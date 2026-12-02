import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
import zmqtt
from dirty_equals import IsPartialDataclass

from faststream.mqtt import MQTTBroker
from tests.brokers.base.consume import BrokerRealConsumeTestcase

from .basic import MQTTTestcaseConfig


class _FailingSubscription:
    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def detach(self) -> None:
        pass

    def __aiter__(self) -> "_FailingSubscription":
        return self

    async def __anext__(self) -> zmqtt.Message:
        msg = "Connection recovery failed"
        raise zmqtt.MQTTDisconnectedError(msg)


class _RecordingSubscription:
    """Minimal fake zmqtt.Subscription recording stop() vs detach() calls."""

    def __init__(
        self,
        *,
        messages: list[zmqtt.Message] | None = None,
        unsubscribe_result: zmqtt.UnsubscribeResult | None = None,
    ) -> None:
        self.events: list[str] = []
        self._detached = False
        self._messages = list(messages or ())
        self._unsubscribe_result = unsubscribe_result or zmqtt.UnsubscribeResult(
            topic_filters=("test",),
            reason_codes=(0,),
            properties=None,
        )

    async def start(self) -> None:
        self.events.append("start")

    async def stop(self) -> zmqtt.UnsubscribeResult:
        self.events.append("stop")
        return self._unsubscribe_result

    async def detach(self) -> None:
        self.events.append("detach")
        self._detached = True

    def __aiter__(self) -> "_RecordingSubscription":
        return self

    async def __anext__(self) -> zmqtt.Message:
        if self._messages:
            return self._messages.pop(0)
        if self._detached:
            msg = "Subscription detached"
            raise zmqtt.MQTTDisconnectedError(msg)
        await asyncio.sleep(1e9)
        raise StopAsyncIteration  # pragma: no cover


def _make_fake_client(
    subscriptions: dict[str, _RecordingSubscription],
    disconnect_events: list[str] | None = None,
) -> MagicMock:
    client = MagicMock()
    client.connect = AsyncMock()

    async def disconnect() -> None:
        if disconnect_events is not None:
            disconnect_events.append("disconnect")

    client.disconnect = AsyncMock(side_effect=disconnect)

    def subscribe(topic: str, *_a: object, **_kw: object) -> _RecordingSubscription:
        return subscriptions[topic]

    client.subscribe = MagicMock(side_effect=subscribe)
    return client


@pytest.mark.mqtt()
@pytest.mark.asyncio()
async def test_broker_stop_detaches_by_default_and_unsubscribes_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = MQTTBroker()
    default_sub = broker.subscriber("sensors/default")
    unsub_sub = broker.subscriber("sensors/unsub", unsubscribe_on_disconnect=True)

    @default_sub
    async def handle_default() -> None:
        pass

    @unsub_sub
    async def handle_unsub() -> None:
        pass

    rec_default = _RecordingSubscription()
    rec_unsub = _RecordingSubscription()
    fake_client = _make_fake_client({
        "sensors/default": rec_default,
        "sensors/unsub": rec_unsub,
    })
    monkeypatch.setattr(zmqtt, "MQTTClient", lambda **_kw: fake_client)

    await broker.start()
    await broker.stop()

    assert rec_default.events == ["start", "detach"]
    assert default_sub.last_unsubscribe_result is None

    assert rec_unsub.events == ["start", "stop"]
    assert unsub_sub.last_unsubscribe_result == rec_unsub._unsubscribe_result
    fake_client.disconnect.assert_awaited_once()


@pytest.mark.mqtt()
@pytest.mark.asyncio()
async def test_explicit_subscriber_stop_unsubscribes_and_survives_broker_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = MQTTBroker()
    subscriber = broker.subscriber("sensors/temp")

    @subscriber
    async def handle() -> None:
        pass

    rec_sub = _RecordingSubscription()
    fake_client = _make_fake_client({"sensors/temp": rec_sub})
    monkeypatch.setattr(zmqtt, "MQTTClient", lambda **_kw: fake_client)

    await broker.start()
    await subscriber.stop()
    result = subscriber.last_unsubscribe_result
    assert rec_sub.events == ["start", "stop"]
    assert result == rec_sub._unsubscribe_result

    await broker.stop()
    assert rec_sub.events == ["start", "stop"]
    assert subscriber.last_unsubscribe_result is result


@pytest.mark.mqtt()
@pytest.mark.asyncio()
async def test_dynamic_subscriber_stop_after_broker_restart_still_unsubscribes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = MQTTBroker()
    first_sub = broker.subscriber("sensors/initial")

    @first_sub
    async def handle_initial() -> None:
        pass

    rec_first = _RecordingSubscription()
    rec_second = _RecordingSubscription()
    rec_dynamic = _RecordingSubscription()
    clients = iter([
        _make_fake_client({"sensors/initial": rec_first}),
        _make_fake_client({
            "sensors/initial": rec_second,
            "sensors/dynamic": rec_dynamic,
        }),
    ])
    monkeypatch.setattr(zmqtt, "MQTTClient", lambda **_kw: next(clients))

    await broker.start()
    await broker.stop()
    assert rec_first.events == ["start", "detach"]

    # Reconnect and stop a dynamic subscriber explicitly: must send UNSUBSCRIBE.
    await broker.start()
    dyn_sub = broker.subscriber("sensors/dynamic", persistent=False)

    @dyn_sub
    async def handle_dynamic() -> None:
        pass

    await dyn_sub.start()
    await dyn_sub.stop()

    assert rec_dynamic.events == ["start", "stop"]
    assert dyn_sub.last_unsubscribe_result == rec_dynamic._unsubscribe_result

    await broker.stop()
    assert rec_second.events == ["start", "detach"]


@pytest.mark.mqtt()
@pytest.mark.asyncio()
async def test_broker_stop_detaches_before_draining_inflight_handler_and_disconnecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    handler_started = asyncio.Event()
    release_handler = asyncio.Event()

    broker = MQTTBroker()
    subscriber = broker.subscriber("sensors/inflight", qos=zmqtt.QoS.AT_LEAST_ONCE)

    @subscriber
    async def handle(body: str) -> None:
        events.append(f"handle_start:{body}")
        handler_started.set()
        await release_handler.wait()
        events.append(f"handle_end:{body}")

    raw_msg = zmqtt.Message(
        topic="sensors/inflight",
        payload=b'"hello"',
        qos=zmqtt.QoS.AT_LEAST_ONCE,
        retain=False,
    )
    rec_sub = _RecordingSubscription(messages=[raw_msg])

    async def recording_detach() -> None:
        events.append("detach")
        rec_sub._detached = True

    rec_sub.detach = recording_detach  # type: ignore[method-assign]
    fake_client = _make_fake_client(
        {"sensors/inflight": rec_sub},
        disconnect_events=events,
    )
    monkeypatch.setattr(zmqtt, "MQTTClient", lambda **_kw: fake_client)

    await broker.start()
    await asyncio.wait_for(handler_started.wait(), timeout=5.0)

    stop_task = asyncio.create_task(broker.stop())
    await asyncio.sleep(0.02)
    assert "detach" in events
    assert "disconnect" not in events

    release_handler.set()
    await asyncio.wait_for(stop_task, timeout=5.0)

    assert events == [
        "handle_start:hello",
        "detach",
        "handle_end:hello",
        "disconnect",
    ]


@pytest.mark.mqtt()
@pytest.mark.asyncio()
async def test_terminal_subscription_failure_is_not_restarted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FASTSTREAM_SUPERVISOR_DISABLED", "0")
    broker = MQTTBroker()
    subscriber = broker.subscriber("test")

    @subscriber
    async def handle() -> None:
        pass

    broker._setup_logger()

    async def create_subscription() -> None:
        subscriber._subscription = _FailingSubscription()  # type: ignore[assignment]

    monkeypatch.setattr(subscriber, "_create_subscription", create_subscription)

    await subscriber.start()
    await asyncio.gather(*subscriber.tasks_supervisor.tasks, return_exceptions=True)
    await asyncio.sleep(0)

    assert len(subscriber.tasks_supervisor.tasks) == 1
    await subscriber.stop()


@pytest.mark.connected()
@pytest.mark.mqtt()
@pytest.mark.asyncio()
class TestConsume(MQTTTestcaseConfig, BrokerRealConsumeTestcase):
    async def test_unsubscribe_result(self, queue: str) -> None:
        broker = self.get_broker()
        subscriber = broker.subscriber(queue)

        async with self.patch_broker(broker) as br:
            await br.start()
            assert await subscriber.get_one(timeout=0.01) is None
            assert subscriber.last_unsubscribe_result is None

            await subscriber.stop()
            result = subscriber.last_unsubscribe_result
            assert result == IsPartialDataclass(
                topic_filters=(queue,),
                reason_codes=(0,) if self.version == "5.0" else (),
            )

            await subscriber.stop()
            assert subscriber.last_unsubscribe_result is result

        assert subscriber.last_unsubscribe_result is result

    async def test_broker_stop_preserves_persistent_session_and_replays_offline_qos1(
        self,
        queue: str,
    ) -> None:
        client_id = f"faststream-replay-{uuid.uuid4().hex[:12]}"
        session_expiry_interval = 0 if self.version == "3.1.1" else 60

        # 1. Subscribe with QoS 1 on a persistent session, then shut down cleanly
        #    (detaches without sending UNSUBSCRIBE).
        broker1 = self.get_broker(
            client_id=client_id,
            clean_session=False,
            session_expiry_interval=session_expiry_interval,
        )
        sub1 = broker1.subscriber(queue, qos=zmqtt.QoS.AT_LEAST_ONCE)

        @sub1
        async def handle1(body: str) -> None:
            pass

        async with self.patch_broker(broker1) as br1:
            await br1.start()
        assert sub1.last_unsubscribe_result is None

        # 2. Publish a QoS 1 message while the subscriber is offline.
        publisher_broker = self.get_broker()
        async with self.patch_broker(publisher_broker) as pub:
            await pub.start()
            await pub.publish("offline-msg", queue, qos=zmqtt.QoS.AT_LEAST_ONCE)

        # 3. Reconnect with the same client_id; the broker must replay the offline message.
        received: list[str] = []
        replayed = asyncio.Event()
        broker2 = self.get_broker(
            client_id=client_id,
            clean_session=False,
            session_expiry_interval=session_expiry_interval,
        )
        sub2 = broker2.subscriber(
            queue,
            qos=zmqtt.QoS.AT_LEAST_ONCE,
            unsubscribe_on_disconnect=True,
        )

        @sub2
        async def handle2(body: str) -> None:
            received.append(body)
            replayed.set()

        async with self.patch_broker(broker2) as br2:
            await br2.start()
            await asyncio.wait_for(replayed.wait(), timeout=self.timeout)

        assert received == ["offline-msg"]
        assert sub2.last_unsubscribe_result == IsPartialDataclass(
            topic_filters=(queue,),
            reason_codes=(0,) if self.version == "5.0" else (),
        )

    async def test_consume_with_filter(
        self,
        queue: str,
        mock: MagicMock,
        event: asyncio.Event,
        event2: asyncio.Event,
    ) -> None:
        if self.version == "3.1.1":
            pytest.skip("content_type filtering not supported in MQTT 3.1.1")
        await super().test_consume_with_filter(queue, mock, event, event2)

    @pytest.mark.asyncio()
    async def test_iteration(
        self,
        queue: str,
        mock: MagicMock,
    ) -> None:
        # Overridden since order is not guaranteed in MQTT.
        expected_messages = {"test_message_1", "test_message_2"}

        broker = self.get_broker(apply_types=True)

        args, kwargs = self.get_subscriber_params(queue)
        subscriber = broker.subscriber(*args, **kwargs)

        async with self.patch_broker(broker) as br:
            await br.start()

            async def publish_test_message() -> None:
                for msg in expected_messages:
                    await br.publish(msg, queue)

            async def consume() -> None:
                index_message = 0
                async for msg in subscriber:
                    result_message = await msg.decode()

                    mock(result_message)

                    index_message += 1
                    if index_message >= len(expected_messages):
                        break

            await asyncio.wait(
                (
                    asyncio.create_task(consume()),
                    asyncio.create_task(publish_test_message()),
                ),
                timeout=self.timeout,
            )

            msgs = {call.args[0] for call in mock.mock_calls}
            assert msgs == expected_messages
