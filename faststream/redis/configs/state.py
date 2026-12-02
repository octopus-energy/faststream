from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Generic, TypeVar

from redis.asyncio.client import Redis
from redis.asyncio.cluster import RedisCluster
from redis.asyncio.connection import ConnectionPool
from redis.asyncio.sentinel import Sentinel

from faststream.__about__ import __version__
from faststream.exceptions import IncorrectState
from faststream.redis._compat import REDIS_V720

if REDIS_V720:
    from redis.driver_info import DriverInfo


ClientT = TypeVar("ClientT")


def _get_driver_info() -> dict[str, Any]:
    if REDIS_V720:
        return {
            "driver_info": DriverInfo(
                name="faststream",
                lib_version=__version__,
            )
        }
    return {
        "lib_name": "faststream",
        "lib_version": __version__,
    }


def _ensure_cluster_pubsub_supported() -> None:
    """Ensure the installed redis-py supports async cluster pub/sub.

    The async ``RedisCluster`` only gained ``publish`` / ``pubsub`` in
    redis-py 8.0.0; on older versions cluster channels cannot work.
    """
    if not hasattr(RedisCluster, "pubsub"):
        msg = (
            "Redis Cluster support requires redis-py >= 8.0.0 for native async "
            "pub/sub. Please upgrade with: pip install 'redis>=8.0.0'."
        )
        raise IncorrectState(msg)


class ConnectionState(ABC, Generic[ClientT]):
    """Base connection state."""

    __slots__ = (
        "_client",
        "_connected",
        "_options",
    )

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        self._options = options or {}

        self._connected = False
        self._client: ClientT | None = None

    @property
    def client(self) -> ClientT:
        if not self._client:
            msg = "Connection is not available yet. Please, connect the broker first."
            raise IncorrectState(msg)

        return self._client

    def __bool__(self) -> bool:
        return self._connected

    @abstractmethod
    async def connect(self) -> ClientT: ...

    async def disconnect(self) -> None:
        if self._client:
            await self._client.aclose()  # type: ignore[attr-defined]

        self._client = None
        self._connected = False


class RedisConnectionState(ConnectionState["Redis[bytes]"]):
    __slots__ = ()

    async def connect(self) -> "Redis[bytes]":
        connection_kwargs = self._options | _get_driver_info()
        pool_class = connection_kwargs.pop("connection_pool_class", ConnectionPool)

        pool = pool_class(**connection_kwargs)
        client: Redis[bytes] = Redis.from_pool(pool)  # type: ignore[attr-defined]

        self._client = client
        self._connected = True

        return client


class RedisSentinelConnectionState(RedisConnectionState):
    """Builds the client via ``Sentinel.master_for`` for HA / failover.

    The underlying ``SentinelConnectionPool`` re-discovers the current master
    on every reconnect, so publishers and stream consumers fail over for free
    (both go through ``connection.client``).
    """

    __slots__ = (
        "_master_name",
        "_sentinel_kwargs",
        "_sentinels",
    )

    def __init__(
        self,
        options: dict[str, Any] | None = None,
        *,
        sentinels: Sequence[tuple[str, int]],
        master_name: str,
        sentinel_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(options)
        self._sentinels = list(sentinels)
        self._master_name = master_name
        self._sentinel_kwargs = sentinel_kwargs

    async def connect(self) -> "Redis[bytes]":
        # ``host``/``port`` describe a single node and are meaningless for
        # Sentinel — the master address is discovered from the sentinels.
        connection_kwargs = {
            k: v for k, v in self._options.items() if k not in {"host", "port"}
        }
        connection_kwargs |= _get_driver_info()

        manager = Sentinel(
            self._sentinels,
            sentinel_kwargs=dict(self._sentinel_kwargs)
            if self._sentinel_kwargs is not None
            else None,
            **connection_kwargs,
        )
        client: Redis[bytes] = manager.master_for(self._master_name)

        self._client = client
        self._connected = True

        return client


class RedisClusterConnectionState(ConnectionState["RedisCluster[bytes]"]):
    """Manages a Redis Cluster connection lifecycle using the async client.

    redis-py >= 8.0.0 is required: the async ``RedisCluster`` exposes native
    ``publish`` / ``pubsub`` (cluster pub/sub) only from 8.0.0 onwards. The
    connection defaults to ``legacy_responses=True`` so RESP3 (the redis-8
    default) still yields RESP2-compatible response shapes.
    """

    __slots__ = ()

    async def connect(self) -> "RedisCluster[bytes]":
        if self._connected:
            return self._client  # type: ignore[return-value]

        _ensure_cluster_pubsub_supported()

        connection_kwargs = {k: v for k, v in self._options.items() if v is not None}
        connection_kwargs.setdefault("legacy_responses", True)
        connection_kwargs |= _get_driver_info()

        client: RedisCluster[bytes] = RedisCluster(**connection_kwargs)
        self._client = client
        self._connected = True
        return client
