"""Async MongoDB (motor) connection lifecycle for the VyaparDock API.

Subphase 2B introduced the Master Profile Vault: a per-user MongoDB document
store behind the ``/api/auth/*`` and ``/api/vault`` endpoints. This module
owns the single lazy ``AsyncIOMotorClient`` singleton, the unique-index
bootstrap (``users.google_sub`` and ``master_vault.user_id``) and the
graceful shutdown hook wired into FastAPI's lifespan in ``main.py``.

Design notes:
  • The client is created LAZILY on first use and NEVER connects at import
    time — test suites and local dev without a running Mongo server keep
    working (``pipeline/test.py`` relies on this).
  • When ``MONGODB_URI`` is unset the whole database layer degrades to
    ``None`` and the auth/vault routes answer 503 ("MongoDB is not
    configured") — every other endpoint (``/health``, ``/analyse``,
    ``/generate-resume-draft``) is completely unaffected.
  • Purification fix — Atlas cold-start tolerance: the old 3s
    ``serverSelectionTimeoutMS`` aborted the index bootstrap during Render
    cold starts and Atlas DNS SRV discovery / replica-set elections
    (``ReplicaSetNoPrimary: No replica set members found yet, Timeout: 3.0s``)
    BEFORE a primary existed. The timeouts now default to 20s (server
    selection) / 15s (connect) — overridable via
    ``MONGODB_SERVER_SELECTION_TIMEOUT_MS`` / ``MONGODB_CONNECT_TIMEOUT_MS``
    — and ``main.py``'s lifespan schedules ``retry_index_bootstrap()`` as a
    background task when the startup attempt fails, so a slow Atlas election
    never permanently skips the unique indexes.
  • ``certifi.where()`` is passed as ``tlsCAFile`` whenever the URI uses TLS
    (``mongodb+srv://`` or ``ssl=true``) so handshake latency / stale system
    CA bundles can never break the encrypted connection.
"""

from __future__ import annotations

import asyncio
import os
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

try:  # certifi ships with the pymongo/motor TLS stack — fall back gracefully
    # to pymongo's bundled CA handling when the package is unavailable.
    import certifi
except ImportError:  # pragma: no cover — certifi is pinned in requirements.txt
    certifi = None  # type: ignore[assignment]

_client: Optional[AsyncIOMotorClient] = None
_database: Optional[AsyncIOMotorDatabase] = None

DEFAULT_DB_NAME = "vyapardock"

# --- Purification: Atlas cold-start timeout + bootstrap-retry policy ---------
# Generous defaults so a free-tier Atlas cluster that is waking from pause (or
# mid replica-set election after a Render cold start) still completes server
# selection. Both are overridable via env without a code change.
DEFAULT_SERVER_SELECTION_TIMEOUT_MS = 20000
DEFAULT_CONNECT_TIMEOUT_MS = 15000
# Background index-bootstrap retry policy (main.py lifespan): after the single
# startup attempt fails, retry_index_bootstrap() keeps trying on this cadence
# instead of permanently skipping the unique indexes for the process lifetime.
INDEX_BOOTSTRAP_RETRY_ATTEMPTS = 3
INDEX_BOOTSTRAP_RETRY_DELAY_S = 10.0


def get_mongodb_uri() -> str:
    """Return the configured ``MONGODB_URI`` ('' when unconfigured)."""
    return (os.getenv("MONGODB_URI") or "").strip()


def get_db_name() -> str:
    """Return the configured database name (default: 'vyapardock')."""
    return (os.getenv("MONGODB_DB_NAME") or "").strip() or DEFAULT_DB_NAME


def _env_timeout_ms(env_var: str, default_ms: int) -> int:
    """Read a positive-int timeout override from the environment.

    Malformed / non-positive values fall back to the shipped default so a
    typo in ``.env`` can never wedge the driver with ``0`` (infinite wait) or
    crash startup.
    """
    raw = (os.getenv(env_var) or "").strip()
    if not raw:
        return default_ms
    try:
        value = int(raw)
    except ValueError:
        return default_ms
    return value if value > 0 else default_ms


def get_server_selection_timeout_ms() -> int:
    """Server-selection timeout (default 20000ms, env-overridable)."""
    return _env_timeout_ms(
        "MONGODB_SERVER_SELECTION_TIMEOUT_MS", DEFAULT_SERVER_SELECTION_TIMEOUT_MS
    )


def get_connect_timeout_ms() -> int:
    """TCP connect timeout (default 15000ms, env-overridable)."""
    return _env_timeout_ms("MONGODB_CONNECT_TIMEOUT_MS", DEFAULT_CONNECT_TIMEOUT_MS)


def _tls_ca_file(uri: str) -> Optional[str]:
    """Return ``certifi.where()`` for TLS URIs, ``None`` for plain local Mongo.

    Atlas free-tier clusters are always encrypted; pinning the CA bundle that
    ships with the Python environment removes any dependence on the host's
    system trust store (a common source of handshake failures on Render).
    """
    lowered = (uri or "").lower()
    uses_tls = lowered.startswith("mongodb+srv://") or "ssl=true" in lowered
    if uses_tls and certifi is not None:
        return certifi.where()
    return None


def get_database() -> Optional[AsyncIOMotorDatabase]:
    """Return the lazily-created ``AsyncIOMotorDatabase``, or ``None`` when
    ``MONGODB_URI`` is not configured. No network I/O happens here — motor
    only connects on the first actual operation."""
    global _client, _database
    if _database is not None:
        return _database
    uri = get_mongodb_uri()
    if not uri:
        return None
    _client = AsyncIOMotorClient(
        uri,
        serverSelectionTimeoutMS=get_server_selection_timeout_ms(),
        connectTimeoutMS=get_connect_timeout_ms(),
        uuidRepresentation="standard",
        tlsCAFile=_tls_ca_file(uri),
    )
    _database = _client[get_db_name()]
    return _database


async def ensure_indexes() -> bool:
    """Create the unique indexes backing the auth + vault collections.

    Returns ``True`` when the indexes were created, ``False`` when MongoDB is
    not configured. Raises whatever pymongo/motor raises when the server is
    unreachable — ``main.py``'s lifespan catches that and boots anyway (the
    non-DB endpoints keep working; auth/vault answer 503).
    """
    database = get_database()
    if database is None:
        return False
    await database.users.create_index("google_sub", unique=True)
    await database.master_vault.create_index("user_id", unique=True)
    return True


async def retry_index_bootstrap(
    attempts: int = INDEX_BOOTSTRAP_RETRY_ATTEMPTS,
    delay_s: float = INDEX_BOOTSTRAP_RETRY_DELAY_S,
) -> bool:
    """Purification — retrying index bootstrap for Atlas cold starts.

    ``main.py``'s lifespan calls this as a BACKGROUND task when the single
    startup ``ensure_indexes()`` attempt raised (e.g. ``ReplicaSetNoPrimary``
    while a free-tier cluster wakes from pause). Each attempt gets the full
    (generous) server-selection window plus a short delay between tries, so a
    slow replica-set election completes without ever permanently skipping the
    unique indexes for the process lifetime.

    Returns ``True`` on the first successful attempt (or when MongoDB is not
    configured), ``False`` when every attempt was exhausted.
    """
    for attempt in range(1, attempts + 1):
        try:
            ready = await ensure_indexes()
            if ready:
                print(
                    f"[database] MongoDB index bootstrap succeeded on retry "
                    f"{attempt}/{attempts} — users/master_vault indexes ensured."
                )
            return ready
        except Exception as exc:
            print(
                f"[database] MongoDB index bootstrap retry {attempt}/{attempts} "
                f"failed: {exc}"
            )
            if attempt < attempts:
                await asyncio.sleep(delay_s)
    print(
        "[database] MongoDB index bootstrap retries exhausted — auth/vault "
        "routes will keep answering 503 until the next restart."
    )
    return False


async def close_database() -> None:
    """Close the motor client (FastAPI shutdown hook)."""
    global _client, _database
    if _client is not None:
        _client.close()
    _client = None
    _database = None