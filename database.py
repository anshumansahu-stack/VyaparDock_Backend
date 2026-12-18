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
  • ``serverSelectionTimeoutMS`` is kept low (3s) so a misconfigured URI can
    never stall startup or tests for motor's 30s default.
"""

from __future__ import annotations

import os
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

_client: Optional[AsyncIOMotorClient] = None
_database: Optional[AsyncIOMotorDatabase] = None

DEFAULT_DB_NAME = "vyapardock"


def get_mongodb_uri() -> str:
    """Return the configured ``MONGODB_URI`` ('' when unconfigured)."""
    return (os.getenv("MONGODB_URI") or "").strip()


def get_db_name() -> str:
    """Return the configured database name (default: 'vyapardock')."""
    return (os.getenv("MONGODB_DB_NAME") or "").strip() or DEFAULT_DB_NAME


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
        serverSelectionTimeoutMS=3000,
        uuidRepresentation="standard",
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


async def close_database() -> None:
    """Close the motor client (FastAPI shutdown hook)."""
    global _client, _database
    if _client is not None:
        _client.close()
    _client = None
    _database = None