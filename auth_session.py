"""Google OAuth verification, session JWTs and the auth cookie contract.

Subphase 2B — shared by ``auth_routes.py`` (login / me / logout) and
``vault_routes.py`` (the ``get_current_user`` dependency). All settings are
read from the environment AT CALL TIME so tests can flip them per-run:

  GOOGLE_CLIENT_ID      required for ``POST /api/auth/google``
  FRONTEND_URL          where ``POST /api/auth/google/redirect`` sends the
                        browser after the 303 (default http://localhost:5173;
                        production sets https://vyapar-dock.vercel.app)
  JWT_SECRET_KEY        required to sign / verify session tokens
  JWT_COOKIE_SECURE     '1' → Secure cookie (default '0' for local http dev)
  JWT_COOKIE_SAMESITE   'lax' (default) | 'none' | 'strict' — production
                        cross-site deploys (vercel.app → onrender.com) need
                        'none' + SECURE '1'; localhost dev works with the
                        'lax' default because ports never affect SameSite.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt as pyjwt
from fastapi import HTTPException, Request, Response

from database import get_database

SESSION_COOKIE_NAME = "vyapar_session"
JWT_ALGORITHM = "HS256"
SESSION_TTL_DAYS = 7

# The exact 14-key create_resume personalDetails schema (the scalar half of
# step6 TOP_LEVEL_KEYS) — the vault's personalDetails section is bound to it.
# Phase 1 added the OPTIONAL `organisationalEmail` (strict email regex on the
# frontend; the vault stores it as entered and never requires it).
PERSONAL_DETAILS_KEYS: tuple[str, ...] = (
    "firstname",
    "lastname",
    "currRole",
    "currOrg",
    "phone",
    "altphone",
    "email",
    "organisationalEmail",
    "github",
    "linkedin",
    "city",
    "state",
    "country",
    "postalcode",
)


def get_jwt_secret() -> str:
    """Return the configured ``JWT_SECRET_KEY`` ('' when unconfigured)."""
    return (os.getenv("JWT_SECRET_KEY") or "").strip()


def get_google_client_id() -> str:
    """Return the configured ``GOOGLE_CLIENT_ID`` ('' when unconfigured)."""
    return (os.getenv("GOOGLE_CLIENT_ID") or "").strip()


def get_frontend_url() -> str:
    """Return the configured ``FRONTEND_URL`` (no trailing slash).

    Landing target of the ``POST /api/auth/google/redirect`` 303 — the SPA
    origin (https://vyapar-dock.vercel.app in production, http://localhost:5173
    in local dev). Read AT CALL TIME so tests can flip it per-run (the same
    convention as every other setting in this module).
    """
    value = (os.getenv("FRONTEND_URL") or "http://localhost:5173").strip()
    return value.rstrip("/")


def _cookie_samesite() -> str:
    value = (os.getenv("JWT_COOKIE_SAMESITE") or "lax").strip().lower()
    return value if value in {"lax", "strict", "none"} else "lax"


def _cookie_secure() -> bool:
    return (os.getenv("JWT_COOKIE_SECURE") or "0").strip() == "1"


def create_session_token(google_sub: str, email: str) -> str:
    """Sign a stateless HS256 session token (``sub`` = google_sub, 7-day TTL)."""
    secret = get_jwt_secret()
    if not secret:
        raise HTTPException(
            status_code=503,
            detail="JWT_SECRET_KEY is not configured on the server.",
        )
    now = datetime.now(timezone.utc)
    payload = {
        "sub": google_sub,
        "email": email,
        "iat": now,
        "exp": now + timedelta(days=SESSION_TTL_DAYS),
    }
    return pyjwt.encode(payload, secret, algorithm=JWT_ALGORITHM)


def read_session_token(request: Request) -> Optional[Dict[str, Any]]:
    """Verify + decode the session cookie; ``None`` when missing/invalid/expired."""
    secret = get_jwt_secret()
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not secret or not token:
        return None
    try:
        return pyjwt.decode(token, secret, algorithms=[JWT_ALGORITHM])
    except pyjwt.PyJWTError:
        return None


def set_session_cookie(response: Response, token: str) -> None:
    """Attach the HTTP-only, SameSite session cookie to an outgoing response."""
    response.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        max_age=SESSION_TTL_DAYS * 24 * 3600,
        path="/",
        httponly=True,
        samesite=_cookie_samesite(),
        secure=_cookie_secure(),
    )


def clear_session_cookie(response: Response) -> None:
    """Expire + clear the session cookie (matching attributes)."""
    response.delete_cookie(
        SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite=_cookie_samesite(),
        secure=_cookie_secure(),
    )


async def get_current_user(request: Request) -> Dict[str, Any]:
    """FastAPI dependency: resolve the session cookie to a ``users`` document.

    401 when the cookie is missing/invalid or the user no longer exists;
    503 when MongoDB is not configured.
    """
    payload = read_session_token(request)
    if not payload or not payload.get("sub"):
        raise HTTPException(
            status_code=401,
            detail="Not authenticated. Sign in with Google first.",
        )
    database = get_database()
    if database is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not configured (MONGODB_URI missing).",
        )
    user = await database.users.find_one({"google_sub": payload["sub"]}, {"_id": 0})
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Session no longer valid. Sign in again.",
        )
    return user


def extract_personal_details_from_google(payload: Dict[str, Any]) -> Dict[str, str]:
    """First-login baseline: map a VERIFIED Google id_token payload onto the
    exact 14-key ``create_resume`` personalDetails schema.

    Only fields Google actually asserts are populated (given_name /
    family_name — or a full-name split when they are absent — plus email);
    everything else stays ``""``. The vault never invents data (the same
    zero-fabrication rule the AI draft sanitizer enforces).
    """
    firstname = str(payload.get("given_name") or "").strip()
    lastname = str(payload.get("family_name") or "").strip()
    if not firstname and not lastname:
        full_name = str(payload.get("name") or "").strip()
        if full_name:
            parts = full_name.split(maxsplit=1)
            firstname = parts[0]
            lastname = parts[1] if len(parts) > 1 else ""
    personal = {key: "" for key in PERSONAL_DETAILS_KEYS}
    personal["firstname"] = firstname
    personal["lastname"] = lastname
    personal["email"] = str(payload.get("email") or "").strip()
    return personal


def verify_google_id_token(credential: str) -> Dict[str, Any]:
    """Verify a Google ID token against ``GOOGLE_CLIENT_ID``.

    Thin wrapper around ``google.oauth2.id_token.verify_oauth2_token`` so the
    Step-11 test suite can patch this single seam instead of the network.
    Raises 503 when unconfigured, 401 on any verification failure.
    """
    client_id = get_google_client_id()
    if not client_id:
        raise HTTPException(
            status_code=503,
            detail="Google sign-in is not configured (GOOGLE_CLIENT_ID missing).",
        )
    try:
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token as google_id_token

        request = google_requests.Request()
        return google_id_token.verify_oauth2_token(credential, request, client_id)
    except HTTPException:
        raise
    except Exception as exc:  # ValueError / google.auth errors → 401
        raise HTTPException(
            status_code=401,
            detail=f"Google token verification failed: {exc}",
        ) from exc