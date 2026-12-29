"""Auth endpoints (Subphase 2B): Google OAuth login, session introspection
and logout.

  POST /api/auth/google — verify the Google id_token, upsert the users
      document, initialize the master_vault on FIRST login (personalDetails
      auto-extracted from the Google payload), issue the HTTP-only
      SameSite=Lax session JWT cookie and return { user, vault, completion }.
  POST /api/auth/google/redirect — the SAME verify/upsert/cookie pipeline for
      the Google GIS ``ux_mode='redirect'`` form_post callback (the credential
      arrives as ``application/x-www-form-urlencoded`` ``credential=...``);
      answers 303 → {FRONTEND_URL}/vault so the browser lands authenticated.
      Kept separate so the JSON endpoint (and its tests/clients) stay intact.
  GET  /api/auth/me     — validate the cookie, return { user, vault, completion }.
  POST /api/auth/logout — clear the session cookie cleanly.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, Depends, Form, HTTPException, Response
from fastapi.responses import RedirectResponse

from auth_session import (
    clear_session_cookie,
    create_session_token,
    get_current_user,
    get_frontend_url,
    set_session_cookie,
    verify_google_id_token,
)
from auth_vault_schemas import (
    AuthSessionResponse,
    GoogleAuthRequest,
    MessageResponse,
    UserOut,
)
from database import get_database
from vault_store import (
    build_first_login_vault,
    compute_completion,
    completion_band,
    fetch_vault_document,
    save_vault_document,
)

router = APIRouter(tags=["Auth"])


async def _upsert_google_user(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Upsert the ``users`` document for a verified Google payload."""
    database = get_database()
    if database is None:
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not configured (MONGODB_URI missing).",
        )
    google_sub = str(payload.get("sub") or "").strip()
    if not google_sub:
        raise HTTPException(
            status_code=401,
            detail="Google token is missing the subject (sub) claim.",
        )
    now = datetime.now(timezone.utc)
    await database.users.update_one(
        {"google_sub": google_sub},
        {
            "$set": {
                "email": str(payload.get("email") or "").strip(),
                "name": str(payload.get("name") or "").strip(),
                "avatar_url": str(payload.get("picture") or "").strip(),
                "last_login_at": now,
            },
            "$setOnInsert": {
                "google_sub": google_sub,
                "created_at": now,
            },
        },
        upsert=True,
    )
    user = await database.users.find_one({"google_sub": google_sub}, {"_id": 0})
    if not user:
        raise HTTPException(status_code=500, detail="User upsert failed unexpectedly.")
    return user


async def _get_or_initialize_vault(
    user_id: str,
    google_payload: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return the stored master_vault; on FIRST login create it from the
    Google payload baseline (auto-extracted personalDetails). An existing
    vault is NEVER overwritten by the Google profile."""
    vault = await fetch_vault_document(user_id)
    if vault is not None:
        return vault
    first_login = build_first_login_vault(google_payload or {})
    return await save_vault_document(user_id, first_login)


@router.post("/api/auth/google", response_model=AuthSessionResponse)
async def google_login(
    body: GoogleAuthRequest,
    response: Response,
) -> AuthSessionResponse:
    """Verify the Google ID token, upsert the user, init the vault on first
    login and open the HTTP-only session cookie."""
    payload = verify_google_id_token(body.credential)
    user = await _upsert_google_user(payload)
    google_sub = str(payload["sub"])
    vault = await _get_or_initialize_vault(google_sub, payload)
    completion = compute_completion(vault)
    set_session_cookie(response, create_session_token(google_sub, user.get("email", "")))
    return AuthSessionResponse(
        user=UserOut(**user),
        vault=vault,
        completion=completion,
        band=completion_band(completion),
    )


@router.post("/api/auth/google/redirect")
async def google_login_redirect(credential: str = Form(...)) -> RedirectResponse:
    """Google GIS ``ux_mode='redirect'`` form_post callback (REDIRECT-FIX).

    ``<GoogleLogin ux_mode='redirect' login_uri=...>`` makes Google POST the
    credential response (``application/x-www-form-urlencoded``, field
    ``credential``) straight to ``login_uri`` — pointing that at this endpoint
    keeps the handoff OFF the Vercel static frontend (which answers 405 to
    POST) and onto FastAPI. Runs the exact same verify → upsert → first-login
    vault init → HTTP-only session cookie pipeline as ``POST
    /api/auth/google``, then answers ``303 See Other`` → ``{FRONTEND_URL}/vault``
    so the browser lands on the vault page already authenticated (303 forces
    the follow-up GET, carrying the Set-Cookie header).
    """
    payload = verify_google_id_token(credential)
    user = await _upsert_google_user(payload)
    google_sub = str(payload["sub"])
    await _get_or_initialize_vault(google_sub, payload)
    token = create_session_token(google_sub, user.get("email", ""))
    # SESSION-TOKEN — the JWT rides BOTH ways: as the HTTP-only
    # SameSite=None; Secure cookie (works wherever third-party cookies are
    # allowed) AND as the #token= URL fragment (the fallback for strict
    # blockers — Safari ITP / Brave / Incognito drop the cross-site cookie;
    # the frontend captures the fragment into sessionStorage and rides it as
    # an Authorization: Bearer header). Fragments are never sent to servers,
    # logged or leaked via Referer, and the SPA scrubs it on mount.
    response = RedirectResponse(
        url=f"{get_frontend_url()}/vault#token={token}",
        status_code=303,
    )
    set_session_cookie(response, token)
    return response


@router.get("/api/auth/me", response_model=AuthSessionResponse)
async def auth_me(
    user: Dict[str, Any] = Depends(get_current_user),
) -> AuthSessionResponse:
    """Validate the session cookie and return the current auth session."""
    vault = await _get_or_initialize_vault(str(user["google_sub"]))
    completion = compute_completion(vault)
    return AuthSessionResponse(
        user=UserOut(**user),
        vault=vault,
        completion=completion,
        band=completion_band(completion),
    )


@router.post("/api/auth/logout", response_model=MessageResponse)
async def logout(response: Response) -> MessageResponse:
    """Clear the HTTP-only session cookie cleanly."""
    clear_session_cookie(response)
    return MessageResponse(status="ok", detail="Logged out — session cookie cleared.")