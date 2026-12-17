"""Google OIDC authorization-code flow and one-time browser session handoff."""
import base64
import hashlib
import os
import re
import secrets
import time
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import requests
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse
from google.auth import exceptions as google_errors
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2 import id_token
from pydantic import BaseModel, Field

from workspace import db, digest, limit, postgres_enabled, token

router = APIRouter(prefix="/api/auth")
COOKIE = "contextiq_oidc"
CALLBACK = "/api/auth/google/callback"
CHALLENGE = re.compile(r"^[A-Za-z0-9_-]{43}$")


def pkce(value):
    return base64.urlsafe_b64encode(hashlib.sha256(value.encode()).digest()).decode().rstrip("=")


def settings():
    # Render and other dashboards can preserve a newline when values are pasted.
    # Environment values are tokens/URLs, so surrounding whitespace is never valid.
    client_id = (os.getenv("GOOGLE_CLIENT_ID") or "").strip()
    secret = (os.getenv("GOOGLE_CLIENT_SECRET") or "").strip()
    redirect = (os.getenv("GOOGLE_REDIRECT_URI") or "").strip()
    frontend = (os.getenv("AUTH_FRONTEND_URL") or "").strip()
    if not client_id or not secret or not redirect or not frontend:
        raise HTTPException(503, "Google sign-in is unavailable.")
    for url, allowed_paths in ((redirect, {CALLBACK}), (frontend, {"", "/"})):
        try:
            parsed = urlsplit(url)
            port = parsed.port
        except ValueError:
            raise HTTPException(503, "Google sign-in URL configuration is invalid.") from None
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"} and os.getenv("APP_ENV") != "production"
        if ((parsed.scheme != "https" and not (local and parsed.scheme == "http")) or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or port == 0 or parsed.path not in allowed_paths):
            raise HTTPException(503, "Google sign-in URL configuration is invalid.")
    return client_id, secret, redirect, frontend.rstrip("/")


def verify_google_code(code, flow, config):
    client_id, secret, redirect, _ = config
    result = requests.post("https://oauth2.googleapis.com/token", data={
        "grant_type": "authorization_code", "code": code, "client_id": client_id,
        "client_secret": secret, "redirect_uri": redirect, "code_verifier": flow["verifier"],
    }, timeout=10)
    result.raise_for_status()
    transport = GoogleRequest()

    def bounded_transport(url, method="GET", **kwargs):
        return transport(url, method=method, **(kwargs | {"timeout": 10}))

    return id_token.verify_oauth2_token(result.json()["id_token"], bounded_transport, audience=client_id)


def google_account(claims):
    subject = claims["sub"]
    email = claims["email"]
    display_name = str(claims.get("name") or email)[:256]
    with db() as conn:
        if postgres_enabled():
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", ("google:"+subject,))
        else:
            conn.execute("BEGIN IMMEDIATE")
        known = conn.execute("SELECT user_id FROM google_identities WHERE subject=?", (subject,)).fetchone()
        if known:
            uid = known["user_id"]
            conn.execute("UPDATE google_identities SET email=?,display_name=? WHERE subject=?",
                         (email, display_name, subject))
        else:
            uid = str(uuid4())
            conn.execute("INSERT INTO users(id) VALUES (?)", (uid,))
            conn.execute("INSERT INTO google_identities(subject,user_id,email,display_name) VALUES (?,?,?,?)",
                         (subject, uid, email, display_name))
    return uid


@router.get("/google/start")
def google_start(challenge: str, request: Request):
    config = settings()
    client_id, _, redirect, _ = config
    limit("oidc-start:" + (request.client.host if request.client else "unknown"), 15)
    if not CHALLENGE.fullmatch(challenge):
        raise HTTPException(422, "Invalid sign-in challenge.")
    state, browser, nonce, verifier = (secrets.token_urlsafe(32) for _ in range(4))
    now = time.time()
    with db() as conn:
        conn.execute("DELETE FROM oauth_flows WHERE expires<=?", (now,))
        conn.execute("INSERT INTO oauth_flows VALUES (?,?,?,?,?,?)",
                     (digest(state), digest(browser), nonce, verifier, challenge, now + 600))
    url = "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode({
        "client_id": client_id, "redirect_uri": redirect, "response_type": "code",
        "scope": "openid email profile", "state": state, "nonce": nonce,
        "prompt": "select_account",
        "code_challenge": pkce(verifier), "code_challenge_method": "S256",
    })
    response = RedirectResponse(url, status_code=303, headers={"Cache-Control":"no-store","Referrer-Policy":"no-referrer"})
    response.set_cookie(COOKIE, browser, httponly=True, secure=redirect.startswith("https://"),
                        samesite="lax", path=CALLBACK, max_age=600)
    return response


@router.get("/google/callback")
def google_callback(request: Request, state: str = "", code: str = ""):
    config = settings()
    client_id, _, redirect, frontend = config
    browser = request.cookies.get(COOKIE, "")
    with db() as conn:
        flow = conn.execute("""DELETE FROM oauth_flows WHERE state=? AND browser=? AND expires>?
            RETURNING nonce,verifier,challenge""", (digest(state), digest(browser), time.time())).fetchone()
    suffix = "#signin_error=1"
    if flow and code:
        try:
            claims = verify_google_code(code, flow, config)
            if (claims.get("nonce") != flow["nonce"] or claims.get("azp", client_id) != client_id
                    or claims.get("email_verified") is not True or not claims.get("sub") or not claims.get("email")):
                raise ValueError("Invalid identity claims")
        except (ValueError, KeyError, requests.RequestException, google_errors.GoogleAuthError):
            claims = None
        if claims:
            uid = google_account(claims)
            ticket = secrets.token_urlsafe(32)
            now = time.time()
            with db() as conn:
                conn.execute("DELETE FROM login_tickets WHERE expires<=?", (now,))
                conn.execute("INSERT INTO login_tickets VALUES (?,?,?,?)",
                             (digest(ticket), uid, flow["challenge"], now + 60))
            suffix = "#signin_ticket=" + ticket
    response = RedirectResponse(frontend + "/" + suffix, status_code=303,
                                headers={"Cache-Control":"no-store","Referrer-Policy":"no-referrer"})
    if flow:
        response.delete_cookie(COOKIE, path=CALLBACK, secure=redirect.startswith("https://"), httponly=True)
    return response


class Exchange(BaseModel):
    ticket: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    verifier: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")


@router.post("/exchange")
def exchange(body: Exchange, request: Request):
    limit("oidc-exchange:" + (request.client.host if request.client else "unknown"), 20)
    with db() as conn:
        row = conn.execute("""DELETE FROM login_tickets WHERE digest=? AND challenge=? AND expires>?
            RETURNING user_id""", (digest(body.ticket), pkce(body.verifier), time.time())).fetchone()
    if not row:
        raise HTTPException(401, "Sign-in expired or invalid. Start again.")
    return {"token": token(row["user_id"])}
