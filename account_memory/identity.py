"""Authorize an already verified Streamlit OIDC principal, never a browser-supplied ID."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import time
from urllib.parse import urlsplit


class AccessError(RuntimeError):
    """Only fixed messages are safe to display. Do not log claims or provider errors."""


class Stale(AccessError):
    """Concurrent change. Discard the in-flight workspace instead of retrying a write."""


class SignedOut(AccessError):
    """Missing, expired or revoked identity."""


@dataclass(frozen=True, repr=False)
class Identity:
    owner: str
    ticket: str
    expires: int

    def check(self) -> None:
        if time.time() >= self.expires:
            raise SignedOut()


def _id(*parts) -> str:
    return sha256(json.dumps(parts, separators=(",", ":")).encode("ascii")).hexdigest()


def authorize(user: Mapping, issuer: str, client_id: str) -> Identity | None:
    """Only call with st.user from the configured, single OIDC provider.

    Streamlit verifies the login response and signs its identity cookie. That
    cookie can outlive the ID token. Enforce the ID token lifetime ourselves.
    """
    url = urlsplit(issuer)
    if (url.scheme != "https" or not url.hostname or url.username is not None or url.query
            or url.fragment or not isinstance(client_id, str) or not client_id.strip()):
        raise AccessError()
    if user.get("is_logged_in") is False:
        return None
    subject, audience = user.get("sub"), user.get("aud")
    issued, expires, start = user.get("iat"), user.get("exp"), user.get("nbf", 0)
    now = time.time()
    if (user.get("is_logged_in") is not True or user.get("iss") != issuer
            or type(subject) is not str or not 1 <= len(subject) <= 255
            or not subject.isascii() or subject != subject.strip() or not subject.isprintable()
            or not all(type(t) is int for t in (issued, expires, start))
            or not 0 < issued <= now < expires or start > now):
        raise SignedOut()
    audiences = [audience] if isinstance(audience, str) else audience
    if (not isinstance(audiences, list) or not all(type(a) is str for a in audiences)
            or client_id not in audiences or user.get("azp", client_id) != client_id
            or (len(audiences) > 1 and "azp" not in user)):
        raise SignedOut()
    # OIDC defines (issuer, subject) as the stable identifier. No email, display
    # name, session_state, attachment, query parameter or prompt participates.
    owner = _id("echo-owner-v1", issuer, subject)
    ticket = _id("echo-login-v1", owner, issued, expires, user.get("nonce"), user.get("sid"))
    return Identity(owner, ticket, expires)
