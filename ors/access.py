"""Admin access rules for the Settings page, kept free of Streamlit so they can be tested.

Identity comes from an OpenID Connect sign-in (`st.login`); this module only decides whether a verified
email is on the admin allowlist (`OR_ADMIN_EMAILS`, comma or whitespace separated)."""
from __future__ import annotations

import re
from dataclasses import dataclass

OPEN, LOCKED, LOGIN, DENIED, GRANTED = "open", "locked", "login", "denied", "granted"


def parse_allowlist(raw: str | None) -> frozenset[str]:
    return frozenset(e.strip().lower() for e in re.split(r"[,\s;]+", raw or "") if e.strip())


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str

    @property
    def allowed(self) -> bool:
        return self.state in (OPEN, GRANTED)


def decide(allowlist: frozenset[str], auth_configured: bool, logged_in: bool, email: str | None,
           email_verified: bool | None = None) -> Decision:
    """Fail closed as soon as an allowlist exists; stay open only when no access control is configured at all."""
    if not allowlist and not auth_configured:
        return Decision(OPEN, "No access control configured (local development mode).")
    if not auth_configured:
        return Decision(LOCKED, "OR_ADMIN_EMAILS is set but no [auth] provider is configured in secrets.")
    if not allowlist:
        return Decision(LOCKED, "Sign-in is configured but OR_ADMIN_EMAILS is empty, so nobody is an admin.")
    if not logged_in:
        return Decision(LOGIN, "Sign in to manage settings.")
    if email_verified is False:
        return Decision(DENIED, "Your identity provider reports this email as unverified.")
    if (email or "").strip().lower() not in allowlist:
        return Decision(DENIED, f"{email or 'This account'} is not on the admin list.")
    return Decision(GRANTED, f"Signed in as {email}.")
