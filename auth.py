"""
Token-based gate for the Streamlit UI.

If `APP_ACCESS_TOKEN` is unset, auth is disabled (local dev mode).
Otherwise the user must enter the matching token before any analysis runs.

Token comparison uses `hmac.compare_digest` to avoid timing-based leaks.
"""

import hmac
from typing import Optional

import streamlit as st

import config
from logging_setup import get_logger

log = get_logger(__name__)

_SESSION_KEY = "auth_ok"


def _matches(provided: Optional[str]) -> bool:
    if not config.APP_ACCESS_TOKEN:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"),
                               config.APP_ACCESS_TOKEN.encode("utf-8"))


def require_auth() -> bool:
    """Render a token-entry gate when auth is enabled.

    Returns True when the user is authorised (or auth is disabled),
    False when the gate is being shown. Call early in the page render.
    """
    if not config.AUTH_ENABLED:
        return True

    if st.session_state.get(_SESSION_KEY):
        return True

    st.markdown(
        """
<div style="max-width:480px;margin:4rem auto;padding:2rem;border:1px solid #1a2d40;
border-radius:14px;background:#040d19;text-align:center;">
  <h2 style="color:#4fc3f7;margin-top:0;">🔒 Access Required</h2>
  <p style="color:#78909c;">Enter the access token to use AeroVision.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    token = st.text_input("Access token", type="password", label_visibility="collapsed",
                          placeholder="Access token")
    submitted = st.button("Unlock", type="primary", use_container_width=True)

    if submitted:
        if _matches(token):
            st.session_state[_SESSION_KEY] = True
            log.info("Auth success")
            st.rerun()
        else:
            log.warning("Auth failure (token length=%d)", len(token or ""))
            st.error("Wrong token.")
    return False
