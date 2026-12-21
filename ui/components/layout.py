"""Shared page layout pieces."""

from __future__ import annotations

import streamlit as st


def page_header(kicker: str, title: str, lead: str = "") -> None:
    """Consistent page title block: small colored kicker, bold title, optional lead text."""
    lead_html = f'<p class="rai-lead">{lead}</p>' if lead else ""
    st.html(
        f'<div class="rai-page-head"><div class="rai-kicker">{kicker}</div>'
        f'<div class="rai-h1">{title}</div>{lead_html}</div>'
    )


def why(text: str, tag: str = "Why this?") -> None:
    """One-line explanation of why the current feature exists (shown at the top of a tab or block)."""
    st.html(f'<div class="rai-why"><span class="rai-why-tag">{tag}</span><span>{text}</span></div>')
