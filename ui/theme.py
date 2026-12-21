"""Light/dark theme.

Streamlit has no Python API to change the theme, but its frontend reads the
user's choice ("Light", "Dark" or "System") from localStorage. This module:
  1. keeps our own choice in a cookie, so Python can read it (`is_dark`);
  2. `theme_sync()` (every page) makes Streamlit's stored choice match the cookie.
     Light is the default, even when the operating system is in dark mode;
  3. `theme_picker()` (Settings page) switches in the browser: it saves the choice
     and reloads the page at once, without waiting for a Python rerun.
"""

from __future__ import annotations

import streamlit as st

COOKIE = "rai_theme"

# Shared JavaScript: save the choice in the cookie and in Streamlit's localStorage keys
_SET_THEME_JS = """
window.raiSetTheme = function (mode) {
  const want = JSON.stringify(mode === "dark" ? "Dark" : "Light");
  document.cookie = "%(cookie)s=" + mode + "; path=/; max-age=31536000; SameSite=Lax";
  // Streamlit keeps one key per page path, e.g. stActiveTheme-/-v2 or stActiveTheme-/settings-v2
  const keys = new Set(Object.keys(localStorage).filter(k => k.startsWith("stActiveTheme-")));
  keys.add("stActiveTheme-/-v2");
  keys.add("stActiveTheme-" + window.location.pathname + "-v2");
  keys.forEach(k => localStorage.setItem(k, want));
};
""" % {"cookie": COOKIE}

_SYNC_JS = """
<script>
(function () {
  %(set_theme)s
  // Step 1: the saved choice (light when nothing was chosen yet)
  const match = document.cookie.match(/(?:^|; )%(cookie)s=(light|dark)/);
  const mode = match ? match[1] : "light";
  window.raiSetTheme(mode);
  // Step 2: compare with what is on screen; reload once if Streamlit started with the other theme
  const app = document.querySelector(".stApp");
  if (!app) return;
  const rgb = (getComputedStyle(app).backgroundColor.match(/\\d+/g) || [255, 255, 255]).map(Number);
  const shownDark = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 128;
  const tries = Number(sessionStorage.getItem("rai_theme_reloads") || 0);
  if (shownDark !== (mode === "dark") && tries < 2) {
    sessionStorage.setItem("rai_theme_reloads", String(tries + 1));
    window.location.reload();
  } else {
    sessionStorage.removeItem("rai_theme_reloads");
  }
})();
</script>
"""

_PICKER_HTML = """
<div class="rai-theme-picker" role="radiogroup" aria-label="Theme">
  <button type="button" id="rai-theme-light" class="%(light_cls)s">☀&nbsp; Light</button>
  <button type="button" id="rai-theme-dark" class="%(dark_cls)s">☾&nbsp; Dark</button>
</div>
<script>
(function () {
  %(set_theme)s
  ["light", "dark"].forEach(function (mode) {
    const button = document.getElementById("rai-theme-" + mode);
    if (!button) return;
    button.addEventListener("click", function () {
      if (button.classList.contains("on")) return;
      document.querySelectorAll(".rai-theme-picker button").forEach(b => b.classList.toggle("on", b === button));
      window.raiSetTheme(mode);
      window.location.reload();
    });
  });
})();
</script>
"""


def is_dark() -> bool:
    """True when the visitor chose dark mode (cookie written by the theme picker)."""
    try:
        return st.context.cookies.get(COOKIE) == "dark"
    except Exception:  # e.g. headless tests without a browser context
        return False


def theme_sync() -> None:
    """Invisible element on every page: keeps Streamlit's theme equal to the saved choice."""
    with st.container(key="rai_theme_sync"):
        st.html(_SYNC_JS % {"set_theme": _SET_THEME_JS, "cookie": COOKIE}, unsafe_allow_javascript=True)


def theme_picker() -> None:
    """Light / Dark switch for the Settings page. Switching takes about one page load."""
    dark = is_dark()
    st.html(
        _PICKER_HTML % {
            "set_theme": _SET_THEME_JS,
            "light_cls": "" if dark else "on",
            "dark_cls": "on" if dark else "",
        },
        unsafe_allow_javascript=True,
    )
