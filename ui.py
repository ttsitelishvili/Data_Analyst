"""Small helpers that draw the styled parts of the page: header, stat cards, badges.

The HTML is built on one line on purpose: in Markdown, indented lines turn into code blocks.
"""

from html import escape
from pathlib import Path

import streamlit as st

STYLE_FILE = Path(__file__).parent / "style.css"


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def load_css():
    html(f"<style>{STYLE_FILE.read_text(encoding='utf-8')}</style>")


# A tiny script that runs in the browser:
# 1. Light is the default. On someone's first visit it picks "Light" in Streamlit's
#    theme menu (⋮ -> Light / Dark). After that, the user's own choice is kept.
# 2. It tells style.css which theme is showing, by putting data-theme="light" or
#    "dark" on the page. So the page changes the moment the user switches.
THEME_SCRIPT = """
<script>
(function () {
  const KEY = "stActiveTheme-/-v2";               // where Streamlit remembers the choice
  const DONE = "analystLightDefaultSet";           // our own note: "we already picked Light once"
  if (!localStorage.getItem(DONE)) {               // first visit: pick Light, only this one time
    localStorage.setItem(DONE, "yes");
    localStorage.setItem(KEY, JSON.stringify("Light"));
    location.reload();
    return;
  }
  if (window.themeWatcherRunning) return;          // the app reruns often; start only once
  window.themeWatcherRunning = true;
  function markTheme() {
    const app = document.querySelector(".stApp");
    if (!app) return;
    const [r, g, b] = getComputedStyle(app).backgroundColor.match(/\\d+/g).map(Number);
    const theme = (r + g + b) / 3 > 128 ? "light" : "dark";
    if (document.documentElement.dataset.theme !== theme) document.documentElement.dataset.theme = theme;
  }
  markTheme();
  setInterval(markTheme, 300);
})();
</script>
"""


def theme_watcher():
    st.html(THEME_SCRIPT, unsafe_allow_javascript=True)


def hero(eyebrow, title, subtitle, badges):
    """Big header: small glowing label, gradient title, subtitle and a row of badges.

    badges are trusted HTML snippets made in app.py.
    """
    badge_html = "".join(f'<span class="badge">{b}</span>' for b in badges)
    html(
        '<div class="hero">'
        f'<div class="eyebrow"><span class="dot"></span>{escape(eyebrow)}</div>'
        f'<div class="hero-title">{escape(title)}</div>'
        f'<p class="hero-sub">{escape(subtitle)}</p>'
        f'<div class="badges">{badge_html}</div>'
        '</div>'
    )


def stat_cards(items):
    """A row of cards. items: list of (big value, small label)."""
    cards = ""
    for value, label in items:
        size = " small" if len(str(value)) > 8 else ""  # long values like a date range get a smaller font
        cards += (f'<div class="stat"><div class="stat-num{size}">{escape(str(value))}</div>'
                  f'<div class="stat-label">{escape(label)}</div></div>')
    html(f'<div class="stats">{cards}</div>')


def section_label(text):
    html(f'<div class="section-label">{escape(text)}</div>')


def pill(text, kind):
    """A rounded badge. kind: "ok" (green) or "warn" (yellow)."""
    html(f'<span class="pill {kind}"><span>●</span>{escape(text)}</span>')
