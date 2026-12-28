"""Colour themes and the CSS that styles the custom components."""
from __future__ import annotations

from string import Template

ACCENTS = {
    "Crimson": "#c0392b",
    "Ocean": "#1f77b4",
    "Forest": "#2e8b57",
    "Violet": "#7e57c2",
    "Sunset": "#e67e22",
    "Slate": "#455a64",
}
TEXT_SIZES = {"Small": "14px", "Normal": "16px", "Large": "18px"}
MODEL_COLORS = {"cb": "#4C78A8", "knn": "#59A14F", "svd": "#F28E2B"}


def hex_to_rgba(h: str, alpha: float) -> str:
    h = h.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def darken(h: str, factor: float = 0.72) -> str:
    h = h.lstrip("#")
    r, g, b = (int(int(h[i : i + 2], 16) * factor) for i in (0, 2, 4))
    return f"#{r:02x}{g:02x}{b:02x}"


_CSS = Template(
    """
html { font-size: $font; }
.block-container { padding-top: $top; max-width: 1280px; }
$chrome
.hm-hero { background: linear-gradient(120deg, $accent, $accent_dark); color: #fff; border-radius: 18px;
           padding: 1.3rem 1.6rem; margin-bottom: 1rem; }
.hm-hero h1 { margin: 0; padding: 0; font-size: 2rem; color: #fff; }
.hm-hero p { margin: .3rem 0 .8rem; opacity: .92; }
.hm-kpi { display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
          padding: .15rem .85rem; margin: 0 .5rem .3rem 0; font-size: .85rem; }
.hm-grid { display: grid; grid-template-columns: repeat($cols, minmax(0, 1fr)); gap: .9rem; margin: .4rem 0 1rem; }
@media (max-width: 900px) { .hm-grid { grid-template-columns: 1fr; } }
.hm-card { border: 1px solid rgba(128,128,128,.28); border-top: 4px solid $accent; border-radius: 14px;
           padding: .85rem 1rem; background: rgba(128,128,128,.06); transition: box-shadow .15s, transform .15s; }
.hm-card:hover { box-shadow: 0 6px 18px rgba(0,0,0,.16); transform: translateY(-2px); }
.hm-top { display: flex; align-items: flex-start; gap: .7rem; }
.hm-rank { flex: none; background: $accent; color: #fff; width: 1.9rem; height: 1.9rem; border-radius: 50%;
           display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: .9rem; }
.hm-title { flex: 1; font-weight: 650; font-size: 1.02rem; line-height: 1.25; }
.hm-title a { color: inherit; text-decoration: none; border-bottom: 1px dotted rgba(128,128,128,.6); }
.hm-title a:hover { color: $accent; }
.hm-year { opacity: .6; font-weight: 400; font-size: .9rem; }
.hm-score { flex: none; text-align: right; font-weight: 700; font-size: 1.25rem; color: $accent; line-height: 1; }
.hm-score small { display: block; font-size: .62rem; font-weight: 500; opacity: .65; letter-spacing: .04em; text-transform: uppercase; }
.hm-chips { margin: .55rem 0 .3rem; }
.hm-chip { display: inline-block; background: $chip; color: inherit; border-radius: 999px; padding: .05rem .6rem;
           margin: 0 .3rem .25rem 0; font-size: .74rem; }
.hm-meta { font-size: .76rem; opacity: .65; }
.hm-bar { display: flex; height: 7px; border-radius: 4px; overflow: hidden; margin: .55rem 0 .15rem; background: rgba(128,128,128,.2); }
.hm-why { font-size: .78rem; opacity: .8; margin-top: .4rem; font-style: italic; }
.hm-legend span { display: inline-block; font-size: .78rem; margin-right: 1rem; }
.hm-legend i { display: inline-block; width: .7rem; height: .7rem; border-radius: 3px; margin-right: .3rem; vertical-align: -1px; }
.stTabs [data-baseweb="tab-highlight"] { background-color: $accent; }
.stTabs [aria-selected="true"] { color: $accent; }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] { background-color: $accent; border-color: $accent; }
a { color: $accent; }
"""
)


def build_css(accent: str, text_size: str, compact: bool, hide_chrome: bool, cols: int) -> str:
    chrome = (
        '[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display: none !important; }'
        if hide_chrome
        else ""
    )
    return _CSS.substitute(
        font=TEXT_SIZES[text_size],
        top="1rem" if compact else "2.6rem",
        chrome=chrome,
        accent=accent,
        accent_dark=darken(accent),
        chip=hex_to_rgba(accent, 0.16),
        cols=cols,
    )
