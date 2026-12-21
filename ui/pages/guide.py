"""Overview (landing) page: what Searchentic is, how it works and why each feature exists.

This is the first page the app opens on. It ends with a button that opens the
New research page.
"""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from ui.theme import is_dark

CSS = (Path(__file__).resolve().parents[1] / "styles" / "landing.css").read_text(encoding="utf-8")

# Step 1: small inline icons (stroke icons, 24x24)
ICONS = {
    "question": '<path d="M4 5h16v11H9l-5 4z"/><path d="M9.5 9.2a2.5 2.5 0 1 1 3.4 2.3c-.6.3-.9.7-.9 1.3"/>',
    "plan": '<path d="M9 6h11M9 12h11M9 18h11"/><path d="M4 6h.01M4 12h.01M4 18h.01"/>',
    "web": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>',
    "academic": '<path d="M2.5 8.5 12 4l9.5 4.5L12 13z"/><path d="M6.5 10.5v4.5c0 1.6 2.5 3 5.5 3s5.5-1.4 5.5-3v-4.5"/>',
    "analysis": '<path d="M5 20V11M12 20V4M19 20v-6"/>',
    "critic": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "writer": '<path d="M14 3H6v18h12V7z"/><path d="M14 3v4h4M9 13h6M9 17h6"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "filter": '<path d="M3 5h18l-7 8v6l-4 2v-8z"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>',
    "refresh": '<path d="M20 12a8 8 0 1 1-2.3-5.7"/><path d="M20 4v5h-5"/>',
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "download": '<path d="M12 3v12M7 10l5 5 5-5M5 21h14"/>',
    "loop": '<path d="M17 2l4 4-4 4"/><path d="M3 11V9a3 3 0 0 1 3-3h15M7 22l-4-4 4-4"/><path d="M21 13v2a3 3 0 0 1-3 3H3"/>',
}


def svg_img(svg: str, css_class: str, alt: str = "") -> str:
    """Streamlit's HTML sanitizer removes inline <svg>, so SVGs are embedded as data-URI images."""
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img class="{css_class}" alt="{alt}" src="data:image/svg+xml;base64,{data}">'


def icon(name: str, color: str = "#4f46e5") -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    )
    return svg_img(svg, "ic")


# Step 2: hero banner. The background image (static/hero.webp, served by Streamlit's static
# file serving) already shows the six agent icons; labels and glowing rings sit on top of them.
HERO_IMAGE = "app/static/hero.webp"
HERO_AGENTS = [  # (label, x %, y %) = centre of each icon in the 2:1 image
    ("Planner", 48.3, 24.2),
    ("Web Research", 77.5, 21.1),
    ("Academic", 89.7, 20.6),
    ("Analysis", 47.7, 63.5),
    ("Critic", 66.0, 78.9),
    ("Writer", 85.5, 73.8),
]


def hero_overlay() -> str:
    parts = []
    for index, (label, x, y) in enumerate(HERO_AGENTS):
        delay = 0.4 + 0.25 * index
        parts.append(
            f'<span class="ring" style="left:{x}%;top:{y}%;animation-delay:{delay}s"></span>'
            f'<span class="lbl" style="left:{x}%;top:{y + 8.2}%;animation-delay:{delay}s">'
            f"<b>{index + 1}</b>{label}</span>"
        )
    return "".join(parts)


# Step 3: page content
COMPARISON = [
    ("A chatbot can invent sources and numbers.",
     "Every [n] citation is checked by code against a source that was really retrieved."),
    ("It answers from memory, which can be outdated.",
     "Agents search the live web (Tavily) and scientific papers (arXiv) for every question."),
    ("Nobody checks whether the answer is complete.",
     "A Critic agent scores the research and can send the team back to search more."),
]
PIPELINE = [
    ("plan", "01", "Plan", "The Planner splits your question into subtopics and writes the search queries.", ""),
    ("web", "02", "Search", "Web and Academic agents search Tavily and arXiv at the same time.", "IN PARALLEL"),
    ("analysis", "03", "Analyze", "Sources are filtered for relevance, then claims are linked to their evidence.", ""),
    ("critic", "04", "Check", "The Critic scores coverage and evidence quality.", ""),
    ("writer", "05", "Write", "The Writer produces the report with [n] citations, verified by code.", ""),
]
AGENTS = [
    ("plan", "Planner", "Splits the question into subtopics and writes the search queries.",
     "A good plan makes every search targeted instead of random."),
    ("web", "Web Research", "Searches the web with Tavily, keeps evidence excerpts, drops off-topic pages.",
     "Brings current, real-world information."),
    ("academic", "Academic Research", "Searches arXiv papers and says clearly when only the abstract was read.",
     "Adds scientific evidence, at the same time as the web search."),
    ("analysis", "Analysis", "Combines both, links every claim to its sources, finds contradictions.",
     "Thinking about the evidence is kept apart from collecting it."),
    ("critic", "Critic", "Scores coverage and evidence; if something is missing, asks for more research.",
     "Quality control that a single model never does on its own answer."),
    ("writer", "Writer", "Writes the report only from the collected sources, with [n] citations.",
     "No outside facts and no invented references."),
]
SAFETY = [
    ("check", "Citation check", "Every [n] must point to a stored source with the same URL.",
     "Fake references cannot hide."),
    ("filter", "Relevance filter", "Results about a different topic are removed before analysis.",
     "Keyword search alone returns unrelated papers."),
    ("shield", "Prompt-injection guard", "Web text is treated as untrusted data, never as instructions.",
     "A web page cannot take control of the agents."),
    ("refresh", "Automatic fallback", "If one AI provider runs out of quota, another one takes over.",
     "A free-tier limit does not stop the work."),
    ("activity", "Live progress", "Each agent card updates from real workflow events.",
     "You watch the teamwork happen, not a fake loading bar."),
    ("download", "History and exports", "Every run is saved; reports export to PDF, Markdown and JSON.",
     "Results can be reopened, compared and submitted."),
]


def section(kicker: str, title: str, sub: str) -> str:
    return (f'<div class="rl-sec rv"><div class="rl-kicker">{kicker}</div>'
            f'<h2 class="rl-h2">{title}</h2><p class="rl-sub">{sub}</p></div>')


def cards(items: list[tuple[str, str, str, str]], alt: bool = False) -> str:
    html = []
    for index, (ico, name, what, reason) in enumerate(items, start=1):
        html.append(
            f'<div class="rl-card rv{" alt" if alt else ""}"><div class="top"><div class="ico">{icon(ico, "#0d9488" if alt else "#4f46e5")}</div>'
            f'<span class="badge">{index:02d}</span></div><h4>{name}</h4><p>{what}</p>'
            f'<div class="why"><b>Why:</b> {reason}</div></div>'
        )
    return f'<div class="rl-cards">{"".join(html)}</div>'


hero = (
    f'<section class="rl-hero" style="background-image:url({HERO_IMAGE})">'
    '<div class="copy">'
    '<span class="rl-eyebrow"><span class="dot"></span>Multi-agent research assistant</span>'
    '<h1 class="rl-h1">One question.<br><span class="grad">Six AI agents.</span><br>A report you can verify.</h1>'
    '<p class="rl-lead">A team of specialist agents plans, searches the web and scientific papers in parallel, '
    "cross-checks the evidence and writes a cited report. Every reference is checked by code.</p>"
    '<div class="rl-tech"><span>LangGraph</span><span>Tavily</span><span>arXiv</span>'
    "<span>Gemini · Groq</span></div></div>"
    f'<div class="overlay">{hero_overlay()}</div></section>'
)
metrics = (
    '<div class="rl-metrics">'
    '<div class="rl-metric rv"><div class="v">6</div><div class="l">specialist agents</div>'
    '<div class="n">Each one has a single job, like a real research team.</div></div>'
    '<div class="rl-metric rv"><div class="v">2</div><div class="l">sources searched in parallel</div>'
    '<div class="n">The live web and arXiv papers, at the same time.</div></div>'
    '<div class="rl-metric rv"><div class="v">0</div><div class="l">unchecked citations</div>'
    '<div class="n">Every [n] in the report is matched to a retrieved source.</div></div>'
    "</div>"
)
comparison = section(
    "Why multi-agent?", "Why not just ask a chatbot?",
    "A single chatbot answer has three weaknesses. Each part of <span class='brand'>Searchentic</span> exists to fix one of them.",
) + '<div class="rl-vs">' + "".join(
    f'<div class="rl-vs-card rv"><div class="bad"><span class="mk">✕</span><span><span class="lab">Single chatbot</span>{p}</span></div>'
    f'<div class="good"><span class="mk">✓</span><span><span class="lab brand">Searchentic</span>{s}</span></div></div>'
    for p, s in COMPARISON
) + "</div>"
pipeline = (
    '<section class="rl-stage">'
    + section("How it works", "From question to verified report in five steps",
              "All agents share one research state managed by LangGraph. You can watch each step live.")
    + '<div class="rl-pipe">'
    + "".join(
        f'<div class="rl-step rv"><div class="ico">{icon(ico, "#ffffff")}</div><div class="num">STEP {num}</div>'
        f'<div class="ttl">{title}</div><div class="dsc">{desc}</div>'
        + (f'<span class="par">{tag}</span>' if tag else "")
        + "</div>"
        for ico, num, title, desc, tag in PIPELINE
    )
    + "</div>"
    + f'<div class="rl-loop rv">{icon("loop", "#99f6e4")}<span><b>The feedback loop:</b> if the Critic finds a gap, it writes new '
    "search queries and the team goes back to step 2, up to a fixed number of rounds.</span></div></section>"
)
# "Meet the team" banner (static/team.webp): one robot per agent, each at its own desk
TEAM_IMAGE = "app/static/team.webp"
TEAM_DESKS = [  # (label, x %, y %) = front of each robot's desk in the 2:1 image
    ("Planner", 56.4, 49.0),
    ("Web Research", 67.6, 46.5),
    ("Academic", 85.7, 46.5),
    ("Analysis", 53.0, 77.0),
    ("Critic", 67.4, 79.0),
    ("Writer", 82.6, 79.0),
]
team = (
    f'<section class="rl-team rv" style="background-image:url({TEAM_IMAGE})">'
    '<div class="copy"><div class="rl-kicker">Meet the team</div>'
    '<h2 class="rl-h2">Six agents, one research office</h2>'
    '<p class="rl-sub">Every agent has its own desk and one job, like a real research team. Each one is a '
    "separate class, so its work can be tested and improved on its own.</p></div>"
    '<div class="overlay">'
    + "".join(
        f'<span class="lbl" style="left:{x}%;top:{y}%;animation-delay:{0.2 + 0.15 * i}s"><b>{i + 1}</b>{label}</span>'
        for i, (label, x, y) in enumerate(TEAM_DESKS)
    )
    + "</div></section>"
)
safety = section("Built-in safety nets", "Why you can trust the report",
                 "These checks run on every research, automatically.")
cta = (
    '<section class="rl-cta"><div class="rl-kicker" style="color:#99f6e4">Your turn</div>'
    '<h2 class="rl-h2">Ready to try it?</h2>'
    "<p>Type any research question. You will see the six agents work live, and get a report with clickable, "
    "verified sources.</p></section>"
)

# Step 4: render the page (the hero button is a real Streamlit button placed over the hero)
dark_class = " dark" if is_dark() else ""
st.html(f"<style>{CSS}</style>" f'<div class="rl{dark_class}">{hero}</div>')
if st.button("Start a new research  →", key="hero_start", type="primary"):
    st.switch_page("ui/pages/research.py")
st.html(
    f'<div class="rl{dark_class}">{metrics}{comparison}{pipeline}{team}{cards(AGENTS)}'
    f"{safety}{cards(SAFETY, alt=True)}{cta}</div>"
)

# Step 5: the button that opens the New research page
_, middle, _ = st.columns([1, 1.1, 1])
with middle:
    if st.button("Start a new research  →", key="landing_start", width="stretch"):
        st.switch_page("ui/pages/research.py")
st.html('<div class="rl"><p class="rl-foot"><span class="brand">Searchentic</span> · Multi-agent research assistant</p></div>')
