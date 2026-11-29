"""Copy the Stitch screens into the Vite public folder and add the live API bridge."""

# ruff: noqa: E501
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "ui frontend file" / "stitch_voxlens_customer_review_intelligence_dashboard"
OUT = ROOT / "frontend" / "public" / "stitch"
BRIDGE = '<script src="/stitch/bridge.js" defer></script>'

FILES = {
    "voxlens_premium_home_overview/code.html": "home.html",
    "voxlens_overview_dark_terminal/code.html": "overview.html",
    "voxlens_ask_rag_sql_dark_terminal/code.html": "ask.html",
    "voxlens_drift_monitoring_dark_terminal/code.html": "drift.html",
    "voxlens_live_demo_dark_terminal/code.html": "demo.html",
}


def shell() -> str:
    """Sidebar + header from the overview screen, up to the <main> opener."""
    text = (SOURCE / "voxlens_overview_dark_terminal" / "code.html").read_text(encoding="utf-8")
    index = text.index("<main")
    return text[:index]


def page(title: str, number: str, kicker: str, body: str) -> str:
    """Build one dark-terminal page with the shared shell."""
    main = f"""<main class="w-full pt-14 bg-surface flex-1 px-margin py-margin">
<div class="flex flex-col gap-space-lg">
<div class="flex flex-col gap-space-xs pb-space-sm border-b border-surface-container-highest/60">
<div class="flex items-center gap-space-sm font-label-xs text-label-xs text-secondary tracking-widest uppercase">
<span class="text-primary font-semibold">{number}</span><span>/</span>
<span>{kicker}</span><span class="text-outline-variant">::</span>
<span class="text-tertiary">LIVE API</span>
</div>
<h1 class="font-headline-lg text-headline-lg text-on-surface tracking-tight font-semibold">{title}</h1>
</div>
{body}
</div></main></div></body></html>"""
    return shell() + main


ASPECTS_BODY = """<section class="p-space-lg rounded-xl bg-surface-container-low border border-surface-container-highest">
<div class="flex flex-wrap items-end gap-space-md">
<div class="flex flex-col gap-1"><label class="font-label-xs text-label-xs uppercase tracking-wider text-outline">Category</label>
<input id="aspect-category" placeholder="All_Beauty" class="bg-surface-container-lowest border border-surface-container-highest rounded px-space-md py-2 text-on-surface font-body-md outline-none focus:border-primary"/></div>
<div class="flex flex-col gap-1"><label class="font-label-xs text-label-xs uppercase tracking-wider text-outline">Sentiment</label>
<select id="aspect-sentiment" class="bg-surface-container-lowest border border-surface-container-highest rounded px-space-md py-2 text-on-surface font-body-md">
<option value="">all</option><option>negative</option><option>neutral</option><option>positive</option></select></div>
<div class="flex flex-col gap-1"><label class="font-label-xs text-label-xs uppercase tracking-wider text-outline">Limit</label>
<select id="aspect-limit" class="bg-surface-container-lowest border border-surface-container-highest rounded px-space-md py-2 text-on-surface font-body-md">
<option>5</option><option selected>10</option><option>25</option><option>50</option></select></div>
<button id="aspect-run" class="rounded bg-primary text-on-primary px-space-lg py-2 font-label-sm font-semibold">Run query</button>
</div></section>
<section class="rounded-xl bg-surface-container-low border border-surface-container-highest overflow-hidden">
<table class="w-full text-left font-body-md"><thead class="bg-surface-container-high text-outline font-label-xs uppercase tracking-wider">
<tr><th class="py-2 px-space-md">#</th><th class="py-2 px-space-md">Aspect</th><th class="py-2 px-space-md text-right">Count</th><th class="py-2 px-space-md text-right">Share</th></tr></thead>
<tbody id="aspect-rows" class="divide-y divide-surface-container-highest"><tr><td colspan="4" class="py-4 px-space-md text-outline">Loading…</td></tr></tbody></table>
</section>"""

MODELS_BODY = """<section class="p-space-lg rounded-xl bg-surface-container-low border border-surface-container-highest flex items-center gap-space-md">
<label class="font-label-xs text-label-xs uppercase tracking-wider text-outline">Dataset</label>
<select id="model-dataset" class="bg-surface-container-lowest border border-surface-container-highest rounded px-space-md py-2 text-on-surface font-body-md">
<option>llm_test_1500</option><option>test_50k</option></select>
<span id="model-source" class="text-outline font-body-sm"></span></section>
<section class="rounded-xl bg-surface-container-low border border-surface-container-highest overflow-hidden">
<table class="w-full text-left font-body-md"><thead class="bg-surface-container-high text-outline font-label-xs uppercase tracking-wider">
<tr><th class="py-2 px-space-md">Model</th><th class="py-2 px-space-md">Version</th><th class="py-2 px-space-md text-right">Accuracy</th>
<th class="py-2 px-space-md text-right">Macro-F1</th><th class="py-2 px-space-md text-right">p50 ms</th>
<th class="py-2 px-space-md text-right">p95 ms</th><th class="py-2 px-space-md text-right">p99 ms</th>
<th class="py-2 px-space-md text-right">Cost / 1k</th><th class="py-2 px-space-md text-right">Monthly</th></tr></thead>
<tbody id="model-rows" class="divide-y divide-surface-container-highest"><tr><td colspan="9" class="py-4 px-space-md text-outline">Loading…</td></tr></tbody></table>
</section>"""

HOME_LINK = (
    '<a class="flex items-center justify-between px-space-md py-space-sm rounded '
    "text-on-surface-variant hover:bg-surface-container hover:text-on-surface "
    'transition-colors font-body-md text-body-md group" data-path="home" href="#">'
    '<div class="flex items-center gap-space-sm">'
    '<span class="material-symbols-outlined text-[18px] text-outline group-hover:text-primary '
    'transition-colors">space_dashboard</span><span>Home</span></div>'
    '<span class="font-label-xs text-label-xs text-outline opacity-70">⌘0</span></a>'
)

HUB = """<!DOCTYPE html><html class="dark" lang="en"><head><meta charset="utf-8"/>
<meta http-equiv="refresh" content="0; url=/stitch/overview.html"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>VoxLens - live screens</title><script src="/stitch/tailwind.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>body{background:#0f131c;color:#dfe2ef;font-family:Inter,sans-serif}</style></head>
<body class="min-h-screen p-10"><p class="font-mono text-sm text-slate-400">
Redirecting to <a class="text-primary" href="/stitch/overview.html">VoxLens dashboard</a>…</p>
<script>location.replace('/stitch/overview.html');</script></body></html>"""


def inject(text: str) -> str:
    text = text.replace("https://cdn.tailwindcss.com", "/stitch/tailwind.js")
    text = text.replace('onclick="scoreReview()"', "")
    text = re.sub(r"(<nav[^>]*>)", r"\1" + HOME_LINK, text, count=1)
    if BRIDGE in text:
        return text
    return text.replace("</body>", f"{BRIDGE}</body>")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for relative, name in FILES.items():
        text = (SOURCE / relative).read_text(encoding="utf-8")
        (OUT / name).write_text(inject(text), encoding="utf-8")
    (OUT / "aspects.html").write_text(
        inject(page("Aspect Explorer", "02", "ASPECT INTELLIGENCE", ASPECTS_BODY)), encoding="utf-8"
    )
    (OUT / "models.html").write_text(
        inject(page("Model Comparison", "04", "MODEL REGISTRY & BENCHMARKS", MODELS_BODY)),
        encoding="utf-8",
    )
    (OUT / "index.html").write_text(HUB, encoding="utf-8")
    print(f"wrote {len(list(OUT.glob('*.html')))} screens to {OUT}")


if __name__ == "__main__":
    main()
