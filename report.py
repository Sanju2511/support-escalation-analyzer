"""Roll the tags up into findings and an HTML report.

Usage:
    python report.py data/conversations.jsonl data/tags.jsonl --out report.html
"""

import argparse
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from taxonomy import ACTIONS, HUMAN_REASONS, INTENTS, SENTIMENTS, TIERS


# ---------- analysis ----------

def load(conversations_path, tags_path):
    convos = {c["id"]: c for c in map(json.loads, conversations_path.open(encoding="utf-8"))}
    tags = {}
    for row in map(json.loads, tags_path.open(encoding="utf-8")):
        if "tags" in row and row["id"] in convos:
            tags[row["id"]] = row["tags"]  # later rows win
    return convos, tags


def clean_actions(t):
    acts = set(t["needed_actions"]) - {"none"}
    return acts


def build_order(tags):
    """Greedy: add the integration that makes the most conversations fully automatable.

    A conversation counts as automatable once it is "faq" tier, or "integration" tier
    with every needed action available. "human" tier never becomes automatable.
    """
    n = len(tags)
    faq = sum(1 for t in tags.values() if t["automation_tier"] == "faq")
    pending = [clean_actions(t) for t in tags.values() if t["automation_tier"] == "integration"]
    have = set()
    steps = [{"action": None, "added": faq, "cumulative": faq, "share": faq / n if n else 0}]
    covered = faq
    remaining_actions = set().union(*pending) if pending else set()
    while remaining_actions:
        best, best_gain = None, -1
        for a in sorted(remaining_actions):
            trial = have | {a}
            gain = sum(1 for acts in pending if acts <= trial and not acts <= have)
            if gain > best_gain:
                best, best_gain = a, gain
        have.add(best)
        remaining_actions.discard(best)
        covered += best_gain
        steps.append({"action": best, "added": best_gain, "cumulative": covered, "share": covered / n})
    # Integration-tier conversations with no actions listed are automatable from the start.
    no_action = sum(1 for acts in pending if not acts)
    if no_action:
        steps[0]["added"] += no_action
        for s in steps:
            s["cumulative"] += no_action
            s["share"] = s["cumulative"] / n
    return steps


def analyse(convos, tags):
    n = len(tags)
    tier = Counter(t["automation_tier"] for t in tags.values())
    human = [t for t in tags.values() if t["automation_tier"] == "human"]
    reasons = Counter(t["human_reason"] for t in human)

    correct = sum(1 for i, t in tags.items() if t["intent"] == convos[i]["flow"])
    per_flow = defaultdict(lambda: [0, 0])
    confusions = Counter()
    for i, t in tags.items():
        flow = convos[i]["flow"]
        per_flow[flow][1] += 1
        if t["intent"] == flow:
            per_flow[flow][0] += 1
        else:
            confusions[(flow, t["intent"])] += 1

    intent_tier = defaultdict(Counter)
    for i, t in tags.items():
        intent_tier[convos[i]["flow"]][t["automation_tier"]] += 1

    sentiment_tier = defaultdict(Counter)
    for t in tags.values():
        sentiment_tier[t["customer_sentiment"]][t["automation_tier"]] += 1

    examples = defaultdict(list)
    for i, t in sorted(tags.items()):
        if t["automation_tier"] == "human" and len(examples[t["human_reason"]]) < 3:
            examples[t["human_reason"]].append({"id": i, **t})

    return {
        "n": n,
        "tiers": {k: tier.get(k, 0) for k in TIERS},
        "human_reasons": {k: v for k, v in reasons.most_common() if k != "none"},
        "intent_accuracy": correct / n if n else 0,
        "intent_correct": correct,
        "per_flow_accuracy": {f: {"correct": c, "total": tot} for f, (c, tot) in sorted(per_flow.items())},
        "top_confusions": [{"label": a, "predicted": b, "count": c} for (a, b), c in confusions.most_common(5)],
        "intent_by_tier": {f: dict(c) for f, c in sorted(intent_tier.items())},
        "sentiment_by_tier": {s: dict(sentiment_tier[s]) for s in SENTIMENTS if s in sentiment_tier},
        "build_order": build_order(tags),
        "examples": dict(examples),
    }


# ---------- HTML ----------

TIER_LABELS = {"faq": "Bot with FAQ knowledge", "integration": "Bot with store integrations", "human": "Needs a human"}
TIER_SLOTS = {"faq": "--series-1", "integration": "--series-2", "human": "--series-3"}


def pct(x):
    return f"{100 * x:.0f}%"


def label(key):
    return key.replace("_", " ").capitalize()


def bar_rows(items, total, unit="conversations"):
    """items: list of (name, count, tooltip_detail). Horizontal single-hue bars."""
    peak = max((c for _, c, _ in items), default=1) or 1
    rows = []
    for name, count, detail in items:
        share = count / total if total else 0
        tip = f"{name}: {count} {unit} ({pct(share)})" + (f". {detail}" if detail else "")
        rows.append(
            f'<div class="bar-row" tabindex="0" data-tip="{escape(tip)}" aria-label="{escape(tip)}">'
            f'<span class="bar-name">{escape(name)}</span>'
            f'<span class="bar-track"><span class="bar" style="width:{100 * count / peak:.1f}%"></span></span>'
            f'<span class="bar-value">{count}</span></div>'
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


def table(headers, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def render(a, model_note):
    n = a["n"]
    tiers = a["tiers"]

    tiles = "".join(
        f'<div class="tile"><div class="tile-num">{pct(tiers[k] / n)}</div>'
        f'<div class="tile-label">{escape(TIER_LABELS[k])}</div><div class="tile-sub">{tiers[k]} of {n}</div></div>'
        for k in TIERS
    ) + (
        f'<div class="tile"><div class="tile-num">{pct(a["intent_accuracy"])}</div>'
        f'<div class="tile-label">Intent tags matching human labels</div>'
        f'<div class="tile-sub">{a["intent_correct"]} of {n}</div></div>'
    )

    seg = "".join(
        f'<div class="seg" tabindex="0" style="flex:{tiers[k]} 1 0; background:var({TIER_SLOTS[k]})" '
        f'data-tip="{escape(TIER_LABELS[k])}: {tiers[k]} ({pct(tiers[k] / n)})" '
        f'aria-label="{escape(TIER_LABELS[k])}: {tiers[k]} ({pct(tiers[k] / n)})">'
        f'{pct(tiers[k] / n) if tiers[k] / n >= 0.08 else ""}</div>'
        for k in TIERS if tiers[k]
    )
    legend = "".join(
        f'<span class="key"><span class="swatch" style="background:var({TIER_SLOTS[k]})"></span>{escape(TIER_LABELS[k])}</span>'
        for k in TIERS
    )
    tier_defs = "".join(f"<li><b>{escape(TIER_LABELS[k])}</b>: {escape(v)}</li>" for k, v in TIERS.items())

    n_human = tiers["human"]
    reason_items = [(label(k), v, HUMAN_REASONS[k]) for k, v in a["human_reasons"].items()]

    steps = a["build_order"]
    build_items = [("Start: FAQ-only bot", steps[0]["cumulative"], "No store integrations")] + [
        (f"+ {label(s['action'])}", s["cumulative"], f"Unlocks {s['added']} more. {ACTIONS[s['action']]}")
        for s in steps[1:] if s["added"] > 0
    ]
    build_table = table(
        ["Step", "Integration added", "Conversations unlocked", "Automatable so far"],
        [[i, label(s["action"]) if s["action"] else "FAQ-only bot", s["added"], f'{s["cumulative"]} ({pct(s["share"])})']
         for i, s in enumerate(steps) if s["added"] > 0 or i == 0],
    )

    intent_rows = []
    for flow, c in a["intent_by_tier"].items():
        tot = sum(c.values())
        intent_rows.append([label(flow), tot] + [f"{c.get(k, 0)} ({pct(c.get(k, 0) / tot)})" for k in TIERS])
    intent_rows.sort(key=lambda r: -r[1])

    acc_rows = [[label(f), v["total"], v["correct"], pct(v["correct"] / v["total"])]
                for f, v in a["per_flow_accuracy"].items()]
    conf_rows = [[label(c["label"]), label(c["predicted"]), c["count"]] for c in a["top_confusions"]]

    sent_rows = []
    for s, c in a["sentiment_by_tier"].items():
        tot = sum(c.values())
        sent_rows.append([s, tot, f"{pct(c.get('human', 0) / tot)}"])

    ex_html = ""
    for reason, items in a["examples"].items():
        cards = "".join(
            f'<div class="card"><div class="card-head">{escape(e["intent_detail"])} '
            f'<span class="muted">· {escape(label(e["intent"]))} · conversation {escape(e["id"])}</span></div>'
            f'<blockquote>“{escape(e["evidence"])}”</blockquote>'
            f'<div><b>Fix:</b> {escape(e["suggested_fix"])}</div></div>'
            for e in items
        )
        ex_html += f"<h3>{escape(label(reason))}</h3>{cards}"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Why support conversations need a human</title>
<style>
.viz-root {{ color-scheme: light; --surface-1:#ffffff; --surface-2:#f5f5f4; --text-primary:#191919; --text-secondary:#666666;
  --border:#e2e2e0; --series-1:#257de0; --series-2:#f47230; --series-3:#00b894; }}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) .viz-root {{ color-scheme: dark;
  --surface-1:#191919; --surface-2:#242424; --text-primary:#efefef; --text-secondary:#9c9c9c; --border:#333333;
  --series-1:#338ced; --series-2:#e76624; --series-3:#00a888; }} }}
:root[data-theme="dark"] .viz-root {{ color-scheme: dark; --surface-1:#191919; --surface-2:#242424; --text-primary:#efefef;
  --text-secondary:#9c9c9c; --border:#333333; --series-1:#338ced; --series-2:#e76624; --series-3:#00a888; }}
body {{ margin:0; }}
.viz-root {{ background:var(--surface-1); color:var(--text-primary); font:15px/1.5 system-ui, -apple-system, sans-serif;
  min-height:100vh; }}
main {{ max-width:880px; margin:0 auto; padding:40px 24px 80px; }}
h1 {{ font-size:28px; margin:0 0 4px; }} h2 {{ font-size:20px; margin:40px 0 8px; }} h3 {{ font-size:16px; margin:24px 0 8px; }}
.muted, .note {{ color:var(--text-secondary); }} .note {{ font-size:13px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin:24px 0; }}
.tile {{ background:var(--surface-2); border-radius:8px; padding:16px; }}
.tile-num {{ font-size:36px; font-weight:600; line-height:1.1; }} .tile-label {{ font-weight:500; }} .tile-sub {{ color:var(--text-secondary); font-size:13px; }}
.segbar {{ display:flex; gap:2px; height:28px; margin:12px 0 8px; }}
.seg {{ border-radius:4px; color:#191919; font-size:13px; font-weight:600; display:flex; align-items:center; padding:0 8px; min-width:0; }}
.legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:13px; color:var(--text-secondary); }}
.key {{ display:inline-flex; align-items:center; gap:6px; }} .swatch {{ width:10px; height:10px; border-radius:2px; display:inline-block; }}
.bars {{ margin:12px 0; }}
.bar-row {{ display:grid; grid-template-columns:240px 1fr 48px; align-items:center; gap:12px; padding:3px 0; border-radius:4px; }}
.bar-row:hover, .bar-row:focus {{ background:var(--surface-2); outline:none; }}
.bar-name {{ font-size:14px; }} .bar-value {{ font-size:14px; font-variant-numeric:tabular-nums; }}
.bar-track {{ height:18px; display:flex; align-items:center; }}
.bar {{ display:block; height:18px; background:var(--series-1); border-radius:0 4px 4px 0; min-width:2px; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; margin:8px 0; }}
th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }} th {{ color:var(--text-secondary); font-weight:500; }}
td {{ font-variant-numeric:tabular-nums; }}
details {{ margin:8px 0; }} summary {{ cursor:pointer; color:var(--text-secondary); font-size:13px; }}
.card {{ background:var(--surface-2); border-radius:8px; padding:12px 16px; margin:8px 0; }}
.card-head {{ font-weight:500; }} blockquote {{ margin:8px 0; padding-left:12px; border-left:2px solid var(--border); color:var(--text-secondary); }}
#tip {{ position:fixed; pointer-events:none; background:var(--text-primary); color:var(--surface-1); font-size:13px;
  padding:6px 10px; border-radius:6px; max-width:320px; display:none; z-index:10; }}
@media (max-width:600px) {{ .bar-row {{ grid-template-columns:130px 1fr 40px; }} }}
</style></head>
<body><div class="viz-root"><main>
<h1>Why support conversations need a human</h1>
<p class="muted">{n} e-commerce support conversations from ASAPP's ABCD dataset, each tagged by an LLM. {escape(model_note)}</p>

<div class="tiles">{tiles}</div>

<h2>What a bot would need to resolve each conversation</h2>
<div class="segbar" role="img" aria-label="Automation tier split">{seg}</div>
<div class="legend">{legend}</div>
<ul class="note">{tier_defs}</ul>
<details><summary>Table view</summary>{table(["Tier", "Conversations", "Share"], [[TIER_LABELS[k], tiers[k], pct(tiers[k] / n)] for k in TIERS])}</details>

<h2>Which integrations to build first</h2>
<p>Each step adds the store integration that makes the most extra conversations fully automatable.
The bars show how many conversations a bot could resolve on its own after each step.</p>
{bar_rows(build_items, n)}
<details><summary>Table view</summary>{build_table}</details>

<h2>Why the rest still need a human</h2>
<p>{n_human} conversations ({pct(n_human / n if n else 0)}) need a human even with every integration in place.</p>
{bar_rows(reason_items, n_human) if reason_items else '<p class="muted">None in this sample.</p>'}
<details><summary>Table view</summary>{table(["Reason", "Conversations", "Share of human-tier"], [[label(k), v, pct(v / n_human)] for k, v in a["human_reasons"].items()]) if n_human else ""}</details>

<h2>Automation tier by intent</h2>
<p class="note">Intent here is the dataset's own human label.</p>
{table(["Intent", "Conversations"] + [TIER_LABELS[k] for k in TIERS], intent_rows)}

<h2>Customer mood and handoffs</h2>
{table(["Sentiment", "Conversations", "Share needing a human"], sent_rows)}

<h2>How accurate are the tags?</h2>
<p>The LLM's intent tag matches the dataset's human-labelled intent in <b>{a["intent_correct"]} of {n}</b> conversations ({pct(a["intent_accuracy"])}).
The automation tier, actions and reasons have no human labels in the dataset, so they are the model's judgement.</p>
{table(["Intent (human label)", "Conversations", "Tagged correctly", "Accuracy"], acc_rows)}
{"<h3>Most common mix-ups</h3>" + table(["Human label", "LLM tagged as", "Count"], conf_rows) if conf_rows else ""}

<h2>Examples that needed a human</h2>
{ex_html or '<p class="muted">None in this sample.</p>'}

<p class="note" style="margin-top:48px">Data: ABCD (Chen et al., NAACL 2021), MIT licence. The dataset's conversations are role-played by crowdworkers,
so customers are calmer and requests tidier than real traffic. Read the tiers as a ceiling on what a bot could take, not a forecast.</p>
</main><div id="tip" role="tooltip"></div></div>
<script>
const tip = document.getElementById('tip');
function show(el, x, y) {{ tip.textContent = el.dataset.tip; tip.style.display = 'block';
  const w = tip.offsetWidth; tip.style.left = Math.min(x + 12, innerWidth - w - 8) + 'px'; tip.style.top = (y + 14) + 'px'; }}
document.querySelectorAll('[data-tip]').forEach(el => {{
  el.addEventListener('mousemove', e => show(el, e.clientX, e.clientY));
  el.addEventListener('mouseleave', () => tip.style.display = 'none');
  el.addEventListener('focus', () => {{ const r = el.getBoundingClientRect(); show(el, r.left, r.bottom - 14); }});
  el.addEventListener('blur', () => tip.style.display = 'none');
}});
</script>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conversations", type=Path)
    ap.add_argument("tags", type=Path)
    ap.add_argument("--out", type=Path, default=Path("report.html"))
    ap.add_argument("--summary", type=Path, default=Path("summary.json"))
    args = ap.parse_args()

    convos, tags = load(args.conversations, args.tags)
    if not tags:
        raise SystemExit("No tagged conversations found. Run tag.py first.")
    models = Counter(json.loads(l).get("model") for l in args.tags.open(encoding="utf-8") if '"tags"' in l)
    model_note = "Tagged with " + ", ".join(m for m, _ in models.most_common() if m) + "."

    a = analyse(convos, tags)
    args.out.write_text(render(a, model_note), encoding="utf-8")
    args.summary.write_text(json.dumps(a, indent=2), encoding="utf-8")

    n, t = a["n"], a["tiers"]
    print(f"{n} conversations tagged")
    for k in TIERS:
        print(f"  {TIER_LABELS[k]:28s} {t[k]:4d}  {pct(t[k] / n)}")
    print(f"Intent accuracy vs human labels: {pct(a['intent_accuracy'])} ({a['intent_correct']}/{n})")
    print("Top reasons a human was needed:")
    for k, v in list(a["human_reasons"].items())[:5]:
        print(f"  {label(k):28s} {v}")
    print(f"Wrote {args.out} and {args.summary}")


if __name__ == "__main__":
    main()
