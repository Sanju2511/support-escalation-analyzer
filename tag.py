"""Tag each support conversation with Claude: intent, automation tier, actions, human reason.

Results are appended to a JSONL file as they arrive, so an interrupted run can be
resumed by running the same command again.

Usage:
    python tag.py data/conversations.jsonl --out data/tags.jsonl --limit 10   # trial run
    python tag.py data/conversations.jsonl --out data/tags.jsonl              # everything
"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic

from taxonomy import SYSTEM_PROMPT, output_schema

DEFAULT_MODEL = "claude-opus-5-6"

# USD per million tokens (input, output), for the running cost estimate.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# Models that accept server-side refusal fallbacks (fallbacks="default").
FALLBACK_MODELS = {"claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5-2"}


def format_transcript(turns):
    lines = []
    for t in turns:
        if t["speaker"] == "action":
            lines.append(f"[system action] {t['text']}")
        else:
            lines.append(f"{t['speaker'].capitalize()}: {t['text']}")
    return "\n".join(lines)


def tag_one(client, model, effort, convo, attempts=2):
    params = dict(
        model=model,
        max_tokens=4000,
        system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        output_config={
            "effort": effort,
            "format": {"type": "json_schema", "schema": output_schema()},
        },
        messages=[{
            "role": "user",
            "content": f"<conversation>\n{format_transcript(convo['turns'])}\n</conversation>",
        }],
    )
    if model in FALLBACK_MODELS:
        params["betas"] = ["server-side-fallback-2026-07-01"]
        params["fallbacks"] = "default"

    usage = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    last_stop = None
    for _ in range(attempts):
        if "betas" in params:
            response = client.beta.messages.create(**params)
        else:
            response = client.messages.create(**params)

        u = response.usage
        usage["input"] += u.input_tokens
        usage["cache_write"] += u.cache_creation_input_tokens or 0
        usage["cache_read"] += u.cache_read_input_tokens or 0
        usage["output"] += u.output_tokens

        last_stop = response.stop_reason
        if last_stop == "end_turn":
            text = next(b.text for b in reversed(response.content) if b.type == "text")
            tags = json.loads(text)
            return {"id": convo["id"], "model": response.model, "tags": tags, "usage": usage}
        if last_stop != "schema_enforcement_failed":
            break  # refusal or max_tokens: retrying the same request won't help

    return {"id": convo["id"], "model": model, "error": f"stop_reason={last_stop}", "usage": usage}


def cost(usage, model):
    inp, out = PRICES.get(model, PRICES[DEFAULT_MODEL])
    billed_in = usage["input"] + 1.25 * usage["cache_write"] + 0.1 * usage["cache_read"]
    return (billed_in * inp + usage["output"] * out) / 1_000_000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conversations", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/tags.jsonl"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--limit", type=int, default=0, help="tag at most this many new conversations")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    convos = [json.loads(l) for l in args.conversations.open(encoding="utf-8")]

    done = set()
    if args.out.exists():
        for line in args.out.open(encoding="utf-8"):
            row = json.loads(line)
            if "tags" in row:
                done.add(row["id"])
    todo = [c for c in convos if c["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(convos)} conversations, {len(done)} already tagged, tagging {len(todo)} with {args.model}")
    if not todo:
        return

    client = anthropic.Anthropic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    total_cost, n_ok, n_err = 0.0, 0, 0

    with args.out.open("a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(tag_one, client, args.model, args.effort, c): c for c in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            convo = futures[fut]
            try:
                row = fut.result()
            except anthropic.AuthenticationError:
                pool.shutdown(cancel_futures=True)
                sys.exit("Authentication failed: set ANTHROPIC_API_KEY or sign in with `ant auth login`.")
            except anthropic.RateLimitError:
                row = {"id": convo["id"], "error": "rate limited after retries"}
            except anthropic.APIStatusError as e:
                row = {"id": convo["id"], "error": f"API error {e.status_code}: {e.message}"}
            except anthropic.APIConnectionError:
                row = {"id": convo["id"], "error": "network error"}

            with lock:
                out.write(json.dumps(row) + "\n")
                out.flush()
            if "tags" in row:
                n_ok += 1
            else:
                n_err += 1
            if "usage" in row:
                total_cost += cost(row["usage"], args.model)
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {n_err} errors, ~${total_cost:.2f} so far")

    print(f"Tagged {n_ok}, failed {n_err}. Estimated cost ${total_cost:.2f}. Results in {args.out}")
    if n_err:
        print("Run the same command again to retry the failed ones.")


if __name__ == "__main__":
    main()
