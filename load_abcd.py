"""Turn the ABCD dataset into a JSONL sample of conversations for tagging.

ABCD (Action-Based Conversations Dataset, ASAPP, MIT licence) holds 10,000+
customer-service dialogues for an online clothing store, each labelled with the
customer's "flow" (intent) and "subflow". Get it from
https://github.com/asappresearch/abcd (data/abcd_v1.1.json.gz).

Usage:
    python load_abcd.py data/abcd_v1.1.json.gz --n 200 --out data/conversations.jsonl
"""

import argparse
import gzip
import json
import random
import sys
from collections import Counter
from pathlib import Path

from taxonomy import INTENTS


def read_abcd(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    # The full file is {"train": [...], "dev": [...], "test": [...]}; the sample file is a list.
    if isinstance(data, dict):
        convos = []
        for split, items in data.items():
            for c in items:
                c["_split"] = split
                convos.append(c)
        return convos
    return data


def to_turns(convo):
    turns = []
    for item in convo["original"]:
        if isinstance(item, dict):
            speaker, text = item.get("speaker"), item.get("text")
        else:
            speaker, text = item[0], item[1]
        turns.append({"speaker": speaker, "text": text})
    return turns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("abcd_file", type=Path)
    ap.add_argument("--n", type=int, default=200, help="how many conversations to sample (0 = all)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/conversations.jsonl"))
    args = ap.parse_args()

    convos = read_abcd(args.abcd_file)
    print(f"Read {len(convos)} conversations from {args.abcd_file}")

    flows = Counter(c["scenario"]["flow"] for c in convos)
    unknown = set(flows) - set(INTENTS)
    if unknown:
        print(f"WARNING: dataset flows not in taxonomy.INTENTS: {sorted(unknown)}", file=sys.stderr)
        print("Update INTENTS in taxonomy.py so intent accuracy can be scored.", file=sys.stderr)

    rng = random.Random(args.seed)
    sample = convos if args.n == 0 else rng.sample(convos, min(args.n, len(convos)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for c in sample:
            row = {
                "id": str(c["convo_id"]),
                "flow": c["scenario"]["flow"],
                "subflow": c["scenario"].get("subflow"),
                "turns": to_turns(c),
            }
            f.write(json.dumps(row) + "\n")

    print(f"Wrote {len(sample)} conversations to {args.out}")
    for flow, count in Counter(json.loads(l)["flow"] for l in args.out.open()).most_common():
        print(f"  {flow:22s} {count}")


if __name__ == "__main__":
    main()
