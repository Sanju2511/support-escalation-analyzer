# Support Escalation Analyzer

An LLM tool that reads e-commerce customer-support conversations and works out **why each one needed a human agent**, then rolls those tags up into the top reasons and **what to automate first**.

The problem it's aimed at: "too many conversations are going to human agents." Before fixing that, you need to know which conversations a bot could have handled, what it was missing, and which ones genuinely need a person.

> **Status:** the code is complete. Results from the first 200-conversation run will be added to this README and `report.html`.

## What it does

For every conversation, Claude tags:

| Field | What it captures |
|---|---|
| `intent` | The customer's main reason for contacting support (10 e-commerce intents) |
| `automation_tier` | The least a bot would need to resolve it: **FAQ knowledge only**, **store integrations** (order lookup, refunds, returns, account updates), or **a human** |
| `needed_actions` | The system actions the agent had to take (look up order, verify identity, issue refund, ...) |
| `human_reason` | For human-tier conversations, why: policy exception, judgement call, upset customer, tangled issues, unclear request, missing information, technical investigation |
| `customer_sentiment` | calm / confused / frustrated / angry |
| `evidence` | A short quote from the conversation backing the tier |
| `suggested_fix` | What the bot or store would need to handle it without a human |

Every field except the free-text ones is a closed list (see [`taxonomy.py`](taxonomy.py)), and the model's output is constrained to a JSON schema, so tags can be counted and compared.

The report then answers three questions:

1. **How much could a bot take?** Share of conversations in each automation tier.
2. **Which integrations to build first?** A greedy build order: at each step, add the integration that makes the most extra conversations fully automatable, and show the running total.
3. **Why do the rest need a human?** Counts by reason, with example quotes and suggested fixes.

## How accurate are the tags?

The dataset labels each conversation's intent, so the report scores the LLM's `intent` tag against those human labels (overall and per intent, plus the most common mix-ups). The other fields have no human labels in the dataset; they are the model's judgement, and the report says so.

## Data

[ABCD](https://github.com/asappresearch/abcd) (Action-Based Conversations Dataset, Chen et al., NAACL 2021, MIT licence): 10,042 customer-service dialogues for an online clothing store, with the agent's system actions recorded inline. `data/conversations.jsonl` is a seeded random sample of 200.

The dialogues were role-played by crowdworkers, so customers are calmer and requests tidier than real traffic. Read the tiers as a ceiling on what a bot could take, not a forecast.

## Run it

Needs Python 3.10+ and access to the Claude API.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

```bash
# 1. Get the dataset and sample conversations (sample already included in data/)
curl -L -o data/abcd_v1.1.json.gz https://github.com/asappresearch/abcd/raw/master/data/abcd_v1.1.json.gz
python load_abcd.py data/abcd_v1.1.json.gz --n 200 --out data/conversations.jsonl

# 2. Tag them (try --limit 10 first; re-running resumes where it stopped)
python tag.py data/conversations.jsonl --out data/tags.jsonl --limit 10
python tag.py data/conversations.jsonl --out data/tags.jsonl

# 3. Build the report
python report.py data/conversations.jsonl data/tags.jsonl --out report.html
```

`tag.py` uses `claude-opus-5-6` at low effort by default (`--model` to change it) and prints a running cost estimate; 200 conversations cost a few dollars.

## Files

| File | Purpose |
|---|---|
| `taxonomy.py` | Tag definitions, the system prompt and the JSON schema |
| `load_abcd.py` | Samples conversations from the ABCD file into JSONL |
| `tag.py` | Tags each conversation with Claude, in parallel, resumable |
| `report.py` | Aggregates the tags into `report.html` and `summary.json` |
