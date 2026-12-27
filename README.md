# Support Escalation Analyzer

An LLM tool that reads e-commerce customer-support conversations and works out **why each one needed a human agent**, then rolls those tags up into the top reasons and **what to automate first**.

The problem it's aimed at: "too many conversations are going to human agents." Before fixing that, you need to know which conversations a bot could have handled, what it was missing, and which ones genuinely need a person.

## Results (200 conversations)

Full report: [`report.html`](report.html) (download and open in a browser). Raw numbers: [`summary.json`](summary.json). Every tag, with its evidence quote: [`data/tags.jsonl`](data/tags.jsonl).

**Only 6% of conversations truly needed a human.**

| A bot would need... | Conversations | Share |
|---|---|---|
| FAQ knowledge only (policies, product catalogue) | 61 | 30% |
| Store integrations (order lookup, refunds, account updates) | 128 | 64% |
| A human, even with every integration | 11 | 6% |

**Which integrations to build first.** Each step adds the integration that makes the most extra conversations fully automatable:

| Step | Bot resolves |
|---|---|
| FAQ-only bot | 61 (31%) |
| + order/account lookup and identity verification | 90 (45%) |
| + password and username reset | 112 (56%) |
| + refunds and store credit | 132 (66%) |
| + order changes (address, speed, cancel) | 150 (75%) |
| + subscription billing | 166 (83%) |
| + returns, account edits, promo codes, inventory | 189 (94.5%) |

Identity verification is the unlock: almost nothing beyond FAQs can be automated without it, and adding it plus lookup takes the bot from 31% to 45%.

**Why the last 11 needed a human:**

- **Policy exception (5):** a return just past the window, a refund credit that hadn't arrived, a reship before the 7-day rule, payment extensions for customers short on money. These are gaps in written policy more than in bot ability: a rule for hardship extensions or goodwill returns would make most of them automatable.
- **Missing information (3):** the customer didn't have their account or order ID. Letting customers verify with an email or address would fix these.
- **Judgement or negotiation (1), technical investigation (1), emotional customer (1):** a price-match argument, a double charge the order system couldn't see, and a customer furious about stock-outs.

**Mood matters.** 2 of 3 angry customers and 4 of 17 frustrated ones needed a human, against 3 of 171 calm ones.

**Intent accuracy: 78%** (156 of 200 match the dataset's human labels). Single-item questions, site troubleshooting and product returns were 100%. Most misses are boundary differences between this taxonomy and the dataset's: the dataset files disputes over unwanted charges under "manage account" (3 of 12 correct), and order issues and shipping issues overlap on delivery changes (9 mix-ups across the two).

**How this run was tagged:** by Claude in an interactive session, following the exact prompt and schema in `taxonomy.py`, with the dataset's intent labels hidden so the accuracy score is a blind test. `tag.py` runs the same tagging through the Claude API.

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
| `data/conversations.jsonl` | The 200 sampled conversations |
| `data/tags.jsonl` | One row of tags per conversation |
| `report.html`, `summary.json` | The results above |
