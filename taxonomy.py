"""Tag schema for the escalation analyzer.

Every enum here is closed so tags can be counted and compared. Intents mirror the
ABCD dataset's own "flow" labels, which lets us score the model's intent tags
against human labels.
"""

INTENTS = {
    "storewide_query": "General store policy questions: shipping times, return policy, pricing, membership perks.",
    "single_item_query": "Questions about one specific product: material, fit, price, availability.",
    "troubleshoot_site": "Website or app problems: search broken, slow site, cart or checkout errors, card declined at checkout.",
    "account_access": "Can't sign in: forgotten password or username, locked account.",
    "manage_account": "Change stored account details: address, phone, email, saved payment method.",
    "order_issue": "Problems with an existing order: status, change or cancel it, wrong or missing item, payment problem on the order.",
    "product_defect": "Item arrived damaged or defective, or the customer wants a return, exchange or refund for it.",
    "purchase_dispute": "Billing disputes: unrecognised or double charge, price or promo code not applied.",
    "shipping_issue": "Delivery problems: late or missing shipment, wrong shipping address, shipping status.",
    "subscription_inquiry": "Membership or subscription questions: status, renewal, payment due, cancelling.",
}

TIERS = {
    "faq": "A bot with the store's policies and product catalogue could fully resolve it without touching any customer record.",
    "integration": "A bot could resolve it if connected to store systems (order lookup, refunds, returns, account updates), following standard policy.",
    "human": "Needs a human agent even with those integrations: an exception, judgement call, upset customer, or unclear problem.",
}

ACTIONS = {
    "lookup_order_or_account": "Read the customer's order or account record.",
    "verify_identity": "Confirm who the customer is before acting.",
    "update_or_cancel_order": "Change or cancel an existing order.",
    "process_return_or_exchange": "Start a return or exchange.",
    "issue_refund_or_credit": "Refund money or give store credit.",
    "apply_promo_or_price_adjustment": "Apply a promo code or correct a price.",
    "update_account_details": "Change address, phone, email or payment details.",
    "reset_credentials": "Reset a password or recover a username.",
    "manage_subscription_or_payment": "Change a membership, subscription or pending payment.",
    "check_product_or_inventory_data": "Look up product details or stock.",
    "none": "No system action needed.",
}

HUMAN_REASONS = {
    "none": "Not a human-tier conversation.",
    "policy_exception": "The customer needs something outside standard policy (late return, extra refund, waived fee).",
    "judgment_or_negotiation": "The agent has to weigh the situation or negotiate an outcome.",
    "emotional_customer": "The customer is upset enough that a human touch matters.",
    "multiple_tangled_issues": "Several linked problems that need to be untangled together.",
    "ambiguous_request": "It's unclear what the customer wants until someone probes.",
    "missing_information": "The customer can't supply what's needed (no order ID, no access to email).",
    "technical_investigation": "A site or system bug that needs investigating, not a scripted fix.",
    "other": "Some other reason (explain in the suggested fix).",
}

SENTIMENTS = ["calm", "confused", "frustrated", "angry"]


def _enum_lines(d):
    return "\n".join(f"- {k}: {v}" for k, v in d.items())


SYSTEM_PROMPT = f"""You review customer-support conversations from an online clothing store. Every conversation below was handled by a human agent. Your job is to judge, for each one, what a first-line AI support bot would have needed in order to resolve it, and if it would still have had to hand off to a human, why.

Read the whole conversation, including lines marked [system action], which show what the human agent did in the store's tools.

Fill in these fields:

intent - the customer's main reason for contacting support. Choose one:
{_enum_lines(INTENTS)}

intent_detail - the specific request in at most 12 words.

automation_tier - the least a bot would need to resolve the conversation on its own. Choose one:
{_enum_lines(TIERS)}

needed_actions - every system action the agent had to take, or would have had to take, to resolve it. Use "none" alone if nothing was needed. Choose from:
{_enum_lines(ACTIONS)}

human_reason - if automation_tier is "human", the main reason a human was needed; otherwise "none". Choose one:
{_enum_lines(HUMAN_REASONS)}

customer_sentiment - the customer's mood at its strongest point: one of {", ".join(SENTIMENTS)}.

evidence - a short exact quote (at most 25 words) from the conversation that best supports your automation_tier.

suggested_fix - one sentence: what the bot or the store would need so this conversation could be handled without a human, or what would make the human step faster.

Judge from the conversation itself. Routine requests that follow standard policy belong in "faq" or "integration" even if the customer phrased them politely or at length; reserve "human" for conversations where a scripted bot following policy would genuinely get stuck."""


def output_schema():
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(INTENTS)},
            "intent_detail": {"type": "string"},
            "automation_tier": {"type": "string", "enum": list(TIERS)},
            "needed_actions": {
                "type": "array",
                "items": {"type": "string", "enum": list(ACTIONS)},
            },
            "human_reason": {"type": "string", "enum": list(HUMAN_REASONS)},
            "customer_sentiment": {"type": "string", "enum": SENTIMENTS},
            "evidence": {"type": "string"},
            "suggested_fix": {"type": "string"},
        },
        "required": [
            "intent",
            "intent_detail",
            "automation_tier",
            "needed_actions",
            "human_reason",
            "customer_sentiment",
            "evidence",
            "suggested_fix",
        ],
        "additionalProperties": False,
    }
