"""
generate_dataset.py
-------------------
Creates a SYNTHETIC customer support ticket dataset (data/tickets.csv).

IMPORTANT: this data is NOT real-world data. It is generated from hand-written
sentence templates so that the full ML workflow can be demonstrated without
downloading anything. Because the sentences come from templates, accuracy on
this dataset will be higher than on real tickets (see README "Limitations").

How priority is created (so you can explain it in an interview):
    priority score = severity of the core issue sentence (0, 1 or 2)
                   + urgency modifier from the wording (-1, 0 or +1)
    score <= 0 -> Low,  score == 1 -> Medium,  score >= 2 -> High
    then ~5% of labels are randomly changed to mimic human labelling noise.

Run:  python src/generate_dataset.py
"""

import random
from pathlib import Path

import pandas as pd

SEED = 42
N_ROWS = 3000          # rows generated BEFORE duplicate removal
NOISE_RATE = 0.05      # fraction of priority labels randomly flipped
MIXED_RATE = 0.20      # fraction of tickets that also mention a second topic

# Each core sentence is (text, severity). Severity: 0 = minor, 1 = normal, 2 = serious.
CORE = {
    "Payment Issue": [
        ("my payment was deducted but my order was not confirmed", 2),
        ("money was debited from my account twice for the same order", 2),
        ("the payment failed but the amount was still taken from my bank", 2),
        ("i was charged an extra amount that i did not authorize", 2),
        ("my credit card was charged but i did not get a receipt", 1),
        ("the upi transaction shows pending and my money is stuck", 2),
        ("the coupon discount was not applied during payment", 0),
        ("i see an unknown transaction on my card statement from your store", 2),
        ("the invoice amount does not match what i paid", 1),
        ("i cannot find any option to pay using net banking", 0),
    ],
    "Delivery Delay": [
        ("my order has not arrived yet and it is past the delivery date", 1),
        ("the tracking page has shown the same status for a week", 1),
        ("the courier marked my package delivered but i never received it", 2),
        ("my parcel is stuck at the local warehouse", 1),
        ("the delivery agent keeps rescheduling and never shows up", 1),
        ("i want to know the expected delivery date for my order", 0),
        ("my package was sent to the wrong address", 2),
        ("the shipment is delayed and i needed it for an event", 1),
        ("the delivery was late by two days", 0),
        ("my order is missing one item from the package", 1),
    ],
    "Refund Request": [
        ("i returned the product two weeks ago and i have not received my refund", 1),
        ("i want to cancel my order and get my money back", 1),
        ("please refund the amount for the item i never received", 2),
        ("the refund was approved but it has not reached my bank account", 1),
        ("i was promised a refund and there is no update yet", 1),
        ("how long does a refund usually take to process", 0),
        ("i received a partial refund instead of the full amount", 1),
        ("i want to return an item that does not fit me", 0),
        ("the refund went to the wrong payment method", 1),
        ("i cancelled my subscription but you still charged me and i need it refunded", 2),
    ],
    "Account Problem": [
        ("i cannot log in to my account even after resetting the password", 1),
        ("someone else has accessed my account and changed my email", 2),
        ("i did not receive the otp to verify my phone number", 1),
        ("my account has been locked without any reason", 2),
        ("i want to change the email address linked to my profile", 0),
        ("i forgot my username and cannot recover it", 0),
        ("two factor authentication is not working for my account", 1),
        ("i want to delete my account permanently", 0),
        ("my account shows suspicious login activity from another country", 2),
        ("the password reset link has expired every time i try", 1),
    ],
    "Product Defect": [
        ("the product i received is damaged and does not work", 1),
        ("the item stopped working after only two days of use", 1),
        ("the phone battery is swelling and getting very hot", 2),
        ("i received the wrong product instead of what i ordered", 1),
        ("the screen has a crack and the box was already open", 1),
        ("the product colour is slightly different from the photo", 0),
        ("the charger gave me an electric shock when i plugged it in", 2),
        ("there is a small scratch on the back of the device", 0),
        ("the appliance makes a loud noise and smells like burning", 2),
        ("the product quality is not as good as described", 0),
    ],
    "Technical Bug": [
        ("the app crashes every time i open the checkout page", 2),
        ("the website shows an error message when i try to place an order", 2),
        ("the mobile app freezes on the home screen", 1),
        ("the search bar does not return any results", 1),
        ("i cannot upload my profile photo it keeps failing", 0),
        ("the page loads very slowly on my phone", 0),
        ("the app logs me out again and again", 1),
        ("the notifications are not working on my device", 0),
        ("the checkout button does nothing when i click on it", 2),
        ("the dark mode setting does not save after i close the app", 0),
    ],
    "General Inquiry": [
        ("what are your customer support working hours", 0),
        ("do you offer international shipping to other countries", 0),
        ("can you tell me more about your warranty policy", 0),
        ("is this product available in other colours", 0),
        ("how can i become a seller on your platform", 0),
        ("do you have a store near my city", 0),
        ("i would like to know about your loyalty rewards program", 0),
        ("is there a student discount available", 0),
        ("how do i track my order using your website", 0),
        ("when will the product be back in stock", 0),
    ],
}

OPENERS = [
    "", "", "hello,", "hi team,", "good morning,", "dear support,", "hi,",
    "i need help.", "please help me.", "hello support,",
]

# Wording that raises priority (+1) or lowers it (-1).
URGENT = [
    "this is very urgent", "please fix this immediately", "i need this resolved today",
    "this is extremely important", "i have been waiting for days and nobody replied",
    "this is unacceptable", "please respond as soon as possible",
]
CASUAL = [
    "no rush", "whenever you get time", "just wanted to know", "not urgent at all",
    "let me know when possible", "it is not a big issue",
]
NEUTRAL = ["", "", "", "thanks", "thank you", "please check", "kindly assist"]

LABELS = ["Low", "Medium", "High"]


def build_ticket(category: str, rng: random.Random) -> tuple[str, str]:
    """Create one (text, priority) pair for the given category."""
    core, severity = rng.choice(CORE[category])

    # Pick an urgency modifier: mostly neutral, sometimes urgent or casual.
    roll = rng.random()
    if roll < 0.25:
        tail, modifier = rng.choice(URGENT), 1
    elif roll < 0.45:
        tail, modifier = rng.choice(CASUAL), -1
    else:
        tail, modifier = rng.choice(NEUTRAL), 0

    # Real customers often mention a second, secondary topic. In ~20% of tickets
    # we add a phrase from ANOTHER category. The label stays the PRIMARY issue,
    # so the model has to learn which problem is the main one (harder task).
    extra = ""
    if rng.random() < MIXED_RATE:
        other = rng.choice([c for c in CORE if c != category])
        other_core, _ = rng.choice(CORE[other])
        extra = rng.choice(["also", "by the way", "and also", "separately"]) + " " + other_core

    # Assemble the ticket text from the pieces.
    parts = [rng.choice(OPENERS), core, extra, tail]
    text = " ".join(p for p in parts if p).strip()

    # Priority from severity + modifier (clipped to 0..2).
    score = max(0, min(2, severity + modifier))
    priority = LABELS[score]

    # Mimic human labelling mistakes.
    if rng.random() < NOISE_RATE:
        priority = rng.choice([l for l in LABELS if l != priority])
    return text, priority


def main() -> None:
    rng = random.Random(SEED)
    # Slightly imbalanced categories on purpose (more payment/delivery tickets
    # than general inquiries), like a real support desk.
    categories = list(CORE.keys())
    weights = [22, 20, 15, 14, 12, 10, 7]

    rows = []
    for i in range(N_ROWS):
        category = rng.choices(categories, weights=weights, k=1)[0]
        text, priority = build_ticket(category, rng)
        rows.append({"text": text, "category": category, "priority": priority})

    df = pd.DataFrame(rows)

    # Make the data a little messy on purpose so preprocessing has work to do:
    # random capitalisation, punctuation and a few missing values.
    def messy(t: str) -> str:
        r = rng.random()
        if r < 0.2:
            return t.upper()
        if r < 0.5:
            return t.capitalize() + rng.choice([".", "!", "!!", "..."])
        return t

    df["text"] = df["text"].apply(messy)
    missing_idx = rng.sample(range(len(df)), 15)
    df.loc[missing_idx[:8], "text"] = None
    df.loc[missing_idx[8:], "category"] = None

    df.insert(0, "ticket_id", [f"TKT-{i:05d}" for i in range(1, len(df) + 1)])
    df["source"] = "synthetic"

    out_path = Path(__file__).resolve().parent.parent / "data" / "tickets.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} synthetic tickets to {out_path}")


if __name__ == "__main__":
    main()
