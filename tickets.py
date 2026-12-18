import json
from pathlib import Path

LABELS = ["returns", "delivery", "billing"]
TICKETS = {
    "returns": [
        "Can I return this shirt?",
        "How do I send this back?",
        "I need a return label",
        "The shoes don't fit",
        "Can I exchange this?",
        "Where is the return form?",
        "I'd like to swap sizes",
        "Is the return window still open?",
    ],
    "delivery": [
        "Where is my parcel?",
        "Send me tracking details",
        "The order is late",
        "When will my package arrive?",
        "My box went missing",
        "I need to change the shipping address",
        "The courier never came",
        "Tracking says delivered but nothing arrived",
    ],
    "billing": [
        "I paid twice",
        "Please email an invoice",
        "The total is wrong",
        "My card was declined",
        "Why was I charged extra?",
        "Can I get a receipt?",
        "My bank shows two charges",
        "The tax on my bill looks wrong",
    ],
}


def prompt(text):
    return (
        f"Choose one queue: returns, delivery, billing.\nTicket: {text.strip()}\nQueue:"
    )


def prepare():
    splits = {"train": [], "test": []}
    seen = set()
    for i, label in enumerate(LABELS):
        for j, text in enumerate(TICKETS[label]):
            key = " ".join(text.lower().split())
            if not key or key in seen:
                raise ValueError(text)
            seen.add(key)
            splits["test" if j >= 6 else "train"].append(
                dict(
                    prompt=prompt(text),
                    chosen=" " + label,
                    rejected=" " + LABELS[(i + 1 + j % 2) % 3],
                )
            )
    return splits


if __name__ == "__main__":
    for name, rows in prepare().items():
        Path(name + ".jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
