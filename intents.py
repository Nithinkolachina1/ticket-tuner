"""Train a compact intent router and compare it with a linear baseline."""

import csv
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

SOURCE = "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
SHA = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"
BASE = "prajjwal1/bert-tiny"
REVISION = "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"


def split(rows):
    groups = {"train": [], "validation": [], "test": []}
    seen = set()
    for row in rows:
        text = row["instruction"].strip()
        key = " ".join(re.findall(r"\w+", text.casefold()))
        if not key or key in seen:
            continue
        seen.add(key)
        bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10
        part = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
        groups[part].append((text, row["intent"]))
    return groups


def dataset(path):
    if not path.exists():
        urllib.request.urlretrieve(SOURCE, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected Bitext file")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return len(rows), split(rows)


def train(path, base, root):
    import torch
    from peft import LoraConfig, get_peft_model
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import classification_report
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    from transformers import BertForSequenceClassification, BertTokenizerFast, set_seed

    set_seed(42)
    total, sets = dataset(path)
    labels = sorted(set(y for _, y in sets["train"]))
    stats = {"raw": total, "counts": {k: len(v) for k, v in sets.items()}, "epochs": []}

    def scores(part, pred):
        actual = [y for _, y in sets[part]]
        return classification_report(
            actual, pred, labels=labels, output_dict=True, zero_division=0
        )

    linear = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)), LinearSVC(random_state=42)
    )
    linear.fit(*zip(*sets["train"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats["device"] = device
    tokenizer = BertTokenizerFast.from_pretrained(
        base, revision=REVISION if base == BASE else None
    )
    network = BertForSequenceClassification.from_pretrained(
        base,
        revision=REVISION if base == BASE else None,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={v: i for i, v in enumerate(labels)},
    )
    model = get_peft_model(
        network,
        LoraConfig(
            task_type="SEQ_CLS",
            target_modules=["query", "value", "key", "dense"],
            r=16,
            lora_alpha=32,
            modules_to_save=["classifier"],
        ),
    ).to(device)

    def loader(part):
        x, y = zip(*sets[part])
        batch = tokenizer(
            list(x),
            padding="max_length",
            truncation=True,
            max_length=40,
            return_tensors="pt",
        )
        tensors = torch.utils.data.TensorDataset(
            batch.input_ids,
            batch.attention_mask,
            torch.tensor([labels.index(label) for label in y]),
        )
        return torch.utils.data.DataLoader(
            tensors, batch_size=128, shuffle=part == "train"
        )

    train_batches = loader("train")

    @torch.no_grad()
    def evaluate(part):
        model.eval()
        pred = []
        for x, mask, _ in loader(part):
            logits = model(
                input_ids=x.to(device), attention_mask=mask.to(device)
            ).logits
            pred.extend(labels[i] for i in logits.argmax(1).tolist())
        return scores(part, pred)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    root.mkdir(parents=True, exist_ok=False)
    best = -1
    for epoch in range(5):
        model.train()
        for x, mask, y in train_batches:
            optimizer.zero_grad()
            loss = model(
                input_ids=x.to(device),
                attention_mask=mask.to(device),
                labels=y.to(device),
            ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        score = evaluate("validation")["macro avg"]["f1-score"]
        stats["epochs"].append(score)
        print(epoch + 1, score, flush=True)
        if score > best:
            best = score
            stats["selected_epoch"] = epoch + 1
            model.save_pretrained(root)
            tokenizer.save_pretrained(root)
            (root / "labels.json").write_text(json.dumps(labels))
    from peft import PeftModel

    model = PeftModel.from_pretrained(
        BertForSequenceClassification.from_pretrained(
            base, revision=REVISION if base == BASE else None, num_labels=len(labels)
        ),
        root,
    ).to(device)
    stats["lora"] = evaluate("test")
    stats["tfidf"] = scores("test", linear.predict([x for x, _ in sets["test"]]))
    (root / "metrics.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    train(
        Path(sys.argv[1] if len(sys.argv) > 1 else "bit.csv"),
        sys.argv[2] if len(sys.argv) > 2 else BASE,
        Path("runs/intents"),
    )
