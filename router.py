"""Serve the best validation checkpoint from the Bitext experiment."""

import json
import os
from pathlib import Path

import torch
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import BertForSequenceClassification, BertTokenizerFast

from intents import BASE, REVISION

root = Path(os.getenv("RUN", "checkpoints/bitext"))
labels = json.loads((root / "labels.json").read_text())
base = os.getenv("BASE_MODEL", BASE)
tokenizer = BertTokenizerFast.from_pretrained(
    base, revision=REVISION if base == BASE else None
)
network = BertForSequenceClassification.from_pretrained(
    base, revision=REVISION if base == BASE else None, num_labels=len(labels)
)
model = PeftModel.from_pretrained(network, root).eval()
app = FastAPI()


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000, pattern=r"\S")


@app.post("/intent")
@torch.inference_mode()
def route(message: Message):
    x = tokenizer(message.text, truncation=True, max_length=40, return_tensors="pt")
    probabilities = model(**x).logits.softmax(-1)[0]
    values, ids = probabilities.topk(3)
    return {
        "intent": labels[ids[0]],
        "candidates": [
            {"label": labels[i], "score": float(p)} for i, p in zip(ids, values)
        ],
    }
