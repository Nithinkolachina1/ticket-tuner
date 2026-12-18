import json
import os
from pathlib import Path

from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel, Field
from tickets import prompt
from train import predict
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path(os.environ["RUN"])
config = json.loads((root / "results.json").read_text())["config"]
base = root / "base" if config["tiny"] else os.getenv("BASE_MODEL", config["model"])
model = PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained(base), root / os.getenv("STAGE", "dpo")
)
tok = AutoTokenizer.from_pretrained(root)
app = FastAPI()


class Ticket(BaseModel):
    text: str = Field(min_length=1, max_length=300)


@app.post("/classify")
def classify(ticket: Ticket):
    return {"queue": predict(model, tok, prompt(ticket.text)), "version": root.name}
