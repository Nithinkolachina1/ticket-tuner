import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from tickets import LABELS, prepare
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)
from trl import (
    DataCollatorForCompletionOnlyLM,
    DPOConfig,
    DPOTrainer,
    SFTConfig,
    SFTTrainer,
)


def tiny(rows):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    vocab.pre_tokenizer = pre_tokenizers.Whitespace()
    vocab.train_from_iterator(
        [r["prompt"] for r in rows],
        trainers.WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[EOS]"]),
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=vocab, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    return GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tok),
            n_layer=2,
            n_head=2,
            n_embd=32,
            n_positions=128,
            bos_token_id=2,
            eos_token_id=2,
            pad_token_id=1,
        )
    ), tok


@torch.inference_mode()
def predict(model, tok, question):
    model.eval()
    prefix = tok.encode(question, add_special_tokens=False)

    def score(label):
        suffix = tok.encode(" " + label, add_special_tokens=False)
        ids = torch.tensor([prefix + suffix], device=model.device)
        logits = model(ids).logits[:, len(prefix) - 1 : -1, :]
        return -torch.nn.functional.cross_entropy(
            logits[0].float(), ids[0, len(prefix) :]
        ).item()

    return max(LABELS, key=score)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--track", action="store_true")
    args = parser.parse_args()
    if args.qlora and (args.tiny or not torch.cuda.is_available()):
        parser.error("Use QLoRA with a CUDA GPU and a pretrained model")
    root = Path("runs") / args.version
    root.mkdir(parents=True, exist_ok=False)
    set_seed(42)
    data = prepare()
    if args.tiny:
        model, tok = tiny(data["train"])
        model.save_pretrained(root / "base")
    else:
        opts = {}
        if args.qlora:
            opts["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            opts["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(args.model, **opts)
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if args.qlora:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=False
            )
        elif torch.cuda.is_available():
            model.to("cuda")
    tok.save_pretrained(root)
    report = {"config": vars(args), "labels": LABELS}

    def evaluate(stage):
        answers = [predict(model, tok, r["prompt"]) for r in data["test"]]
        correct = sum(a == r["chosen"].strip() for a, r in zip(answers, data["test"]))
        report[stage] = {"accuracy": correct / len(answers), "answers": answers}
        print(stage, report[stage])
        (root / "results.json").write_text(json.dumps(report, indent=2))

    evaluate("baseline")
    model = get_peft_model(
        model,
        LoraConfig(
            r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
    )
    common = dict(
        output_dir=str(root),
        per_device_train_batch_size=2,
        save_strategy="no",
        report_to="none",
        bf16=False,
        gradient_checkpointing=False,
    )
    rows = Dataset.from_list(data["train"])
    supervised = rows.map(
        lambda r: {"text": r["prompt"] + r["chosen"] + tok.eos_token},
        remove_columns=rows.column_names,
    )
    SFTTrainer(
        model=model,
        data_collator=DataCollatorForCompletionOnlyLM("Queue:", tokenizer=tok),
        processing_class=tok,
        train_dataset=supervised,
        args=SFTConfig(**common, max_length=96, num_train_epochs=4, learning_rate=2e-4),
    ).train()
    model.save_pretrained(root / "sft")
    evaluate("sft")
    # Keep a frozen copy so DPO compares against the supervised checkpoint.
    model.load_adapter(str(root / "sft"), adapter_name="reference")
    model.set_adapter("default")
    DPOTrainer(
        model=model,
        processing_class=tok,
        train_dataset=rows,
        args=DPOConfig(
            **common,
            max_length=96,
            max_prompt_length=80,
            num_train_epochs=1,
            learning_rate=5e-6,
            model_adapter_name="default",
            ref_adapter_name="reference",
        ),
    ).train()
    model.save_pretrained(root / "dpo", selected_adapters=["default"])
    evaluate("dpo")
    if args.track:
        import mlflow

        with mlflow.start_run(run_name=args.version):
            mlflow.log_params(vars(args))
            mlflow.log_metrics(
                {
                    stage: report[stage]["accuracy"]
                    for stage in ("baseline", "sft", "dpo")
                }
            )
            mlflow.log_artifacts(str(root))


if __name__ == "__main__":
    main()
