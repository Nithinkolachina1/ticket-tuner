# Ticket Tuner

Which support team should handle a ticket? I compared two approaches on the same 27 intents from [Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

| Model | Correct out of 2,443 | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| TF-IDF and linear SVM | 2,424 | 99.22% | 0.9918 |
| BERT-Tiny with LoRA | 2,413 | 98.77% | 0.9870 |

The linear model made 11 fewer mistakes. I would start with that model for this dataset. Both struggled most with order cancellations. The [full report](checkpoints/bitext/metrics.json) includes precision, recall and F1 for each intent. Macro F1 gives each intent equal weight.

```mermaid
flowchart TB
  Data[26872 synthetic messages] --> Clean[Normalize and remove duplicates]
  Clean --> Train[19223 training]
  Clean --> Val[2406 validation]
  Clean --> Test[2443 test]
  Train --> SVM[TF-IDF and linear SVM]
  Train --> BERT[BERT-Tiny with LoRA]
  Val --> Select[Choose epoch by macro F1]
  BERT --> Select
  Select --> Report[Compare held-out predictions]
  SVM --> Report
  Test --> Report
  Select --> API[Intent API]
```

## Try the trained adapter

Use Python 3.12 in this folder. The API downloads the pinned BERT-Tiny base model and tokenizer. The trained adapter and classification head are in checkpoints/bitext. Only load model files from sources you trust.

```sh
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m unittest
uvicorn router:app --port 8081
```

```sh
curl localhost:8081/intent -H 'Content-Type: application/json' -d '{"text":"How do I cancel my order?"}'
```

The API returns the top three labels and their softmax scores. The scores are uncalibrated. Long messages are truncated to 40 tokens. The model must pick a label even when the question is outside the training domain.

## Reproduce the comparison

Run `OMP_NUM_THREADS=2 python intents.py` in a fresh checkout. The script downloads the pinned Bitext CSV, verifies SHA-256, and writes to runs/intents. To use local files, run `python intents.py path/to/bit.csv path/to/bert-tiny`. Use `RUN=runs/intents uvicorn router:app --port 8081` to serve your own weights.

The dataset is synthetic and published under CDLA-Sharing-1.0. Only the instruction and intent fields are used. After ignoring case, punctuation and spacing, 24,072 unique messages remained from 26,872 rows. A hash of the normalized text assigns each message to one split. All splits cover all 27 labels. Similar templates and paraphrases can still cross splits. These scores don't estimate accuracy on real customer traffic.

The CPU experiment used seed 42, word unigrams and bigrams for the SVM, and five epochs of rank-16 LoRA on [BERT-Tiny](https://huggingface.co/prajjwal1/bert-tiny). Epoch 5 had the best validation macro F1. This encoder experiment is separate from the generative training example below.

## Smaller SmolLM2 experiment

### What happened

I used 18 synthetic tickets for training and held out six, two per queue. The model was SmolLM2-135M-Instruct. Each stage used the same scoring rule.

| Stage | Correct out of 6 |
| --- | ---: |
| Original model | 2 |
| LoRA with supervised training | 3 |
| LoRA followed by DPO | 3 |

The original model chose returns every time. After training it picked billing five times and returns once. Both delivery tickets still went to billing. DPO changed none of the six answers. See benchmark.json for the predictions in the order returned by prepare() in tickets.py.

An earlier free-text run often repeated the full list of queues. The current classifier scores each label by its mean token log probability and picks the highest. This guarantees a valid queue. The test set helped guide that change, so a larger, untouched test set is needed before estimating real accuracy.

### Run it

Use Python 3.12. These commands install the CPU build of PyTorch.

```sh
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m unittest
python tickets.py
OMP_NUM_THREADS=3 python train.py first --track
RUN=runs/first uvicorn serve:app --port 8081
```

In a second terminal, try a ticket.

```sh
curl localhost:8081/classify -H 'Content-Type: application/json' -d '{"text":"Can I exchange this?"}'
```

The trainer reads the same examples directly from tickets.py. Running that file writes JSONL copies for inspection. It checks for duplicates before splitting. Each rejected answer is another queue picked by a fixed rule. These are synthetic preferences. A reviewer could replace them with errors from real tickets after removing personal details.

### Compare runs

- Each run needs a fresh name. The folder contains tokenizer files, results.json and separate sft and dpo adapters. Set STAGE=sft to load the first adapter. The default is dpo.
- For the supplied adapter archive, extract it in this folder and use RUN=runs/queue. Set BASE_MODEL to a local copy of the original model to run offline.
- The supervised step scores only the answer after Queue:. DPO compares the trainable adapter with a frozen copy of the supervised adapter.
- The --track option records parameters, scores and artifacts in MLflow. Set MLFLOW_TRACKING_URI to use an existing tracking server. The default is local storage.
- Run `python train.py smoke --tiny` for an offline check with a randomly initialized two-layer model. Its score has no practical meaning.
- For QLoRA, start a separate environment with a CUDA build of PyTorch 2.6, install the requirements and bitsandbytes, then run `python train.py four-bit --qlora --track`. This loads the base weights in NF4. The CPU run used regular LoRA. The GPU path is untested.
