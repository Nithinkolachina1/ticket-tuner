# Ticket Tuner

Can a small model decide which team should handle a support ticket? This experiment routes short messages to returns, delivery or billing.

## What happened

I used 18 synthetic tickets for training and held out six, two per queue. The model was SmolLM2-135M-Instruct. Each stage used the same scoring rule.

| Stage | Correct out of 6 |
| --- | ---: |
| Original model | 2 |
| LoRA with supervised training | 3 |
| LoRA followed by DPO | 3 |

The original model chose returns every time. After training it picked billing five times and returns once. Both delivery tickets still went to billing. DPO changed none of the six answers. See benchmark.json for the predictions in the order returned by prepare() in tickets.py.

An earlier free-text run often repeated the full list of queues. The current classifier scores each label by its mean token log probability and picks the highest. This guarantees a valid queue. The test set helped guide that change, so a larger, untouched test set is needed before estimating real accuracy.

## Run it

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

## Compare runs

- Each run needs a fresh name. The folder contains tokenizer files, results.json and separate sft and dpo adapters. Set STAGE=sft to load the first adapter. The default is dpo.
- For the supplied adapter archive, extract it in this folder and use RUN=runs/queue. Set BASE_MODEL to a local copy of the original model to run offline.
- The supervised step scores only the answer after Queue:. DPO compares the trainable adapter with a frozen copy of the supervised adapter.
- The --track option records parameters, scores and artifacts in MLflow. Set MLFLOW_TRACKING_URI to use an existing tracking server. The default is local storage.
- Run `python train.py smoke --tiny` for an offline check with a randomly initialized two-layer model. Its score has no practical meaning.
- For QLoRA, start a separate environment with a CUDA build of PyTorch 2.6, install the requirements and bitsandbytes, then run `python train.py four-bit --qlora --track`. This loads the base weights in NF4. The CPU run used regular LoRA. The GPU path is untested.
