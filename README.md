# Bilingual Urdu–English Compact Language Model

Adapt Qwen2.5-0.5B for Urdu–English instruction following through continual
pre-training (CPT), supervised fine-tuning (SFT), evaluation, and a chat demo.

## Setup

For instruction tuning, controlled comparisons, evaluation and the Gradio demo,
follow the [experiment guide](EXPERIMENTS.md). The [four-page interim report](reports/technical-report.pdf)
documents the inherited checkpoint, its loss curve and the remaining measurements.

Use Python 3.11+ and `uv`:

```bash
uv sync --extra training --extra dev --no-install-package torch
```

Install the PyTorch build for your hardware into `.venv` using the
[official selector](https://pytorch.org/get-started/locally/) before training.

## Tokenizer

The custom 50,000-token BPE tokenizer and Urdu corpus are in
[BPE Urdu Tokenizer](https://github.com/Momena-akhtar/bpe-urdu-tokenizer/). CPT and SFT use that tokenizer with
Qwen's pretrained transformer layers. The conversion script initializes each
new embedding from Qwen subword embeddings, uses byte embeddings for incomplete
UTF-8 tokens, and maps the custom end-of-document token to Qwen's EOS embedding.
Keep the converted model and tokenizer together.

## CPT

The [Colab notebook](notebooks/cpt_colab.ipynb) mounts private Drive data,
checks the GPU, runs a smoke test, and trains with outputs saved to Drive. Input files are found in `MyDrive/urdu-llm-cpt/input/`:

```text
tokenizer.json
train.bin
val.bin
```

We use the previously trained `data/tokenized/train.bin` and `val.bin` for the Urdu
files. The notebook downloads the WikiText-103 raw training split and creates
`english_replay.txt`. WikiText is derived from Wikipedia under
CC BY-SA 3.0/GFDL; The default CPT mix is
75% Urdu and 25% English.

For local training, export the tokenizer and convert Qwen:

```bash
uv run python -m urdu_llm.data.tokenizer \
  --source ../Assignment01/bpe-urdu-tokenizer/data/tokenizer/tokenizer.json \
  --output-dir outputs/urdu-bpe-tokenizer
uv run python -m urdu_llm.cpt.initialize_model \
  --source-tokenizer ../Assignment01/bpe-urdu-tokenizer/data/tokenizer/tokenizer.json
```

Encode English replay text:

```bash
uv run python -m urdu_llm.data.encode_text \
  --source data/raw/english_replay.txt \
  --tokenizer outputs/urdu-bpe-tokenizer \
  --output data/tokenized/english_replay.bin
```

Run CPT:

```bash
uv run python -m urdu_llm.cpt.train \
  --model outputs/qwen2.5-0.5b-urdu-bpe \
  --urdu-train ../Assignment01/bpe-urdu-tokenizer/data/tokenized/train.bin \
  --english-train data/tokenized/english_replay.bin \
  --urdu-validation ../Assignment01/bpe-urdu-tokenizer/data/tokenized/val.bin \
  --output-dir outputs/cpt-qwen-urdu-bpe \
  --bf16
```

The trainer records before/after validation metrics and checkpoints. Its LoRA
adapter includes the trained custom embeddings and output head; retain the
converted base model with it. For cross-tokenizer comparisons, use bits per
byte rather than raw token perplexity.


