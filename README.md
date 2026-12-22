# Bilingual Urdu–English Compact Language Model

Author: Momena Akhtar

Adapt Qwen2.5-0.5B for Urdu–English instruction following through continual
pre-training (CPT), supervised fine-tuning (SFT), evaluation, and a chat demo.

## Setup

Use Python 3.11+ and `uv`:

```bash
uv sync --extra training --extra dev --no-install-package torch
```

Install the PyTorch build for your hardware into `.venv` using the
[official selector](https://pytorch.org/get-started/locally/) before training.

## Tokenizer

The custom 50,000-token BPE tokenizer and Urdu corpus are in
`../Assignment01/bpe-urdu-tokenizer`. CPT and SFT use that tokenizer with
Qwen's pretrained transformer layers. The conversion script initializes each
new embedding from Qwen subword embeddings, uses byte embeddings for incomplete
UTF-8 tokens, and maps the custom end-of-document token to Qwen's EOS embedding.
Keep the converted model and tokenizer together.

## CPT

The [Colab notebook](notebooks/cpt_colab.ipynb) mounts private Drive data,
checks the GPU, runs a smoke test, and trains with outputs saved to Drive. Push
the repository to GitHub before opening the notebook in Colab. Upload these
files to `MyDrive/urdu-llm-cpt/input/`:

```text
tokenizer.json
urdu_train.bin
urdu_val.bin
```

Use the Assignment 1 `data/tokenized/train.bin` and `val.bin` for the Urdu
files. The notebook downloads the WikiText-103 raw training split and creates
`english_replay.txt` in Drive. WikiText is derived from Wikipedia under
CC BY-SA 3.0/GFDL; include attribution in the report. The default CPT mix is
75% Urdu and 25% English. Colab saves checkpoints to Drive and resumes from
the latest checkpoint after a disconnect.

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

## Remaining work

Person 1 handles data preparation and CPT. Person 2 handles bilingual SFT,
direct-SFT comparison, evaluation, and the demo. Both contribute to the report.

Keep datasets, checkpoints, and credentials out of GitHub. The Assignment 1
data card notes that some collected text is copyrighted and restricted to
coursework; check source terms before uploading or training on it.
