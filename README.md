# Bilingual Urdu–English Compact Language Model

Semester project to adapt `Qwen/Qwen2.5-0.5B` into a bilingual Urdu–English
instruction-following assistant through continual pre-training (CPT) and
supervised fine-tuning (SFT).

## Project layout

```text
configs/                 Experiment configurations
data/
  raw/                   Locally collected source data (not committed)
  processed/             Cleaned and mixed text (not committed)
  tokenized/             Encoded datasets (not committed)
outputs/
  checkpoints/           Model adapters/checkpoints (not committed)
  logs/                  Training logs (not committed)
  evaluations/           Generated evaluation outputs (not committed)
src/urdu_llm/
  data/                  Dataset preparation
  cpt/                   Continual pre-training
  sft/                   Supervised fine-tuning
  evaluation/            Perplexity and bilingual task evaluation
  demo/                  Chat demo
tests/                   Focused tests for project code
```

Large datasets, checkpoints, and generated outputs are intentionally excluded
from Git. Document their sources, licences, preparation steps, and checksums
where appropriate; do not commit credentials or private data.

## Development setup

Python 3.11 or newer is required. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra training --extra dev
```

Install the `demo` extra when setting up the Gradio interface:

```bash
uv sync --extra training --extra dev --extra demo
```

PyTorch installation can be hardware-specific. If the default package does
not match the available CUDA/ROCm environment, install the matching PyTorch
build using the official PyTorch instructions before training.

## Tokenizer and model compatibility

The Assignment 1 repository is kept separately at
`../Assignment01/bpe-urdu-tokenizer`. Its Urdu normalizer and corpus-preparation
work can inform this project's data pipeline. The custom 50,000-token BPE
vocabulary is **not a drop-in replacement** for Qwen2.5's tokenizer: Qwen's
pretrained input and output embedding rows correspond to its own token IDs.
The main CPT/SFT experiments therefore retain the Qwen tokenizer. Treat using
the custom vocabulary inside the model as a separate experiment that must
explicitly handle vocabulary and embedding initialization, and record the
resulting setup.

## Planned workflow

1. Reuse and review Assignment 1 corpus cleaning/normalization; create
   document-level train/validation/test splits and a documented English replay
   mix.
2. Run CPT on the Qwen2.5-0.5B base checkpoint and save configuration, logs,
   validation loss, and adapter/checkpoint details.
3. Run bilingual SFT on the CPT checkpoint and a direct-SFT control from the
   original base checkpoint.
4. Evaluate base, instruction-tuned, direct-SFT, and CPT+SFT models on held-out
   Urdu perplexity and a fixed bilingual prompt set; record settings and
   failure cases.
5. Build the bilingual chat demo and write the report together.

Use fixed dataset splits and seeds for controlled comparisons. For the Urdu
ratio experiment, vary the Urdu/English token mix while keeping the model,
training budget, and evaluation sets fixed.

## Collaboration handoff

- **Person 1 (Momena):** data preparation, tokenizer integration decision,
  English replay mix, CPT runs, and checkpoint handoff.
- **Person 2:** bilingual SFT data and runs, direct-SFT control, evaluation,
  and demo.
- **Together:** agree on data formats and model-loading details before the
  handoff; review results and complete the report.
