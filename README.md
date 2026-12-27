# Bilingual Urdu–English Compact Language Model

Semester project: adapt **Qwen2.5-0.5B** into a bilingual Urdu–English
instruction-following assistant in two stages: continual pre-training (CPT) on a
mixed Urdu/English corpus, then supervised fine-tuning (SFT) with a chat
template. The final model is compared with the base and Instruct models, and a Gradio demo serves it.

**Final model:** `outputs/sft-cpt-0.75` (CPT with 75% Urdu, then SFT), loaded on the converted
base `urdu-llm-cpt/outputs/qwen2.5-0.5b-urdu-bpe`.

## Repository layout

```text
notebooks/cpt_colab.ipynb       CPT procedure step by step: setup, smoke test, training, results
src/urdu_llm/
  data/tokenizer.py             export the Assignment 1 BPE tokenizer to Hugging Face format
  data/encode_text.py           encode English replay text to a uint16 token stream
  cpt/initialize_model.py       swap Qwen's vocabulary for the Urdu BPE vocabulary
  cpt/train.py                  LoRA CPT on mixed Urdu/English token windows
  sft/data.py                   build the bilingual SFT split from the Aya dataset
  sft/models.py                 shared model loading, chat template and generation
  sft/train.py                  SFT for the comparison arms (direct / converted / cpt)
  evaluation/respond.py         generate answers for the 54-prompt evaluation bank
  evaluation/judge.py           LLM-as-a-judge scoring with a local model
  evaluation/judge_openrouter.py  same rubric with a hosted judge (used for the reported scores)
  evaluation/perplexity.py      Urdu next-token loss / perplexity before and after CPT
  checks/environment.py         record the GPU environment and verify model files before training
  checks/reload.py              reload a saved SFT adapter and generate one reply per language
  demo.py                       Gradio chat interface
data/evaluation/prompts.jsonl   54 bilingual prompts (QA, summarization, translation)
data/smoke/                     32 + 8 hand-written examples for a quick SFT check
tests/                          unit tests for tokenizer export, model init and CPT labels
bpe-urdu-tokenizer/             submodule: Assignment 1 tokenizer and Urdu corpus
```

## Setup

Python 3.11+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --extra training --extra demo --extra dev --no-install-package torch
```

Then install the PyTorch build for your GPU into `.venv` with the
[official selector](https://pytorch.org/get-started/locally/). All runs used Python 3.12.3,
torch 2.14.1 (cu126), transformers 4.57.6 and peft 0.22.0 on an NVIDIA TITAN Xp (12 GB).
Transformers is held below 5 because 5.x removed `warmup_ratio`.

### Data and model files

Corpora and weights are not in Git. They are kept on Google Drive. Place them in the
repository root, because the scripts' default paths expect this layout:

```text
urdu-llm-cpt/
  input/
    tokenizer.json              Assignment 1 BPE tokenizer (50,000 tokens)
    train.bin, val.bin          tokenized Urdu train/validation streams (uint16)
    english_replay.txt          WikiText-103 raw train split, one document per line
  outputs/
    qwen2.5-0.5b-urdu-bpe/      converted base model and tokenizer (needed by every adapter
                                except sft-direct-base)
outputs/
  cpt-0.75/, cpt-0.80/          CPT adapters, metrics and trainer state
  sft-direct-base/              SFT on original Qwen
  sft-direct-converted/         SFT on the converted base without CPT
  sft-cpt-0.75/, sft-cpt-0.80/  SFT on each CPT adapter
  evaluations/                  raw answers, per-prompt scores, summaries, perplexity
  logs/                         environment record, wall times, stage logs
data/sft/                       Aya split used by every SFT run, with its manifest
```

The hosted judge reads `OPENROUTER_API_KEY` from the environment or a git-ignored `.env`.

## Pipeline and results

### 1. Data

- **Urdu corpus** (Assignment 1): news, blogs, Wikimedia text and CC-100, cleaned and
  deduplicated. Split by document, stratified by source (seed 2026): 420,656 train /
  4,450 validation / 4,415 test documents; **165.9M train tokens**, 1.7M validation tokens.
- **English replay:** WikiText-103 raw train split (CC BY-SA 3.0 / GFDL), 96,712 articles,
  199.9M tokens with our tokenizer. Each training window is Urdu with probability 0.75 or 0.80.
- **SFT data:** human-written English and Urdu pairs from the
  [Aya dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset), revision `f9ea045`.
  2,000 English + 502 Urdu training pairs and 200 English + 41 Urdu validation pairs, split by
  template group with no shared questions. 2,010 training and 194 validation pairs fit the
  512-token limit under both tokenizers.

### 2. Tokenizer and vocabulary transfer

We use our own 50,000-token Urdu byte-level BPE
([bpe-urdu-tokenizer](https://github.com/Momena-akhtar/bpe-urdu-tokenizer)) instead of Qwen's.
`cpt/initialize_model.py` keeps Qwen's transformer layers and builds new embedding and output rows:
- each token starts from the mean of the Qwen sub-word embeddings that spell it;
- incomplete UTF-8 tokens use Qwen's byte embeddings;
- the end-of-document token (ID 256) takes Qwen's EOS embedding.

### 3. Continual pre-training

Two runs from the same converted base, identical except for the Urdu share:

| Setting | Value |
|---|---|
| Method | LoRA r=8, α=16, dropout 0.05 on all attention + MLP projections; embeddings and LM head fully trained (94.0M trainable / 496.7M total) |
| Context / batch | 1,024 tokens, batch 2 × grad-accum 8 = 16 windows per step |
| Steps / LR | 1,000 steps (16.4M tokens), peak LR 2e-4, 3% warmup, linear decay |
| Mix | 75% or 80% Urdu, seed 2026, bf16 |
| Time | 4.1 h per run |

Urdu next-token perplexity on 523,776 held-out tokens:

| Model | Loss | Perplexity |
|---|---|---|
| Converted base, before CPT | 10.320 | 30,320 |
| After CPT, 75% Urdu | 3.715 | 41.1 |
| After CPT, 80% Urdu | 3.694 | 40.2 |

```bash
uv run python -m urdu_llm.data.tokenizer --source urdu-llm-cpt/input/tokenizer.json \
  --output-dir urdu-llm-cpt/outputs/urdu-bpe-tokenizer
uv run python -m urdu_llm.cpt.initialize_model --source-tokenizer urdu-llm-cpt/input/tokenizer.json \
  --output-dir urdu-llm-cpt/outputs/qwen2.5-0.5b-urdu-bpe
uv run python -m urdu_llm.data.encode_text --source urdu-llm-cpt/input/english_replay.txt \
  --tokenizer urdu-llm-cpt/outputs/qwen2.5-0.5b-urdu-bpe --output data/tokenized/english_replay.bin
for ratio in 0.75 0.80; do
  uv run python -m urdu_llm.cpt.train --model urdu-llm-cpt/outputs/qwen2.5-0.5b-urdu-bpe \
    --urdu-train urdu-llm-cpt/input/train.bin --urdu-validation urdu-llm-cpt/input/val.bin \
    --english-train data/tokenized/english_replay.bin --urdu-fraction "$ratio" \
    --output-dir "outputs/cpt-$ratio" --bf16 || exit 1
done
```

### 4. Supervised fine-tuning

Plain `User: … / Assistant: …` template with EOS after each turn (our vocabulary has no ChatML
tokens). Four arms with identical settings: 300 steps, effective batch 8, LR 1e-4, 512-token limit,
LoRA r=8, loss on assistant tokens + EOS only, seed 2026; about 10 minutes each.

| Arm | Starting point | Output |
|---|---|---|
| Direct SFT, original | Qwen2.5-0.5B with its own tokenizer | `outputs/sft-direct-base` |
| Direct SFT, converted | converted base, no CPT | `outputs/sft-direct-converted` |
| CPT 75% + SFT | `outputs/cpt-0.75` | `outputs/sft-cpt-0.75` |
| CPT 80% + SFT | `outputs/cpt-0.80` | `outputs/sft-cpt-0.80` |

```bash
uv run python -m urdu_llm.checks.environment
uv run python -m urdu_llm.sft.data --out data/sft
uv run python -m urdu_llm.sft.train direct    --out outputs/sft-direct-base
uv run python -m urdu_llm.sft.train converted --out outputs/sft-direct-converted
uv run python -m urdu_llm.sft.train cpt --cpt outputs/cpt-0.75 --out outputs/sft-cpt-0.75
uv run python -m urdu_llm.sft.train cpt --cpt outputs/cpt-0.80 --out outputs/sft-cpt-0.80
```

For a two-step pipeline check: `python -m urdu_llm.sft.train cpt --smoke --data data/smoke
--cpt <adapter> --out outputs/smoke-cpt`, then `python -m urdu_llm.checks.reload outputs/smoke-cpt`.

### 5. Evaluation

Every system answers the 54 prompts greedily (at most 160 new tokens). Answers are scored 1 to 5 by
**Qwen2.5-72B-Instruct** through OpenRouter (served by DeepInfra, temperature 0, seed 2026), using
the rubric in `judge.py`; the planned local 7B judge did not fit in GPU memory. The judge never sees
which system wrote an answer.

| System | Urdu | English | Overall | Ur QA | Ur Sum | Ur Tr | En QA | En Sum | En Tr |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 1.33 | 2.26 | 1.80 | 1.00 | 1.89 | 1.11 | 3.22 | 2.56 | 1.00 |
| Qwen2.5-0.5B-Instruct | 1.56 | **3.11** | 2.33 | 1.22 | 2.11 | 1.33 | **4.11** | 4.00 | 1.22 |
| Direct SFT, original | 2.11 | 2.67 | 2.39 | 1.44 | **3.89** | 1.00 | 3.33 | 3.67 | 1.00 |
| Direct SFT, converted | 1.04 | 2.44 | 1.74 | 1.00 | 1.00 | 1.11 | 2.11 | 4.11 | 1.11 |
| **CPT 75% + SFT** | **2.30** | 2.56 | **2.43** | **2.33** | 2.78 | **1.78** | 2.22 | 4.11 | **1.33** |
| CPT 80% + SFT | 2.00 | 2.56 | 2.28 | 1.78 | 2.89 | 1.33 | 2.00 | **4.33** | **1.33** |

```bash
uv run python -m urdu_llm.evaluation.respond base      --out outputs/evaluations/base.jsonl
uv run python -m urdu_llm.evaluation.respond instruct  --out outputs/evaluations/instruct.jsonl
uv run python -m urdu_llm.evaluation.respond direct    --adapter outputs/sft-direct-base      --out outputs/evaluations/direct-base.jsonl
uv run python -m urdu_llm.evaluation.respond converted --adapter outputs/sft-direct-converted --out outputs/evaluations/direct-converted.jsonl
uv run python -m urdu_llm.evaluation.respond cpt       --adapter outputs/sft-cpt-0.75         --out outputs/evaluations/cpt-0.75-sft.jsonl
uv run python -m urdu_llm.evaluation.respond cpt       --adapter outputs/sft-cpt-0.80         --out outputs/evaluations/cpt-0.80-sft.jsonl
# for each response file:
uv run python -m urdu_llm.evaluation.judge_openrouter outputs/evaluations/cpt-0.75-sft.jsonl
# perplexity before/after CPT, for each ratio:
uv run python -m urdu_llm.evaluation.perplexity urdu-llm-cpt/input/val.bin \
  --adapter outputs/cpt-0.75 --out outputs/evaluations/perplexity-0.75.json
```

### 6. Research questions

1. **Does more Urdu in CPT improve Urdu at the cost of English?** Going from 75% to 80% Urdu lowered
   perplexity slightly (41.1 to 40.2) but the Urdu judge score fell (2.30 to 2.00) and English
   was unchanged (2.56). The 80% model also fell into repetition loops more often. The 75% mix was kept.
2. **Does CPT + SFT beat direct SFT?** With the converted vocabulary, clearly: 2.30 against 1.04 in
   Urdu. Against direct SFT of the original Qwen it is slightly ahead overall (2.43 vs 2.39) and in
   Urdu (2.30 vs 2.11), and behind in English (2.56 vs 2.67). Most of that arm's Urdu answers copy the prompt.

Translation fails for every system (task means 1.0 to 1.8), because Aya has almost no translation pairs.

### 7. Demo

```bash
uv run python -m urdu_llm.demo --adapter outputs/sft-cpt-0.75               # final model
uv run python -m urdu_llm.demo --adapter outputs/sft-direct-base --direct   # original-Qwen arm
```

## Remaining work

- [ ] Push the final adapter, converted base and tokenizer to the Hugging Face Hub.
- [ ] Add the Drive, Hub and demo-recording links to this README.

## Tests

```bash
uv run pytest
```
