# Bilingual instruction tuning

## First run on the lab machine

After installing the dependencies below, run this trial from `LLM-project`. The bundled
hand-authored trial data contains 32 training examples and eight validation examples.
English and Urdu versions of each task stay together in one split.

```sh
python -m urdu_llm.sft.train cpt --smoke --data data/smoke --cpt urdu-llm-cpt/outputs/cpt-qwen-urdu-bpe --out outputs/smoke-cpt
python -m urdu_llm.demo --adapter outputs/smoke-cpt
```

The trial uses the local converted base and inherited CPT adapter. It exercises two updates,
validation, and saving. Open the demo and enter a prompt to check reloading and generation.
Use the full Aya data and standard training settings for the reported experiments.

## Full experiment setup

Run all commands from `LLM-project` in a Python 3.11/3.12 GPU environment. Install a compatible PyTorch build, then install the project and experiment dependencies. The handoff records Transformers 4.57.6 and PEFT 0.22.0. The judge requires enough memory for a separate 7B model.

```sh
python -m pip install -e ".[training,demo]" "transformers==4.57.6" "peft==0.22.0" "gradio>=5,<6" datasets
python -m urdu_llm.sft.data
python -m urdu_llm.sft.train direct --out outputs/direct
python -m urdu_llm.sft.train converted --out outputs/converted
python -m urdu_llm.sft.train cpt --cpt outputs/cpt-0.75 --out outputs/cpt-sft
```

Data preparation downloads the English and Urdu human instruction pairs from the [Aya dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset), removes duplicate normalized questions, splits before sampling and records actual counts, revision and hashes in `data/sft/manifest.json`. Pass its revision to reproduce the split. The cap is 2,000 training pairs and 200 validation pairs per language. The SFT run records the counts that fit its context limit. For comparisons across native and converted tokenizers, use the common length-filtered examples.

Each SFT arm uses the same 300 optimizer steps, accumulation of eight examples, 512-token limit, learning rate 0.0001, LoRA targets and seed. Loss covers assistant tokens and EOS. Direct starts from original Qwen. Converted starts from the Assignment 1 embedding conversion. CPT resumes the handed-off adapter, including its independently trained input and output weights. The latter two arms isolate the effect of CPT with a shared vocabulary. Their adapters load directly on the local converted base.

## Evaluation

```sh
python -m urdu_llm.evaluation.respond base --out outputs/evaluations/base.jsonl
python -m urdu_llm.evaluation.respond instruct --out outputs/evaluations/instruct.jsonl
python -m urdu_llm.evaluation.respond direct --adapter outputs/direct --out outputs/evaluations/direct.jsonl
python -m urdu_llm.evaluation.respond converted --adapter outputs/converted --out outputs/evaluations/converted.jsonl
python -m urdu_llm.evaluation.respond cpt --adapter outputs/cpt-sft --out outputs/evaluations/cpt.jsonl
python -m urdu_llm.evaluation.judge outputs/evaluations/cpt.jsonl --revision JUDGE_COMMIT_SHA
python -m urdu_llm.evaluation.perplexity urdu-llm-cpt/input/val.bin --adapter outputs/cpt-0.75 --out outputs/evaluations/next-token.json
```

Run the judge command for each response file with the same immutable judge revision. Each summary includes mean and sample count by prompt language and task. Each score row retains its prompt and response for inspecting omissions, language mismatches and invented details. Inspect low-scoring responses alongside a higher-scoring baseline on the same prompt. Scores are ordinal and the judge shares a model family with the candidates. The 54 original prompts balance QA, summarization and translation across both prompt languages. Translation requires the opposite output language.

## Ratio experiment

Recover the original Assignment 1 held-out `val.bin` into `urdu-llm-cpt/input`. Use new output directories. The handed-off CPT dataset class pre-shifted labels before Qwen's internal shift. Its archived perplexities describe that objective. The corrected trainer and standalone evaluation use ordinary next-token labels. Rerun **both** ratios from the same converted initialization.

```sh
python -m urdu_llm.data.encode_text --source urdu-llm-cpt/input/english_replay.txt --tokenizer urdu-llm-cpt/outputs/qwen2.5-0.5b-urdu-bpe --output data/tokenized/english_replay.bin
```

The following loop uses Bash. Keep the precision flag identical on both runs.

```bash
for ratio in 0.75 0.80; do
  python -m urdu_llm.cpt.train --model urdu-llm-cpt/outputs/qwen2.5-0.5b-urdu-bpe --urdu-train urdu-llm-cpt/input/train.bin --urdu-validation urdu-llm-cpt/input/val.bin --english-train data/tokenized/english_replay.bin --urdu-fraction "$ratio" --output-dir "outputs/cpt-$ratio" --bf16 || exit 1
  python -m urdu_llm.sft.train cpt --cpt "outputs/cpt-$ratio" --out "outputs/sft-$ratio" || exit 1
  python -m urdu_llm.evaluation.respond cpt --adapter "outputs/sft-$ratio" --out "outputs/evaluations/ratio-$ratio.jsonl" || exit 1
done
```

Judge both response files as above. Compare the QA and summary scores separately by language for English retention and Urdu instruction following. Inspect translation separately since output and prompt languages differ. Report the two CPT validation losses on the shared validation windows. A single training seed limits the strength of a generalization about replay ratios.

## Demo

After evaluation, pass the selected SFT adapter to the local chat interface.

```sh
python -m urdu_llm.demo --adapter outputs/cpt-sft
```

For the native-tokenizer direct model add `--direct`. Keep the converted base beside its tokenizer for the other arms. For a Hub handoff include the adapter, tokenizer, template, base revision or converted base repository, and experiment manifest. Publishing requires a destination repository and account access.
