"""Prepare parallel, group-disjoint language splits from an Aya revision."""
import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

SOURCE = "CohereLabs/aya_dataset"


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def prepare(rows, dest, count, revision):
    groups = {}
    seen = set()
    for row in rows:
        lang = row["language_code"]
        if lang not in {"eng", "urd"}:
            continue
        question, answer = (row["inputs"] or "").strip(), (row["targets"] or "").strip()
        key = normalized(question)
        if not key or not answer or key in seen:
            continue
        seen.add(key)
        group = str(row.get("template_id") or key)
        groups.setdefault(group, []).append(dict(language=lang, messages=[
            dict(role="user", content=question), dict(role="assistant", content=answer)]))
    splits = {"train": [], "validation": []}
    counts = Counter()
    for group in sorted(groups, key=lambda k: hashlib.sha256(("2026"+k).encode()).digest()):
        split = "validation" if int.from_bytes(hashlib.sha256(group.encode()).digest()[:4]) % 10 == 0 else "train"
        for row in groups[group]:
            k = split, row["language"]
            if counts[k] < (count if split == "train" else max(1, count//10)):
                splits[split].append(row)
                counts[k] += 1
    if any(not counts[s, lang] for s in splits for lang in ("urd", "eng")):
        raise ValueError(f"Insufficient bilingual coverage: {counts}")
    dest.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, examples in splits.items():
        random.Random(2026).shuffle(examples)
        path = dest / (split + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in examples), encoding="utf8")
        stats[split] = dict(languages=dict(Counter(r["language"] for r in examples)),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (dest/"manifest.json").write_text(json.dumps(dict(source=SOURCE,
        revision=revision, splits=stats), indent=2), encoding="utf8")


if __name__ == "__main__":
    from datasets import load_dataset
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", default="main")
    parser.add_argument("--per-language", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path("data/sft"))
    args = parser.parse_args()
    sha = HfApi().dataset_info(SOURCE, revision=args.revision).sha
    prepare(load_dataset(SOURCE, split="train", revision=sha),
            args.out, args.per_language, sha)
