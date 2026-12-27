"""Score responses with a hosted judge through OpenRouter, using the same rubric as judge.py.

The API key is read from the OPENROUTER_API_KEY environment variable.
A hosted model cannot be pinned to a commit, so every score row records the model ID, the provider that served
it and the decoding settings. Rows already scored are kept, so an interrupted run resumes where it stopped.
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from statistics import mean

from urdu_llm.evaluation.judge import RUBRIC

URL = "https://openrouter.ai/api/v1/chat/completions"


def load_env(path=Path(".env")):
    if path.is_file():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def ask(model, provider, messages, seed, attempts=6):
    body = dict(model=model, messages=messages, temperature=0, top_p=1, max_tokens=8, seed=seed)
    if provider:
        body["provider"] = dict(order=[provider], allow_fallbacks=False)
    request = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read())
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code in (400, 401, 402, 403):
                raise SystemExit(f"OpenRouter refused the request ({error.code}): {error.read()[:300]!r}")
            time.sleep(min(60, 2 ** attempt * 3))
    raise SystemExit("OpenRouter did not answer after several attempts")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("responses", type=Path)
    p.add_argument("--judge", default="qwen/qwen-2.5-72b-instruct")
    p.add_argument("--provider", default="DeepInfra", help="Serve every call from one provider")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    load_env()
    expected = [json.loads(s) for s in Path("data/evaluation/prompts.jsonl").read_text(encoding="utf8").splitlines()]
    rows = [json.loads(s) for s in args.responses.read_text(encoding="utf8").splitlines()]
    if len(rows) != len(expected) or [{k: r[k] for k in q} for r, q in zip(rows, expected)] != expected:
        raise ValueError("Responses must cover the entire canonical prompt set in order.")
    score_path = args.responses.with_suffix(".scores.jsonl")
    done = {}
    if score_path.exists():
        for line in score_path.read_text(encoding="utf8").splitlines():
            done[json.loads(line)["id"]] = json.loads(line)
    with score_path.open("a", encoding="utf8") as out:
        for row in rows:
            if row["id"] in done:
                continue
            messages = [dict(role="system", content=RUBRIC), dict(role="user",
                        content=json.dumps({k: row[k] for k in ("prompt", "answer")}, ensure_ascii=False))]
            for _ in range(3):
                reply = ask(args.judge, args.provider, messages, args.seed)
                raw = (reply["choices"][0]["message"].get("content") or "").strip()
                if re.fullmatch("[1-5]", raw):
                    break
            else:
                raise ValueError(f"Invalid judge score for {row['id']}: {raw!r}")
            scored = dict(**row, score=int(raw), judge=args.judge, provider=reply.get("provider"),
                          judge_model_served=reply.get("model"), temperature=0, max_tokens=8, seed=args.seed)
            print(json.dumps(scored, ensure_ascii=False), file=out, flush=True)
            done[row["id"]] = scored
    scores = defaultdict(list)
    for scored in done.values():
        for key in ("overall", scored["language"], scored["task"], scored["language"] + "/" + scored["task"]):
            scores[key].append(scored["score"])
    args.responses.with_suffix(".summary.json").write_text(json.dumps(
        {k: dict(n=len(v), mean=round(mean(v), 3)) for k, v in scores.items()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
