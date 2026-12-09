"""Repeat the four conditions on the archived sample and vary retrieval depth.

Run from any directory. Each question is checkpointed only after all eight
model calls finish. The original prompts, scoring and decision parser live
in run_experiment.py.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import requests
import run_experiment as original


ROOT = Path(__file__).resolve().parent
DEPTHS = (3, 5, 10)
SEED = 42
MODEL = "qwen2.5:3b"
CONTEXT = 4096


def read_lines(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def fingerprint(path):
    # Text checkouts can have LF or CRLF. Hash their canonical LF content.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, path)


def get_json(session, url):
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def make_manifest(session, host):
    tags = get_json(session, host + "/api/tags")["models"]
    model = next((row for row in tags if row["name"] == MODEL), None)
    if model is None:
        raise RuntimeError(f"Install the study model first: ollama pull {MODEL}")
    inputs = ("data/NQ-open.dev.jsonl", "results/corpus.jsonl", "results/records.jsonl",
              "run_experiment.py", "run_final.py")
    return {
        "model": MODEL, "digest": model["digest"], "model_details": model["details"],
        "ollama_version": get_json(session, host + "/api/version")["version"],
        "platform": platform.system() + " " + platform.release(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("requests", "rank-bm25", "numpy")},
        "n": 100, "sampling_seed": SEED, "depths": list(DEPTHS),
        "options": {"temperature": 0, "seed": 0, "num_ctx": CONTEXT},
        "answer_token_limit": 32, "checker_token_limit": 96,
        "sha256_lf": {name: fingerprint(ROOT / name) for name in inputs},
    }


class QuestionCalls:
    """Reuse only the two depth-independent calls within the same question."""

    def __init__(self, session, host, question):
        self.session = session
        self.url = host + "/api/chat"
        self.baselines = {original.P_A.format(q=question), original.P_B.format(q=question)}
        self.cache = {}
        self.events = []

    def __call__(self, prompt, limit):
        if prompt in self.cache:
            return self.cache[prompt]
        options = {"temperature": 0, "seed": 0, "num_ctx": CONTEXT, "num_predict": limit}
        response = self.session.post(self.url, json={
            "model": MODEL, "stream": False, "options": options,
            "messages": [{"role": "user", "content": prompt}],
        }, timeout=600)
        response.raise_for_status()
        data = response.json()
        if not data.get("done") or data["prompt_eval_count"] + limit >= CONTEXT:
            raise RuntimeError("Incomplete response or context window too small")
        self.events.append({
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "done_reason": data.get("done_reason"),
            "tok_in": data["prompt_eval_count"], "tok_out": data["eval_count"],
            "total_duration_ns": data.get("total_duration"),
        })
        result = (data["message"]["content"].strip(), data["prompt_eval_count"], data["eval_count"])
        if prompt in self.baselines:
            self.cache[prompt] = result
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--out", type=Path, default=ROOT / "final_results")
    args = parser.parse_args()
    host = args.host.rstrip("/")
    out = args.out.resolve()
    questions_dir = out / "questions"
    questions_dir.mkdir(parents=True, exist_ok=True)

    archived = read_lines(ROOT / "results/records.jsonl")
    questions, _ = original.load_questions(str(ROOT / "data/NQ-open.dev.jsonl"), 100, SEED)
    for q, old in zip(questions, archived, strict=True):
        if any(q[key] != old[key] for key in ("qid", "question", "answers")):
            raise ValueError("Archived sample does not match the seeded NQ sample")
    retriever = original.Retriever(read_lines(ROOT / "results/corpus.jsonl"))

    with requests.Session() as session:
        manifest = make_manifest(session, host)
        manifest_path = out / "manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Run settings changed. Select a new --out directory.")
        else:
            if any(questions_dir.iterdir()):
                raise ValueError("Existing checkpoints have no manifest. Select a new --out directory.")
            write_json(manifest_path, manifest)
        for index, (q, old) in enumerate(zip(questions, archived), 1):
            dest = questions_dir / (q["qid"] + ".json")
            if dest.exists():
                saved = json.loads(dest.read_text(encoding="utf-8"))
                if saved["qid"] != q["qid"] or set(saved["depths"]) != {"3", "5", "10"}:
                    raise ValueError(f"Invalid checkpoint: {dest}")
                continue
            llm = QuestionCalls(session, host, q["question"])
            result = {**q, "depths": {}}
            for k in DEPTHS:
                row = original.run_one(q, llm, retriever, k)
                if k == DEPTHS[0]:
                    result.update(A=row["A"], B=row["B"])
                if k == 5 and (row["passage_ids"] != old["passage_ids"]
                               or row["gold_in_topk"] != old["gold_in_topk"]):
                    raise ValueError(f"Archive retrieval mismatch for {q['qid']}")
                keys = ("C", "D", "passage_ids", "gold_in_topk", "retrieval_ms")
                result["depths"][str(k)] = {key: row[key] for key in keys}
            if len(llm.events) != 8:
                raise ValueError("Expected eight unique live calls per question")
            result["calls_in_order"] = llm.events  # A, B, C3, D3, C5, D5, C10, D10
            write_json(dest, result)
            if index == 1 or index % 10 == 0:
                print(f"{index}/{len(questions)} questions complete", flush=True)


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10+ is required.")
    main()
