"""Generate C once more with a different question's five passages.

The same permutation uses every original five-passage block exactly once.
The seed is fixed independently of the text, gold labels, and model answers.
"""
import argparse
import json
import random
from pathlib import Path

import requests
import run_experiment as base
from run_final import ROOT, QuestionCalls, fingerprint, make_manifest, read_lines, write_json


CONTROL_SEED = 2026


def donor_order(n):
    if n < 2:
        raise ValueError("At least two questions are required")
    rng = random.Random(CONTROL_SEED)
    order = list(range(n))
    while True:
        rng.shuffle(order)
        if all(i != donor for i, donor in enumerate(order)):
            return order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--run", type=Path, default=ROOT / "final_results")
    args = parser.parse_args()
    out = args.run.resolve()
    host = args.host.rstrip("/")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    archived = read_lines(ROOT / "results/records.jsonl")
    passages = {p["pid"]: p for p in read_lines(ROOT / "results/corpus.jsonl")}
    folder = out / "shuffled_questions"
    folder.mkdir(exist_ok=True)
    settings = {"seed": CONTROL_SEED, "source": "archived top five passage IDs",
                "generation": manifest, "script_sha256_lf": fingerprint(Path(__file__))}
    settings_path = out / "shuffled_manifest.json"
    with requests.Session() as session:
        if make_manifest(session, host) != manifest:
            raise ValueError("The generation environment must match the fresh main run")
        if settings_path.exists():
            if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
                raise ValueError("Shuffled run settings changed")
        elif any(folder.iterdir()):
            raise ValueError("Existing shuffled checkpoints have no manifest")
        else:
            write_json(settings_path, settings)
        for i, j in enumerate(donor_order(len(archived))):
            q, donor = archived[i], archived[j]
            dest = folder / (q["qid"] + ".json")
            if dest.exists():
                saved = json.loads(dest.read_text(encoding="utf-8"))
                if (saved["qid"], saved["donor_qid"]) != (q["qid"], donor["qid"]):
                    raise ValueError("Shuffled checkpoint mismatch")
                continue
            ids = donor["passage_ids"]
            evidence = [passages[pid] for pid in ids]
            llm = QuestionCalls(session, host, q["question"])
            raw, n_in, n_out = llm(base.P_C.format(q=q["question"], ctx=base.ctx_block(evidence)), 32)
            answer = base.clean_answer(raw)
            record = {
                "qid": q["qid"], "donor_qid": donor["qid"], "passage_ids": ids,
                "gold_in_topk": base.gold_in_passages(q["answers"], evidence),
                "C": {"raw": raw, "answer": answer, "label": base.label(answer, q["answers"]),
                      "calls": 1, "tok_in": n_in, "tok_out": n_out},
                "event": llm.events[0],
            }
            write_json(dest, record)
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(archived)} shuffled prompts complete", flush=True)


if __name__ == "__main__":
    main()
