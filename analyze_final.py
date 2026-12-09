"""Rebuild the final tables from the saved model replies, without Ollama."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import run_experiment as base
from run_final import DEPTHS, ROOT, fingerprint, read_lines, write_json
from run_control import CONTROL_SEED, donor_order


LABELS = ("correct", "incorrect", "abstain")


def require(value, message):
    if not value:
        raise ValueError(message)


def csv_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def strict_label(answer, golds):
    if base.is_abstain(answer):
        return "abstain"
    candidate = base.norm(answer)
    return "correct" if candidate and candidate in {base.norm(g) for g in golds} else "incorrect"


def verify_output(row, c, golds):
    output = row[c]
    require(output["label"] == base.label(output["answer"], golds), f"Label mismatch in {c}")
    if c != "D":
        require(output["answer"] == base.clean_answer(output["raw"]), f"Raw answer mismatch in {c}")
        return
    decision, change, reason = base.parse_checker(output["raw"])
    require(output["parsed"] == (decision is not None), "Checker parse flag mismatch")
    decision = decision or "KEEP"
    answer = row["C"]["answer"] if decision == "KEEP" else (
        change if decision == "CORRECT" and change else "I don't know")
    require((decision, answer, reason) == (output["decision"], output["answer"], output["reason"]),
            "Checker reconstruction failed")


def summarize_condition(name, answers, golds, times):
    totals = Counter(a["label"] for a in answers)
    n = len(answers)
    answered = n - totals["abstain"]
    return {
        "setting": name, "n": n, **{label: totals[label] for label in LABELS},
        "coverage_pct": round(100 * answered / n, 2),
        "selective_acc_pct": round(100 * totals["correct"] / answered, 2) if answered else None,
        "strict_em_correct": sum(strict_label(a["answer"], g) == "correct" for a, g in zip(answers, golds)),
        "calls_per_q": mean(a["calls"] for a in answers),
        "tokens_per_q": round(mean(a["tok_in"] + a["tok_out"] for a in answers), 2),
        "retrieval_ms_per_q": round(mean(times), 3) if times else None,
    }


def paired_delta(name, left, right, label):
    rows = [{"x": {"label": a}, "y": {"label": b}} for a, b in zip(left, right, strict=True)]
    point, low, high = base.bootstrap_diff(rows, "x", "y", label, B=2000, seed=0)
    return {
        "contrast": name, "outcome": label, "n": len(rows),
        "gained": sum(a != label and b == label for a, b in zip(left, right)),
        "lost": sum(a == label and b != label for a, b in zip(left, right)),
        "delta_pp": round(point, 2), "lo95_pp": round(low, 2), "hi95_pp": round(high, 2),
    }


def read_shuffled_control(run, manifest, old, passages):
    path = run / "shuffled_manifest.json"
    folder = run / "shuffled_questions"
    if not path.exists() and not folder.exists():
        return []
    settings = json.loads(path.read_text(encoding="utf-8"))
    require(settings["generation"] == manifest and settings["seed"] == CONTROL_SEED
            and settings["script_sha256_lf"] == fingerprint(ROOT / "run_control.py"),
            "Shuffled control provenance mismatch")
    require(len(list(folder.glob("*.json"))) == len(old), "Shuffled sample size mismatch")
    shuffled = []
    for i, j in enumerate(donor_order(len(old))):
        q = old[i]
        ctrl = json.loads((folder / (q["qid"] + ".json")).read_text(encoding="utf-8"))
        require(ctrl["qid"] == q["qid"] and ctrl["donor_qid"] == old[j]["qid"] and i != j,
                "Incorrect control assignment")
        require(ctrl["passage_ids"] == old[j]["passage_ids"], "Incorrect shuffled passages")
        evidence = [passages[pid] for pid in ctrl["passage_ids"]]
        require(ctrl["gold_in_topk"] == base.gold_in_passages(q["answers"], evidence), "Shuffled hit mismatch")
        verify_output(ctrl, "C", q["answers"])
        require(all(ctrl["event"][t] == ctrl["C"][t] and ctrl["C"][t] > 0 for t in ("tok_in", "tok_out")),
                "Shuffled token cost mismatch")
        shuffled.append(ctrl)
    return shuffled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "final_results")
    args = parser.parse_args()
    run = args.run.resolve()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256_lf"].items():
        require(fingerprint(ROOT / name) == digest, f"Fingerprint mismatch in {name}")
    old = read_lines(ROOT / "results/records.jsonl")
    new = [json.loads((run / "questions" / (r["qid"] + ".json")).read_text(encoding="utf-8"))
           for r in old]
    n = len(old)
    require(n == manifest["n"] == len({r["qid"] for r in new}) == 100, "Sample size mismatch")
    require(len(list((run / "questions").glob("*.json"))) == n, "Unexpected question files")
    corpus = read_lines(ROOT / "results/corpus.jsonl")
    passages = {p["pid"]: p for p in corpus}
    require(len(passages) == len(corpus), "Duplicate passage ID")
    sampled, sample_stats = base.load_questions(str(ROOT / "data/NQ-open.dev.jsonl"), n, 42)
    for q, archived, fresh in zip(sampled, old, new, strict=True):
        for key in ("qid", "question", "answers"):
            require(q[key] == archived[key] == fresh[key], f"Sample mismatch in {key}")
        for c in "ABCD":
            verify_output(archived, c, q["answers"])
        for c in "AB":
            verify_output(fresh, c, q["answers"])
        calls = fresh["calls_in_order"]
        require(len(calls) == 8 and all(e["tok_in"] > 0 and e["tok_out"] > 0 for e in calls),
                "Missing model call or token counts")
        for idx, c in enumerate("AB"):
            require(all(fresh[c][t] == calls[idx][t] for t in ("tok_in", "tok_out")), "Baseline cost mismatch")
        all_pids = fresh["depths"]["10"]["passage_ids"]
        for i, k in enumerate(DEPTHS):
            block = fresh["depths"][str(k)]
            ids = block["passage_ids"]
            require(len(ids) == k and ids == all_pids[:k], "Depths are not nested")
            require(len(set(ids)) == k, "Duplicate passage in a ranking")
            require(block["gold_in_topk"] == base.gold_in_passages(q["answers"], [passages[pid] for pid in ids]),
                    "Hit flag mismatch")
            for c in "CD":
                verify_output(block, c, q["answers"])
            draft, check = calls[2 + 2*i:4 + 2*i]
            for t in ("tok_in", "tok_out"):
                require(block["C"][t] == draft[t] and block["D"][t] == draft[t] + check[t], "Token cost mismatch")
        require(fresh["depths"]["5"]["passage_ids"] == archived["passage_ids"]
                and fresh["depths"]["5"]["gold_in_topk"] == archived["gold_in_topk"],
                "Archived top-five retrieval mismatch")

    golds = [r["answers"] for r in old]
    systems = {f"archive_{c}": [r[c] for r in old] for c in "ABCD"}
    systems.update({c: [r[c] for r in new] for c in "AB"})
    times = {f"archive_{c}": [r["retrieval_ms"] for r in old] for c in "CD"}
    diagnostics = {}
    strata = []
    for k in DEPTHS:
        blocks = [r["depths"][str(k)] for r in new]
        hits = [r["gold_in_topk"] for r in blocks]
        for c in "CD":
            name = f"{c}{k}"
            systems[name] = [r[c] for r in blocks]
            times[name] = [r["retrieval_ms"] for r in blocks]
            for hit in (True, False):
                count = Counter(r[c]["label"] for r in blocks if r["gold_in_topk"] == hit)
                strata.append({"k": k, "condition": c, "hit": hit, "n": sum(count.values()),
                               **{lab: count[lab] for lab in LABELS}})
        diagnostics[str(k)] = {
            "hits": sum(hits), "n": n, "unparsed": sum(not r["D"]["parsed"] for r in blocks),
            "decisions": dict(Counter(r["D"]["decision"] for r in blocks)),
            "transitions": {first: {second: sum(r["C"]["label"] == first and r["D"]["label"] == second
                                                for r in blocks) for second in LABELS} for first in LABELS},
        }
        # A printed ANSWER accompanying KEEP can differ from the retained draft.
        keep_disagreements = []
        for r, block in zip(new, blocks, strict=True):
            decision, printed, _ = base.parse_checker(block["D"]["raw"])
            if decision == "KEEP" and printed and printed != block["D"]["answer"]:
                keep_disagreements.append({
                    "qid": r["qid"], "retained": block["D"]["label"],
                    "printed": base.label(printed, r["answers"]),
                })
        diagnostics[str(k)]["keep_answer_disagreements"] = keep_disagreements

    shuffled = read_shuffled_control(run, manifest, old, passages)
    if shuffled:
        systems["C5_shuffled"] = [r["C"] for r in shuffled]
    metrics = [summarize_condition(name, values, golds, times.get(name)) for name, values in systems.items()]
    old_summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    for row in metrics[:4]:
        expected = old_summary["conditions"][row["setting"][-1]]
        require(all(row[t] == expected[t] for t in LABELS + ("tokens_per_q",)), "Archived totals changed")

    contrasts = [("A", "B"), ("B", "C5"), ("C5", "D5"), ("C3", "D3"), ("C10", "D10"),
                 ("C3", "C5"), ("C5", "C10"), ("C3", "C10"), ("D3", "D5"), ("D5", "D10"), ("D3", "D10")]
    if shuffled:
        contrasts.append(("C5_shuffled", "C5"))
    paired = []
    transitions = []
    for a, b in contrasts:
        left = [r["label"] for r in systems[a]]
        right = [r["label"] for r in systems[b]]
        paired.extend(paired_delta(f"{a} to {b}", left, right, outcome) for outcome in LABELS)
        tab = Counter(zip(left, right))
        transitions.extend({"contrast": f"{a} to {b}", "from": x, "to": y, "n": tab[x, y]}
                           for x in LABELS for y in LABELS)
    for a, b in ((3, 5), (5, 10), (3, 10)):
        hit_labels = lambda k: ["hit" if r["depths"][str(k)]["gold_in_topk"] else "miss" for r in new]
        paired.append(paired_delta(f"Hit@{a} to Hit@{b}", hit_labels(a), hit_labels(b), "hit"))
    replication = {}
    for c, fresh_name in zip("ABCD", ("A", "B", "C5", "D5")):
        pairs = list(zip(systems[f"archive_{c}"], systems[fresh_name]))
        replication[c] = {
            "identical_clean_answer": sum(a["answer"] == b["answer"] for a, b in pairs),
            "same_label": sum(a["label"] == b["label"] for a, b in pairs),
        }
    events = [e for r in new for e in r["calls_in_order"]] + [r["event"] for r in shuffled]
    with (ROOT / "results/annotation_sample.csv").open(encoding="utf-8", newline="") as f:
        anno = list(csv.DictReader(f))
    summary = {
        "sample": sample_stats, "n_passages": len(corpus), "n_pages": len({p["title"] for p in corpus}),
        "model_calls": len(events), "max_prompt_tokens": max(e["tok_in"] for e in events),
        "depth_study_calls": sum(len(r["calls_in_order"]) for r in new),
        "shuffled_control": ({"n": len(shuffled), "hits": sum(r["gold_in_topk"] for r in shuffled),
                              "seed": CONTROL_SEED} if shuffled else None),
        "completion_reasons": dict(Counter(e["done_reason"] for e in events)),
        "metrics": metrics, "retrieval_and_verification": diagnostics, "by_hit": strata,
        "archive_agreement": replication, "paired": paired,
        "annotation_rows": len(anno),
        "annotation_fields_filled": {key: sum(bool(r[key].strip()) for r in anno)
            for key in anno[0] if key.startswith(("annotator", "evidence"))},
    }
    write_json(run / "summary.json", summary)
    csv_table(run / "metrics.csv", metrics)
    csv_table(run / "paired.csv", paired)
    csv_table(run / "transitions.csv", transitions)
    csv_table(run / "by_hit.csv", strata)
    print(f"Validated {n} questions, {len(events)} new calls and {len(corpus)} frozen passages.")
    for row in metrics:
        print(row["setting"], *(row[key] for key in LABELS + ("strict_em_correct", "tokens_per_q")))


if __name__ == "__main__":
    main()
