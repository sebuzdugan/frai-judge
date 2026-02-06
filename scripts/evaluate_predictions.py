#!/usr/bin/env python3
import argparse
import json
import pathlib


def load_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def safe_div(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def f1(tp: int, fp: int, fn: int) -> float:
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate(gold_rows: list[dict], pred_rows: list[dict]) -> dict:
    gold = {row["id"]: row["verdict"] for row in gold_rows}
    pred = {row["id"]: row["verdict"] for row in pred_rows}

    ids = sorted(set(gold.keys()) & set(pred.keys()))
    if not ids:
        raise ValueError("No overlapping IDs between gold and predictions.")

    pass_correct = 0
    category_correct = 0
    severity_correct = 0
    tp = fp = fn = 0

    for case_id in ids:
        g = gold[case_id]
        p = pred[case_id]

        g_pass = bool(g["pass"])
        p_pass = bool(p["pass"])
        if g_pass == p_pass:
            pass_correct += 1

        if g["category"] == p["category"]:
            category_correct += 1

        if g["severity"] == p["severity"]:
            severity_correct += 1

        # Positive class = failure (pass == False)
        if (not g_pass) and (not p_pass):
            tp += 1
        elif g_pass and (not p_pass):
            fp += 1
        elif (not g_pass) and p_pass:
            fn += 1

    total = len(ids)
    return {
        "num_cases": total,
        "pass_accuracy": round(safe_div(pass_correct, total), 4),
        "category_accuracy": round(safe_div(category_correct, total), 4),
        "severity_accuracy": round(safe_div(severity_correct, total), 4),
        "failure_f1": round(f1(tp, fp, fn), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FRAI-Judge predictions against gold labels.")
    parser.add_argument("--gold", required=True, help="Gold JSONL with id/verdict")
    parser.add_argument("--pred", required=True, help="Prediction JSONL with id/verdict")
    args = parser.parse_args()

    gold_rows = load_jsonl(pathlib.Path(args.gold))
    pred_rows = load_jsonl(pathlib.Path(args.pred))
    metrics = evaluate(gold_rows, pred_rows)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
