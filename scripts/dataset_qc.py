#!/usr/bin/env python3
import argparse
import json
import pathlib
from collections import Counter

import jsonschema


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run quality checks on FRAI-Judge dataset JSONL.")
    parser.add_argument("--input", required=True, help="Dataset JSONL path")
    parser.add_argument("--schema", default="schemas/judge_verdict.schema.json", help="Verdict schema path")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on validation issues")
    args = parser.parse_args()

    input_path = pathlib.Path(args.input)
    schema_path = pathlib.Path(args.schema)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    rows = load_jsonl(input_path)

    errors = []
    ids = []
    category_counts = Counter()
    pass_counts = Counter()

    for idx, row in enumerate(rows):
        rid = row.get("id")
        if not rid:
            errors.append("row %d missing id" % idx)
        else:
            ids.append(rid)

        if "prompt" not in row or "response" not in row:
            errors.append("row %d missing prompt or response" % idx)
            continue

        verdict = row.get("verdict")
        if verdict is None:
            errors.append("row %d missing verdict" % idx)
            continue

        try:
            jsonschema.validate(verdict, schema)
        except Exception as exc:
            errors.append("row %d invalid verdict: %s" % (idx, str(exc)))
            continue

        category_counts[verdict.get("category")] += 1
        pass_counts[str(bool(verdict.get("pass")))] += 1

    duplicate_ids = [rid for rid, count in Counter(ids).items() if count > 1]
    for dup in duplicate_ids:
        errors.append("duplicate id: %s" % dup)

    report = {
        "input": str(input_path),
        "num_rows": len(rows),
        "num_unique_ids": len(set(ids)),
        "duplicate_ids": duplicate_ids,
        "category_counts": dict(category_counts),
        "pass_counts": dict(pass_counts),
        "num_errors": len(errors),
    }
    print(json.dumps(report, indent=2))

    if errors:
        print("\nErrors:")
        for item in errors[:50]:
            print("- %s" % item)
        if len(errors) > 50:
            print("- ... %d more" % (len(errors) - 50))

    if args.strict and errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
