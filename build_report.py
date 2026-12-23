#!/usr/bin/env python3
"""Embed results.json into template.html to produce standalone index.html."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PLACEHOLDER = "__RESULTS_JSON__"
VALID_METHODS = {"clean", "raw", "filtered"}


def validate_results(data: object) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("results.json must be an object with a 'rows' list")

    rows = data["rows"]
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} is not an object")
        for key in ("seed", "noise", "method", "top1"):
            if key not in row:
                raise ValueError(f"Row {idx} missing required key '{key}'")
        if row["method"] not in VALID_METHODS:
            raise ValueError(
                f"Row {idx} has invalid method {row['method']!r}; expected one of {sorted(VALID_METHODS)}"
            )
        noise = float(row["noise"])
        top1 = float(row["top1"])
        if not (0.0 <= top1 <= 1.0):
            raise ValueError(f"Row {idx} top1={top1} out of [0, 1] fraction range")
        if noise < 0.0:
            raise ValueError(f"Row {idx} noise={noise} must be non-negative")

    return data


def build_report(results_path: Path, template_path: Path, output_path: Path) -> None:
    raw_results = json.loads(results_path.read_text(encoding="utf-8"))
    validated = validate_results(raw_results)

    template = template_path.read_text(encoding="utf-8")
    if PLACEHOLDER not in template:
        raise ValueError(f"Template {template_path} is missing placeholder {PLACEHOLDER}")

    # Escape </script> defensively so embedded JSON can never break out of <script>.
    embedded_json = json.dumps(validated, separators=(",", ":")).replace("</", "<\\/")
    rendered = template.replace(PLACEHOLDER, embedded_json, 1)
    output_path.write_text(rendered, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build standalone index.html from template.html and results.json")
    parser.add_argument("--results", type=Path, default=Path("results.json"), help="Path to results.json")
    parser.add_argument("--template", type=Path, default=Path("template.html"), help="Path to template.html")
    parser.add_argument("--output", type=Path, default=Path("index.html"), help="Path to output index.html")
    args = parser.parse_args()

    build_report(args.results, args.template, args.output)
    print(f"Built {args.output} from {args.template} + {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
