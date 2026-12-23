"""Command line: json-extract-eval PRED.jsonl GOLD.jsonl [options]."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .core import Options, Report, evaluate, index_records


def _read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as e:
                raise SystemExit(f"{path}:{n}: not valid JSON ({e})")
    return rows


def to_markdown(rep: Report, top: int = 10) -> str:
    m = rep.micro
    lines = [
        "## Extraction eval",
        "",
        f"Records: **{len(rep.records)}**  |  exact match: **{rep.exact_match:.1%}**  |  "
        f"micro F1: **{m.f1:.3f}** (P {m.precision:.3f} / R {m.recall:.3f})  |  macro F1: **{rep.macro_f1:.3f}**",
        "",
        "| field | TP | FP | FN | precision | recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in sorted(rep.per_field().items(), key=lambda kv: kv[1].f1):
        lines.append(f"| `{name}` | {c.tp} | {c.fp} | {c.fn} | {c.precision:.2f} | {c.recall:.2f} | {c.f1:.2f} |")
    worst = sorted((r for r in rep.records if not r.exact), key=lambda r: r.counts.f1)[:top]
    if worst:
        lines += ["", f"### Worst {len(worst)} records", ""]
        for r in worst:
            lines.append(f"- **{r.id}** F1 {r.counts.f1:.2f}")
            for path, p, g in r.mismatches[:5]:
                lines.append(f"  - `{path}`: got `{json.dumps(p)}`, expected `{json.dumps(g)}`")
    if rep.missing_predictions:
        lines += ["", f"Missing predictions: {', '.join(rep.missing_predictions)}"]
    return "\n".join(lines) + "\n"


def to_json(rep: Report) -> str:
    m = rep.micro
    return json.dumps(
        {
            "records": len(rep.records),
            "exact_match": rep.exact_match,
            "micro": {"precision": m.precision, "recall": m.recall, "f1": m.f1, "tp": m.tp, "fp": m.fp, "fn": m.fn},
            "macro_f1": rep.macro_f1,
            "per_field": {k: {"tp": c.tp, "fp": c.fp, "fn": c.fn, "f1": c.f1} for k, c in rep.per_field().items()},
            "missing_predictions": rep.missing_predictions,
        },
        indent=2,
    )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="json-extract-eval", description="Field-level precision/recall/F1 for LLM JSON extraction.")
    ap.add_argument("pred", help="JSONL of model outputs")
    ap.add_argument("gold", help="JSONL of gold answers")
    ap.add_argument("--id-key", default="id")
    ap.add_argument("--pred-key", help="sub-key holding the prediction (object or raw model text)")
    ap.add_argument("--gold-key", help="sub-key holding the gold object")
    ap.add_argument("--case-sensitive", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-6, help="relative tolerance for numbers")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    ap.add_argument("--min-f1", type=float, help="exit 1 if micro F1 is below this (for CI)")
    a = ap.parse_args(argv)

    opts = Options(case_sensitive=a.case_sensitive, num_tolerance=a.tol)
    preds = index_records(_read_jsonl(a.pred), a.id_key, a.pred_key)
    golds = index_records(_read_jsonl(a.gold), a.id_key, a.gold_key)
    rep = evaluate(preds, golds, opts)
    sys.stdout.write(to_markdown(rep) if a.format == "md" else to_json(rep) + "\n")
    if a.min_f1 is not None and rep.micro.f1 < a.min_f1:
        sys.stderr.write(f"micro F1 {rep.micro.f1:.3f} < --min-f1 {a.min_f1}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
