"""Field-level scoring of LLM structured extraction against gold JSON.

Each record is flattened into (path, value) leaves. Lists of objects are
matched to gold items order-free (greedy best overlap), lists of scalars are
compared as multisets. A leaf counts as a true positive when the path exists in
both and the normalized values are equal (numbers within a tolerance).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class Options:
    case_sensitive: bool = False
    num_tolerance: float = 1e-6  # relative tolerance for numbers
    numeric_strings: bool = True  # "1,200" == 1200
    ignore_null: bool = True  # a null / "" / [] / {} leaf is treated as missing


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 1.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


@dataclass
class RecordResult:
    id: str
    counts: Counts
    per_field: Dict[str, Counts]
    mismatches: List[Tuple[str, Any, Any]] = field(default_factory=list)

    @property
    def exact(self) -> bool:
        return self.counts.fp == 0 and self.counts.fn == 0


_NUM_RE = re.compile(r"^[-+]?\$?[\d,]*\.?\d+(e[-+]?\d+)?%?$", re.I)


def normalize(value: Any, opts: Options) -> Any:
    """Normalize a scalar so formatting noise does not count as an error."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = unicodedata.normalize("NFKC", value).strip()
        s = re.sub(r"\s+", " ", s)
        if opts.numeric_strings and _NUM_RE.match(s.replace(" ", "")):
            t = s.replace(" ", "").replace(",", "").replace("$", "").rstrip("%")
            try:
                return float(t)
            except ValueError:
                pass
        return s if opts.case_sensitive else s.casefold()
    return value


def values_equal(a: Any, b: Any, opts: Options) -> bool:
    a, b = normalize(a, opts), normalize(b, opts)
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=opts.num_tolerance, abs_tol=opts.num_tolerance)
    return a == b


def _is_empty(v: Any) -> bool:
    return v is None or v == "" or v == [] or v == {}


def _field_name(path: str) -> str:
    """'items[].price' style name used for per-field totals."""
    return re.sub(r"\[\d+\]", "[]", path)


def flatten(obj: Any, prefix: str = "") -> List[Tuple[str, Any]]:
    """Flatten dicts to dotted paths. Lists stay as leaves (handled by score)."""
    if isinstance(obj, dict):
        out: List[Tuple[str, Any]] = []
        for k in sorted(obj):
            p = f"{prefix}.{k}" if prefix else str(k)
            out.extend(flatten(obj[k], p))
        return out
    return [(prefix, obj)]


def _score_scalar_list(path: str, pred: list, gold: list, opts: Options, res: RecordResult) -> None:
    g = Counter(_hashable(normalize(x, opts)) for x in gold if not (opts.ignore_null and _is_empty(x)))
    p = Counter(_hashable(normalize(x, opts)) for x in pred if not (opts.ignore_null and _is_empty(x)))
    tp = sum((g & p).values())
    c = Counts(tp, sum(p.values()) - tp, sum(g.values()) - tp)
    _record(res, path + "[]", c)
    if c.fp or c.fn:
        res.mismatches.append((path, pred, gold))


def _hashable(v: Any) -> Any:
    return repr(v) if isinstance(v, (list, dict)) else v


def _overlap(a: dict, b: dict, opts: Options) -> int:
    fa = dict(flatten(a))
    return sum(1 for k, v in flatten(b) if k in fa and not isinstance(v, list) and values_equal(fa[k], v, opts))


def _score_object_list(path: str, pred: list, gold: list, opts: Options, res: RecordResult) -> None:
    pairs = sorted(
        ((_overlap(p, g, opts), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    used_p, used_g, matches = set(), set(), []
    for ov, i, j in pairs:
        if ov == 0:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j))
    for i, j in sorted(matches, key=lambda t: t[1]):
        _score(pred[i], gold[j], f"{path}[{j}]", opts, res)
    for i, p in enumerate(pred):
        if i not in used_p:
            _score(p, {}, f"{path}[+{i}]", opts, res)
    for j, g in enumerate(gold):
        if j not in used_g:
            _score({}, g, f"{path}[{j}]", opts, res)


def _record(res: RecordResult, path: str, c: Counts) -> None:
    res.counts.add(c)
    res.per_field[_field_name(re.sub(r"\[\+\d+\]", "[]", path))].add(c)


def _score(pred: Any, gold: Any, path: str, opts: Options, res: RecordResult) -> None:
    if isinstance(gold, dict) or isinstance(pred, dict):
        pd = pred if isinstance(pred, dict) else {}
        gd = gold if isinstance(gold, dict) else {}
        if not isinstance(pred, dict) and not _is_empty(pred):
            _record(res, path or "$", Counts(fp=1))  # wrong shape
            res.mismatches.append((path or "$", pred, gold))
        for k in sorted(set(pd) | set(gd)):
            sub = f"{path}.{k}" if path else str(k)
            _score(pd.get(k), gd.get(k), sub, opts, res)
        return
    if isinstance(gold, list) or isinstance(pred, list):
        pl = pred if isinstance(pred, list) else ([] if _is_empty(pred) else [pred])
        gl = gold if isinstance(gold, list) else ([] if _is_empty(gold) else [gold])
        if any(isinstance(x, dict) for x in pl + gl):
            _score_object_list(path, [x for x in pl if isinstance(x, dict)], [x for x in gl if isinstance(x, dict)], opts, res)
        else:
            _score_scalar_list(path, pl, gl, opts, res)
        return
    p_missing = pred is None or (opts.ignore_null and _is_empty(pred))
    g_missing = gold is None or (opts.ignore_null and _is_empty(gold))
    if p_missing and g_missing:
        return
    if g_missing:
        _record(res, path, Counts(fp=1))
    elif p_missing:
        _record(res, path, Counts(fn=1))
    elif values_equal(pred, gold, opts):
        _record(res, path, Counts(tp=1))
        return
    else:  # present but wrong: one false positive and one false negative
        _record(res, path, Counts(fp=1, fn=1))
    res.mismatches.append((path, pred, gold))


def score_record(pred: Any, gold: Any, opts: Optional[Options] = None, rid: str = "") -> RecordResult:
    opts = opts or Options()
    res = RecordResult(rid, Counts(), defaultdict(Counts))
    _score(pred, gold, "", opts, res)
    res.per_field = dict(res.per_field)
    return res


@dataclass
class Report:
    records: List[RecordResult]
    missing_predictions: List[str]

    @property
    def micro(self) -> Counts:
        c = Counts()
        for r in self.records:
            c.add(r.counts)
        return c

    @property
    def macro_f1(self) -> float:
        return sum(r.counts.f1 for r in self.records) / len(self.records) if self.records else 0.0

    @property
    def exact_match(self) -> float:
        return sum(r.exact for r in self.records) / len(self.records) if self.records else 0.0

    def per_field(self) -> Dict[str, Counts]:
        out: Dict[str, Counts] = defaultdict(Counts)
        for r in self.records:
            for k, c in r.per_field.items():
                out[k].add(c)
        return dict(sorted(out.items()))


def evaluate(preds: Dict[str, Any], golds: Dict[str, Any], opts: Optional[Options] = None) -> Report:
    """Score every gold id. A gold id with no prediction is scored against {}."""
    opts = opts or Options()
    records, missing = [], []
    for rid in golds:
        if rid not in preds:
            missing.append(rid)
        records.append(score_record(preds.get(rid, {}), golds[rid], opts, rid))
    return Report(records, missing)


def parse_json_text(text: str) -> Any:
    """Parse model output that may be wrapped in a ```json fence. {} if invalid."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except ValueError:
        return {}


def index_records(rows: Iterable[dict], id_key: str = "id", body_key: Optional[str] = None) -> Dict[str, Any]:
    """Turn JSONL rows into {id: body}. body_key picks a sub-object (e.g. 'output')."""
    out: Dict[str, Any] = {}
    for n, row in enumerate(rows):
        rid = str(row.get(id_key, n))
        if body_key:
            body = row.get(body_key, {})
        else:
            body = {k: v for k, v in row.items() if k != id_key}
        if isinstance(body, str):  # raw model text: parse it, keep {} if it is not JSON
            body = parse_json_text(body)
        out[rid] = body
    return out
