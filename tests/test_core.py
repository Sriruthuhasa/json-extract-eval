import json
import os
import subprocess
import sys

from json_extract_eval import Options, evaluate, score_record
from json_extract_eval.cli import main
from json_extract_eval.core import index_records, parse_json_text, values_equal

HERE = os.path.dirname(__file__)
EX = os.path.join(HERE, "..", "examples")


def test_exact_match():
    g = {"name": "Acme", "total": 12.5, "items": [{"sku": "A1", "qty": 2}]}
    r = score_record(g, g)
    assert r.exact and r.counts.tp == 4 and r.counts.f1 == 1.0


def test_formatting_noise_is_not_an_error():
    r = score_record({"name": "  ACME  inc ", "total": "$1,200.00"}, {"name": "acme inc", "total": 1200})
    assert r.exact


def test_wrong_value_is_fp_and_fn():
    r = score_record({"city": "Austin"}, {"city": "Dallas"})
    assert (r.counts.tp, r.counts.fp, r.counts.fn) == (0, 1, 1)
    assert r.mismatches == [("city", "Austin", "Dallas")]


def test_missing_and_extra_fields():
    r = score_record({"a": 1, "extra": "x"}, {"a": 1, "b": 2})
    assert (r.counts.tp, r.counts.fp, r.counts.fn) == (1, 1, 1)


def test_null_counts_as_missing():
    r = score_record({"a": 1, "b": None, "c": ""}, {"a": 1, "b": None})
    assert r.exact


def test_object_list_is_order_free():
    gold = {"items": [{"sku": "A", "qty": 1}, {"sku": "B", "qty": 2}]}
    pred = {"items": [{"sku": "B", "qty": 2}, {"sku": "A", "qty": 1}]}
    assert score_record(pred, gold).exact


def test_object_list_extra_and_missing_items():
    gold = {"items": [{"sku": "A", "qty": 1}, {"sku": "B", "qty": 2}]}
    pred = {"items": [{"sku": "A", "qty": 1}, {"sku": "Z", "qty": 9}, {"sku": "Q", "qty": 3}]}
    r = score_record(pred, gold)
    # A matched (2 tp); Z and Q share nothing with B -> extra items (4 fp); B missing (2 fn)
    assert (r.counts.tp, r.counts.fp, r.counts.fn) == (2, 4, 2)
    assert set(r.per_field) == {"items[].sku", "items[].qty"}


def test_scalar_list_multiset():
    r = score_record({"tags": ["ai", "AI", "rag"]}, {"tags": ["ai", "llm"]})
    # ai once matches; second ai and rag are extra; llm missed
    assert (r.counts.tp, r.counts.fp, r.counts.fn) == (1, 2, 1)


def test_bool_is_not_number():
    assert not values_equal(True, 1, Options())
    assert values_equal(False, False, Options())


def test_number_tolerance():
    assert values_equal(0.1 + 0.2, 0.3, Options())
    assert not values_equal(100, 101, Options(num_tolerance=0.001))
    assert values_equal(100, 101, Options(num_tolerance=0.02))


def test_parse_json_text_fenced_and_invalid():
    assert parse_json_text('Here:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_text("sorry, I cannot") == {}


def test_index_records_with_text_output():
    rows = [{"id": "1", "output": '```json\n{"a": 2}\n```'}]
    assert index_records(rows, "id", "output") == {"1": {"a": 2}}


def test_evaluate_missing_prediction_counts_fn():
    rep = evaluate({}, {"x": {"a": 1, "b": 2}})
    assert rep.missing_predictions == ["x"]
    assert rep.micro.fn == 2 and rep.micro.f1 == 0.0


def test_cli_on_examples(capsys):
    code = main([os.path.join(EX, "pred.jsonl"), os.path.join(EX, "gold.jsonl"), "--pred-key", "output", "--format", "json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["records"] == 3 and out["missing_predictions"] == []
    assert 0 < out["micro"]["f1"] < 1


def test_cli_min_f1_gate():
    root = os.path.join(HERE, "..")
    p = subprocess.run(
        [sys.executable, "-m", "json_extract_eval", "examples/pred.jsonl", "examples/gold.jsonl", "--pred-key", "output", "--min-f1", "0.99"],
        cwd=root, capture_output=True, text=True,
    )
    assert p.returncode == 1 and "Extraction eval" in p.stdout
