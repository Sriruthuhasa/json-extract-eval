# json-extract-eval

Field-level **precision, recall and F1** for LLM structured extraction (invoices, resumes, tickets, forms → JSON).

"Exact match" on whole JSON objects hides where a model is wrong. This tool scores every field instead, so you can see that the model gets `vendor` right 100% of the time but misses `currency` and invents extra line items.

- Works offline, standard library only, Python 3.9+
- Formatting noise is not counted as an error: case, extra spaces, `"$1,200.00"` vs `1200`, `0.1+0.2` vs `0.3`
- Lists of objects are matched **order-free** (greedy best overlap), so a model that lists line items in a different order is not punished
- Lists of scalars are compared as multisets (`tags[]`)
- `null`, `""`, `[]`, `{}` count as "not extracted"
- Raw model text is accepted: a ```` ```json ```` fence is stripped; text that is not JSON scores as an empty object
- Markdown report for PR comments, JSON for dashboards, `--min-f1` exit code for CI

## Install

```bash
pip install git+https://github.com/Sriruthuhasa/json-extract-eval
```

## Use

Two JSONL files keyed by `id`: model outputs and gold answers.

```bash
json-extract-eval examples/pred.jsonl examples/gold.jsonl --pred-key output
```

```
Records: 3  |  exact match: 33.3%  |  micro F1: 0.830 (P 0.815 / R 0.846)  |  macro F1: 0.817

| field         | TP | FP | FN | precision | recall | F1   |
| items[].qty   | 3  | 2  | 1  | 0.60      | 0.75   | 0.67 |
| invoice_no    | 2  | 1  | 1  | 0.67      | 0.67   | 0.67 |
| currency      | 2  | 0  | 1  | 1.00      | 0.67   | 0.80 |
...
### Worst 2 records
- inv-002 F1 0.71
  - invoice_no: got "NW-098", expected "NW-0098"
```

Options:

| flag | meaning |
|---|---|
| `--id-key id` | field that joins predictions to gold |
| `--pred-key output` / `--gold-key` | read the record from a sub-key (object or raw model text) |
| `--case-sensitive` | do not ignore case |
| `--tol 1e-6` | relative tolerance for numbers |
| `--format md\|json` | output format |
| `--min-f1 0.9` | exit 1 when micro F1 is lower (CI gate) |

## Python

```python
from json_extract_eval import score_record, evaluate

r = score_record({"city": "austin"}, {"city": "Dallas"})
r.counts.fp, r.counts.fn   # (1, 1): a wrong value is one false positive and one false negative
```

## How it scores

| case | counts as |
|---|---|
| field right (after normalizing) | TP |
| field wrong | FP + FN |
| field missing | FN |
| field invented | FP |

Micro F1 adds all fields across all records; macro F1 is the mean of per-record F1.

## Tests

```bash
pip install pytest && python -m pytest -q
```

## License

MIT
