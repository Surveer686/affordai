"""Score the engine against the 25 solved examples in dataset/sample_requests.csv.

Run:  python code/evaluation/evaluate.py

Prints per-field accuracy and lists every sample whose status or method differs.
"""
from __future__ import annotations

import csv
import os
import sys
from datetime import date

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)

from data import Request, load_dataset  # noqa: E402
from decision import decide  # noqa: E402
from normalize import normalize_dataset  # noqa: E402
from recurrence import build_forecast  # noqa: E402

FIELDS = [
    "affordability_status",
    "recommended_payment_method",
    "payment_plan",
    "earliest_date_for_full_payment",
    "spending_changes_needed",
]


def _request_from_row(row: dict) -> Request:
    return Request(
        request_id=row["request_id"],
        user_id=row["user_id"],
        request_date=date.fromisoformat(row["request_date"]),
        request_type=row["request_type"],
        requested_amount=float(row["requested_amount"]),
        desired_completion_date=date.fromisoformat(row["desired_completion_date"]),
        allows_partial_payment=row["allows_partial_payment"] == "true",
        request_text=row["request_text"],
    )


def main() -> int:
    dataset_dir = os.path.join(CODE_DIR, "..", "dataset")
    ds = load_dataset(dataset_dir)
    views = normalize_dataset(ds, os.path.join(CODE_DIR, "evidence", "blank_amounts.json"))

    with open(os.path.join(dataset_dir, "sample_requests.csv"), encoding="utf-8") as fh:
        samples = list(csv.DictReader(fh))

    hits = {f: 0 for f in FIELDS}
    amount_exact = amount_within_1pct = 0
    misses = []
    for row in samples:
        r = _request_from_row(row)
        ds.requests_by_id[r.request_id] = r  # samples are not in requests.csv
        fc = build_forecast(ds, views[r.user_id], r.user_id, r.request_date)
        out = decide(ds, fc, r)

        for f in FIELDS:
            hits[f] += out[f] == row[f]
        truth, pred = float(row["amount_safe_to_pay"]), float(out["amount_safe_to_pay"])
        amount_exact += abs(truth - pred) < 0.01
        amount_within_1pct += abs(truth - pred) <= 0.01 * max(truth, 1.0)

        if (out["affordability_status"] != row["affordability_status"]
                or out["recommended_payment_method"] != row["recommended_payment_method"]):
            misses.append((r.request_id, row["affordability_status"], out["affordability_status"],
                           row["recommended_payment_method"], out["recommended_payment_method"]))

    n = len(samples)
    print(f"Accuracy on {n} solved samples")
    print(f"  {'amount_safe_to_pay (exact)':34s} {amount_exact:2d}/{n}  {amount_exact / n:.0%}")
    print(f"  {'amount_safe_to_pay (within 1%)':34s} {amount_within_1pct:2d}/{n}  {amount_within_1pct / n:.0%}")
    for f in FIELDS:
        print(f"  {f:34s} {hits[f]:2d}/{n}  {hits[f] / n:.0%}")

    if misses:
        print("\nStatus / method mismatches (truth -> predicted):")
        for rid, ts, ps, tm, pm in misses:
            print(f"  {rid}: {ts} -> {ps} | {tm} -> {pm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
