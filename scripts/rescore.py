"""
scripts/rescore.py

Re-score a saved eval report with the CURRENT scoring code, without
re-running the model.

    python3 scripts/rescore.py eval/reports/compare-decide-v1.json \
                               eval/reports/compare-decide-v2.json

WHY THIS IS POSSIBLE, AND WHY IT MATTERS
----------------------------------------
An eval run has two separable halves:

  1. GENERATION -- expensive, non-reproducible, needs a model.
  2. SCORING    -- cheap, deterministic, pure functions over text.

The saved reports contain the generated text and the retrieved chunk
ids, which is everything half 2 needs. So when the SCORER is wrong, the
fix does not require re-running half 1.

That distinction turned out to matter a great deal here. The decide@v2
A/B failed its gate on `faithfulness_min: 0.50`, apparently because one
answer contained a fabricated duration. It hadn't: the model quoted
"20 minutes" straight out of the employee's own ticket, and the scorer
was only comparing against retrieved POLICY chunks. A correct answer was
scored as a hallucination, and that single false positive was enough to
reject a prompt version that was working.

Without this script, confirming that costs another 73 minutes of GPU
time. With it, the answer takes about a second -- which is the
difference between actually checking and just believing the number.

THE LESSON WORTH KEEPING: a false positive in an evaluation metric is
not noise. It pushes you toward the wrong decision while wearing the
authority of a measurement. Keep enough raw material in the report to
re-derive every score, because sooner or later the scorer will be the
thing that is wrong.
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from config.settings import EVAL_DIR, RAW_DOCS
from eval.faithfulness import ngram_overlap, score_faithfulness
from eval.metrics import aggregate, check_thresholds
from eval.run_offline_eval import load_golden
from ingestion.chunking import load_all_chunks

THRESHOLDS_PATH = os.path.join(EVAL_DIR, "thresholds.yaml")


def rescore(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        report = json.load(f)

    chunk_text = {c["chunk_id"]: c["text"] for c in load_all_chunks(RAW_DOCS)}
    tickets = {r["id"]: r["issue"] for r in load_golden()}

    changed = []

    for row in report["per_ticket"]:
        generated = row.get("generated_text") or ""
        ticket = tickets.get(row["id"], "")

        # Rebuild the context the model saw, from the ids in the report.
        context = [
            chunk_text[cid] for cid in (row.get("retrieved_chunk_ids") or [])
            if cid in chunk_text
        ]

        before = (row.get("faithfulness") or {}).get("score")
        result = score_faithfulness(generated, context, ticket_text=ticket)
        row["faithfulness"] = result.as_dict()
        row["ngram_overlap"] = ngram_overlap(generated, context, ticket_text=ticket)

        if before is not None and abs(before - result.score) > 1e-9:
            changed.append((row["id"], before, result.score,
                            [c["text"] for c in result.unsupported]))

    report["summary"].update({
        k: v for k, v in aggregate(report["per_ticket"]).items()
        if k.startswith("faithfulness") or k.startswith("n_tickets")
        or k == "ngram_overlap_mean"
    })

    with open(THRESHOLDS_PATH, encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)[report.get("mode", "full")]

    report["thresholds"] = thresholds
    report["failures"] = check_thresholds(report["summary"], thresholds)
    report["passed"] = not report["failures"]
    report["rescored"] = True

    return report, changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--write", action="store_true",
                        help="overwrite each report with its re-scored version")
    args = parser.parse_args()

    results = {}
    for path in args.reports:
        if not os.path.exists(path):
            print(f"missing: {path}")
            return 2

        report, changed = rescore(path)
        label = os.path.basename(path)
        results[label] = report

        print("=" * 78)
        print(f"RE-SCORED  {label}")
        print(f"prompts: {report['summary'].get('prompt_versions')}")
        print("=" * 78)

        if changed:
            print(f"\n{len(changed)} ticket score(s) CHANGED under the fixed scorer:")
            for tid, before, after, unsupported in changed:
                arrow = "up" if after > before else "DOWN"
                print(f"  {tid:<9} {before:.2f} -> {after:.2f}  ({arrow})"
                      + (f"   still unsupported: {unsupported}" if unsupported else ""))
        else:
            print("\nNo ticket scores changed.")

        s = report["summary"]
        print(f"\n  faithfulness_mean                  {s.get('faithfulness_mean')}")
        print(f"  faithfulness_min                   {s.get('faithfulness_min')}")
        print(f"  n_tickets_with_unsupported_claims  {s.get('n_tickets_with_unsupported_claims')}")
        print(f"  n_tickets_no_checkable_claims      {s.get('n_tickets_no_checkable_claims')}")
        print(f"  ngram_overlap_mean                 {s.get('ngram_overlap_mean')}")

        print()
        if report["failures"]:
            print(f"RESULT: FAIL -- {len(report['failures'])} violation(s)")
            for fail in report["failures"]:
                print(f"  x {fail['metric']}: {fail['reason']}")
        else:
            print("RESULT: PASS -- all thresholds met")
        print()

        if args.write:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=str)
            print(f"  written back to {path}\n")

    # Side-by-side when exactly two reports were given.
    if len(results) == 2:
        (la, ra), (lb, rb) = results.items()
        print("=" * 78)
        print(f"RE-SCORED COMPARISON: {la}  vs  {lb}")
        print("=" * 78)
        print(f"{'metric':<36}{'A':>12}{'B':>12}{'delta':>12}")
        for key in ("faithfulness_mean", "faithfulness_min",
                    "n_tickets_with_unsupported_claims",
                    "n_tickets_no_checkable_claims", "ngram_overlap_mean"):
            va, vb = ra["summary"].get(key), rb["summary"].get(key)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                print(f"{key:<36}{va:>12.4f}{vb:>12.4f}{vb - va:>+12.4f}")
        print("=" * 78)

    return 0


if __name__ == "__main__":
    sys.exit(main())
