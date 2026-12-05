"""
scripts/mutation_check.py

Mutation testing for the eval gate.

    python3 scripts/mutation_check.py

WHAT THIS IS FOR
----------------
A test suite that has never failed has not been tested. Passing tests only
tell you the tests pass -- they say nothing about whether the tests would
NOTICE if the code broke.

This script answers that directly. It copies the repo to a temp directory,
deliberately re-introduces each bug that was fixed, and checks that the
offline eval gate turns red. A mutant that "survives" (gate stays green) is
a blind spot in the gate, not a success.

Every mutation below is a REAL defect that existed in this codebase, not a
hypothetical. Two of them originally survived, and fixing that taught more
than the original bugs did:

  * `context_complete` measured doc_type SHAPE as a proxy for grounding
    CONTENT, and stayed green while the severity definitions vanished.
    -> fixed by adding `global_policy_rate`, which measures the actual
       requirement instead of a proxy for it.

  * The doc-type backfill silently repaired a genuinely broken retriever,
    holding final recall at 1.00.
    -> fixed by splitting `ranked_recall` (what the retriever found on its
       own merit) from `retrieval_recall` (what the model finally saw).

NOTHING IN YOUR WORKING TREE IS MODIFIED. All mutations happen inside a
temporary copy that is deleted on exit.

Runs in a few seconds and needs no model.
"""

import os
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (label, file, find, replace)
MUTATIONS = [
    (
        "Collapse `scope` back into category='Other'\n"
        "   (the original bug: hides the severity definitions from every ticket)",
        "ingestion/chunking.py",
        "return None, SCOPE_GLOBAL",
        'return "Other", SCOPE_CATEGORY  # MUTANT',
    ),
    (
        "Delete the Network/Critical row from the routing table",
        "data/raw/routing_rules.md",
        "| Critical | Network Infrastructure Team | #network-incidents "
        "(page on-call) | Trigger incident response protocol |\n",
        "",
    ),
    (
        "Break the BM25 compound-token rule\n"
        "   (so a 'WiFi' query no longer matches the corpus's 'Wi-Fi')",
        "ingestion/bm25.py",
        "    for compound in _COMPOUND_RE.findall(lowered):",
        "    for compound in []:  # MUTANT",
    ),
    (
        "Disable doc-type quotas entirely",
        "agents/retrieval.py",
        "    min_per_doc_type = min_per_doc_type or {}",
        "    min_per_doc_type = {}  # MUTANT",
    ),
    (
        "Stop over-fetching, restoring the FAISS post-filter bug\n"
        "   (fetch_k below corpus size makes chunks unreachable)",
        "config/settings.py",
        "RETRIEVAL_FETCH_K = 50",
        "RETRIEVAL_FETCH_K = 3  # MUTANT",
    ),
]


def run_gate(cwd: str):
    """Run the offline eval. Returns (exit_code, combined_output)."""
    proc = subprocess.run(
        [sys.executable, "-m", "eval.run_offline_eval"],
        cwd=cwd, capture_output=True, text=True,
    )
    return proc.returncode, proc.stdout + proc.stderr


def failure_lines(output: str):
    return [
        line.strip() for line in output.splitlines()
        if line.strip().startswith("x ") or "RESULT:" in line
    ]


def main() -> int:
    print("=" * 76)
    print("MUTATION CHECK  --  does the eval gate actually catch these bugs?")
    print("=" * 76)

    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "repo")
        shutil.copytree(
            REPO_ROOT, work,
            ignore=shutil.ignore_patterns(
                "venv", ".git", "__pycache__", "*.pyc", ".civenv", ".fullvenv"),
        )

        code, output = run_gate(work)
        print(f"\nBASELINE (nothing mutated): "
              f"{'PASS' if code == 0 else 'FAIL'} (exit {code})")
        if code != 0:
            print("\nThe baseline must pass before mutation testing means anything.")
            print("Fix the failures below first:\n")
            print("\n".join(failure_lines(output)))
            return 2

        originals = {}
        survivors = []

        for label, rel_path, find, replace in MUTATIONS:
            path = os.path.join(work, rel_path)
            if rel_path not in originals:
                with open(path, encoding="utf-8") as f:
                    originals[rel_path] = f.read()

            source = originals[rel_path]
            if find not in source:
                print(f"\n-- SKIP: {label}\n   anchor text not found in "
                      f"{rel_path} (the code has moved on)")
                continue

            with open(path, "w", encoding="utf-8") as f:
                f.write(source.replace(find, replace, 1))

            code, output = run_gate(work)
            caught = code != 0

            print(f"\n-- {label}")
            print(f"   {rel_path}")
            if caught:
                print("   CAUGHT -- gate went red")
                for line in failure_lines(output):
                    print(f"     {line}")
            else:
                print("   *** SURVIVED -- gate stayed green. This is a blind spot. ***")
                survivors.append(label)

            # Restore before the next mutation so they never compound.
            with open(path, "w", encoding="utf-8") as f:
                f.write(originals[rel_path])

    print("\n" + "=" * 76)
    if survivors:
        print(f"{len(survivors)} mutant(s) SURVIVED. The gate has blind spots:")
        for s in survivors:
            print(f"  - {s.splitlines()[0]}")
        print("\nA surviving mutant means a metric is measuring a proxy rather")
        print("than the requirement, or a safety net is masking the failure.")
        return 1

    print("All mutants caught. The gate detects every bug it was built to prevent.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
