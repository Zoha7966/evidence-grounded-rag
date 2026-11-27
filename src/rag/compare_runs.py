"""Paired comparison of two runs on the same questions.
    python src/rag/compare_runs.py bm25_c120_o20 dense_c120_o20 --k 5
"""
import argparse
import json
from math import comb
from pathlib import Path


def load(name: str, results_dir: str = "results") -> dict:
    data = json.loads(Path(results_dir, f"{name}.json").read_text(encoding="utf-8"))
    return {r["id"]: r for r in data["per_question"]}


def sign_test_p(a_only: int, b_only: int) -> float:
    """Two-sided exact sign test on the questions where exactly one run succeeded."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args(argv)

    a, b = load(args.run_a, args.results_dir), load(args.run_b, args.results_dir)
    ids = sorted(set(a) & set(b))
    key = f"hit@{args.k}"
    a_only = [i for i in ids if a[i][key] and not b[i][key]]
    b_only = [i for i in ids if b[i][key] and not a[i][key]]
    both = [i for i in ids if a[i][key] and b[i][key]]
    neither = [i for i in ids if not a[i][key] and not b[i][key]]
    print(f"{key} on {len(ids)} shared questions")
    print(f"  both succeed      : {len(both)}")
    print(f"  only {args.run_a}: {len(a_only)} {a_only}")
    print(f"  only {args.run_b}: {len(b_only)} {b_only}")
    print(f"  both fail         : {len(neither)} {neither}")
    print(f"  exact sign test p = {sign_test_p(len(a_only), len(b_only)):.3f} "
          "(small samples: treat as a rough guide, not proof)")


if __name__ == "__main__":
    main()
