"""Run several retrieval configurations and print ONE summary table with every row
(report all of them, not only the best).

    python src/rag/sweep.py --sizes 60 120 180 --overlaps 20 --strip-prefix
    python src/rag/sweep.py --sizes 120 --overlaps 0 40 --strip-prefix --out results/sweep_overlap.csv
"""
import argparse
import contextlib
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.eval_retrieval import main as run_eval  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[120])
    ap.add_argument("--overlaps", nargs="+", type=int, default=[20])
    ap.add_argument("--strip-prefix", action="store_true")
    ap.add_argument("--out", default="results/sweep_summary.csv")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--questions", default="data/eval/questions.jsonl")
    args = ap.parse_args(argv)

    rows = []
    for method in args.methods:
        for size in args.sizes:
            for overlap in args.overlaps:
                if overlap >= size:
                    continue
                name = f"{method}_c{size}_o{overlap}" + ("_noprefix" if args.strip_prefix else "")
                eval_args = ["--method", method, "--chunk-size", str(size), "--overlap", str(overlap),
                             "--name", name, "--out-dir", args.results_dir,
                             "--processed-dir", args.processed_dir, "--questions", args.questions]
                if args.strip_prefix:
                    eval_args.append("--strip-prefix")
                with contextlib.redirect_stdout(io.StringIO()):
                    run_eval(eval_args)
                data = json.loads(Path(args.results_dir, f"{name}.json").read_text(encoding="utf-8"))
                s = data["summary"]["ALL"]
                rows.append({"run": name, "method": method, "chunk_size": size, "overlap": overlap,
                             "total_chunks": sum(data["chunks_per_paper"].values()), "n": s["n"],
                             "hit@1": round(s["hit@1"], 3), "hit@5": round(s["hit@5"], 3),
                             "hit@10": round(s["hit@10"], 3), "MRR": round(s["MRR"], 3)})
                print(f"done: {name}", flush=True)

    cols = ["run", "chunk_size", "overlap", "total_chunks", "n", "hit@1", "hit@5", "hit@10", "MRR"]
    print("\n" + " | ".join(f"{c:>9}" if c != "run" else f"{c:<30}" for c in cols))
    for r in rows:
        print(" | ".join(f"{r[c]!s:>9}" if c != "run" else f"{r[c]:<30}" for c in cols))
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "method", "chunk_size", "overlap", "total_chunks",
                                               "n", "hit@1", "hit@5", "hit@10", "MRR"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()