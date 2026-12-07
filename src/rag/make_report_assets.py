"""Build results/summary_table.md and two figures from the files in results/.

Read-only on all inputs. Every number is read or counted from a file in results/;
nothing is typed in by hand. Run from the repository root:

    python src/rag/make_report_assets.py
    python src/rag/make_report_assets.py --results-dir results

Outputs: results/summary_table.md, results/figures/hit5.png, results/figures/manual_grading.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RETRIEVERS = ("bm25", "dense", "hybrid")


def load_hit5(path: Path) -> tuple[int, int]:
    """Return (k, n): number of questions with the gold chunk in the top 5, and n."""
    summary = json.loads(path.read_text(encoding="utf-8"))["summary"]["ALL"]
    n = int(summary["n"])
    return round(summary["hit@5"] * n), n


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_bm25_grades(results: Path) -> tuple[dict, dict]:
    """Return ({id: grade}, {id: answerable_bool}) from the BM25 manual grading CSVs.

    The 'rest' CSV has no 'answerable' column; all of its rows are answerable.
    """
    grades, answerable = {}, {}
    for p in sorted(results.glob("gen_bm25_manual_grading*.csv")):
        for r in read_rows(p):
            grades[r["id"]] = (r.get("manual_correct") or "").strip().lower()
            answerable[r["id"]] = (r.get("answerable") or "true").strip().lower() == "true"
    return grades, answerable


def load_hybrid_grades(results: Path, bm25_grades: dict) -> dict:
    """Hybrid grade = fresh grade for the answers that differed from BM25, else the BM25 grade."""
    grades = dict(bm25_grades)
    for r in read_rows(results / "hybrid_grading_diff.csv"):
        grades[r["id"]] = (r.get("hybrid_manual_correct") or "").strip().lower()
    return grades


def count_grades(grades: dict, answerable: dict, want_answerable: bool) -> dict:
    out: dict[str, int] = {}
    for i, g in grades.items():
        if answerable[i] == want_answerable:
            out[g] = out.get(g, 0) + 1
    return out


def build(results: Path) -> dict:
    data: dict = {"hit5": {}, "hit5_prefix": {}}
    for m in RETRIEVERS:
        data["hit5"][m] = load_hit5(results / f"{m}_c120_o20_noprefix.json")
        data["hit5_prefix"][m] = load_hit5(results / f"{m}_c120_o20.json")

    proxy = {Path(e["file"]).name: e for e in json.loads((results / "proxy_v4_summary.json").read_text(encoding="utf-8"))}
    data["proxy"] = {
        "bm25": proxy["gen_bm25_rescored_v3.json"],
        "hybrid": proxy["gen_hybrid_rescored_v3.json"],
    }

    bm25, answerable = load_bm25_grades(results)
    hybrid = load_hybrid_grades(results, bm25)
    data["manual_ans"] = {"bm25": count_grades(bm25, answerable, True),
                          "hybrid": count_grades(hybrid, answerable, True)}
    data["manual_unans_old"] = {"bm25": count_grades(bm25, answerable, False),
                                "hybrid": count_grades(hybrid, answerable, False)}
    new = json.loads((results / "new_unans_summary.json").read_text(encoding="utf-8"))
    data["manual_unans_new"] = {m: (new[m]["manual_correct_abstain"], new[m]["n"]) for m in ("bm25", "hybrid")}
    return data


def kn(k: int, n: int) -> str:
    return f"{k}/{n}"


def write_table(data: dict, out_path: Path) -> str:
    rows = []

    def add(metric, value, source):
        rows.append(f"| {metric} | {value} | {source} |")

    for m in RETRIEVERS:
        k, n = data["hit5"][m]
        add(f"Hit@5, {m} (chunk 120, overlap 20, prefix removed)", kn(k, n), f"`{m}_c120_o20_noprefix.json`")
    for m in RETRIEVERS:
        k, n = data["hit5_prefix"][m]
        add(f"Hit@5, {m} (prefix kept; ablation)", kn(k, n), f"`{m}_c120_o20.json`")
    for m in ("bm25", "hybrid"):
        p = data["proxy"][m]
        add(f"Proxy v4 correct, answerable, {m}", kn(p["correct_v4"], p["n_answerable"]), "`proxy_v4_summary.json`")
    for m in ("bm25", "hybrid"):
        a = data["manual_ans"][m]
        n = sum(a.values())
        add(f"Manual: correct / partial / wrong, answerable, {m}",
            f"{kn(a.get('y', 0), n)} / {kn(a.get('partial', 0), n)} / {kn(a.get('n', 0), n)}",
            "`gen_bm25_manual_grading*.csv`" + (", `hybrid_grading_diff.csv`" if m == "hybrid" else ""))
    for m in ("bm25", "hybrid"):
        u = data["manual_unans_old"][m]
        n = sum(u.values())
        add(f"Manual: correct abstention, original unanswerable, {m}", kn(u.get("y", 0), n),
            "`gen_bm25_manual_grading*.csv`" + (", `hybrid_grading_diff.csv`" if m == "hybrid" else ""))
    for m in ("bm25", "hybrid"):
        k, n = data["manual_unans_new"][m]
        add(f"Manual: correct abstention, new unanswerable, {m}", kn(k, n), "`new_unans_summary.json`")
    for m in ("bm25", "hybrid"):
        k_old = data["manual_unans_old"][m].get("y", 0)
        n_old = sum(data["manual_unans_old"][m].values())
        k_new, n_new = data["manual_unans_new"][m]
        add(f"Manual: correct abstention, all unanswerable, {m}", kn(k_old + k_new, n_old + n_new),
            "sum of the two rows above")

    text = ("# Empirical results summary\n\n"
            "Generated by `src/rag/make_report_assets.py`; every value is read or counted from the listed file(s) in `results/`.\n\n"
            "| Metric | Value | Source |\n|---|---|---|\n" + "\n".join(rows) + "\n")
    out_path.write_text(text, encoding="utf-8")
    return text


def draw_figures(data: dict, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: hit@5 per retriever, prefix removed vs prefix kept
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.38
    xs = range(len(RETRIEVERS))
    for offset, key, label in ((-width / 2, "hit5", "question prefix removed (used for generation)"),
                               (width / 2, "hit5_prefix", "question prefix kept")):
        ks = [data[key][m][0] for m in RETRIEVERS]
        ns = [data[key][m][1] for m in RETRIEVERS]
        bars = ax.bar([x + offset for x in xs], ks, width, label=label)
        for bar, k, n in zip(bars, ks, ns):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{k}/{n}", ha="center", fontsize=9)
    n_all = data["hit5"]["bm25"][1]
    ax.set_xticks(list(xs))
    ax.set_xticklabels(RETRIEVERS)
    ax.set_ylim(0, n_all + 3)
    ax.set_ylabel(f"questions with gold chunk in top 5 (of {n_all})")
    ax.set_title(f"Retrieval hit@5, {n_all} answerable questions, chunk 120 / overlap 20")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "hit5.png", dpi=200)
    plt.close(fig)

    # Figure 2: manual grading, answerable and unanswerable
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    models = ("bm25", "hybrid")
    na = sum(data["manual_ans"]["bm25"].values())
    bottoms = [0, 0]
    for grade, label in (("y", "correct"), ("partial", "partial"), ("n", "wrong")):
        vals = [data["manual_ans"][m].get(grade, 0) for m in models]
        ax1.bar(models, vals, bottom=bottoms, label=label)
        for i, v in enumerate(vals):
            if v:
                ax1.text(i, bottoms[i] + v / 2, f"{v}/{na}", ha="center", va="center", fontsize=9)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax1.set_ylabel("questions")
    ax1.set_title(f"Answerable questions (n={na}), manual grading")
    ax1.legend(fontsize=8)

    groups = (("original 8", "manual_unans_old"), ("new 12", "manual_unans_new"))
    width = 0.38
    max_n = 0
    for j, m in enumerate(models):
        ks, ns = [], []
        for _, key in groups:
            if key == "manual_unans_old":
                ks.append(data[key][m].get("y", 0))
                ns.append(sum(data[key][m].values()))
            else:
                ks.append(data[key][m][0])
                ns.append(data[key][m][1])
        max_n = max(max_n, *ns)
        bars = ax2.bar([i + (j - 0.5) * width for i in range(len(groups))], ks, width, label=m)
        for bar, k, n in zip(bars, ks, ns):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"{k}/{n}", ha="center", fontsize=9)
    ax2.set_ylim(0, max_n + 1)
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("correct abstentions")
    ax2.set_title("Unanswerable questions: correct abstention")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "manual_grading.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    results = Path(args.results_dir)
    data = build(results)
    text = write_table(data, results / "summary_table.md")
    print(text)
    draw_figures(data, results / "figures")
    print(f"Wrote {results / 'summary_table.md'} and figures in {results / 'figures'}")


if __name__ == "__main__":
    main()
