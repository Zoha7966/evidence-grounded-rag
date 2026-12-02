import json
import csv
from pathlib import Path
from typing import Dict, List

def load_manual_grading(csv_paths: List[Path]) -> Dict[str, Dict]:
    grading = {}
    for path in csv_paths:
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                id_ = row["id"]
                if id_ in grading:
                    raise ValueError(f"Duplicate ID found: {id_}")
                grading[id_] = row
    return grading

def run_summary(json_path: Path, csv_paths: List[Path], out_dir: Path = None):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    grading = load_manual_grading(csv_paths)

    # Verification
    per_question = data["per_question"]
    ids_in_json = {q["id"] for q in per_question}

    for id_ in grading:
        if id_ not in ids_in_json:
            raise ValueError(f"ID {id_} in CSV not found in JSON")
    for id_ in ids_in_json:
        if id_ not in grading:
            raise ValueError(f"ID {id_} in JSON missing from CSV")

    ans_q = [r for r in per_question if r["answerable"]]
    unans_q = [r for r in per_question if not r["answerable"]]

    # 1. Answerable: manual_correct (y/partial/n)
    ans_manual_correct = {"y": 0, "partial": 0, "n": 0}
    for q in ans_q:
        val = grading[q["id"]]["manual_correct"].lower()
        ans_manual_correct[val] = ans_manual_correct.get(val, 0) + 1

    total_ans = len(ans_q)
    print(f"1. Answerable questions (y/partial/n): {ans_manual_correct['y']}/{ans_manual_correct['partial']}/{ans_manual_correct['n']} out of {total_ans}")

    # 2. manual_supported (y/n) among answered answerable
    answered_ans_q = [r for r in ans_q if r["status"] == "answered"]
    supported = {"y": 0, "n": 0}
    for q in answered_ans_q:
        val = grading[q["id"]]["manual_supported"].lower()
        if val in supported: supported[val] += 1
    print(f"2. manual_supported (y/n) among answered: {supported['y']}/{supported['n']} out of {len(answered_ans_q)}")

    # 3. Unanswerable: manual_correct (y/n) and agreement with status == abstained
    unans_correct = {"y": 0, "n": 0}
    agreed = 0
    for q in unans_q:
        val = grading[q["id"]]["manual_correct"].lower()
        unans_correct[val] = unans_correct.get(val, 0) + 1
        if (q["status"] == "abstained") == (val == "y"):
            agreed += 1
    print(f"3. Unanswerable (y/n): {unans_correct['y']}/{unans_correct['n']} out of {len(unans_q)}; Agree with abstained status: {agreed}/{len(unans_q)}")

    # 4. Proxy vs manual (ans only)
    proxy_vs_manual = { (True, "y"): [], (True, "partial"): [], (True, "n"): [],
                        (False, "y"): [], (False, "partial"): [], (False, "n"): [] }
    for q in ans_q:
        proxy = bool(q["is_correct_proxy"])
        manual = grading[q["id"]]["manual_correct"].lower()
        proxy_vs_manual[(proxy, manual)].append(q["id"])

    print("\n4. Proxy vs Manual:")
    for key, ids in proxy_vs_manual.items():
        print(f"  Proxy {key[0]} | Manual {key[1]}: {len(ids)} ids: {ids}")

    # 5. gold_in_top5 vs manual_correct
    gold_vs_manual = { (True, "y"): [], (True, "partial"): [], (True, "n"): [],
                       (False, "y"): [], (False, "partial"): [], (False, "n"): [] }
    for q in ans_q:
        gold = bool(q["gold_in_top5"])
        manual = grading[q["id"]]["manual_correct"].lower()
        gold_vs_manual[(gold, manual)].append(q["id"])

    print("\n5. Gold_in_top5 vs Manual:")
    for key, ids in gold_vs_manual.items():
        print(f"  Gold {key[0]} | Manual {key[1]}: {len(ids)} ids: {ids}")

    # Write summary
    summary = {
        "ans_manual_correct": ans_manual_correct,
        "supported": supported,
        "unans_correct": unans_correct,
        "proxy_vs_manual": {str(k): v for k, v in proxy_vs_manual.items()},
        "gold_vs_manual": {str(k): v for k, v in gold_vs_manual.items()}
    }

    target_dir = out_dir if out_dir else json_path.parent
    (target_dir / "manual_summary_bm25.json").write_text(json.dumps(summary, indent=2))

if __name__ == "__main__":
    json_p = Path("results/gen_bm25.json")
    csv_ps = [Path("results/gen_bm25_manual_grading.csv"), Path("results/gen_bm25_manual_grading_rest.csv")]
    run_summary(json_p, csv_ps)
