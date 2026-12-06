import json
import re
import argparse
from pathlib import Path

def count_matches(text, term):
    """Count case-insensitive whole-term matches of term in text."""
    # Use word boundaries \b to ensure whole-term match
    pattern = rf"\b{re.escape(term)}\b"
    return len(re.findall(pattern, text, re.IGNORECASE))

def context_snippets(text, term, width=80, max_n=3):
    """Find up to max_n snippets around whole-term matches of term in text."""
    pattern = rf"\b{re.escape(term)}\b"
    matches = list(re.finditer(pattern, text, re.IGNORECASE))
    snippets = []

    for m in matches[:max_n]:
        start = max(0, m.start() - width // 2)
        end = min(len(text), m.end() + width // 2)
        snippet = text[start:end].replace("\n", " ")
        snippets.append(f"...{snippet}...")

    return snippets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, help="Path to candidates jsonl")
    args = parser.parse_args()

    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        print(f"Error: {candidates_path} not found")
        return

    # Map paper names to processed file paths
    # Papers: Attention_is_all_you_need, 1512.03385_ResNet, 2010.00619_CAMELS, 2405.06211_RAG_Survey
    processed_dir = Path("data/processed")
    paper_files = {f.stem: f for f in processed_dir.glob("*.txt")}

    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            cand = json.loads(line)
            paper_id = cand["paper"]
            question = cand["question"]
            terms = cand.get("search_terms", [])

            print(f"\nCandidate {cand['id']}: {question}")
            print(f"Paper: {paper_id}")

            paper_file = paper_files.get(paper_id)
            if not paper_file:
                # Try fallback for different naming
                # The question.jsonl uses 'Attention_is_all_you_need'
                # and processed file is 'Attention_is_all_you_need.txt'
                # So stem match should work.
                print(f"  Warning: Processed file for {paper_id} not found.")
                continue

            text = paper_file.read_text(encoding="utf-8")

            for term in terms:
                count = count_matches(text, term)
                snippets = context_snippets(text, term)
                print(f"  Term: '{term}' -> {count} matches")
                for s in snippets:
                    print(f"    {s}")

if __name__ == "__main__":
    main()
