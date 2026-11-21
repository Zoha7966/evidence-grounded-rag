import re
import unicodedata
from pathlib import Path
from pypdf import PdfReader

OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)


def clean(text: str, dehyphenate: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text)  # ligatures: ﬁ -> fi
    text = re.sub(r"[ \t]+", " ", text)
    if dehyphenate:
        # heuristic: "simu- lation" -> "simulation" (can be wrong, e.g. "pre- and")
        text = re.sub(r"(\w)- ([a-z])", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


for pdf in sorted(Path("data/papers").glob("*.pdf")):
    pages = [clean(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    out = OUT / (pdf.stem + ".txt")
    out.write_text("\n\n".join(f"<<PAGE {i}>>\n{t}" for i, t in enumerate(pages, 1)),
                   encoding="utf-8")
    print(out.name, sum(len(t) for t in pages), "chars")