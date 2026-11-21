from pathlib import Path
from pypdf import PdfReader

for pdf in sorted(Path("data/papers").glob("*.pdf")):
    reader = PdfReader(str(pdf))
    texts = [(p.extract_text() or "") for p in reader.pages]
    chars = sum(len(t) for t in texts)
    empty = sum(1 for t in texts if len(t.strip()) < 100)
    print(f"\n{pdf.name}: {len(texts)} pages, {chars} chars, "
          f"{empty} nearly-empty pages")
    print("sample:", texts[min(2, len(texts) - 1)][:300].replace("\n", " "))