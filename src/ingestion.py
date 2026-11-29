import pymupdf
from pathlib import Path

def extract_pdf(file_path):
    pages = []

    with pymupdf.open(file_path) as document:
        for index, page in enumerate(document):
            
            text = page.get_text(
                "text", sort = True
            ).strip()

            if not text:
                continue

            pages.append({
                "source": Path(file_path).name,
                "page": index + 1,
                "text": text
            })

    return pages