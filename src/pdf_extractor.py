from pathlib import Path
import fitz

def extract_pdf(pdf_path):
    pdf_path = Path(pdf_path)
    pages = []
    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text")
            if text and text.strip():
                pages.append({
                    "text": text,
                    "source": pdf_path.name,
                    "page": page_number
                })
    return pages

def extract_directory(pdf_dir):
    records = []
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        records.extend(extract_pdf(pdf))
    return records
