from pathlib import Path
from . import config
from .pdf_extractor import extract_directory, extract_pdf
from .chunker import chunk_pages
from .faiss_index import build_faiss_index, load_faiss_index

def build_knowledge_base(pdf_paths=None):
    paths = list(pdf_paths) if pdf_paths else sorted(config.PDF_DIR.glob("*.pdf"))
    if not paths:
        raise ValueError("Upload at least one PDF into data/pdfs.")
    pages = []
    for path in paths:
        pages.extend(extract_pdf(Path(path)))
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("No extractable PDF text. Scanned PDFs require OCR.")
    count = build_faiss_index(chunks)
    return {"pdf_count": len(paths), "page_count": len(pages), "chunk_count": count}

def get_knowledge_base():
    return load_faiss_index()
