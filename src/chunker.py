from . import config
from .text_cleaner import clean_text

# Keep chunks short enough for the embedding model's input window.
# The original 850-word chunks were likely being truncated by the embedding model.
DEFAULT_MAX_WORDS = 140
DEFAULT_OVERLAP_WORDS = 25


def chunk_pages(pages, chunk_size=None, overlap=None):
    configured_size = config.CHUNK_SIZE if chunk_size is None else chunk_size
    configured_overlap = config.CHUNK_OVERLAP if overlap is None else overlap

    size = min(int(configured_size), DEFAULT_MAX_WORDS)
    overlap = min(int(configured_overlap), DEFAULT_OVERLAP_WORDS, size - 1)

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    chunks = []
    for page in pages:
        words = clean_text(page.get("text", "")).split()
        start = 0

        while start < len(words):
            end = min(start + size, len(words))
            text = " ".join(words[start:end]).strip()

            if len(text) >= 40:
                chunks.append({
                    "text": text,
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_id": len(chunks),
                })

            if end >= len(words):
                break
            start = end - overlap

    return chunks
