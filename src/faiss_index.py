import json
import faiss
from . import config
from .embedding import encode_texts

def build_faiss_index(chunks):
    if not chunks:
        raise ValueError("No chunks supplied to FAISS.")
    vectors = encode_texts([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(config.INDEX_PATH))
    config.CHUNKS_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return index.ntotal

def load_faiss_index():
    if not config.INDEX_PATH.exists() or not config.CHUNKS_PATH.exists():
        raise FileNotFoundError("FAISS index not found. Build the knowledge base first.")
    index = faiss.read_index(str(config.INDEX_PATH))
    chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
    if index.ntotal != len(chunks):
        raise RuntimeError("FAISS vector count and chunk metadata count differ. Rebuild index.")
    return index, chunks
