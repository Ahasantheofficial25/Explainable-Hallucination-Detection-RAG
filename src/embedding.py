import torch
from sentence_transformers import SentenceTransformer
from . import config

_model = None

def get_device():
    if config.RAG_DEVICE == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"

def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL, device=get_device())
    return _model

def encode_texts(texts, batch_size=16):
    if not texts:
        raise ValueError("Cannot embed an empty text list.")
    vectors = get_embedding_model().encode(
        texts, batch_size=batch_size, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True
    )
    return vectors.astype("float32")
