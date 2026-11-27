"""Resolve embedding encoders without loading weights until needed."""

from functools import lru_cache
from os import PathLike

from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_embedding_model(model_name, device):
    return SentenceTransformer(model_name, device=device)


def get_embedding_model(embedding_model=DEFAULT_EMBEDDING_MODEL, *, device=None):
    """Return an encoder for semantic topic matching.

    Parameters
    ----------
    embedding_model : str, PathLike or SentenceTransformer
        Hugging Face model name, local model path, or an existing encoder.
    device : str, optional
        Device for loading a named model. An existing encoder keeps its device.

    Returns
    -------
    SentenceTransformer
        Encoder, reusing the most recently loaded model when applicable.
    """
    if isinstance(embedding_model, (str, PathLike)):
        return _load_embedding_model(str(embedding_model), device)
    return embedding_model
