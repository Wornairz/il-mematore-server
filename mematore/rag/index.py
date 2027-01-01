"""Vector index over the templates, kept in memory: a few thousand rows need no database."""
import hashlib
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"

# name -> (fastembed model, query prefix, passage prefix). All multilingual: the dataset is in English, requests are in
# any language.
MODELS = {
    "gemma": ("google/embeddinggemma-300m", "task: search result | query: ", "title: none | text: "),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
    "mpnet": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "", ""),
    "e5-large": ("intfloat/multilingual-e5-large", "query: ", "passage: "),
    "potion": ("minishlab/potion-multilingual-128M", "", ""),
}
DEFAULT_MODEL = "gemma"


def _words(text):
    """The words of a text without case, accents and punctuation, between spaces."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    return f" {' '.join(re.findall(r'[a-z0-9]+', plain))} "


def _fits(template, language, asked):
    """Whether to propose a template to who writes in `language`, and wrote `asked`."""
    if template.language in ("", language):
        return True
    return any(_words(name) in asked for name in (template.name, *template.aliases))


class Embedder:
    def __init__(self, name):
        from fastembed import TextEmbedding
        model, self.query_prefix, self.passage_prefix = MODELS[name]
        self.model = TextEmbedding(
            model_name=model,
            # fastembed would use the temporary folder, which macOS empties: 1.2 GB to download again.
            cache_dir=os.environ.get("FASTEMBED_CACHE_PATH", str(CACHE_DIR / "models")),
        )

    def _encode(self, texts):
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def passages(self, texts):
        return self._encode([self.passage_prefix + t for t in texts])

    def query(self, text):
        return self._encode([self.query_prefix + text])[0]


class Index:
    """One vector per template, from its text in the dataset."""

    def __init__(self, templates, model=DEFAULT_MODEL, embedder=None):
        self.templates = templates
        self.embedder = embedder or Embedder(model)
        texts = [t.text() for t in templates]
        if embedder:
            self.vectors = embedder.passages(texts)
            return
        # The cache is keyed by the texts, so it is rebuilt by itself when they change.
        key = hashlib.sha1("\n".join([*MODELS[model], *texts]).encode()).hexdigest()[:16]
        cached = CACHE_DIR / f"{model}-{key}.npy"
        if cached.exists():
            self.vectors = np.load(cached)
        else:
            self.vectors = self.embedder.passages(texts)
            CACHE_DIR.mkdir(exist_ok=True)
            np.save(cached, self.vectors)

    def search(self, query, english="", k=10, language=""):
        """The k closest templates, as [(Template, similarity)], best first.

        query is the request as the user wrote it, english the same in English. Each one finds what the other misses:
        the dataset is in English, but a catchphrase is lost when it is translated.

        language is the one the user writes in, as "it" or "pt-BR": memes that only work in another language are left
        out, unless the request names them."""
        vector = self.embedder.query(query)
        if english.strip() not in ("", query.strip()):
            vector = (vector + self.embedder.query(english)) / 2
        scores = self.vectors @ vector
        order = np.argsort(-scores)
        code = re.split("[-_]", language.strip().lower())[0]
        if len(code) == 2:   # anything else is not a language code: better to leave nothing out
            asked = _words(query)
            order = [i for i in order if _fits(self.templates[i], code, asked)]
        return [(self.templates[i], float(scores[i])) for i in order[:k]]
