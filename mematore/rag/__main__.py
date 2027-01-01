"""Search from the terminal, without the agent: python -m mematore.rag "the dog that says wow" """
import argparse

from ..catalog import load_templates
from .index import DEFAULT_MODEL, MODELS, Index

ap = argparse.ArgumentParser(prog="python -m mematore.rag")
ap.add_argument("query")
ap.add_argument("--english", default="", help="the same request in English, if it is in another language")
ap.add_argument("--language", default="", help="two-letter code of the user's language")
ap.add_argument("--model", default=DEFAULT_MODEL, choices=MODELS)
ap.add_argument("-n", type=int, default=5)
a = ap.parse_args()
for t, score in Index(load_templates(), a.model).search(a.query, a.english, a.n, a.language):
    print(f"{score:.3f}  {t.slug:40} {t.usage}")
