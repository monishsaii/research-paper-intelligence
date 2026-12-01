import re
import json
import numpy as np

from pathlib import Path
from rank_bm25 import  BM25Okapi
import snowballstemmer

STEMMER = snowballstemmer.stemmer("english")

# Function words that match almost every chunk and only add noise
# to BM25 scores (e.g. "in", "the", "this" in "What journal ... in?").
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be
because been before being below between both but by can could did do
does doing down during each few for from further had has have having
he her here hers him his how i if in into is it its itself just me
more most my no nor not now of off on once only or other our ours out
over own same she should so some such than that the their theirs them
then there these they this those through to too under until up very
was we were what when where which while who whom why will with would
you your yours
""".split())


def tokenize(text):
    """Lowercase, split, drop stopwords and stem.

    Hyphenated words are indexed both whole and by part, so
    "knowledge" matches "knowledge-based" and vice versa.
    """
    tokens = []

    for word in re.findall(
        r"[a-z0-9]+(?:-[a-z0-9]+)*",
        text.lower()
    ):
        parts = [word]

        if "-" in word:
            parts += word.split("-")

        tokens += [
            part for part in parts
            if part not in STOPWORDS
        ]

    return STEMMER.stemWords(tokens)


class LexicalSearch:
    
    def __init__(self, file_path):

        self.chunks = json.loads(
            Path(file_path).read_text(
                encoding="utf-8"
            )
        )

        if not self.chunks:
            raise ValueError("No chunks available.")

        self.corpus = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(self.corpus)

    def search(self, query, top_k = 10, source = None):

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        indices = np.argsort(scores)[::-1]

        results = []

        for i in indices:

            chunk = self.chunks[i]

            if source and chunk["source"] != source:
                continue

            if not set(query_tokens).intersection(
                self.corpus[i]
            ):
                continue

            results.append({
                "chunk_id": chunk["chunk_id"],
                "score": float(scores[i]),
                "payload": chunk
            })

            if len(results) >= top_k:
                break

        return results