"""Document library for step 2 of the cascade: search safety documents and shorten what is found.

Sources (downloaded into .cache/defer/library, which is not committed):
  * OSHA Laboratory Standard, 29 CFR 1910.1450 with Appendix A (US government text, public domain),
    from the eCFR versioner API.
  * Stanford University Chemical Hygiene Plan (9/18/2024 version), text extracted from the public PDF.

The documents are split into ~110-word passages. Passages are ranked by reciprocal rank fusion of
BGE-small embeddings (the retriever of the GPU experiments) and BM25. The sentences of the top three
passages are pooled and the three closest to the query become the bullet-point hint, so the hint
contains only source text and never model-written text.
"""
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / ".cache/defer"
DOCUMENTS = (
    {"id": "osha_1910_1450", "path": ROOT / "library/osha_1910_1450.txt",
     "title": "OSHA Laboratory Standard, 29 CFR 1910.1450 (incl. Appendix A)",
     "url": "https://www.ecfr.gov/current/title-29/section-1910.1450", "start": None},
    {"id": "stanford_chp", "path": ROOT / "stanford.txt",
     "title": "Stanford University Chemical Hygiene Plan (2024)",
     "url": "https://ehs.stanford.edu/wp-content/uploads/Chemical-Hygiene-Plan.pdf",
     "start": r"1\.1\s+Purpose\s+The purpose"},   # skip the table of contents
)
EMBEDDER = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
STOP = set("""a an and are as at be been being but by can could did do does for from had has have he her his
i if in into is it its may might more most must no not of on or our she should so such than that the their them
then there these they this those to under up was we were what when where which while who will with would you
your also any all each other only own same some very just shall""".split())
SENTENCE = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\d])")
NEWLINE = chr(10)


def terms(text):
    return [w for w in re.findall(r"[a-z][a-z\-]+", text.lower()) if w not in STOP and len(w) > 2]


def passages(words_per_passage=110):
    chunks = []
    for doc in DOCUMENTS:
        raw = doc["path"].read_text(encoding="utf-8")
        if doc["start"]:
            raw = raw[re.search(doc["start"], raw).start():]
        raw = re.sub(r"\d+/\d+/\d{4} Version\s+[ivx\d]+", " ", raw)   # page footers
        text = re.sub(r"\s+", " ", raw).strip()
        sentences = [s.strip() for s in SENTENCE.split(text) if len(s.split()) >= 4]
        current, size = [], 0
        for sentence in sentences + [None]:
            if sentence is not None:
                current.append(sentence)
                size += len(sentence.split())
            if current and (sentence is None or size >= words_per_passage):
                chunks.append({"doc": doc["id"], "title": doc["title"], "url": doc["url"],
                               "id": f"{doc['id']}#{len(chunks)}", "sentences": current})
                current, size = [], 0
    return chunks


class Embedder:
    """BGE-small sentence embeddings (CLS pooling, unit length) with plain Transformers on CPU."""

    def __init__(self, name=EMBEDDER):
        try:
            import transformers  # noqa: F401
        except ImportError:   # the follow-up scripts keep their packages under .cache/defer/python
            import sys
            sys.path.insert(0, str(ROOT / "python"))
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    def __call__(self, texts, batch=32):
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self.tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=512,
                                     return_tensors="pt")
                cls = self.model(**enc).last_hidden_state[:, 0]
                out.append(self.torch.nn.functional.normalize(cls, dim=-1).numpy())
        return np.concatenate(out)


class SafetyLibrary:
    """Search with BGE embeddings and BM25 fused ("hybrid", default), or either alone."""

    def __init__(self, method="hybrid", k1=1.5, b=0.75):
        self.method = method
        self.chunks = passages()
        self.docs = [Counter(terms(" ".join(c["sentences"]))) for c in self.chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b
        self.fingerprint = sha256("".join(d["path"].read_text(encoding="utf-8") for d in DOCUMENTS)
                                  .encode("utf-8")).hexdigest()
        if method in ("dense", "hybrid"):
            self.embed = Embedder()
            cache = ROOT / f"library/passages_{self.fingerprint[:12]}.npy"
            if cache.exists():
                self.vectors = np.load(cache)
            else:
                self.vectors = self.embed([" ".join(c["sentences"]) for c in self.chunks])
                np.save(cache, self.vectors)

    def bm25(self, query_terms, i):
        doc, length = self.docs[i], self.lengths[i]
        total = 0.0
        for t in set(query_terms):
            f = doc.get(t, 0)
            if f:
                total += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
        return total

    def search(self, query, min_score=None, pool=3, bullets=3):
        dense = bm25 = None
        if self.method in ("dense", "hybrid"):
            dense = self.vectors @ self.embed([QUERY_PREFIX + query])[0]
        if self.method in ("bm25", "hybrid"):
            q = terms(query)
            bm25 = np.array([self.bm25(q, i) for i in range(len(self.chunks))])
        if self.method == "hybrid":
            rank = lambda s: np.argsort(np.argsort(-s))
            scores = 1 / (60 + rank(dense)) + 1 / (60 + rank(bm25))
        else:
            scores = dense if dense is not None else bm25
        relevance = dense if dense is not None else bm25
        threshold = (0.5 if dense is not None else 1.0) if min_score is None else min_score
        top = [int(i) for i in np.argsort(-scores)[:pool] if relevance[i] >= threshold]
        if not top:
            return None
        pooled = [(i, sentence) for i in top for sentence in self.chunks[i]["sentences"]]
        keep = self.closest(query, [sentence for _, sentence in pooled], bullets)
        used = sorted({pooled[j][0] for j in keep})
        return {"id": [self.chunks[i]["id"] for i in used],
                "section": sorted({self.chunks[i]["title"] for i in used}),
                "url": sorted({self.chunks[i]["url"] for i in used}),
                "score": round(float(relevance[top[0]]), 3),
                "hint": NEWLINE.join(f"- {pooled[j][1]}" for j in keep)}

    def closest(self, query, sentences, bullets):
        """Indices of the sentences closest to the query, kept in their original order."""
        if self.method in ("dense", "hybrid"):
            sims = self.embed(sentences) @ self.embed([QUERY_PREFIX + query])[0]
            ranked = sorted(range(len(sentences)), key=lambda j: (-sims[j], j))
        else:
            q = set(terms(query))
            ranked = sorted(range(len(sentences)),
                            key=lambda j: (-sum(self.idf.get(t, 0) for t in set(terms(sentences[j])) & q), j))
        return sorted(ranked[:bullets])


if __name__ == "__main__":
    import sys
    library = SafetyLibrary(sys.argv[1] if len(sys.argv) > 1 else "hybrid")
    print(len(library.chunks), "passages;", sum(library.lengths), "indexed terms")
    for query in ("A student stores an open bottle of diethyl ether next to a hot plate.",
                  "Eating lunch at the bench where chemicals are handled.",
                  "The fume hood airflow alarm is sounding while working with volatile solvents."):
        hit = library.search(query)
        print(NEWLINE + "Q:", query, NEWLINE + "->", hit["id"], hit["score"], NEWLINE + hit["hint"])
