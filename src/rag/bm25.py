import re
import unicodedata

from rank_bm25 import BM25Okapi

TRANSLATION = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
    "أ": "ا", "إ": "ا", "\u200c": " ", "ـ": None,
    **{d: str(i) for i, d in enumerate("۰۱۲۳۴۵۶۷۸۹")},
    **{d: str(i) for i, d in enumerate("٠١٢٣٤٥٦٧٨٩")},
})


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).translate(TRANSLATION).lower()
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)  # حذف اِعراب
    return re.findall(r"\w+", text)


class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.ids = [str(c["chunk_id"]) for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c["content"]) for c in chunks])

    def search(self, query: str, top_k: int = 20) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.ids[i] for i in order[:top_k] if scores[i] != 0]