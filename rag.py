from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DOC_DIR = Path(__file__).resolve().parents[2] / "data" / "knowledge"

class RAGEngine:
    def __init__(self):
        self.reload()

    def reload(self):
        self.docs, self.names = [], []
        for p in sorted(DOC_DIR.glob("*.txt")):
            self.docs.append(p.read_text(encoding="utf-8"))
            self.names.append(p.name)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.docs) if self.docs else None

    def retrieve(self, query, k=3):
        if self.matrix is None:
            return []
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()
        idx = np.argsort(scores)[::-1][:k]
        return [{"source": self.names[i], "score": round(float(scores[i]), 4), "text": self.docs[i]} for i in idx]

    def answer(self, question):
        hits = self.retrieve(question)
        if not hits:
            return {"answer": "No hospital knowledge documents are available.", "sources": []}
        context = "\n".join(h["text"] for h in hits)
        return {"answer": "Evidence-based prototype response:\n" + context[:1400], "sources": hits}
