from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from decision_card import build_decision_output

from run_logger import save_run



# -------------------------
# Data model
# -------------------------

@dataclass
class Exhibit:
    exhibit_id: str
    path: Path
    title: str
    keywords: List[str]
    body: str

    @property
    def weighted_search_text(self) -> str:
        # Title 3x, keywords 2x, body 1x
        title = (self.title + " ") * 3
        keywords = (" ".join(self.keywords) + " ") * 2
        return f"{title}{keywords}{self.body}"


# -------------------------
# Text helpers
# -------------------------

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while",
    "to", "of", "in", "on", "for", "with", "by", "from", "as", "at", "into", "over",
    "is", "are", "was", "were", "be", "been", "being",
    "it", "this", "that", "these", "those",
    "i", "you", "we", "they", "he", "she", "them", "our", "your", "their",
    "do", "does", "did", "doing",
    "can", "could", "should", "would", "may", "might", "must",
    "what", "why", "how", "who", "which", "where",
}

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str) -> List[str]:
    text = normalize(text)
    tokens = [t for t in text.split(" ") if t and t not in STOPWORDS and len(t) > 1]
    return tokens


# -------------------------
# Markdown parsing
# -------------------------

TITLE_RE = re.compile(r"^\#\s+(.+?)\s*$", re.MULTILINE)
KEYWORDS_RE = re.compile(r"^\#\#\s+Keywords\s*$", re.IGNORECASE | re.MULTILINE)

def parse_title(md: str, fallback: str) -> str:
    m = TITLE_RE.search(md)
    return m.group(1).strip() if m else fallback

def parse_keywords(md: str) -> List[str]:
    """
    Expects a section:

    ## Keywords
    token1, token2, token3

    or keywords in a single line.
    """
    m = KEYWORDS_RE.search(md)
    if not m:
        return []

    # Grab the text after the heading until next '## ' heading or EOF
    start = m.end()
    rest = md[start:]
    next_heading = re.search(r"^\#\#\s+", rest, flags=re.MULTILINE)
    block = rest[: next_heading.start()] if next_heading else rest

    # Take first non-empty line(s)
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return []

    # Join lines, split by comma
    joined = " ".join(lines)
    kws = [k.strip() for k in joined.split(",") if k.strip()]
    return kws

def parse_body(md: str) -> str:
    # Remove the top title line for body
    md_wo_title = re.sub(r"^\#\s+.+?\s*$", "", md, count=1, flags=re.MULTILINE).strip()
    return md_wo_title


# -------------------------
# Loader
# -------------------------

def load_exhibits(exhibits_dir: Path) -> List[Exhibit]:
    if not exhibits_dir.exists():
        raise FileNotFoundError(f"Exhibits directory not found: {exhibits_dir}")

    md_files = sorted(exhibits_dir.glob("*.md"))
    md_files = [p for p in md_files if "template" not in p.stem.lower()]

    if not md_files:
        raise FileNotFoundError(f"No .md exhibit files found in: {exhibits_dir}")

    exhibits: List[Exhibit] = []
    for p in md_files:
        md = p.read_text(encoding="utf-8")
        exhibit_id = p.stem  # filename without extension
        title = parse_title(md, fallback=exhibit_id)
        keywords = parse_keywords(md)
        body = parse_body(md)

        exhibits.append(
            Exhibit(
                exhibit_id=exhibit_id,
                path=p,
                title=title,
                keywords=keywords,
                body=body,
            )
        )
    return exhibits


# -------------------------
# Retrieval core
# -------------------------

def compute_overlap_score(q_tokens: List[str], doc_text: str) -> Tuple[float, List[str]]:
    doc_tokens = set(tokenize(doc_text))
    matched = sorted(set(t for t in q_tokens if t in doc_tokens))
    if not q_tokens:
        return 0.0, []
    overlap = len(matched) / (len(set(q_tokens)) + 1e-9)
    return overlap, matched

def retrieval_confidence(score1: float, score2: float) -> str:
    # v1 thresholds (conservative for 7 docs)
    if score1 >= 0.35 and score2 >= 0.20:
        return "high"
    if score1 >= 0.22 and score2 >= 0.12:
        return "medium"
    return "low"

def retrieve(
    question: str,
    exhibits: List[Exhibit],
    k_max: int = 3,
) -> Dict:
    q_tokens = tokenize(question)

    corpus = [ex.weighted_search_text for ex in exhibits]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_df=1.0,
    )
    X = vectorizer.fit_transform(corpus)
    q_vec = vectorizer.transform([question])
    tfidf_scores = cosine_similarity(q_vec, X).flatten()

    combined: List[Dict] = []
    for ex, tfidf_s in zip(exhibits, tfidf_scores):
        overlap_s, matched = compute_overlap_score(q_tokens, ex.weighted_search_text)
        score = 0.6 * float(tfidf_s) + 0.4 * float(overlap_s)
        combined.append(
            {
                "exhibit_id": ex.exhibit_id,
                "title": ex.title,
                "score": round(score, 4),
                "tfidf": round(float(tfidf_s), 4),
                "overlap": round(float(overlap_s), 4),
                "matched_terms": matched[:12],
                "path": str(ex.path),
            }
        )

    combined.sort(key=lambda x: x["score"], reverse=True)

    # Choose K using conservative rules
    top = combined[:k_max]
    if len(top) >= 3:
        score1, score2, score3 = top[0]["score"], top[1]["score"], top[2]["score"]
        # Keep 3 only if it is meaningful
        if not (score3 >= 0.18 and score3 >= 0.6 * score1):
            top = top[:2]
    elif len(top) == 2:
        score1, score2 = top[0]["score"], top[1]["score"]
    else:
        score1, score2 = (top[0]["score"], 0.0) if top else (0.0, 0.0)

    # Drop weak 2nd result
    if len(top) == 2 and top[1]["score"] < 0.12:
        top = top[:1]

    score1 = top[0]["score"] if top else 0.0
    score2 = top[1]["score"] if len(top) > 1 else 0.0

    return {
        "question": question,
        "retrieval_confidence": retrieval_confidence(score1, score2),
        "results": top,
    }

def load_exhibit_markdown_map(exhibits_dir: Path) -> dict[str, str]:
    md_map: dict[str, str] = {}
    for p in sorted(exhibits_dir.glob("*.md")):
        if "template" in p.stem.lower():
            continue
        md_map[p.stem] = p.read_text(encoding="utf-8")
    return md_map



# -------------------------
# CLI-ish quick test
# -------------------------

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]  # project root if app/prototype.py
    exhibits_dir = root / "data" / "oecd_exhibits"

    exhibits = load_exhibits(exhibits_dir)

    print("\nLoaded exhibits:")
    for ex in exhibits:
        print(f"- {ex.exhibit_id}: {ex.title}")

    print("\nType a question (or Ctrl+C to exit)\n")
    md_map = load_exhibit_markdown_map(exhibits_dir)

    while True:
        q = input("> ").strip()
        if not q:
            continue

        retrieval_out = retrieve(q, exhibits)
        out = build_decision_output(q, retrieval_out, md_map)
        record = {
            "question": q,
            "retrieval": retrieval_out,
            "output": out,
        }
        saved_path = save_run(record, root / "runs")
        print(f"(saved) {saved_path}\n")

        print(f"\nAnswer:\n{out['answer']}\n")
        print("Decision Card:")
        dc = out["decision_card"]
        print(f"- confidence: {dc['confidence']}")
        if dc["evidence_used"]:
            print("- evidence_used:")
            for ev in dc["evidence_used"]:
                print(f"  * {ev['exhibit_id']} ({ev['title']}): {ev['snippet']}")
        if dc["assumptions"]:
            print("- assumptions:")
            for a in dc["assumptions"]:
                print(f"  * {a}")
        if dc["limits"]:
            print("- limits:")
            for l in dc["limits"]:
                print(f"  * {l}")
        if dc["next_question"]:
            print(f"- next_question: {dc['next_question']}")
        print("")
