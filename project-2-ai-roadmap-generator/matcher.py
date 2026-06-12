import os
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CAREERS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "careers.json")


def load_careers(path=None):
    """Load all career paths from JSON dataset."""
    fpath = path or CAREERS_PATH
    with open(fpath, "r", encoding="utf-8") as f:
        return json.load(f)["careers"]


def match_careers(user_skills: list, careers: list, top_n: int = 3) -> list:
    """
    Match user's skills to career paths using a hybrid scoring model:
      - 60% TF-IDF cosine similarity  (term importance weighting)
      - 40% Jaccard overlap coefficient (direct skill intersection)

    Args:
        user_skills : list of skill strings from the user
        careers     : list of career dicts loaded from careers.json
        top_n       : number of top matches to return

    Returns:
        list of career dicts sorted by combined match_score (desc)
    """
    user_set  = set(s.lower().strip() for s in user_skills)
    user_text = " ".join(user_set)

    career_texts = [" ".join(c["all_skills"]) for c in careers]

    # ── TF-IDF cosine similarity ──────────────────────────
    corpus = [user_text] + career_texts
    vectorizer   = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    cosine_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

    # ── Hybrid scoring ────────────────────────────────────
    results = []
    for i, career in enumerate(careers):
        career_set = set(s.lower() for s in career["all_skills"])

        # Jaccard: |A ∩ B| / |A ∪ B|
        intersection = len(user_set & career_set)
        union        = len(user_set | career_set)
        jaccard      = intersection / union if union > 0 else 0.0

        combined = 0.6 * float(cosine_scores[i]) + 0.4 * jaccard
        results.append({**career, "match_score": round(combined, 4)})

    results.sort(key=lambda x: x["match_score"], reverse=True)
    return results[:top_n]


if __name__ == "__main__":
    careers = load_careers()
    test_skills = ["python", "numpy", "pandas", "statistics", "git", "tensorflow"]
    matches = match_careers(test_skills, careers, top_n=3)
    for m in matches:
        print(f"{m['emoji']} {m['title']:<35} → score: {m['match_score']:.4f}")