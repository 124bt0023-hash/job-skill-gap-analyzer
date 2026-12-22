"""NLP skill extraction, market analytics, skill-gap comparison, and job matching."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Iterable

import numpy as np
import pandas as pd

from src.skills_catalog import (
    RELATED_SKILLS,
    SKILL_CATALOG,
    SKILL_CATEGORIES,
    get_phrase_to_canonical,
    get_skill_display_name,
)

# Short/ambiguous phrases that should only match case-sensitively or with stricter guards
_STRICT_UPPERCASE_PHRASES: dict[str, str] = {
    "R": "r",
    "ML": "machine learning",
    "DL": "deep learning",
    "AI": "generative ai",  # intentionally not auto-matched alone
}
# Exclude bare "AI" from auto-mapping to generative ai; rely on explicit terms
_STRICT_UPPERCASE_PHRASES.pop("AI", None)

_AMBIGUOUS_SKIP_LOWER = {"r", "ml", "dl", "pd", "tf", "dag", "bq"}
_R_GUARD_RE = re.compile(r"(?<![A-Za-z0-9/])R(?![A-Za-z0-9&.\-])")

try:
    import spacy
    from spacy.matcher import PhraseMatcher

    _SPACY_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when spaCy missing
    spacy = None
    PhraseMatcher = None
    _SPACY_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when sklearn missing
    TfidfVectorizer = None
    cosine_similarity = None
    _SKLEARN_AVAILABLE = False


def get_nlp_backend() -> str:
    """Return a human-readable label for the active skill extraction engine."""
    return "spaCy PhraseMatcher" if _SPACY_AVAILABLE else "Regex Fallback (spaCy not installed)"


def get_similarity_backend() -> str:
    """Return a human-readable label for the active job-matching similarity engine."""
    return "Skill Overlap + TF-IDF Cosine" if _SKLEARN_AVAILABLE else "Skill Overlap + Token Jaccard"


@lru_cache(maxsize=1)
def _build_spacy_matcher():
    """Initialize blank English spaCy pipeline + PhraseMatcher once per process."""
    if not _SPACY_AVAILABLE:
        return None, None
    nlp = spacy.blank("en")
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

    grouped_phrases: dict[str, list[str]] = {}
    for phrase, canonical in get_phrase_to_canonical().items():
        if phrase in _AMBIGUOUS_SKIP_LOWER:
            continue
        grouped_phrases.setdefault(canonical, []).append(phrase)

    for canonical, phrases in grouped_phrases.items():
        patterns = [nlp.make_doc(p) for p in sorted(set(phrases))]
        matcher.add(canonical, patterns)

    return nlp, matcher


@lru_cache(maxsize=1)
def _build_regex_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Compile word-boundary regex fallback patterns (longest phrase first)."""
    mapping = get_phrase_to_canonical()
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for phrase in sorted(mapping.keys(), key=len, reverse=True):
        if phrase in _AMBIGUOUS_SKIP_LOWER:
            continue
        canonical = mapping[phrase]
        pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(phrase)}(?![A-Za-z0-9_])", re.IGNORECASE)
        compiled.append((canonical, pattern))
    return compiled


def _extract_strict_tokens(text: str) -> set[str]:
    """Extract case-sensitive short tokens (e.g., R, ML, DL) with false-positive guards."""
    found: set[str] = set()
    # Guard R from R&D, R-squared, R., Rs., etc.
    for match in _R_GUARD_RE.finditer(text):
        start, end = match.span()
        prev_chunk = text[max(0, start - 15) : start].lower()
        next_chunk = text[end : min(len(text), end + 15)].lower()
        # Require at least one analytical/programming context cue or list punctuation nearby
        if re.search(r"(python|sql|scala|java|studio|shiny|programming|language|stats|statistics|sas|data)", prev_chunk + " " + next_chunk):
            found.add("r")
        elif start > 0 and text[start - 1] in (",", "/", "(") and end < len(text) and text[end] in (",", "/", ")", " "):
            found.add("r")

    if re.search(r"(?<![A-Za-z0-9])ML(?![A-Za-z0-9])", text):
        found.add("machine learning")
    if re.search(r"(?<![A-Za-z0-9])DL(?![A-Za-z0-9])", text):
        found.add("deep learning")
    if re.search(r"(?<![A-Za-z0-9])TF(?![A-Za-z0-9])", text) and re.search(
        r"(pytorch|keras|neural|deep learning|tensorflow|model)", text, re.IGNORECASE
    ):
        found.add("tensorflow")
    return found


def extract_skills(text: str | None) -> list[str]:
    """Extract canonical technical & professional skills from raw text."""
    if not text or not isinstance(text, str):
        return []
    cleaned = text.strip()
    if not cleaned:
        return []

    found: set[str] = set()
    nlp, matcher = _build_spacy_matcher()

    if nlp is not None and matcher is not None:
        doc = nlp.make_doc(cleaned)
        for match_id, _start, _end in matcher(doc):
            found.add(nlp.vocab.strings[match_id])
    else:
        for canonical, pattern in _build_regex_patterns():
            if pattern.search(cleaned):
                found.add(canonical)

    found.update(_extract_strict_tokens(cleaned))
    return sorted(found)


def enrich_jobs_with_skills(df: pd.DataFrame) -> pd.DataFrame:
    """Add extracted `skills`, `skill_count`, and `skills_display` columns."""
    out = df.copy()
    if out.empty:
        out["skills"] = pd.Series(dtype="object")
        out["skill_count"] = pd.Series(dtype="int64")
        out["skills_display"] = pd.Series(dtype="object")
        return out

    # Combine title + description so title skills (e.g., "Python Developer") are captured
    combined_texts = (
        out.get("title", pd.Series("", index=out.index)).fillna("").astype(str)
        + " . "
        + out.get("description", pd.Series("", index=out.index)).fillna("").astype(str)
    )
    skills_list = [extract_skills(txt) for txt in combined_texts]
    out["skills"] = skills_list
    out["skill_count"] = [len(s) for s in skills_list]
    out["skills_display"] = [
        ", ".join(get_skill_display_name(s) for s in s_list) if s_list else "—"
        for s_list in skills_list
    ]
    return out


def compute_market_summary(df: pd.DataFrame) -> dict[str, object]:
    """Compute top-level KPI metrics for the Market Intelligence dashboard."""
    total_jobs = int(len(df))
    if total_jobs == 0:
        return {
            "total_jobs": 0,
            "unique_skills": 0,
            "companies_count": 0,
            "locations_count": 0,
            "median_salary": float("nan"),
            "mean_salary": float("nan"),
            "min_salary": float("nan"),
            "max_salary": float("nan"),
            "salary_listings": 0,
            "salary_disclosure_pct": 0.0,
        }

    all_skills = {s for row in df.get("skills", []) for s in (row if isinstance(row, list) else [])}
    salaries = pd.to_numeric(df.get("salary_mid", pd.Series(dtype="float64")), errors="coerce").dropna()
    salary_count = int(len(salaries))

    return {
        "total_jobs": total_jobs,
        "unique_skills": len(all_skills),
        "companies_count": int(df["company"].nunique()) if "company" in df.columns else 0,
        "locations_count": int(df["location"].nunique()) if "location" in df.columns else 0,
        "median_salary": float(salaries.median()) if salary_count else float("nan"),
        "mean_salary": float(salaries.mean()) if salary_count else float("nan"),
        "min_salary": float(salaries.min()) if salary_count else float("nan"),
        "max_salary": float(salaries.max()) if salary_count else float("nan"),
        "salary_listings": salary_count,
        "salary_disclosure_pct": round((salary_count / total_jobs) * 100.0, 1),
    }


def compute_skill_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate job listing counts, share %, and median salary per skill."""
    columns = ["skill", "display_name", "category", "count", "percentage", "median_salary"]
    total_jobs = len(df)
    if total_jobs == 0 or "skills" not in df.columns:
        return pd.DataFrame(columns=columns)

    counts: Counter[str] = Counter()
    skill_salaries: dict[str, list[float]] = {}

    salary_series = pd.to_numeric(df.get("salary_mid", pd.Series(np.nan, index=df.index)), errors="coerce")
    for skills, sal in zip(df["skills"], salary_series):
        if not isinstance(skills, (list, tuple, set)):
            continue
        unique_row_skills = set(skills)
        for skill in unique_row_skills:
            counts[skill] += 1
            if pd.notna(sal):
                skill_salaries.setdefault(skill, []).append(float(sal))

    if not counts:
        return pd.DataFrame(columns=columns)

    rows = []
    for skill, count in counts.items():
        info = SKILL_CATALOG.get(skill)
        category = info.category if info else "Other"
        sals = skill_salaries.get(skill, [])
        rows.append(
            {
                "skill": skill,
                "display_name": get_skill_display_name(skill),
                "category": category,
                "count": int(count),
                "percentage": round((count / total_jobs) * 100.0, 1),
                "median_salary": float(np.median(sals)) if sals else float("nan"),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(by=["count", "percentage", "display_name"], ascending=[False, False, True])
        .reset_index(drop=True)
    )


def compute_skill_cooccurrence(df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    """Compute pairwise skill co-occurrence matrix for the top N demanded skills."""
    demand = compute_skill_demand(df)
    if demand.empty:
        return pd.DataFrame()

    top_skills = demand.head(top_n)["skill"].tolist()
    labels = [get_skill_display_name(s) for s in top_skills]
    idx = {skill: i for i, skill in enumerate(top_skills)}
    mat = np.zeros((len(top_skills), len(top_skills)), dtype=int)

    for row_skills in df.get("skills", []):
        if not isinstance(row_skills, (list, tuple, set)):
            continue
        present = [s for s in set(row_skills) if s in idx]
        for a in present:
            for b in present:
                mat[idx[a], idx[b]] += 1

    return pd.DataFrame(mat, index=labels, columns=labels)


def compare_resume_to_market(
    resume_skills: Iterable[str],
    skill_demand_df: pd.DataFrame,
    top_n: int = 15,
) -> dict[str, object]:
    """Compare candidate résumé skills against the top N market-demanded skills.

    Returns exact dictionary-based skill coverage, demand-weighted readiness,
    category-level radar data, bonus skills, and transferable-skill hints.
    """
    candidate_set = {s.lower().strip() for s in resume_skills if s and str(s).strip()}
    if skill_demand_df.empty:
        return {
            "market_skills": [],
            "matched_skills": [],
            "missing_skills": [],
            "bonus_skills": sorted(candidate_set),
            "skill_coverage_pct": 0.0,
            "demand_weighted_readiness_pct": 0.0,
            "missing_demand_df": pd.DataFrame(),
            "comparison_df": pd.DataFrame(),
            "category_radar_df": pd.DataFrame(columns=["category", "market_score", "candidate_score"]),
            "related_skill_hints": [],
        }

    top_df = skill_demand_df.head(max(1, int(top_n))).copy()
    market_skills = top_df["skill"].tolist()
    market_set = set(market_skills)

    matched = [s for s in market_skills if s in candidate_set]
    missing = [s for s in market_skills if s not in candidate_set]
    bonus = sorted(candidate_set - market_set)

    # Exact formula from specification: matched / market * 100
    skill_coverage_pct = (len(matched) / len(market_skills)) * 100.0 if market_skills else 0.0

    # Demand-weighted readiness score (weighting high-frequency skills more heavily)
    total_weight = float(top_df["count"].sum())
    matched_weight = float(top_df[top_df["skill"].isin(candidate_set)]["count"].sum())
    demand_weighted_pct = (matched_weight / total_weight) * 100.0 if total_weight > 0 else 0.0

    top_df["status"] = np.where(top_df["skill"].isin(candidate_set), "Matched", "Missing")
    missing_demand_df = top_df[top_df["status"] == "Missing"].reset_index(drop=True)

    # Build category radar scores (% of top market demand in each category covered by candidate)
    radar_rows = []
    for cat in SKILL_CATEGORIES:
        cat_df = top_df[top_df["category"] == cat]
        if cat_df.empty:
            continue
        cat_total_weight = float(cat_df["count"].sum())
        cat_matched_weight = float(cat_df[cat_df["skill"].isin(candidate_set)]["count"].sum())
        coverage = (cat_matched_weight / cat_total_weight) * 100.0 if cat_total_weight > 0 else 0.0
        radar_rows.append(
            {
                "category": cat,
                "market_score": 100.0,
                "candidate_score": round(coverage, 1),
                "matched_in_category": int((cat_df["status"] == "Matched").sum()),
                "total_in_category": int(len(cat_df)),
            }
        )
    category_radar_df = pd.DataFrame(radar_rows)

    # Identify related / transferable skill hints for missing skills
    hints = []
    missing_set = set(missing)
    for have_skill in sorted(candidate_set):
        for related_target in RELATED_SKILLS.get(have_skill, ()):
            if related_target in missing_set:
                hints.append(
                    {
                        "candidate_skill": get_skill_display_name(have_skill),
                        "missing_skill": get_skill_display_name(related_target),
                        "note": (
                            f"Your {get_skill_display_name(have_skill)} background gives you a head start "
                            f"on {get_skill_display_name(related_target)}."
                        ),
                    }
                )
    # Deduplicate hints by (candidate_skill, missing_skill)
    seen_hints: set[tuple[str, str]] = set()
    unique_hints = []
    for h in hints:
        key = (h["candidate_skill"], h["missing_skill"])
        if key not in seen_hints:
            seen_hints.add(key)
            unique_hints.append(h)

    return {
        "market_skills": market_skills,
        "matched_skills": matched,
        "missing_skills": missing,
        "bonus_skills": bonus,
        "skill_coverage_pct": round(skill_coverage_pct, 1),
        "demand_weighted_readiness_pct": round(demand_weighted_pct, 1),
        "missing_demand_df": missing_demand_df,
        "comparison_df": top_df.reset_index(drop=True),
        "category_radar_df": category_radar_df,
        "related_skill_hints": unique_hints,
    }


def _token_jaccard(text_a: str, text_b: str) -> float:
    tok_a = set(re.findall(r"[a-z0-9\+#]+", text_a.lower()))
    tok_b = set(re.findall(r"[a-z0-9\+#]+", text_b.lower()))
    if not tok_a or not tok_b:
        return 0.0
    return len(tok_a & tok_b) / len(tok_a | tok_b)


def recommend_jobs(
    df: pd.DataFrame,
    resume_skills: Iterable[str],
    resume_text: str = "",
    top_k: int = 10,
) -> pd.DataFrame:
    """Rank job listings using hybrid Skill Overlap + semantic text similarity."""
    if df.empty:
        return pd.DataFrame()

    candidate_set = {s.lower().strip() for s in resume_skills if s and str(s).strip()}
    job_texts = (
        df.get("title", pd.Series("", index=df.index)).fillna("").astype(str)
        + " "
        + df.get("description", pd.Series("", index=df.index)).fillna("").astype(str)
    ).tolist()

    query_text = (resume_text or "").strip()
    if not query_text and candidate_set:
        query_text = " ".join(sorted(candidate_set))

    text_scores = np.zeros(len(df), dtype=float)
    if query_text:
        if _SKLEARN_AVAILABLE and len(job_texts) >= 1:
            try:
                vectorizer = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1, 2))
                matrix = vectorizer.fit_transform([query_text] + job_texts)
                sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
                text_scores = np.clip(sims, 0.0, 1.0)
            except ValueError:
                text_scores = np.array([_token_jaccard(query_text, jt) for jt in job_texts])
        else:
            text_scores = np.array([_token_jaccard(query_text, jt) for jt in job_texts])

    # Normalize text scores gently relative to batch max so match % stays interpretable
    max_text = float(text_scores.max()) if len(text_scores) else 0.0
    norm_text = text_scores / max_text if max_text > 0 else text_scores

    rows = []
    skill_col = df["skills"] if "skills" in df.columns else [[] for _ in range(len(df))]
    for idx, (_, row) in enumerate(df.iterrows()):
        job_skills = list(row["skills"]) if isinstance(row.get("skills"), list) else []
        job_skill_set = set(job_skills)
        matched = sorted(job_skill_set & candidate_set)
        missing = sorted(job_skill_set - candidate_set)

        if job_skill_set:
            overlap_score = len(matched) / len(job_skill_set)
            hybrid_score = 0.72 * overlap_score + 0.28 * float(norm_text[idx])
        else:
            overlap_score = 0.0
            hybrid_score = float(text_scores[idx])

        rows.append(
            {
                "id": row.get("id", ""),
                "title": row.get("title", "Untitled Role"),
                "company": row.get("company", "Unknown"),
                "location": row.get("location", "Unknown"),
                "salary_min": row.get("salary_min", float("nan")),
                "salary_max": row.get("salary_max", float("nan")),
                "salary_mid": row.get("salary_mid", float("nan")),
                "url": row.get("url", ""),
                "match_score": round(hybrid_score * 100.0, 1),
                "skill_overlap_pct": round(overlap_score * 100.0, 1),
                "text_similarity_pct": round(float(text_scores[idx]) * 100.0, 1),
                "matched_skills": [get_skill_display_name(s) for s in matched],
                "missing_skills": [get_skill_display_name(s) for s in missing],
                "matched_count": len(matched),
                "total_job_skills": len(job_skill_set),
                "description": row.get("description", ""),
            }
        )

    ranked = (
        pd.DataFrame(rows)
        .sort_values(by=["match_score", "matched_count", "salary_mid"], ascending=[False, False, False], na_position="last")
        .head(max(1, int(top_k)))
        .reset_index(drop=True)
    )
    return ranked


def format_salary(amount: float | int | None, currency: str = "₹") -> str:
    """Format salary nicely (using Lakhs for INR, K/M for other currencies)."""
    if amount is None or (isinstance(amount, float) and (math.isnan(amount) or math.isinf(amount))):
        return "Not disclosed"
    val = float(amount)
    if currency == "₹":
        if val >= 100_000:
            lakhs = val / 100_000.0
            return f"₹{lakhs:,.1f}L"
        return f"₹{val:,.0f}"
    if val >= 1_000_000:
        return f"{currency}{val / 1_000_000.0:,.2f}M"
    if val >= 1_000:
        return f"{currency}{val / 1_000.0:,.1f}K"
    return f"{currency}{val:,.0f}"
