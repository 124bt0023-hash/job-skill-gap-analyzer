"""Unit tests for Job Market Skill-Gap Analyzer core modules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.adzuna import clean_jobs_dataframe, load_sample_jobs
from src.analysis import (
    compare_resume_to_market,
    compute_market_summary,
    compute_skill_cooccurrence,
    compute_skill_demand,
    enrich_jobs_with_skills,
    extract_skills,
    format_salary,
    recommend_jobs,
)
from src.resume import SAMPLE_RESUME_TEXT, extract_resume_skills, extract_text_from_bytes
from src.roadmap import generate_learning_roadmap, roadmap_to_markdown

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_jobs.csv"


def test_extract_skills_core_and_aliases() -> None:
    text = (
        "Looking for an engineer fluent in Python, PostgreSQL, PowerBI, GenAI, "
        "Retrieval Augmented Generation, Scikit-Learn, k8s, and Data Visualisation."
    )
    skills = extract_skills(text)
    for expected in (
        "python",
        "postgresql",
        "power bi",
        "generative ai",
        "rag",
        "scikit-learn",
        "kubernetes",
        "data visualization",
    ):
        assert expected in skills, f"Expected {expected} in {skills}"


def test_extract_skills_avoids_false_positives_for_r() -> None:
    assert "r" not in extract_skills("Strong R&D experience and R-squared reporting.")
    assert "r" in extract_skills("Experience in Python, R, and SQL for statistical modeling.")


def test_sample_dataset_pipeline_and_summary() -> None:
    df = enrich_jobs_with_skills(load_sample_jobs(DATA_PATH))
    assert len(df) == 60
    summary = compute_market_summary(df)
    assert summary["total_jobs"] == 60
    assert summary["unique_skills"] >= 25
    assert summary["companies_count"] >= 20
    assert summary["salary_listings"] > 0

    demand = compute_skill_demand(df)
    assert not demand.empty
    assert demand.iloc[0]["skill"] in ("python", "sql")

    cooc = compute_skill_cooccurrence(df, top_n=8)
    assert cooc.shape == (8, 8)


def test_clean_jobs_deduplication_and_salary_midpoint() -> None:
    raw = pd.DataFrame(
        [
            {
                "id": "1",
                "title": "<b>Data Analyst</b>",
                "company": "Acme",
                "location": "Bengaluru",
                "description": "<p>Python and SQL</p>",
                "salary_min": 1000000,
                "salary_max": 1400000,
            },
            {
                "id": "1",
                "title": "Data Analyst",
                "company": "Acme",
                "location": "Bengaluru",
                "description": "Duplicate",
                "salary_min": 1000000,
                "salary_max": 1400000,
            },
        ]
    )
    cleaned = clean_jobs_dataframe(raw)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "title"] == "Data Analyst"
    assert cleaned.loc[0, "description"] == "Python and SQL"
    assert cleaned.loc[0, "salary_mid"] == 1200000.0


def test_resume_gap_roadmap_and_recommendations() -> None:
    df = enrich_jobs_with_skills(load_sample_jobs(DATA_PATH))
    demand = compute_skill_demand(df)
    resume_skills = extract_resume_skills(SAMPLE_RESUME_TEXT)
    assert "python" in resume_skills
    assert "sql" in resume_skills
    assert "power bi" in resume_skills

    gap = compare_resume_to_market(resume_skills, demand, top_n=10)
    assert len(gap["market_skills"]) == 10
    assert 0.0 <= gap["skill_coverage_pct"] <= 100.0
    assert len(gap["matched_skills"]) + len(gap["missing_skills"]) == 10

    roadmap = generate_learning_roadmap(gap["missing_demand_df"], hours_per_day=2.0)
    assert len(roadmap) == len(gap["missing_skills"])
    if not roadmap.empty:
        assert roadmap["start_day"].iloc[0] == 1
        md = roadmap_to_markdown(roadmap, target_role="Data Analyst", coverage_pct=gap["skill_coverage_pct"])
        assert "Personalized Learning Roadmap" in md

    recs = recommend_jobs(df, resume_skills, resume_text=SAMPLE_RESUME_TEXT, top_k=5)
    assert len(recs) == 5
    assert recs["match_score"].is_monotonic_decreasing


def test_txt_resume_bytes_parser() -> None:
    text = extract_text_from_bytes("cv.txt", b"Skills: Python, SQL, Tableau")
    assert "Tableau" in text


def test_format_salary() -> None:
    assert format_salary(1_500_000, "₹") == "₹15.0L"
    assert format_salary(120_000, "$") == "$120.0K"
    assert format_salary(None, "₹") == "Not disclosed"
