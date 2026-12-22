"""Adzuna Job Search API client and dataset normalization helpers."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import pandas as pd
import requests

SUPPORTED_COUNTRIES: dict[str, tuple[str, str]] = {
    "in": ("India", "₹"),
    "us": ("United States", "$"),
    "gb": ("United Kingdom", "£"),
    "au": ("Australia", "A$"),
    "ca": ("Canada", "C$"),
    "sg": ("Singapore", "S$"),
    "de": ("Germany", "€"),
    "nl": ("Netherlands", "€"),
}

DEFAULT_ROLE_QUERIES: list[str] = [
    "Data Analyst",
    "Data Scientist",
    "AI Engineer",
    "Machine Learning",
    "Business Analyst",
    "Python Developer",
]

REQUIRED_COLUMNS: list[str] = [
    "id",
    "title",
    "company",
    "location",
    "description",
    "salary_min",
    "salary_max",
    "salary_mid",
    "created",
    "category",
    "url",
]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


class AdzunaAPIError(RuntimeError):
    """Raised when the Adzuna API returns an error or invalid response."""


def strip_html(text: Any) -> str:
    """Remove HTML markup and collapse whitespace."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = html.unescape(str(text))
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def _parse_job_record(item: dict[str, Any]) -> dict[str, Any]:
    company_obj = item.get("company") or {}
    location_obj = item.get("location") or {}
    category_obj = item.get("category") or {}

    salary_min = pd.to_numeric(item.get("salary_min"), errors="coerce")
    salary_max = pd.to_numeric(item.get("salary_max"), errors="coerce")
    if pd.notna(salary_min) and pd.notna(salary_max):
        salary_mid = (float(salary_min) + float(salary_max)) / 2.0
    elif pd.notna(salary_min):
        salary_mid = float(salary_min)
    elif pd.notna(salary_max):
        salary_mid = float(salary_max)
    else:
        salary_mid = float("nan")

    area = location_obj.get("area") or []
    location_name = location_obj.get("display_name") or (
        ", ".join(str(part) for part in area if part) if area else "Unknown"
    )

    return {
        "id": str(item.get("id", "")),
        "title": strip_html(item.get("title", "Untitled Role")),
        "company": strip_html(company_obj.get("display_name", "Unknown")),
        "location": strip_html(location_name),
        "description": strip_html(item.get("description", "")),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_mid": salary_mid,
        "created": item.get("created"),
        "category": strip_html(category_obj.get("label", "General")),
        "url": str(item.get("redirect_url", "")),
    }


def fetch_jobs(
    app_id: str,
    app_key: str,
    query: str,
    country: str = "in",
    location: str = "",
    max_results: int = 100,
    results_per_page: int = 50,
    sort_by: str = "relevance",
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetch paginated job listings from the Adzuna Job Search API.

    Args:
        app_id: Adzuna application ID.
        app_key: Adzuna application key.
        query: Search keywords (e.g., "Data Analyst").
        country: Two-letter Adzuna country code (default "in").
        location: Optional city/region filter (e.g., "Bengaluru").
        max_results: Maximum number of job listings to collect.
        results_per_page: Page size (Adzuna caps at 50).
        sort_by: One of "relevance", "date", or "salary".
        timeout: HTTP timeout in seconds per page.

    Returns:
        Cleaned, deduplicated DataFrame with REQUIRED_COLUMNS.
    """
    app_id = (app_id or "").strip()
    app_key = (app_key or "").strip()
    query = (query or "").strip()
    country = (country or "in").lower().strip()

    if not app_id or not app_key:
        raise AdzunaAPIError("Adzuna App ID and App Key are required.")
    if not query:
        raise AdzunaAPIError("Please enter a job search keyword.")
    if country not in SUPPORTED_COUNTRIES:
        raise AdzunaAPIError(f"Unsupported country code: '{country}'.")

    per_page = max(1, min(int(results_per_page), 50))
    target = max(1, int(max_results))
    records: list[dict[str, Any]] = []
    page = 1
    max_pages = (target + per_page - 1) // per_page + 1

    with requests.Session() as session:
        while len(records) < target and page <= max_pages:
            url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
            params: dict[str, Any] = {
                "app_id": app_id,
                "app_key": app_key,
                "what": query,
                "results_per_page": min(per_page, target - len(records)),
                "sort_by": sort_by,
                "content-type": "application/json",
            }
            if location and location.strip():
                params["where"] = location.strip()

            try:
                response = session.get(url, params=params, timeout=timeout)
            except requests.RequestException as exc:
                raise AdzunaAPIError(f"Network error contacting Adzuna API: {exc}") from exc

            if response.status_code in (401, 403):
                raise AdzunaAPIError(
                    "Authentication failed (HTTP 401/403). Verify your Adzuna App ID, "
                    "App Key, and that your account supports the selected country."
                )
            if response.status_code == 429:
                raise AdzunaAPIError(
                    "Adzuna API rate limit reached (HTTP 429). Wait briefly and try again."
                )
            if response.status_code >= 400:
                raise AdzunaAPIError(
                    f"Adzuna API error (HTTP {response.status_code}): {response.text[:250]}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise AdzunaAPIError("Adzuna API returned invalid JSON.") from exc

            results = payload.get("results") or []
            if not results:
                break

            records.extend(_parse_job_record(item) for item in results)
            if len(results) < params["results_per_page"]:
                break
            page += 1

    if not records:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    df = pd.DataFrame(records).head(target)
    return clean_jobs_dataframe(df)


def clean_jobs_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize job listing DataFrame schema, salaries, dates, and duplicates."""
    out = df.copy()

    # Rename common alternate column names from custom uploads
    rename_map = {
        "job_id": "id",
        "job_title": "title",
        "company_name": "company",
        "redirect_url": "url",
        "link": "url",
    }
    for src, dst in rename_map.items():
        if src in out.columns and dst not in out.columns:
            out = out.rename(columns={src: dst})

    for col in REQUIRED_COLUMNS:
        if col not in out.columns:
            out[col] = "" if col in ("id", "title", "company", "location", "description", "category", "url") else float("nan")

    for text_col in ("title", "company", "location", "description", "category"):
        out[text_col] = out[text_col].map(strip_html)

    out["company"] = out["company"].replace("", "Unknown")
    out["location"] = out["location"].replace("", "Unknown")
    out["category"] = out["category"].replace("", "General")
    out["id"] = out["id"].astype(str).replace("nan", "")
    out["url"] = out["url"].fillna("").astype(str).str.strip()

    out["salary_min"] = pd.to_numeric(out["salary_min"], errors="coerce")
    out["salary_max"] = pd.to_numeric(out["salary_max"], errors="coerce")
    out["salary_mid"] = pd.to_numeric(out["salary_mid"], errors="coerce")

    # Treat non-positive salaries as missing
    for s_col in ("salary_min", "salary_max", "salary_mid"):
        out.loc[out[s_col] <= 0, s_col] = float("nan")

    # Compute salary_mid when absent
    both_mask = out["salary_mid"].isna() & out["salary_min"].notna() & out["salary_max"].notna()
    out.loc[both_mask, "salary_mid"] = (out.loc[both_mask, "salary_min"] + out.loc[both_mask, "salary_max"]) / 2.0
    min_only = out["salary_mid"].isna() & out["salary_min"].notna()
    out.loc[min_only, "salary_mid"] = out.loc[min_only, "salary_min"]
    max_only = out["salary_mid"].isna() & out["salary_max"].notna()
    out.loc[max_only, "salary_mid"] = out.loc[max_only, "salary_max"]

    out["created"] = pd.to_datetime(out["created"], errors="coerce", utc=True)

    # Deduplicate by id if populated, else title + company + location
    has_id = out["id"].str.len() > 0
    if has_id.any():
        dedup_with_id = out[has_id].drop_duplicates(subset=["id"], keep="first")
        dedup_without_id = out[~has_id].drop_duplicates(subset=["title", "company", "location"], keep="first")
        out = pd.concat([dedup_with_id, dedup_without_id], ignore_index=True)
    else:
        out = out.drop_duplicates(subset=["title", "company", "location"], keep="first").reset_index(drop=True)

    ordered = REQUIRED_COLUMNS + [c for c in out.columns if c not in REQUIRED_COLUMNS]
    return out[ordered].reset_index(drop=True)


def load_sample_jobs(path: str | Path) -> pd.DataFrame:
    """Load the bundled illustrative sample dataset CSV."""
    df = pd.read_csv(path)
    return clean_jobs_dataframe(df)
