"""Job Market Skill-Gap Analyzer — Interactive Streamlit Dashboard."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.adzuna import (
    DEFAULT_ROLE_QUERIES,
    SUPPORTED_COUNTRIES,
    AdzunaAPIError,
    clean_jobs_dataframe,
    fetch_jobs,
    load_sample_jobs,
)
from src.analysis import (
    compare_resume_to_market,
    compute_market_summary,
    compute_skill_cooccurrence,
    compute_skill_demand,
    enrich_jobs_with_skills,
    format_salary,
    get_nlp_backend,
    get_similarity_backend,
    recommend_jobs,
)
from src.resume import (
    SAMPLE_RESUME_TEXT,
    ResumeParseError,
    extract_resume_skills,
    extract_text_from_upload,
)
from src.roadmap import (
    generate_learning_roadmap,
    roadmap_to_csv_bytes,
    roadmap_to_markdown,
)
from src.skills_catalog import get_skill_display_name

ROOT_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = ROOT_DIR / "data" / "sample_jobs.csv"

CATEGORY_COLORS = {
    "Programming & Core": "#2563EB",
    "Data Analysis & BI": "#0EA5E9",
    "Data Engineering & DBs": "#14B8A6",
    "ML & Deep Learning": "#8B5CF6",
    "GenAI & LLMs": "#EC4899",
    "Cloud & DevOps": "#F59E0B",
    "Soft & Domain": "#64748B",
    "Other": "#94A3B8",
}

st.set_page_config(
    page_title="Job Market Skill-Gap Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1320px; }
    .hero-card {
        background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 58%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.12);
    }
    .hero-card h1 { color: #FFFFFF; font-size: 1.85rem; margin: 0 0 0.35rem 0; font-weight: 700; letter-spacing: -0.02em; }
    .hero-card p { color: #DBEAFE; font-size: 0.98rem; margin: 0; max-width: 820px; }
    .hero-badges { margin-top: 0.85rem; display: flex; flex-wrap: wrap; gap: 0.5rem; }
    .hero-badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #F8FAFC;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label { font-size: 0.78rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.65rem; font-weight: 700; color: #0F172A; margin-top: 0.25rem; line-height: 1.15; }
    .kpi-sub { font-size: 0.76rem; color: #64748B; margin-top: 0.28rem; }
    .pill-wrap { display: flex; flex-wrap: wrap; gap: 0.42rem; margin-top: 0.45rem; }
    .pill {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        line-height: 1.25;
    }
    .pill-match { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
    .pill-miss { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
    .pill-bonus { background: #DBEAFE; color: #1E40AF; border: 1px solid #BFDBFE; }
    .pill-neutral { background: #F1F5F9; color: #334155; border: 1px solid #E2E8F0; }
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .job-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .job-title { font-size: 1.05rem; font-weight: 700; color: #0F172A; margin: 0; }
    .job-meta { font-size: 0.84rem; color: #475569; margin: 0.2rem 0 0.55rem 0; }
    .match-badge {
        background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;
        border-radius: 999px; padding: 0.25rem 0.7rem; font-weight: 700; font-size: 0.85rem;
    }
    .footer-note { color: #64748B; font-size: 0.8rem; text-align: center; margin-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_kpi(label: str, value: str, subtitle: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_pills(skills: list[str], variant: str = "neutral", format_names: bool = True) -> None:
    if not skills:
        st.caption("None detected.")
        return
    cls_map = {
        "match": "pill-match",
        "miss": "pill-miss",
        "bonus": "pill-bonus",
        "neutral": "pill-neutral",
    }
    css_cls = cls_map.get(variant, "pill-neutral")
    chips = [
        f'<span class="pill {css_cls}">{html.escape(get_skill_display_name(s) if format_names else s)}</span>'
        for s in skills
    ]
    st.markdown(f'<div class="pill-wrap">{"".join(chips)}</div>', unsafe_allow_html=True)


def _get_secret(key: str) -> str:
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


@st.cache_data(show_spinner=False)
def _load_cached_sample() -> pd.DataFrame:
    return enrich_jobs_with_skills(load_sample_jobs(SAMPLE_CSV_PATH))


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_cached_adzuna(
    app_id: str,
    app_key: str,
    query: str,
    country: str,
    location: str,
    max_results: int,
    sort_by: str,
) -> pd.DataFrame:
    raw = fetch_jobs(
        app_id=app_id,
        app_key=app_key,
        query=query,
        country=country,
        location=location,
        max_results=max_results,
        sort_by=sort_by,
    )
    return enrich_jobs_with_skills(raw)


def _init_state() -> None:
    if "jobs_df" not in st.session_state:
        st.session_state["jobs_df"] = _load_cached_sample()
        st.session_state["data_source_label"] = "Sample Dataset (Illustrative Demo)"
        st.session_state["country_code"] = "in"
    if "resume_text" not in st.session_state:
        st.session_state["resume_text"] = ""
    if "resume_source" not in st.session_state:
        st.session_state["resume_source"] = ""


_init_state()

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("## ⚙️ Data & Filters")
    source_mode = st.radio(
        "Job Data Source",
        options=["Sample Dataset (Demo)", "Live Adzuna API", "Upload CSV"],
        index=0,
        help="Start instantly with the bundled sample dataset, fetch live listings from Adzuna, or upload your own CSV.",
    )

    if source_mode == "Sample Dataset (Demo)":
        if st.button("Reload Sample Dataset", use_container_width=True):
            st.session_state["jobs_df"] = _load_cached_sample()
            st.session_state["data_source_label"] = "Sample Dataset (Illustrative Demo)"
            st.session_state["country_code"] = "in"
            st.success("Loaded 60 illustrative job listings.")

    elif source_mode == "Live Adzuna API":
        secret_id = _get_secret("adzuna_app_id")
        secret_key = _get_secret("adzuna_app_key")

        with st.expander("API Credentials", expanded=not (secret_id and secret_key)):
            app_id_input = st.text_input(
                "Adzuna App ID",
                value=secret_id,
                type="password",
                help="Stored automatically if configured in `.streamlit/secrets.toml`.",
            )
            app_key_input = st.text_input(
                "Adzuna App Key",
                value=secret_key,
                type="password",
                help="Register free at https://developer.adzuna.com/",
            )

        country_code = st.selectbox(
            "Country",
            options=list(SUPPORTED_COUNTRIES.keys()),
            format_func=lambda c: f"{SUPPORTED_COUNTRIES[c][0]} ({c.upper()})",
            index=0,
        )
        preset_role = st.selectbox(
            "Role Preset",
            options=DEFAULT_ROLE_QUERIES + ["Custom Keyword"],
            index=0,
        )
        if preset_role == "Custom Keyword":
            query = st.text_input("Search Keyword", value="Data Analyst")
        else:
            query = st.text_input("Search Keyword", value=preset_role)
        api_location = st.text_input("Location Filter (optional)", placeholder="e.g., Bengaluru")
        max_results = st.slider("Max Listings", min_value=20, max_value=250, value=100, step=10)
        sort_by = st.selectbox("Sort By", options=["relevance", "date", "salary"], index=0)

        if st.button("Fetch Live Jobs", type="primary", use_container_width=True):
            with st.spinner("Fetching live listings from Adzuna..."):
                try:
                    live_df = _fetch_cached_adzuna(
                        app_id_input,
                        app_key_input,
                        query,
                        country_code,
                        api_location,
                        max_results,
                        sort_by,
                    )
                    if live_df.empty:
                        st.warning("No listings returned for that search. Try a broader keyword or location.")
                    else:
                        st.session_state["jobs_df"] = live_df
                        st.session_state["data_source_label"] = (
                            f"Adzuna Live • '{query}' ({SUPPORTED_COUNTRIES[country_code][0]})"
                        )
                        st.session_state["country_code"] = country_code
                        st.success(f"Fetched {len(live_df)} unique job listings.")
                except AdzunaAPIError as exc:
                    st.error(str(exc))

    else:
        uploaded_csv = st.file_uploader("Upload Jobs CSV", type=["csv"])
        csv_country = st.selectbox(
            "Salary Currency",
            options=list(SUPPORTED_COUNTRIES.keys()),
            format_func=lambda c: f"{SUPPORTED_COUNTRIES[c][0]} ({SUPPORTED_COUNTRIES[c][1]})",
            index=0,
        )
        st.caption("Expected columns: `title`, `company`, `location`, `description` (+ optional `salary_min`, `salary_max`, `url`).")
        if uploaded_csv is not None and st.button("Load Uploaded CSV", type="primary", use_container_width=True):
            try:
                raw_csv = pd.read_csv(uploaded_csv)
                cleaned_csv = enrich_jobs_with_skills(clean_jobs_dataframe(raw_csv))
                st.session_state["jobs_df"] = cleaned_csv
                st.session_state["data_source_label"] = f"Custom CSV • {uploaded_csv.name}"
                st.session_state["country_code"] = csv_country
                st.success(f"Loaded {len(cleaned_csv)} listings.")
            except Exception as exc:
                st.error(f"Could not parse CSV: {exc}")

    st.divider()
    st.markdown("### 🔎 Market Filters")
    raw_jobs: pd.DataFrame = st.session_state["jobs_df"]
    role_filter = st.text_input(
        "Filter by Title / Keyword",
        placeholder="e.g., Analyst, AI, Engineer",
    )
    all_locations = sorted(raw_jobs["location"].dropna().unique().tolist()) if not raw_jobs.empty else []
    selected_locations = st.multiselect("Locations", options=all_locations, default=[])
    salary_only = st.checkbox("Only listings with advertised salary", value=False)
    top_n_skills = st.slider("Top N Market Skills for Comparison", min_value=5, max_value=25, value=12, step=1)

    st.divider()
    st.caption(f"**NLP Engine:** {get_nlp_backend()}")
    st.caption(f"**Matcher:** {get_similarity_backend()}")
    st.caption("Note: API snippets may be truncated, so skill frequencies reflect the available listing text.")

# --- Apply Filters ---
filtered_df = raw_jobs.copy()
if not filtered_df.empty:
    if role_filter.strip():
        kw = role_filter.strip().lower()
        mask = (
            filtered_df["title"].str.lower().str.contains(kw, na=False)
            | filtered_df["description"].str.lower().str.contains(kw, na=False)
        )
        filtered_df = filtered_df[mask]
    if selected_locations:
        filtered_df = filtered_df[filtered_df["location"].isin(selected_locations)]
    if salary_only:
        filtered_df = filtered_df[pd.to_numeric(filtered_df["salary_mid"], errors="coerce").notna()]
    filtered_df = filtered_df.reset_index(drop=True)

currency = SUPPORTED_COUNTRIES.get(st.session_state.get("country_code", "in"), ("India", "₹"))[1]
summary = compute_market_summary(filtered_df)
skill_demand_df = compute_skill_demand(filtered_df)

# --- Hero Header ---
st.markdown(
    f"""
    <div class="hero-card">
        <h1>Job Market Skill-Gap Analyzer</h1>
        <p>NLP-powered career intelligence platform that analyzes employer skill demand, benchmarks your résumé, identifies missing capabilities, builds a prioritized learning roadmap, and ranks best-fit roles.</p>
        <div class="hero-badges">
            <span class="hero-badge">Source: {html.escape(st.session_state['data_source_label'])}</span>
            <span class="hero-badge">{summary['total_jobs']} Active Listings</span>
            <span class="hero-badge">{html.escape(get_nlp_backend())}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered_df.empty:
    st.warning("No job listings match your current filters. Clear a filter in the sidebar or load a dataset.")
    st.stop()

# Compute résumé analysis globally so all tabs stay synchronized
resume_text = st.session_state.get("resume_text", "")
resume_skills = extract_resume_skills(resume_text) if resume_text else []
gap_result = compare_resume_to_market(resume_skills, skill_demand_df, top_n=top_n_skills)

tab_market, tab_resume, tab_roadmap, tab_matches = st.tabs(
    [
        "📊 Market Intelligence",
        "📄 Résumé Skill-Gap",
        "🗺️ Learning Roadmap",
        "🎯 Job Matches",
    ]
)

# ==============================================================================
# TAB 1: MARKET INTELLIGENCE
# ==============================================================================
with tab_market:
    if "Sample Dataset" in st.session_state["data_source_label"]:
        st.info(
            "You are viewing **illustrative demo listings** (`data/sample_jobs.csv`). "
            "Switch to **Live Adzuna API** in the sidebar to analyze real-time job postings.",
            icon="ℹ️",
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _render_kpi("Job Listings", f"{summary['total_jobs']:,}", "After active filters")
    with c2:
        _render_kpi("Unique Skills", f"{summary['unique_skills']:,}", "Extracted via NLP")
    with c3:
        _render_kpi("Companies", f"{summary['companies_count']:,}", f"Across {summary['locations_count']} locations")
    with c4:
        _render_kpi(
            "Median Salary",
            format_salary(summary["median_salary"], currency),
            f"Mean: {format_salary(summary['mean_salary'], currency)}",
        )
    with c5:
        _render_kpi(
            "Salary Disclosed",
            f"{summary['salary_disclosure_pct']:.0f}%",
            f"{summary['salary_listings']} of {summary['total_jobs']} listings",
        )

    st.markdown("")
    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        st.subheader("Most Demanded Skills")
        if not skill_demand_df.empty:
            chart_df = skill_demand_df.head(min(18, len(skill_demand_df))).copy()
            chart_df = chart_df.sort_values(by=["count", "display_name"], ascending=[True, False])
            chart_df["salary_label"] = chart_df["median_salary"].map(lambda v: format_salary(v, currency))
            fig_skills = px.bar(
                chart_df,
                x="count",
                y="display_name",
                color="category",
                orientation="h",
                text="percentage",
                color_discrete_map=CATEGORY_COLORS,
                custom_data=["percentage", "category", "salary_label"],
                labels={"count": "Job Listings Mentioning Skill", "display_name": "", "category": "Category"},
            )
            fig_skills.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Listings: %{x} (%{customdata[0]:.1f}%)<br>"
                    "Category: %{customdata[1]}<br>"
                    "Median Salary: %{customdata[2]}<extra></extra>"
                ),
            )
            fig_skills.update_layout(
                height=500,
                margin=dict(l=10, r=40, t=15, b=20),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
                xaxis=dict(gridcolor="#F1F5F9", rangemode="tozero"),
            )
            st.plotly_chart(fig_skills, use_container_width=True)
        else:
            st.info("No cataloged skills detected in the filtered listings.")

    with col_right:
        st.subheader("Advertised Salary Distribution")
        sal_df = filtered_df[pd.to_numeric(filtered_df["salary_mid"], errors="coerce").notna()].copy()
        if not sal_df.empty:
            sal_df["salary_mid"] = pd.to_numeric(sal_df["salary_mid"], errors="coerce")
            scale = 100_000.0 if currency == "₹" else 1_000.0
            unit_label = f"Salary Midpoint ({currency} Lakhs)" if currency == "₹" else f"Salary Midpoint ({currency} Thousands)"
            sal_df["sal_scaled"] = sal_df["salary_mid"] / scale
            median_scaled = float(sal_df["sal_scaled"].median())

            fig_sal = px.histogram(
                sal_df,
                x="sal_scaled",
                nbins=min(18, max(6, len(sal_df) // 3)),
                color_discrete_sequence=["#2563EB"],
                labels={"sal_scaled": unit_label, "count": "Listings"},
            )
            fig_sal.add_vline(
                x=median_scaled,
                line_dash="dash",
                line_color="#EF4444",
                line_width=2,
                annotation_text=f"Median: {format_salary(summary['median_salary'], currency)}",
                annotation_position="top right",
            )
            fig_sal.update_layout(
                height=245,
                margin=dict(l=10, r=15, t=25, b=15),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                yaxis=dict(gridcolor="#F1F5F9", title="Listings"),
                xaxis=dict(gridcolor="#F1F5F9"),
                bargap=0.08,
            )
            st.plotly_chart(fig_sal, use_container_width=True)
        else:
            st.info("No advertised salary values available for the current filter.")

        st.subheader("Median Salary by Top Skill")
        sal_skill_df = skill_demand_df.dropna(subset=["median_salary"]).head(10).copy()
        if not sal_skill_df.empty:
            scale = 100_000.0 if currency == "₹" else 1_000.0
            sal_skill_df["sal_scaled"] = sal_skill_df["median_salary"] / scale
            sal_skill_df = sal_skill_df.sort_values("sal_scaled", ascending=True)
            sal_skill_df["sal_label"] = sal_skill_df["median_salary"].map(lambda v: format_salary(v, currency))
            fig_sal_skill = px.bar(
                sal_skill_df,
                x="sal_scaled",
                y="display_name",
                orientation="h",
                text="sal_label",
                color_discrete_sequence=["#0EA5E9"],
                labels={"sal_scaled": f"Median Salary ({'Lakhs' if currency == '₹' else 'K'})", "display_name": ""},
            )
            fig_sal_skill.update_traces(textposition="outside")
            fig_sal_skill.update_layout(
                height=230,
                margin=dict(l=10, r=45, t=10, b=15),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                xaxis=dict(gridcolor="#F1F5F9"),
            )
            st.plotly_chart(fig_sal_skill, use_container_width=True)

    col_comp, col_loc, col_heat = st.columns([1.0, 1.0, 1.25], gap="large")
    with col_comp:
        st.subheader("Top Hiring Companies")
        comp_df = (
            filtered_df["company"].value_counts().head(10).rename_axis("company").reset_index(name="listings")
            .sort_values("listings", ascending=True)
        )
        fig_comp = px.bar(
            comp_df,
            x="listings",
            y="company",
            orientation="h",
            text="listings",
            color_discrete_sequence=["#334155"],
            labels={"listings": "Listings", "company": ""},
        )
        fig_comp.update_traces(textposition="outside")
        fig_comp.update_layout(
            height=330,
            margin=dict(l=10, r=25, t=10, b=15),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            xaxis=dict(gridcolor="#F1F5F9"),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with col_loc:
        st.subheader("Listings by Location")
        loc_df = (
            filtered_df["location"].value_counts().head(10).rename_axis("location").reset_index(name="listings")
            .sort_values("listings", ascending=True)
        )
        fig_loc = px.bar(
            loc_df,
            x="listings",
            y="location",
            orientation="h",
            text="listings",
            color_discrete_sequence=["#14B8A6"],
            labels={"listings": "Listings", "location": ""},
        )
        fig_loc.update_traces(textposition="outside")
        fig_loc.update_layout(
            height=330,
            margin=dict(l=10, r=25, t=10, b=15),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            xaxis=dict(gridcolor="#F1F5F9"),
        )
        st.plotly_chart(fig_loc, use_container_width=True)

    with col_heat:
        st.subheader("Skill Co-Occurrence Matrix")
        cooc_df = compute_skill_cooccurrence(filtered_df, top_n=10)
        if not cooc_df.empty and len(cooc_df) >= 2:
            fig_heat = px.imshow(
                cooc_df,
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig_heat.update_layout(
                height=330,
                margin=dict(l=10, r=10, t=10, b=10),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("Need at least 2 extracted skills to plot co-occurrence.")

    st.subheader("Job Listings Explorer")
    display_df = filtered_df[
        ["title", "company", "location", "salary_mid", "category", "skills_display", "created", "url"]
    ].copy()
    display_df["salary_fmt"] = display_df["salary_mid"].map(lambda v: format_salary(v, currency))
    display_df["posted"] = pd.to_datetime(display_df["created"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d").fillna("—")
    table_view = display_df[["title", "company", "location", "salary_fmt", "category", "skills_display", "posted", "url"]].rename(
        columns={
            "title": "Job Title",
            "company": "Company",
            "location": "Location",
            "salary_fmt": "Est. Salary",
            "category": "Category",
            "skills_display": "Extracted Skills",
            "posted": "Posted",
            "url": "Listing Link",
        }
    )
    st.dataframe(
        table_view,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Listing Link": st.column_config.LinkColumn("Listing Link", display_text="Open ↗"),
        },
    )
    export_csv = filtered_df.drop(columns=["skills"], errors="ignore").to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Analyzed Jobs CSV",
        data=export_csv,
        file_name="analyzed_job_listings.csv",
        mime="text/csv",
    )


# ==============================================================================
# TAB 2: RÉSUMÉ SKILL-GAP ANALYSIS
# ==============================================================================
with tab_resume:
    up_col, demo_col = st.columns([2.2, 1.0], gap="large")
    with up_col:
        uploaded_resume = st.file_uploader(
            "Upload your résumé (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt"],
            help="Files are processed locally in memory and never persisted.",
        )
        if uploaded_resume is not None:
            file_tag = f"{uploaded_resume.name}:{uploaded_resume.size}"
            if st.session_state.get("resume_source") != file_tag:
                try:
                    extracted = extract_text_from_upload(uploaded_resume)
                    st.session_state["resume_text"] = extracted
                    st.session_state["resume_source"] = file_tag
                    st.success(f"Parsed résumé: **{uploaded_resume.name}**")
                    st.rerun()
                except ResumeParseError as exc:
                    st.error(str(exc))

    with demo_col:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            if st.button("✨ Try Sample Résumé", use_container_width=True):
                st.session_state["resume_text"] = SAMPLE_RESUME_TEXT
                st.session_state["resume_source"] = "Sample Data Analyst Résumé"
                st.rerun()
        with b2:
            if st.button("Clear Résumé", use_container_width=True, disabled=not bool(resume_text)):
                st.session_state["resume_text"] = ""
                st.session_state["resume_source"] = ""
                st.rerun()

    if not resume_text:
        st.info(
            "Upload a **PDF, DOCX, or TXT** résumé above — or click **✨ Try Sample Résumé** — "
            "to benchmark your skills against the current job market.",
            icon="📄",
        )
    else:
        st.caption(
            f"Active résumé: **{st.session_state.get('resume_source', 'Uploaded').split(':')[0]}** · "
            "Dictionary-based matching estimates keyword coverage, not depth of proficiency."
        )
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            _render_kpi(
                "Skill Coverage",
                f"{gap_result['skill_coverage_pct']:.1f}%",
                f"{len(gap_result['matched_skills'])} / {len(gap_result['market_skills'])} top market skills",
            )
        with k2:
            _render_kpi(
                "Demand-Weighted Readiness",
                f"{gap_result['demand_weighted_readiness_pct']:.1f}%",
                "Weighted by posting frequency",
            )
        with k3:
            _render_kpi("Matched Skills", f"{len(gap_result['matched_skills'])}", "Ready to highlight")
        with k4:
            _render_kpi("Missing Skills", f"{len(gap_result['missing_skills'])}", "Prioritized in Roadmap tab")

        st.markdown("")
        r_left, r_right = st.columns([1.05, 1.15], gap="large")
        with r_left:
            st.subheader("Skill Category Radar")
            radar_df = gap_result["category_radar_df"]
            if not radar_df.empty and len(radar_df) >= 3:
                categories = radar_df["category"].tolist()
                cand_vals = radar_df["candidate_score"].tolist()
                mkt_vals = radar_df["market_score"].tolist()

                fig_radar = go.Figure()
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=mkt_vals + [mkt_vals[0]],
                        theta=categories + [categories[0]],
                        fill="toself",
                        fillcolor="rgba(148, 163, 184, 0.18)",
                        line=dict(color="#64748B", dash="dash", width=2),
                        name="Market Target (100%)",
                    )
                )
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=cand_vals + [cand_vals[0]],
                        theta=categories + [categories[0]],
                        fill="toself",
                        fillcolor="rgba(37, 99, 235, 0.25)",
                        line=dict(color="#2563EB", width=2.5),
                        name="Your Coverage",
                    )
                )
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%", gridcolor="#E2E8F0"),
                        angularaxis=dict(gridcolor="#E2E8F0"),
                    ),
                    height=390,
                    margin=dict(l=45, r=45, t=30, b=30),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_radar, use_container_width=True)
            else:
                st.info("Select a broader skill range (Top N) to display at least 3 categories on the radar chart.")

        with r_right:
            st.subheader(f"Top {len(gap_result['market_skills'])} Market Skills: You vs Market")
            comp_df = gap_result["comparison_df"].copy()
            if not comp_df.empty:
                comp_df = comp_df.sort_values(by=["percentage", "display_name"], ascending=[True, False])
                fig_gap = px.bar(
                    comp_df,
                    x="percentage",
                    y="display_name",
                    color="status",
                    orientation="h",
                    text="percentage",
                    color_discrete_map={"Matched": "#10B981", "Missing": "#EF4444"},
                    labels={"percentage": "% of Job Listings Requiring Skill", "display_name": "", "status": "Status"},
                )
                fig_gap.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_gap.update_layout(
                    height=390,
                    margin=dict(l=10, r=40, t=20, b=20),
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
                    xaxis=dict(gridcolor="#F1F5F9", rangemode="tozero"),
                )
                st.plotly_chart(fig_gap, use_container_width=True)

        p1, p2, p3 = st.columns(3, gap="medium")
        with p1:
            st.markdown('<div class="section-card"><strong>✅ Matched Market Skills</strong>', unsafe_allow_html=True)
            _render_pills(gap_result["matched_skills"], variant="match")
            st.markdown("</div>", unsafe_allow_html=True)
        with p2:
            st.markdown('<div class="section-card"><strong>⚠️ Missing Market Skills</strong>', unsafe_allow_html=True)
            _render_pills(gap_result["missing_skills"], variant="miss")
            st.markdown("</div>", unsafe_allow_html=True)
        with p3:
            st.markdown('<div class="section-card"><strong>💡 Additional Résumé Skills</strong>', unsafe_allow_html=True)
            _render_pills(gap_result["bonus_skills"], variant="bonus")
            st.markdown("</div>", unsafe_allow_html=True)

        hints = gap_result["related_skill_hints"]
        if hints:
            with st.expander(f"🔗 Transferable Skill Insights ({len(hints)} related matches detected)", expanded=True):
                for h in hints[:8]:
                    st.markdown(f"- **{h['candidate_skill']} → {h['missing_skill']}**: {h['note']}")

        with st.expander("Preview Extracted Résumé Text"):
            st.text_area("Extracted Text", value=resume_text, height=220, label_visibility="collapsed")


# ==============================================================================
# TAB 3: PERSONALIZED LEARNING ROADMAP
# ==============================================================================
with tab_roadmap:
    if not resume_text:
        st.info(
            "Upload your résumé (or load the sample résumé) in the **📄 Résumé Skill-Gap** tab "
            "to generate a personalized, demand-prioritized learning roadmap.",
            icon="🗺️",
        )
    else:
        cfg_a, cfg_b = st.columns([1.4, 1.0])
        with cfg_a:
            target_role = st.text_input(
                "Target Role Label (for export header)",
                value=role_filter.strip() or "Data Analyst / AI Engineer",
            )
        with cfg_b:
            hours_per_day = st.slider(
                "Daily Study Pace (hours/day)",
                min_value=0.5,
                max_value=6.0,
                value=2.0,
                step=0.5,
            )

        roadmap_df = generate_learning_roadmap(gap_result["missing_demand_df"], hours_per_day=hours_per_day)

        if roadmap_df.empty:
            st.success("🎉 Outstanding! Your résumé already matches every skill in the selected Top-N market benchmark.")
        else:
            total_days = int(roadmap_df["end_day"].max())
            total_hours = float(roadmap_df["estimated_hours"].sum())
            high_count = int((roadmap_df["priority"] == "High").sum())

            rk1, rk2, rk3, rk4 = st.columns(4)
            with rk1:
                _render_kpi("Skills to Learn", f"{len(roadmap_df)}", f"{high_count} high priority")
            with rk2:
                _render_kpi("Total Timeline", f"{total_days} days", f"~{(total_days / 7):.1f} weeks at {hours_per_day:.1f}h/day")
            with rk3:
                _render_kpi("Estimated Effort", f"{total_hours:.0f} hrs", "Includes mini-projects")
            with rk4:
                _render_kpi("Projected Coverage", "100%", f"Up from {gap_result['skill_coverage_pct']:.1f}%")

            st.markdown("")
            st.subheader("Sprint Timeline")
            timeline_df = roadmap_df.copy()
            timeline_df["duration_len"] = timeline_df["end_day"] - timeline_df["start_day"] + 1
            timeline_df = timeline_df.iloc[::-1].reset_index(drop=True)

            fig_time = go.Figure()
            priority_colors = {"High": "#EF4444", "Medium": "#F59E0B", "Foundation": "#2563EB"}
            for prio in ("High", "Medium", "Foundation"):
                sub = timeline_df[timeline_df["priority"] == prio]
                if sub.empty:
                    continue
                fig_time.add_trace(
                    go.Bar(
                        y=sub["display_name"],
                        x=sub["duration_len"],
                        base=sub["start_day"] - 1,
                        orientation="h",
                        name=f"{prio} Priority",
                        marker_color=priority_colors[prio],
                        customdata=sub[["start_day", "end_day", "estimated_hours", "market_demand_pct"]],
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Days %{customdata[0]}–%{customdata[1]} (%{x}d)<br>"
                            "Effort: %{customdata[2]:.0f} hrs<br>"
                            "Market Demand: %{customdata[3]:.1f}%<extra></extra>"
                        ),
                        text=[f"Day {s}–{e}" for s, e in zip(sub["start_day"], sub["end_day"])],
                        textposition="auto",
                    )
                )
            fig_time.update_layout(
                barmode="stack",
                height=max(260, 42 * len(roadmap_df) + 80),
                margin=dict(l=10, r=20, t=20, b=30),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                xaxis=dict(title="Study Day", gridcolor="#F1F5F9", dtick=max(2, total_days // 10)),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_time, use_container_width=True)

            st.subheader("Prioritized Resources & Mini-Projects")
            view_roadmap = roadmap_df[
                [
                    "priority_rank",
                    "priority",
                    "display_name",
                    "market_demand_pct",
                    "week_label",
                    "duration_days",
                    "difficulty",
                    "resource_name",
                    "resource_url",
                    "project_idea",
                ]
            ].rename(
                columns={
                    "priority_rank": "#",
                    "priority": "Priority",
                    "display_name": "Skill",
                    "market_demand_pct": "Demand %",
                    "week_label": "Sprint",
                    "duration_days": "Days",
                    "difficulty": "Level",
                    "resource_name": "Resource",
                    "resource_url": "Link",
                    "project_idea": "Portfolio Project",
                }
            )
            st.dataframe(
                view_roadmap,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Demand %": st.column_config.NumberColumn(format="%.1f%%"),
                    "Link": st.column_config.LinkColumn("Link", display_text="Open Course ↗"),
                },
            )

            md_plan = roadmap_to_markdown(
                roadmap_df,
                target_role=target_role,
                coverage_pct=gap_result["skill_coverage_pct"],
                matched_skills=gap_result["matched_skills"],
                hours_per_day=hours_per_day,
            )
            dl1, dl2 = st.columns([1, 1])
            with dl1:
                st.download_button(
                    "⬇️ Download Learning Plan (Markdown)",
                    data=md_plan.encode("utf-8"),
                    file_name="learning_roadmap.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    "⬇️ Download Learning Plan (CSV)",
                    data=roadmap_to_csv_bytes(roadmap_df),
                    file_name="learning_roadmap.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# ==============================================================================
# TAB 4: RECOMMENDED JOB MATCHES
# ==============================================================================
with tab_matches:
    if not resume_text:
        st.info(
            "Upload your résumé (or load the sample résumé) in the **📄 Résumé Skill-Gap** tab "
            "to rank the best-matching job listings.",
            icon="🎯",
        )
    else:
        top_k = st.slider("Number of Recommended Roles", min_value=5, max_value=20, value=8, step=1)
        ranked_jobs = recommend_jobs(filtered_df, resume_skills, resume_text=resume_text, top_k=top_k)

        st.caption(
            f"Ranking uses **{get_similarity_backend()}** combining job skill overlap (72%) "
            "with text similarity between your résumé and each job description (28%)."
        )

        for _, row in ranked_jobs.iterrows():
            sal_text = format_salary(row["salary_mid"], currency)
            link_html = (
                f'<a href="{html.escape(str(row["url"]))}" target="_blank" '
                f'style="color:#2563EB;font-weight:600;text-decoration:none;">View Listing ↗</a>'
                if row["url"]
                else ""
            )
            matched_html = " ".join(
                f'<span class="pill pill-match">{html.escape(s)}</span>' for s in row["matched_skills"]
            ) or '<span style="color:#64748B;font-size:0.82rem;">None</span>'
            missing_html = " ".join(
                f'<span class="pill pill-miss">{html.escape(s)}</span>' for s in row["missing_skills"][:6]
            ) or '<span style="color:#166534;font-size:0.82rem;font-weight:600;">Full skill match!</span>'

            st.markdown(
                f"""
                <div class="job-card">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;">
                        <div>
                            <div class="job-title">{html.escape(str(row['title']))}</div>
                            <div class="job-meta">{html.escape(str(row['company']))} · {html.escape(str(row['location']))} · {html.escape(sal_text)}</div>
                        </div>
                        <div class="match-badge">{row['match_score']:.1f}% Match</div>
                    </div>
                    <div style="font-size:0.83rem;color:#334155;margin-bottom:0.55rem;">
                        {html.escape(str(row['description'])[:240])}{'...' if len(str(row['description'])) > 240 else ''}
                    </div>
                    <div style="font-size:0.78rem;color:#475569;margin-bottom:0.25rem;">
                        <strong>Matched ({row['matched_count']}/{row['total_job_skills']}):</strong> {matched_html}
                    </div>
                    <div style="font-size:0.78rem;color:#475569;margin-bottom:0.4rem;">
                        <strong>Gap:</strong> {missing_html}
                    </div>
                    <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.78rem;color:#64748B;">
                        <span>Skill Overlap: {row['skill_overlap_pct']:.0f}% · Text Similarity: {row['text_similarity_pct']:.0f}%</span>
                        {link_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.markdown(
    '<div class="footer-note">Job Market Skill-Gap Analyzer · Built with Python, spaCy, Plotly, Pandas & Streamlit</div>',
    unsafe_allow_html=True,
)
