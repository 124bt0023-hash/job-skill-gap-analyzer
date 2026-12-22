# Job Market Skill-Gap Analyzer

An NLP-powered career intelligence web application that analyzes employer skill demand from real-world job listings, benchmarks candidate résumés, highlights missing capabilities, generates a prioritized learning roadmap, and recommends best-fit roles.

Built for **Data Analyst** and **AI Engineer** portfolios using Python, spaCy, Pandas, NumPy, Plotly, scikit-learn, and Streamlit.

---

## Features

- **Market Intelligence Dashboard**
  - Top-level KPIs: Total Listings, Unique Skills, Companies Analysed, Median Advertised Salary, and Salary Disclosure Rate.
  - Horizontal bar chart of the most demanded skills colored by category with median salary tooltips.
  - Advertised salary distribution histogram with median marker and median salary by top skill.
  - Top hiring companies, listings by location, and interactive **Skill Co-Occurrence Heatmap**.
  - Searchable job listings table with clickable links and analyzed CSV export.
- **Live Data Ingestion + Offline Demo Mode**
  - Connects to the [Adzuna Job Search API](https://developer.adzuna.com/) with automatic pagination, deduplication, HTML cleanup, and salary normalization (defaults to India `in`).
  - Also supports uploading custom CSV datasets or exploring immediately with the bundled illustrative dataset (`data/sample_jobs.csv`, 60 listings across Data Analyst, Data Scientist, AI Engineer, ML Engineer, Business Analyst, and Python Developer roles).
- **NLP Skill Extraction & Résumé Parsing**
  - Extracts 60+ canonical technical and professional skills (plus aliases such as `PowerBI`, `Postgres`, `GenAI`, `Retrieval Augmented Generation`, `k8s`, `sklearn`) using **spaCy `PhraseMatcher`** (with automatic regex fallback if spaCy is unavailable).
  - Supports **PDF** (`pypdf`), **DOCX** (`python-docx`, including tables), and **TXT** résumé uploads — plus a one-click **Try Sample Résumé** button.
  - Computes both exact **Skill Coverage %**:
    $$\text{Skill Coverage} = \frac{\text{Matched Skills}}{\text{Top-}N\text{ Market Skills}} \times 100$$
    and **Demand-Weighted Readiness %**, plus a **Plotly Radar Chart** comparing candidate coverage vs. market requirements across skill categories.
  - Flags **transferable/related skill hints** (e.g., *PyTorch → Deep Learning*, *Power BI → Tableau*).
- **Automated Prioritized Learning Roadmap**
  - Ranks missing skills by employer demand frequency, assigns priorities (`High`, `Medium`, `Foundation`), links reputable learning resources, and suggests concrete portfolio mini-projects.
  - Renders an interactive **Sprint Timeline** scaled to your daily study pace (`hours/day`).
  - Exports the plan as downloadable **Markdown (`.md`)** and **CSV (`.csv`)** files.
- **Hybrid Job Match Recommendations**
  - Scores and ranks listings by combining skill overlap (72%) with TF-IDF cosine similarity (28%) between your résumé and job descriptions.

---

## Project Structure

```text
job-market-skill-gap-analyzer/
├── app.py                        # Main Streamlit multi-tab dashboard
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── .gitignore                    # Excludes venvs, caches, and real secrets
├── .streamlit/
│   ├── config.toml               # Dashboard theme and server config
│   └── secrets.toml.example      # Adzuna API credential template
├── data/
│   └── sample_jobs.csv           # 60 illustrative job listings for offline demo
├── src/
│   ├── __init__.py
│   ├── adzuna.py                 # Adzuna API client, pagination, cleaning & normalization
│   ├── skills_catalog.py         # Skill taxonomy, aliases, relations, resources & projects
│   ├── analysis.py               # spaCy PhraseMatcher, market metrics, gap & match engine
│   ├── resume.py                 # PDF / DOCX / TXT résumé text extraction
│   └── roadmap.py                # Prioritized roadmap generator & MD/CSV exporters
└── tests/
    └── test_analysis.py          # Unit tests for core pipeline
```

---

## Quick Start (Local)

### 1. Create and activate a virtual environment

```powershell
python -m venv venv
venv\Scripts\activate
```

*(On macOS/Linux: `source venv/bin/activate`)*

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. (Optional) Configure Adzuna API credentials

1. Register a free application at [Adzuna Developer Portal](https://developer.adzuna.com/).
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
3. Add your credentials:

```toml
adzuna_app_id = "YOUR_ADZUNA_APP_ID"
adzuna_app_key = "YOUR_ADZUNA_APP_KEY"
```

> **Security:** `.streamlit/secrets.toml` is listed in `.gitignore`. Never commit real API keys to GitHub.

### 4. Run the Streamlit app

```powershell
streamlit run app.py
```

The dashboard opens in your browser and loads the sample dataset automatically so you can test every feature even without API credentials.

### 5. Run unit tests

```powershell
pytest -q
```

---

## Deploy to Streamlit Community Cloud

1. Push this folder to a public GitHub repository (confirm `.streamlit/secrets.toml` is **not** committed).
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app**.
3. Choose your repository, branch (`main`), and main file path (`app.py`).
4. Under **Advanced settings → Secrets**, paste:
   ```toml
   adzuna_app_id = "YOUR_ADZUNA_APP_ID"
   adzuna_app_key = "YOUR_ADZUNA_APP_KEY"
   ```
5. Click **Deploy**.

---

## Limitations & Notes

- **Sample data:** `data/sample_jobs.csv` contains illustrative demo records created for testing and UI exploration, not live API output.
- **API snippets:** Adzuna often returns truncated job description snippets, so extracted skill frequencies reflect the returned text rather than full vacancies.
- **Dictionary matching:** Skill coverage measures keyword presence against a curated taxonomy, not actual proficiency level.

---

## Recommended Next Upgrades

- **Semantic Embeddings:** Upgrade matching from TF-IDF to Sentence Transformers (`all-MiniLM-L6-v2`) for deeper synonym understanding.
- **LLM Roadmap Coach:** Add optional Gemini/OpenAI integration to tailor a 30-day study schedule and interview prep questions to a candidate's exact résumé.
- **Scheduled Snapshots & Trends:** Store daily Adzuna extracts in PostgreSQL/Supabase to track skill demand time-series trends and forecast emerging skills.
