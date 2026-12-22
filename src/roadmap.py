"""Automated, demand-prioritized learning roadmap generator and exporters."""

from __future__ import annotations

import math
from typing import Iterable

import pandas as pd

from src.skills_catalog import SKILL_CATALOG, get_skill_display_name


def _priority_label(rank_idx: int, percentage: float) -> str:
    if rank_idx < 3 or percentage >= 40.0:
        return "High"
    if rank_idx < 6 or percentage >= 20.0:
        return "Medium"
    return "Foundation"


def generate_learning_roadmap(
    missing_demand_df: pd.DataFrame,
    hours_per_day: float = 2.0,
) -> pd.DataFrame:
    """Create a sequenced learning roadmap from missing market-demanded skills."""
    columns = [
        "priority_rank",
        "priority",
        "skill",
        "display_name",
        "category",
        "market_demand_pct",
        "job_count",
        "difficulty",
        "duration_days",
        "estimated_hours",
        "start_day",
        "end_day",
        "week_label",
        "resource_name",
        "resource_url",
        "project_idea",
    ]
    if missing_demand_df is None or missing_demand_df.empty:
        return pd.DataFrame(columns=columns)

    pace = max(0.5, float(hours_per_day))
    # Default reference baseline is 2 hours/day when scaling curated durations
    pace_factor = 2.0 / pace

    sorted_df = missing_demand_df.sort_values(by=["count", "percentage"], ascending=[False, False]).reset_index(drop=True)

    rows = []
    current_day = 1
    for idx, row in sorted_df.iterrows():
        skill = str(row["skill"]).lower().strip()
        info = SKILL_CATALOG.get(skill)
        base_days = info.duration_days if info else 5
        base_hours = base_days * 2.0
        scaled_days = max(1, int(math.ceil(base_days * pace_factor)))
        end_day = current_day + scaled_days - 1
        week_num = ((current_day - 1) // 7) + 1
        pct = float(row.get("percentage", 0.0))

        rows.append(
            {
                "priority_rank": idx + 1,
                "priority": _priority_label(idx, pct),
                "skill": skill,
                "display_name": row.get("display_name") or get_skill_display_name(skill),
                "category": info.category if info else row.get("category", "General"),
                "market_demand_pct": round(pct, 1),
                "job_count": int(row.get("count", 0)),
                "difficulty": info.difficulty if info else "Intermediate",
                "duration_days": scaled_days,
                "estimated_hours": round(base_hours, 1),
                "start_day": current_day,
                "end_day": end_day,
                "week_label": f"Week {week_num}",
                "resource_name": info.resource_name if info else f"Official {get_skill_display_name(skill)} Docs",
                "resource_url": info.resource_url if info else "",
                "project_idea": (
                    info.project_idea
                    if info
                    else f"Build a small end-to-end portfolio project applying {get_skill_display_name(skill)} to job data."
                ),
            }
        )
        current_day = end_day + 1

    return pd.DataFrame(rows, columns=columns)


def roadmap_to_markdown(
    roadmap_df: pd.DataFrame,
    target_role: str = "Data Analyst / AI Engineer",
    coverage_pct: float = 0.0,
    matched_skills: Iterable[str] | None = None,
    hours_per_day: float = 2.0,
) -> str:
    """Export the generated roadmap as a clean, shareable Markdown plan."""
    matched_list = [get_skill_display_name(s) for s in (matched_skills or [])]
    lines = [
        f"# Personalized Learning Roadmap — {target_role}",
        "",
        f"- **Current Skill Coverage:** {coverage_pct:.1f}%",
        f"- **Study Pace:** {hours_per_day:.1f} hours/day",
        f"- **Matched Skills ({len(matched_list)}):** {', '.join(matched_list) if matched_list else 'None detected'}",
        "",
    ]

    if roadmap_df.empty:
        lines.append("Great news! You already cover all top market skills for the current filter.")
        return "\n".join(lines)

    total_days = int(roadmap_df["end_day"].max())
    total_hours = float(roadmap_df["estimated_hours"].sum())
    lines.extend(
        [
            f"- **Skills to Learn:** {len(roadmap_df)}",
            f"- **Estimated Timeline:** {total_days} days (~{total_hours:.0f} total study hours)",
            "",
            "## Prioritized Study Plan",
            "",
            "| # | Priority | Skill | Demand | Timeline | Resource | Portfolio Mini-Project |",
            "|---:|---|---|---:|---|---|---|",
        ]
    )

    for _, row in roadmap_df.iterrows():
        resource_cell = (
            f"[{row['resource_name']}]({row['resource_url']})"
            if row["resource_url"]
            else row["resource_name"]
        )
        lines.append(
            f"| {row['priority_rank']} | {row['priority']} | **{row['display_name']}** | "
            f"{row['market_demand_pct']:.1f}% | Days {row['start_day']}–{row['end_day']} ({row['duration_days']}d) | "
            f"{resource_cell} | {row['project_idea']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "*Generated by Job Market Skill-Gap Analyzer.*",
        ]
    )
    return "\n".join(lines)


def roadmap_to_csv_bytes(roadmap_df: pd.DataFrame) -> bytes:
    """Serialize roadmap DataFrame to UTF-8 CSV bytes for download."""
    return roadmap_df.to_csv(index=False).encode("utf-8")
