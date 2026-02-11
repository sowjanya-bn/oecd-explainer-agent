from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def find_latest_demo_batch(runs_dir: Path) -> Path:
    candidates = sorted(runs_dir.glob("demo_batch_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No demo_batch_*.json files found in {runs_dir}")
    return candidates[-1]


def safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def format_md(batch: List[Dict[str, Any]], title: str, source_file: str) -> str:
    lines: List[str] = []
    lines.append(f"# {title}\n")
    lines.append(f"Source batch: `{source_file}`\n")

    # Quick summary stats
    conf_counts = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
    for rec in batch:
        conf = safe_get(rec, ["output", "decision_card", "confidence"], "unknown")
        if conf not in conf_counts:
            conf_counts["unknown"] += 1
        else:
            conf_counts[conf] += 1

    lines.append("## Summary\n")
    lines.append(f"- Total questions: {len(batch)}")
    lines.append(f"- High confidence: {conf_counts['high']}")
    lines.append(f"- Medium confidence: {conf_counts['medium']}")
    lines.append(f"- Low confidence: {conf_counts['low']}\n")

    lines.append("## Results\n")

    for i, rec in enumerate(batch, start=1):
        q = rec.get("question", "").strip()
        answer = safe_get(rec, ["output", "answer"], "").strip()
        dc = safe_get(rec, ["output", "decision_card"], {}) or {}

        conf = dc.get("confidence", "unknown")
        evidence = dc.get("evidence_used", []) or []
        limits = dc.get("limits", []) or []
        assumptions = dc.get("assumptions", []) or []
        next_q = dc.get("next_question", None)

        # Evidence titles only (keeps report compact)
        evidence_titles: List[str] = []
        for ev in evidence:
            title_ev = ev.get("title") or ev.get("exhibit_id") or "unknown"
            evidence_titles.append(str(title_ev).strip())

        lines.append(f"### {i}. {q}\n")
        lines.append(f"**Confidence:** {conf}\n")

        if answer:
            lines.append("**Answer:**")
            lines.append(answer)
            lines.append("")  # blank line

        if evidence_titles:
            lines.append("**Evidence used:**")
            for t in evidence_titles:
                lines.append(f"- {t}")
            lines.append("")

        if assumptions:
            lines.append("**Assumptions:**")
            for a in assumptions:
                lines.append(f"- {a}")
            lines.append("")

        if limits:
            lines.append("**Limits:**")
            for l in limits:
                lines.append(f"- {l}")
            lines.append("")

        if next_q:
            lines.append("**Follow-up question:**")
            lines.append(str(next_q).strip())
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(batch_path_str: Optional[str] = None) -> None:
    root = Path(__file__).resolve().parents[1]
    runs_dir = root / "runs"

    batch_path = Path(batch_path_str) if batch_path_str else find_latest_demo_batch(runs_dir)
    if not batch_path.exists():
        raise FileNotFoundError(f"Batch file not found: {batch_path}")

    batch = json.loads(batch_path.read_text(encoding="utf-8"))
    if not isinstance(batch, list):
        raise ValueError("Expected the batch JSON to be a list of records.")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = runs_dir / f"demo_report_{ts}.md"

    md = format_md(
        batch=batch,
        title="OECD Explainer Agent Demo Report",
        source_file=str(batch_path.name),
    )
    report_path.write_text(md, encoding="utf-8")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    import sys

    # Usage:
    #   python app/report_generator.py
    #   python app/report_generator.py runs/demo_batch_YYYYMMDD_HHMMSS.json
    batch_arg = sys.argv[1] if len(sys.argv) > 1 else None
    main(batch_arg)
