from pathlib import Path
from datetime import datetime, timezone
import json

from prototype import retrieve, load_exhibits, load_exhibit_markdown_map
from decision_card import build_decision_output
from run_logger import save_run


def load_questions(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip("- ").strip() for ln in lines if ln.strip().startswith("-")]


def run_demo():
    root = Path(__file__).resolve().parents[1]
    exhibits_dir = root / "data" / "oecd_exhibits"
    runs_dir = root / "runs"
    notes_dir = root / "notes"

    exhibits = load_exhibits(exhibits_dir)
    md_map = load_exhibit_markdown_map(exhibits_dir)
    questions = load_questions(notes_dir / "demo_questions.md")

    batch = []
    for q in questions:
        retrieval_out = retrieve(q, exhibits)
        out = build_decision_output(q, retrieval_out, md_map)

        record = {
            "question": q,
            "retrieval": retrieval_out,
            "output": out,
        }
        batch.append(record)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = runs_dir / f"demo_batch_{ts}.json"
    path.write_text(json.dumps(batch, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved demo batch to {path}")


if __name__ == "__main__":
    run_demo()
