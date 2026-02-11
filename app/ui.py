from pathlib import Path
import streamlit as st

from prototype import load_exhibits, load_exhibit_markdown_map, retrieve
from decision_card import build_decision_output
from run_logger import save_run


@st.cache_resource
def load_system():
    root = Path(__file__).resolve().parents[1]
    exhibits_dir = root / "data" / "oecd_exhibits"
    exhibits = load_exhibits(exhibits_dir)
    md_map = load_exhibit_markdown_map(exhibits_dir)
    return root, exhibits, md_map


st.set_page_config(page_title="OECD Explainer Agent", page_icon="🧾", layout="centered")
st.title("🧾 OECD Explainer Agent")
st.caption("Traceable Q&A over a small set of OECD AI explainers, with a Decision Card for evidence and limits.")

root, exhibits, md_map = load_system()

q = st.text_input("Ask a question", placeholder="e.g. Why do some firms struggle to adopt AI?")
ask = st.button("Ask", type="primary", disabled=not q.strip())

if ask:
    retrieval_out = retrieve(q, exhibits)
    out = build_decision_output(q, retrieval_out, md_map)

    st.subheader("Answer")
    st.write(out["answer"])

    st.subheader("Decision Card")
    dc = out["decision_card"]
    st.write(f"**Confidence:** {dc.get('confidence', 'unknown')}")

    with st.expander("Evidence used", expanded=False):
        evs = dc.get("evidence_used", []) or []
        if not evs:
            st.write("No evidence used for this response.")
        for ev in evs:
            st.markdown(f"**{ev.get('title', ev.get('exhibit_id',''))}**")
            st.markdown(f"- {ev.get('snippet','')}")
            score = ev.get("score", None)
            if score is not None:
                st.caption(f"Retrieval score: {score}")

    with st.expander("Assumptions", expanded=False):
        for a in (dc.get("assumptions", []) or []):
            st.markdown(f"- {a}")

    with st.expander("Limits", expanded=True):
        lims = dc.get("limits", []) or []
        if not lims:
            st.write("No limits listed.")
        for l in lims:
            st.markdown(f"- {l}")

    # Save the run (optional but nice)
    record = {"question": q, "retrieval": retrieval_out, "output": out}
    saved = save_run(record, root / "runs")
    st.caption(f"Saved run: {saved.name}")
