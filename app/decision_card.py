from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

# -------------------------
# Helpers to pull evidence from Markdown
# -------------------------

NORMATIVE_TRIGGERS = {
    "doom", "doomed", "apocalypse", "apocalyptic", "destroy", "destruction",
    "evil", "end", "wipe", "catastrophe", "catastrophic", "ruin", "enslave",
    "kill", "extinction", "existential"
}

import os
USE_BEDROCK = os.getenv("USE_BEDROCK", "0") == "1"



def is_normative_or_apocalyptic(question: str) -> bool:
    from prototype import tokenize
    q = set(tokenize(question))
    return len(q.intersection(NORMATIVE_TRIGGERS)) > 0


SECTION_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)

def extract_section(md: str, heading: str) -> str:
    """
    Returns the raw text under a '## {heading}' section up to the next '## ' heading.
    If not found, returns "".
    """
    # Find the heading line
    pattern = re.compile(rf"^##\s+{re.escape(heading)}\s*$", re.IGNORECASE | re.MULTILINE)
    m = pattern.search(md)
    if not m:
        return ""
    start = m.end()
    rest = md[start:]
    next_heading = SECTION_RE.search(rest)
    block = rest[: next_heading.start()] if next_heading else rest
    return block.strip()

def extract_bullets(section_text: str, max_bullets: int = 6) -> List[str]:
    """
    Extracts bullet lines beginning with '- '.
    """
    bullets = []
    for line in section_text.splitlines():
        line = line.strip()
        if line.startswith("- "):
            bullets.append(line[2:].strip())
        if len(bullets) >= max_bullets:
            break
    return bullets

def pick_evidence_snippets(md: str, question: str, max_snippets: int = 2) -> List[str]:
    """
    Evidence snippets come from Key points + Conditions and limits.
    We pick bullets that share tokens with the question.
    Falls back to first bullets if nothing matches.
    """
    from prototype import tokenize  # reuse tokenizer

    q_tokens = set(tokenize(question))
    key_points = extract_bullets(extract_section(md, "Key points"), max_bullets=8)
    limits = extract_bullets(extract_section(md, "Conditions and limits"), max_bullets=8)

    candidates = [("key_point", b) for b in key_points] + [("limit", b) for b in limits]

    scored: List[Tuple[int, str]] = []
    for _, text in candidates:
        t_tokens = set(tokenize(text))
        score = len(q_tokens.intersection(t_tokens))
        scored.append((score, text))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Choose the best-scoring snippets
    chosen = [t for s, t in scored if s > 0][:max_snippets]

    # Fallback if no overlap
    if not chosen:
        chosen = (key_points[:max_snippets] or limits[:max_snippets])[:max_snippets]

    return chosen


# -------------------------
# Decision Card + Answer
# -------------------------

@dataclass
class DecisionCard:
    confidence: str  # high|medium|low
    evidence_used: List[Dict]
    assumptions: List[str]
    limits: List[str]
    next_question: Optional[str] = None


def decide_answer_confidence(retrieval_conf: str, evidence_count: int, force_low: bool = False) -> str:
    if force_low:
        return "low"
    if retrieval_conf == "low":
        return "low"
    if retrieval_conf == "medium":
        return "medium"
    return "high" if evidence_count >= 2 else "medium"



def propose_clarification(question: str) -> str:
    return (
        "I cannot answer 'doom' directly from these OECD exhibits. "
        "Which aspect of AI are you asking about: productivity and growth, firm adoption barriers, skills and training, "
        "data governance, public sector use, or public perceptions of generative AI?"
    )

def build_bedrock_prompt(question: str, evidence_used: list[dict], limits: list[str]) -> str:
    ev_lines = []
    for ev in evidence_used:
        title = ev.get("title") or ev.get("exhibit_id") or "OECD exhibit"
        snippet = ev.get("snippet", "")
        ev_lines.append(f"- {title}: {snippet}")

    lim_lines = [f"- {l}" for l in limits if l]

    return (
        "You are an assistant that answers ONLY using the OECD evidence provided.\n"
        "Rules:\n"
        "1) Use only the evidence below. Do not add new facts.\n"
        "2) If evidence is insufficient, say so and ask one clarifying question.\n"
        "3) Keep the answer concise (3–6 sentences).\n\n"
        f"Question: {question}\n\n"
        "OECD evidence:\n"
        + "\n".join(ev_lines)
        + "\n\n"
        "Limits/caveats:\n"
        + ("\n".join(lim_lines) if lim_lines else "- The exhibits are limited and may not cover all contexts.")
    )



def grounded_answer_from_evidence(question: str, evidence_used: List[Dict]) -> str:
    """
    Deterministic answer for v1: a short synthesis from evidence snippets.
    Later, replace with Nova / LLM generation.
    """
    if not evidence_used:
        return "I do not have enough evidence in this mini-museum to answer that."

    # Build a compact response using snippets (paraphrase-lite, still grounded)
    lines = []
    lines.append("Based on the OECD exhibits in this mini-museum:")
    for ev in evidence_used:
        # Keep it short and readable
        lines.append(f"- {ev['snippet']}")
    lines.append("If you want a more precise answer, narrow the question to a specific context or group.")
    return "\n".join(lines)


def build_decision_output(
    question: str,
    retrieval_output: Dict,
    exhibit_md_by_id: Dict[str, str],
) -> Dict:
    """
    Takes output from retrieve() and builds:
    - answer
    - decision_card
    """
    results = retrieval_output.get("results", [])
    r_conf = retrieval_output.get("retrieval_confidence", "low")
    force_low = is_normative_or_apocalyptic(question)

    evidence_used: List[Dict] = []
    limits: List[str] = []
    assumptions: List[str] = []

    # Gather evidence snippets from up to top 2 exhibits (keeps it tight)
    max_exhibits_for_evidence = 1 if r_conf == "low" else 2
    for r in results[:max_exhibits_for_evidence]:
        ex_id = r["exhibit_id"]
        md = exhibit_md_by_id.get(ex_id, "")
        snippets = pick_evidence_snippets(md, question, max_snippets=2)

        for sn in snippets[:1]:  # one snippet per exhibit keeps Decision Card clean
            evidence_used.append(
                {
                    "exhibit_id": ex_id,
                    "title": r.get("title", ""),
                    "snippet": sn,
                    "why_used": "Matched the question focus via retrieved exhibit relevance.",
                    "score": r.get("score"),
                }
            )

        # add 1–2 explicit limits for the Decision Card
        limit_bullets = extract_bullets(extract_section(md, "Conditions and limits"), max_bullets=4)
        limits.extend(limit_bullets[:1])

    # Simple assumptions rule: if retrieval is medium, we note uncertainty
    if r_conf in {"medium", "low"}:
        assumptions.append("The question may require more specific context than the current exhibits provide.")

    # Determine answer confidence
    ans_conf = decide_answer_confidence(r_conf, evidence_count=len(evidence_used), force_low=force_low)

    next_q = None
    if ans_conf == "low":
        next_q = None
        evidence_used = []
    card = DecisionCard(
        confidence=ans_conf,
        evidence_used=evidence_used,
        assumptions=assumptions,
        limits=limits[:3],
        next_question=next_q,
    )

    print(">>> Dummy Log <<<")
    print(USE_BEDROCK)
    # Build the answer
    if ans_conf == "low":
        answer = propose_clarification(question)
    else:
        if USE_BEDROCK:
            print("in if USE_BEDROCK")
            try:
                from bedrock_client import BedrockTextGenerator
                gen = BedrockTextGenerator()
                prompt = build_bedrock_prompt(question, evidence_used, limits[:3])
                print(">>> Bedrock Prompt <<<")
                print(prompt)
                answer = gen.generate(prompt)
                print(">>> Bedrock Answer <<<")
                print(answer)
            except Exception as e:
                print(">>> Bedrock generation failed, falling back to deterministic answer <<<")
                print(f"Error: {e}")
                # Safe fallback to deterministic behaviour if Bedrock isn't available
                answer = grounded_answer_from_evidence(question, evidence_used)
        else:
            answer = grounded_answer_from_evidence(question, evidence_used)

    return {
        "answer": answer,
        "decision_card": {
            "confidence": card.confidence,
            "evidence_used": card.evidence_used,
            "assumptions": card.assumptions,
            "limits": card.limits,
            "next_question": card.next_question,
        },
    }
