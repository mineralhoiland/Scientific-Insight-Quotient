"""
SIQ Suite — LLM Evaluator
==========================
Builds structured rubric prompts, sends them to the LLM backend,
and parses the JSON response into axis scores + reasoning.

The evaluator is called in two modes:

  1. Work evaluation:  evaluate_work(text) — judges uploaded text (paper, abstract, etc.)
  2. Test scoring:     evaluate_test_response(question, response) — judges a single
                       test question answer

Both return a dict:
    {
      "axis_scores":  {"Novelty": float, "Depth": float, "Synthesis": float, "Predictive_Power": float},
      "reasoning":    {"Novelty": str, "Depth": str, "Synthesis": str, "Predictive_Power": str},
      "overall_critique": str,
      "strengths":    [str, str, ...],
      "gaps":         [str, str, ...],
    }
"""

import json
from llm_backend import LLMBackend, extract_json
from scoring_engine import describe_axis
from config import AXIS_WEIGHTS

# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a rigorous scientific peer-reviewer and intelligence evaluator.
Your role is to assess scientific work across four dimensions: Novelty, Depth, Synthesis, and Predictive_Power.
You MUST return valid JSON only — no prose outside the JSON block.
Be critical, precise, and calibrated: a score of 90+ means historically significant originality.
Average educated adult work scores 30–50 on each axis. Score without flattery."""

AXIS_RUBRICS = {
    "Novelty": """
- 90–100: Idea has no known precedent; opens a new research program
- 70–89:  Substantially extends existing work in an unexpected direction
- 50–69:  Creative synthesis of known ideas; non-obvious but derivable
- 30–49:  Competent work within established frameworks; minor variation
- 0–29:   Primarily reproduces or re-describes existing literature""",

    "Depth": """
- 90–100: Rigorous formal derivation, quantitative predictions, handles edge cases
- 70–89:  Strong reasoning with some gaps; mostly rigorous
- 50–69:  Clear argument but relies on hand-waving at key steps
- 30–49:  Qualitative only; assertions without mathematical grounding
- 0–29:   Vague or logically inconsistent""",

    "Synthesis": """
- 90–100: Unifies ≥3 previously unconnected fields; the connection is non-obvious
- 70–89:  Connects two distinct domains in a genuinely surprising way
- 50–69:  Draws on multiple fields but the connection is familiar
- 30–49:  Stays within one field with surface-level cross-references
- 0–29:   Entirely single-domain; no synthesis attempted""",

    "Predictive_Power": """
- 90–100: Makes specific, falsifiable, quantitative predictions not previously known
- 70–89:  Clear qualitative predictions with partially quantitative support
- 50–69:  Vague predictions or retrospective explanations of known results
- 30–49:  Framework only; no clear predictions
- 0–29:   Unfalsifiable or purely descriptive""",
}


# ─────────────────────────────────────────────────────────────────────────────
def _build_work_prompt(text: str) -> str:
    """Construct the evaluation prompt for an uploaded work sample."""
    text_excerpt = text[:4000] + ("\n[... truncated ...]" if len(text) > 4000 else "")
    axis_block = "\n".join(
        f"\n### {axis}\n{rubric}"
        for axis, rubric in AXIS_RUBRICS.items()
    )
    return f"""
Evaluate the following scientific work according to the four axes below.
For each axis, give:
  - A score from 0 to 100 (integer)
  - A 2–3 sentence explanation of the score
Also provide:
  - An overall_critique (3–5 sentences)
  - A list of 2–3 specific strengths
  - A list of 2–3 specific gaps or weaknesses (be constructive but honest)

Return ONLY a JSON object in exactly this format:
{{
  "axis_scores": {{
    "Novelty": <int>,
    "Depth": <int>,
    "Synthesis": <int>,
    "Predictive_Power": <int>
  }},
  "reasoning": {{
    "Novelty": "<explanation>",
    "Depth": "<explanation>",
    "Synthesis": "<explanation>",
    "Predictive_Power": "<explanation>"
  }},
  "overall_critique": "<critique>",
  "strengths": ["<strength 1>", "<strength 2>"],
  "gaps": ["<gap 1>", "<gap 2>"]
}}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SCORING RUBRICS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{axis_block}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WORK TO EVALUATE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{text_excerpt}
"""


def _build_test_prompt(question: dict, response: str) -> str:
    """Construct the evaluation prompt for a single test question response."""
    q_text    = question.get("question", "")
    q_context = question.get("context", "")
    q_type    = question.get("type", "open-ended")
    axis_block = "\n".join(
        f"\n### {axis}\n{rubric}"
        for axis, rubric in AXIS_RUBRICS.items()
    )
    return f"""
A test-taker answered a scientific insight diagnostic question.
Evaluate the response according to the four axes below.
Question type: {q_type}

QUESTION: {q_text}
CONTEXT:  {q_context}

RESPONSE:
{response[:2000]}

Return ONLY a JSON object in exactly this format:
{{
  "axis_scores": {{
    "Novelty": <int>,
    "Depth": <int>,
    "Synthesis": <int>,
    "Predictive_Power": <int>
  }},
  "reasoning": {{
    "Novelty": "<explanation>",
    "Depth": "<explanation>",
    "Synthesis": "<explanation>",
    "Predictive_Power": "<explanation>"
  }},
  "overall_critique": "<critique>",
  "strengths": ["<strength 1>", "<strength 2>"],
  "gaps": ["<gap 1>", "<gap 2>"]
}}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SCORING RUBRICS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{axis_block}
"""


# ─────────────────────────────────────────────────────────────────────────────
def _parse_evaluation(raw_text: str) -> dict:
    """
    Parse LLM JSON response into a clean evaluation dict.
    Returns fallback on parse error.
    """
    try:
        data = extract_json(raw_text)
        # Validate and clamp scores
        scores = data.get("axis_scores", {})
        for axis in AXIS_WEIGHTS:
            val = scores.get(axis, 50)
            scores[axis] = max(0, min(100, int(val)))
        data["axis_scores"] = scores
        return data
    except Exception as e:
        # Graceful fallback: return mid-range scores with error note
        return {
            "axis_scores": {a: 50 for a in AXIS_WEIGHTS},
            "reasoning": {a: f"Parse error: {str(e)[:100]}" for a in AXIS_WEIGHTS},
            "overall_critique": f"Could not parse LLM response. Raw output:\n{raw_text[:500]}",
            "strengths": [],
            "gaps": ["Response could not be parsed — check LLM connectivity"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_work(text: str, provider: str = None) -> dict:
    """
    Evaluate uploaded text (paper, abstract, hypothesis, etc.) on all four axes.

    Parameters
    ----------
    text     : The text content to evaluate
    provider : Override provider (uses config default if None)

    Returns
    -------
    dict with axis_scores, reasoning, overall_critique, strengths, gaps
    """
    backend = LLMBackend(provider)
    prompt  = _build_work_prompt(text)
    raw     = backend.evaluate(prompt, SYSTEM_PROMPT)
    return _parse_evaluation(raw)


def evaluate_test_response(question: dict, response: str, provider: str = None) -> dict:
    """
    Evaluate a test-taker's answer to a diagnostic question.

    Parameters
    ----------
    question : dict from question_bank.QUESTIONS — must have 'question', 'context', 'type'
    response : The test-taker's written answer
    provider : Override provider (uses config default if None)

    Returns
    -------
    dict with axis_scores, reasoning, overall_critique, strengths, gaps
    """
    backend = LLMBackend(provider)
    prompt  = _build_test_prompt(question, response)
    raw     = backend.evaluate(prompt, SYSTEM_PROMPT)
    return _parse_evaluation(raw)


def aggregate_evaluations(eval_list: list) -> dict:
    """
    Aggregate multiple evaluation dicts (e.g. from multiple test questions)
    by averaging axis scores.

    Parameters
    ----------
    eval_list : list of evaluation dicts (from evaluate_work or evaluate_test_response)

    Returns
    -------
    Single aggregated evaluation dict
    """
    if not eval_list:
        return {}
    axes = list(AXIS_WEIGHTS.keys())
    avg_scores = {}
    for axis in axes:
        vals = [e["axis_scores"].get(axis, 50) for e in eval_list]
        avg_scores[axis] = round(sum(vals) / len(vals), 1)

    # Combine critiques
    critiques = [e.get("overall_critique", "") for e in eval_list if e.get("overall_critique")]
    strengths = []
    gaps      = []
    reasoning = {a: [] for a in axes}
    for e in eval_list:
        for a in axes:
            r = e.get("reasoning", {}).get(a, "")
            if r:
                reasoning[a].append(r)
        strengths.extend(e.get("strengths", []))
        gaps.extend(e.get("gaps", []))

    return {
        "axis_scores":    avg_scores,
        "reasoning":      {a: " | ".join(v) for a, v in reasoning.items()},
        "overall_critique": " ".join(critiques),
        "strengths":      list(dict.fromkeys(strengths))[:5],  # deduplicate
        "gaps":           list(dict.fromkeys(gaps))[:5],
    }
