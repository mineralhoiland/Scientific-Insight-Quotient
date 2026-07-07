"""
SIQ Suite — Scientific Insight Quotient
========================================
Single-file Streamlit app. No shared mutable config state.
API keys live exclusively in st.session_state and are passed
directly to each HTTP call.

Run locally:    streamlit run app.py
Dependencies:   pip install streamlit numpy scipy plotly pandas requests
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import json, os, re, requests
from math import erf, sqrt

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

AXIS_WEIGHTS = {
    "Novelty":          0.30,
    "Depth":            0.25,
    "Synthesis":        0.25,
    "Predictive_Power": 0.20,
}

AXIS_COLORS = {
    "Novelty":          "#e74c3c",
    "Depth":            "#3498db",
    "Synthesis":        "#2ecc71",
    "Predictive_Power": "#9b59b6",
}

AXIS_ICONS = {
    "Novelty": "🌱", "Depth": "🔬",
    "Synthesis": "🔗", "Predictive_Power": "🎯",
}

AXIS_DESCRIPTIONS = {
    "Novelty": (
        "Measures how unprecedented the idea is. 100 = entirely uncharted territory. "
        "50 = creative extension of existing ideas. Below 30 = mainly reproductive work."
    ),
    "Depth": (
        "Measures rigor and logical completeness. High scores require formal derivations, "
        "consistent structure, and quantitative predictions. Not about word count."
    ),
    "Synthesis": (
        "Measures cross-domain connection-making. Feynman's path integrals, Turing's "
        "computation+biology paper — connecting fields that don't normally talk."
    ),
    "Predictive_Power": (
        "Measures whether the work generates concrete, falsifiable predictions — "
        "specific and quantitative, made before experimental confirmation."
    ),
}

MODELS = {
    "groq":   "llama-3.3-70b-versatile",
    "gemini": "gemini-1.5-flash",
    "ollama": "mistral",
    "openai": "gpt-4o-mini",
}

OLLAMA_HOST = "http://localhost:11434"

SIQ_MEAN = 100.0
SIQ_STD  = 15.0
POP_MEAN_RAW = 40.0
POP_STD_RAW  = 18.0

REFERENCE_ANCHORS = [
    ("John von Neumann",    "1903-1957", "Math/CS/Physics",   98.5, "QM axiomatization, game theory, stored-program architecture"),
    ("Isaac Newton",        "1643-1727", "Physics/Math",      98.0, "Calculus, mechanics, optics, gravity — unified celestial/terrestrial physics"),
    ("Carl Gauss",          "1777-1855", "Math/Physics",      97.5, "Disquisitiones, least squares, differential geometry"),
    ("Leonhard Euler",      "1707-1783", "Math/Physics",      97.0, "Graph theory, complex analysis — most prolific mathematician ever"),
    ("Albert Einstein",     "1879-1955", "Physics",           97.0, "Special/general relativity, photoelectric effect, Brownian motion"),
    ("Richard Feynman",     "1918-1988", "Physics",           96.5, "Path integrals, QED, Feynman diagrams"),
    ("Srinivasa Ramanujan", "1887-1920", "Mathematics",       96.0, "Intuitive leaps in number theory — theorems without proofs, all verified"),
    ("Emmy Noether",        "1882-1935", "Math/Physics",      96.0, "Noether's theorem — symmetry/conservation, abstract algebra"),
    ("Niels Bohr",          "1885-1962", "Physics",           95.5, "Atomic model, complementarity, Copenhagen interpretation"),
    ("Henri Poincare",      "1854-1912", "Math/Physics",      95.5, "Topology, chaos theory, special relativity precursor"),
    ("Paul Dirac",          "1902-1984", "Physics",           95.0, "Dirac equation, antimatter prediction, QFT foundations"),
    ("Werner Heisenberg",   "1901-1976", "Physics",           94.5, "Matrix mechanics, uncertainty principle"),
    ("Erwin Schrodinger",   "1887-1961", "Physics/Biology",   94.0, "Wave equation, 'What is Life?' — QM + biological synthesis"),
    ("Alan Turing",         "1912-1954", "CS/Math/Biology",   94.0, "Computability, Turing machine, morphogenesis"),
    ("Gottfried Leibniz",   "1646-1716", "Math/Philosophy",   93.5, "Calculus (independent), binary arithmetic, metaphysics"),
    ("James Maxwell",       "1831-1879", "Physics",           93.0, "Unified electricity/magnetism/light — predicted EM waves"),
    ("Marie Curie",         "1867-1934", "Chemistry/Physics", 91.5, "Radioactivity theory, two Nobel prizes"),
    ("Charles Darwin",      "1809-1882", "Biology",           91.0, "Natural selection — unified all of biology"),
    ("Linus Pauling",       "1901-1994", "Chemistry/Biology", 90.0, "Chemical bond theory, protein alpha-helix"),
    ("John Nash",           "1928-2015", "Math/Economics",    89.0, "Nash equilibrium — transformed game theory"),
]

RUBRICS = {
    "Novelty":
        "90-100: No known precedent; opens a new research program\n"
        "70-89:  Substantially extends existing work unexpectedly\n"
        "50-69:  Creative synthesis of known ideas; non-obvious\n"
        "30-49:  Competent within established frameworks\n"
        "0-29:   Reproduces or re-describes existing literature",
    "Depth":
        "90-100: Rigorous formal derivation, quantitative predictions, handles edge cases\n"
        "70-89:  Strong reasoning with minor gaps\n"
        "50-69:  Clear argument but hand-waving at key steps\n"
        "30-49:  Qualitative only; assertions without grounding\n"
        "0-29:   Vague or logically inconsistent",
    "Synthesis":
        "90-100: Unifies 3+ previously unconnected fields non-obviously\n"
        "70-89:  Connects two distinct domains surprisingly\n"
        "50-69:  Cross-field connection but familiar\n"
        "30-49:  Single field with surface cross-references\n"
        "0-29:   No synthesis attempted",
    "Predictive_Power":
        "90-100: Specific, falsifiable, quantitative predictions not previously known\n"
        "70-89:  Clear qualitative predictions with partial quantitative support\n"
        "50-69:  Vague predictions or retrospective explanations\n"
        "30-49:  Framework only; no predictions\n"
        "0-29:   Unfalsifiable or purely descriptive",
}

QUESTIONS = [
    {"id":"S01","type":"open_synthesis","difficulty":2,"time_min":15,
     "axes":["Novelty","Synthesis"],"domain":"Cross-domain",
     "question":"Both thermodynamic entropy and Shannon information entropy share the form S = -Σ p_i log p_i. Propose a physical system where this shared structure implies a non-obvious, testable connection between heat flow and information processing. Name the system, the predicted effect, and how you'd measure it.",
     "context":"Landauer's principle establishes a minimum energy cost for bit erasure. Go beyond restating it."},
    {"id":"S02","type":"open_synthesis","difficulty":3,"time_min":20,
     "axes":["Novelty","Synthesis","Predictive_Power"],"domain":"Physics/Biology",
     "question":"Protein folding and quantum tunneling both involve finding a low-energy configuration through a high-dimensional landscape. Propose a rigorous analogy (not a metaphor) between the two: define a correspondence between specific mathematical objects in each framework. What does this predict that could be falsified?",
     "context":"Levinthal's paradox: proteins fold in microseconds despite astronomically large conformational space. WKB approximation describes tunneling through classically forbidden regions."},
    {"id":"S03","type":"open_synthesis","difficulty":3,"time_min":20,
     "axes":["Synthesis","Depth"],"domain":"Math/Physics",
     "question":"Noether's theorem: every continuous symmetry of a physical action corresponds to a conserved quantity. Identify a domain outside physics — economics, biology, information theory — where an analogous theorem might hold. State the symmetry, conserved quantity, and action-like functional explicitly.",
     "context":""},
    {"id":"P01","type":"prediction","difficulty":2,"time_min":15,
     "axes":["Predictive_Power","Depth"],"domain":"Condensed Matter",
     "question":"A new 2D material has a honeycomb lattice with asymmetric sublattice potential — one sublattice has higher on-site energy by Δ. Predict: (a) how this affects graphene's Dirac spectrum, (b) what happens to the Berry phase, (c) propose one experiment to confirm (a).",
     "context":"In pristine graphene, equal sublattices produce a zero-gap Dirac cone and Berry phase π. Breaking sublattice symmetry opens a gap."},
    {"id":"P02","type":"prediction","difficulty":3,"time_min":20,
     "axes":["Predictive_Power","Novelty"],"domain":"Quantum Optics",
     "question":"A BEC is inside a cavity with a red-detuned laser. As atom-photon coupling g increases, what phase transitions do you expect, and what order parameters characterize each? Predict a measurable signature in photon statistics that changes at the first transition.",
     "context":"Dicke model: N two-level atoms coupled to a cavity mode. Superradiant QPT at g_c = √(ω_a ω_c)/2."},
    {"id":"P03","type":"prediction","difficulty":2,"time_min":12,
     "axes":["Predictive_Power","Depth"],"domain":"Cosmology",
     "question":"If dark energy has w = -1 + ε (quintessence) rather than a pure cosmological constant, propose three observational signatures distinguishing it from Λ. Rank by observational feasibility.",
     "context":"Cosmological constant has w = -1 exactly and is spatially uniform. Quintessence allows w to evolve with scale factor."},
    {"id":"A01","type":"analogy","difficulty":2,"time_min":12,
     "axes":["Synthesis","Novelty"],"domain":"Mathematics",
     "question":"Describe a situation where a non-sinusoidal basis (wavelets, Hermite polynomials, Bessel functions) is not just computationally convenient but physically necessary — where the physics itself selects that basis. Explain why.",
     "context":""},
    {"id":"A02","type":"analogy","difficulty":3,"time_min":20,
     "axes":["Synthesis","Novelty","Depth"],"domain":"Physics/CS",
     "question":"The renormalization group describes how a system's effective description changes with scale. Deep networks coarse-grain data at each layer. Develop the analogy formally: what is the RG beta function in a deep network? What are fixed points and universality classes? Write a specific mathematical equivalence if you can.",
     "context":"Mehta & Schwab (2014) showed a formal equivalence between Kadanoff's variational RG and a restricted Boltzmann machine. Go beyond this."},
    {"id":"A03","type":"analogy","difficulty":2,"time_min":15,
     "axes":["Synthesis","Predictive_Power"],"domain":"Economics/StatMech",
     "question":"Market crashes and phase transitions share phenomenology: rapid state changes, diverging fluctuations, long-range correlations. Give the most precise formal analogy you can. What is the order parameter? The control parameter? State one quantitative prediction from taking it seriously.",
     "context":""},
    {"id":"C01","type":"critique","difficulty":2,"time_min":12,
     "axes":["Depth","Novelty"],"domain":"Quantum Mechanics",
     "question":"A student argues: 'Schrödinger's cat shows quantum superposition extends to macroscopic objects. Since a cat can be simultaneously alive and dead, quantum mechanics invalidates classical logic — there are no definite facts until observed.' Identify the precise logical and physical errors. State what the experiment actually implies about the measurement problem.",
     "context":""},
    {"id":"C02","type":"critique","difficulty":2,"time_min":15,
     "axes":["Depth","Predictive_Power"],"domain":"Cosmology",
     "question":"A paper claims: 'Fine-tuning of the cosmological constant proves the multiverse, because only in an ensemble with different Λ values would observers exist.' What is the strongest scientific objection? Is this falsifiable? What would count as evidence against the multiverse?",
     "context":""},
    {"id":"C03","type":"critique","difficulty":3,"time_min":20,
     "axes":["Depth","Synthesis"],"domain":"Biology/Thermodynamics",
     "question":"A biophysicist argues: 'Evolution is a compression algorithm and the second law means complex life cannot spontaneously arise.' Identify every error. Explain precisely why life does not violate the second law using correct thermodynamic formalism.",
     "context":""},
    {"id":"D01","type":"design","difficulty":3,"time_min":25,
     "axes":["Predictive_Power","Depth","Novelty"],"domain":"Quantum Experiment",
     "question":"Design an experiment using currently feasible technology to measure the Casimir force between two metamaterial plates with engineered negative permittivity. Specify: (a) geometry, (b) expected force sign and magnitude, (c) primary systematic errors, (d) how to confirm a repulsive Casimir regime.",
     "context":"Standard Casimir force: F/A = -ℏcπ²/(240d⁴), attractive. Boyer (1974): conducting plate facing a permeable plate produces repulsion."},
    {"id":"D02","type":"design","difficulty":3,"time_min":25,
     "axes":["Novelty","Predictive_Power","Synthesis"],"domain":"Topology/CondMat",
     "question":"Propose a minimal Hamiltonian exhibiting a topological phase transition driven by a non-thermal control parameter. Identify the topological invariant that changes, the experimentally accessible proxy, and the edge/surface state appearing at the transition.",
     "context":"Haldane model (1988) and Kitaev chain (2001) are classic examples. Propose something distinct."},
    {"id":"D03","type":"design","difficulty":3,"time_min":25,
     "axes":["Synthesis","Predictive_Power","Depth"],"domain":"Theoretical Physics",
     "question":"Formulate a Lagrangian or EFT that unifies two phenomena currently treated with separate formalisms. Explain: (a) field content, (b) symmetries, (c) how each original formalism emerges as a limit, (d) one new prediction neither theory makes.",
     "context":"Example: Landau-Ginzburg unifies superconductivity and phase transitions under a ψ⁴ action."},
    {"id":"H01","type":"open_synthesis","difficulty":3,"time_min":30,
     "axes":["Novelty","Depth","Synthesis","Predictive_Power"],"domain":"Open",
     "question":"Identify the deepest open problem in your primary field. State it precisely, explain why existing approaches fail, propose a novel angle of attack (not previously published), and derive at least one independently testable consequence.",
     "context":"Scored on originality, precision, and reasoning — not on whether the approach works."},
    {"id":"H02","type":"prediction","difficulty":3,"time_min":20,
     "axes":["Novelty","Predictive_Power"],"domain":"Open",
     "question":"State three predictions about nature that you believe are true, are not yet confirmed, and are not widely held. For each: give reasoning, estimate probability, describe how to test within 10 years.",
     "context":""},
    {"id":"H03","type":"open_synthesis","difficulty":2,"time_min":15,
     "axes":["Synthesis","Novelty","Depth"],"domain":"Meta-science",
     "question":"Von Neumann said: 'In mathematics you don't understand things. You just get used to them.' Feynman said: 'If you can't explain it simply, you don't understand it.' These appear contradictory. Resolve the contradiction — and articulate your own theory of what mathematical or physical understanding actually is.",
     "context":""},
]


# ═══════════════════════════════════════════════════════════════════════════════
# MATH
# ═══════════════════════════════════════════════════════════════════════════════

def _norm_cdf(x):
    return (1.0 + erf(x / sqrt(2.0))) / 2.0

def weighted_composite(scores: dict) -> float:
    C = total = 0.0
    for axis, w in AXIS_WEIGHTS.items():
        C     += w * float(scores.get(axis, 0.0))
        total += w
    return C / total if total else C

def raw_to_siq(raw: float) -> float:
    return SIQ_MEAN + SIQ_STD * (raw - POP_MEAN_RAW) / POP_STD_RAW

def siq_percentile(siq: float) -> float:
    return _norm_cdf((siq - SIQ_MEAN) / SIQ_STD) * 100.0

def siq_ci(scores: dict, noise: float = 10.0) -> tuple:
    var_C  = sum((w * noise) ** 2 for w in AXIS_WEIGHTS.values())
    sd_SIQ = (SIQ_STD / POP_STD_RAW) * np.sqrt(var_C)
    siq    = raw_to_siq(weighted_composite(scores))
    return siq - sd_SIQ, siq + sd_SIQ

def siq_label(siq: float) -> str:
    if siq >= 160: return "Transcendent — once-per-century insight"
    if siq >= 145: return "Exceptional — paradigm-shifting originality"
    if siq >= 130: return "Very Superior — strong novel contribution"
    if siq >= 120: return "Superior — significant creative depth"
    if siq >= 110: return "High Average — above-baseline originality"
    if siq >= 90:  return "Average — competent but derivative"
    if siq >= 80:  return "Below Average — limited novelty"
    return               "Low — primarily reproduces known ideas"

def nearest_anchors(siq: float, n: int = 5) -> list:
    with_siq = [(name, era, field, raw_to_siq(raw), notes)
                for name, era, field, raw, notes in REFERENCE_ANCHORS]
    return sorted(with_siq, key=lambda x: abs(x[3] - siq))[:n]

def ref_table() -> list:
    rows = [(name, era, field, raw, round(raw_to_siq(raw), 1),
             round(siq_percentile(raw_to_siq(raw)), 3), notes)
            for name, era, field, raw, notes in REFERENCE_ANCHORS]
    return sorted(rows, key=lambda x: x[4], reverse=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LLM CALLS  —  keys passed in directly, never read from a module global
# ═══════════════════════════════════════════════════════════════════════════════

def _messages(prompt, system_prompt):
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    return msgs

def call_groq(prompt: str, system_prompt: str, api_key: str) -> str:
    if not api_key:
        raise ValueError("Groq API key is missing. Paste it in the sidebar.")
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": MODELS["groq"], "messages": _messages(prompt, system_prompt),
              "temperature": 0.3, "max_tokens": 2048},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def call_gemini(prompt: str, system_prompt: str, api_key: str) -> str:
    if not api_key:
        raise ValueError("Gemini API key is missing. Paste it in the sidebar.")
    text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{MODELS['gemini']}:generateContent?key={api_key}",
        json={"contents": [{"parts": [{"text": text}]}],
              "generationConfig": {"temperature": 0.3, "maxOutputTokens": 2048}},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]

def call_ollama(prompt: str, system_prompt: str) -> str:
    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json={"model": MODELS["ollama"], "messages": _messages(prompt, system_prompt),
                  "stream": False, "options": {"temperature": 0.3}},
            timeout=120,
        )
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise ValueError(
            f"Cannot connect to Ollama at {OLLAMA_HOST}. "
            "Ollama only works when running Streamlit locally — not on Streamlit Cloud. "
            "Run `ollama serve` on your machine, then use `streamlit run app.py` locally."
        )
    return r.json()["message"]["content"]

def call_openai(prompt: str, system_prompt: str, api_key: str) -> str:
    if not api_key:
        raise ValueError("OpenAI API key is missing. Paste it in the sidebar.")
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": MODELS["openai"], "messages": _messages(prompt, system_prompt),
              "temperature": 0.3, "max_tokens": 2048},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def llm_call(prompt: str, system_prompt: str = "") -> str:
    """Route to the active provider using keys from st.session_state only."""
    provider = st.session_state.get("provider", "groq")
    if provider == "groq":
        return call_groq(prompt, system_prompt, st.session_state.get("groq_key", ""))
    elif provider == "gemini":
        return call_gemini(prompt, system_prompt, st.session_state.get("gemini_key", ""))
    elif provider == "ollama":
        return call_ollama(prompt, system_prompt)
    elif provider == "openai":
        return call_openai(prompt, system_prompt, st.session_state.get("openai_key", ""))
    else:
        raise ValueError(f"Unknown provider: {provider}")

def ping_llm() -> dict:
    try:
        result = llm_call("Reply with exactly the word: OK")
        return {"ok": True, "msg": result.strip()[:80]}
    except Exception as e:
        return {"ok": False, "msg": str(e)}


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = (
    "You are a rigorous scientific peer-reviewer. "
    "Assess work across four dimensions: Novelty, Depth, Synthesis, Predictive_Power. "
    "Return ONLY valid JSON — no text outside the JSON block. "
    "Be critical and calibrated: 90+ means historically significant originality. "
    "Average educated adult work scores 30-50 on each axis."
)

JSON_TEMPLATE = """{
  "axis_scores": {
    "Novelty": <int 0-100>,
    "Depth": <int 0-100>,
    "Synthesis": <int 0-100>,
    "Predictive_Power": <int 0-100>
  },
  "reasoning": {
    "Novelty": "<2-3 sentence explanation>",
    "Depth": "<2-3 sentence explanation>",
    "Synthesis": "<2-3 sentence explanation>",
    "Predictive_Power": "<2-3 sentence explanation>"
  },
  "overall_critique": "<3-5 sentences>",
  "strengths": ["<strength 1>", "<strength 2>"],
  "gaps": ["<gap 1>", "<gap 2>"]
}"""

def rubric_block():
    return "\n\n".join(f"### {axis}\n{r}" for axis, r in RUBRICS.items())

def extract_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError(f"No JSON found in response:\n{text[:300]}")

def parse_eval(raw_text: str) -> dict:
    try:
        data   = extract_json(raw_text)
        scores = data.get("axis_scores", {})
        for axis in AXIS_WEIGHTS:
            scores[axis] = max(0, min(100, int(scores.get(axis, 50))))
        data["axis_scores"] = scores
        return data
    except Exception as e:
        return {
            "axis_scores":    {a: 50 for a in AXIS_WEIGHTS},
            "reasoning":      {a: f"Parse error: {e}" for a in AXIS_WEIGHTS},
            "overall_critique": f"Could not parse LLM response.\n\nRaw output:\n{raw_text[:600]}",
            "strengths": [], "gaps": ["LLM response could not be parsed — check connection"],
        }

def evaluate_text(text: str) -> dict:
    excerpt = text[:4000] + ("\n[truncated]" if len(text) > 4000 else "")
    prompt  = (f"Evaluate this scientific work on four axes.\n\n"
               f"Return ONLY:\n{JSON_TEMPLATE}\n\n"
               f"RUBRICS\n{'='*40}\n{rubric_block()}\n\n"
               f"WORK\n{'='*40}\n{excerpt}")
    return parse_eval(llm_call(prompt, SYSTEM_PROMPT))

def evaluate_answer(question: dict, response: str) -> dict:
    prompt = (f"A test-taker answered a scientific insight question.\n"
              f"Type: {question.get('type','open-ended')}\n\n"
              f"QUESTION: {question.get('question','')}\n"
              f"CONTEXT: {question.get('context','')}\n\n"
              f"RESPONSE:\n{response[:2000]}\n\n"
              f"Return ONLY:\n{JSON_TEMPLATE}\n\n"
              f"RUBRICS\n{'='*40}\n{rubric_block()}")
    return parse_eval(llm_call(prompt, SYSTEM_PROMPT))

def aggregate(evals: list) -> dict:
    if not evals:
        return {"axis_scores": {a: 50 for a in AXIS_WEIGHTS},
                "reasoning": {}, "overall_critique": "", "strengths": [], "gaps": []}
    axes = list(AXIS_WEIGHTS.keys())
    avg  = {a: round(sum(e["axis_scores"].get(a, 50) for e in evals) / len(evals), 1) for a in axes}
    reasoning = {a: " | ".join(filter(None, (e.get("reasoning", {}).get(a, "") for e in evals)))
                 for a in axes}
    strengths, gaps, critiques = [], [], []
    for e in evals:
        strengths.extend(e.get("strengths", []))
        gaps.extend(e.get("gaps", []))
        if e.get("overall_critique"):
            critiques.append(e["overall_critique"])
    return {"axis_scores": avg, "reasoning": reasoning,
            "overall_critique": " ".join(critiques),
            "strengths": list(dict.fromkeys(strengths))[:5],
            "gaps":      list(dict.fromkeys(gaps))[:5]}


# ═══════════════════════════════════════════════════════════════════════════════
# RENDER RESULTS  —  defined here, before any tab code
# ═══════════════════════════════════════════════════════════════════════════════

def render_results(scores: dict, raw: float, siq: float, pct: float,
                   ci_lo: float, ci_hi: float, eval_data: dict):
    st.markdown("---")
    st.markdown("## 🎯 Your Results")

    col_score, col_label = st.columns([1, 2])
    with col_score:
        st.markdown(
            f'<div style="font-size:72px;font-weight:900;text-align:center">{siq:.0f}</div>'
            f'<div style="font-size:14px;color:#888;text-align:center">95% CI: [{ci_lo:.0f} – {ci_hi:.0f}]</div>',
            unsafe_allow_html=True,
        )
    with col_label:
        st.markdown(
            f'<div style="font-size:22px;font-weight:700">{siq_label(siq)}</div>'
            f'<div style="font-size:18px;margin-top:8px">Percentile: <b>{pct:.2f}%</b></div>'
            f'<div style="font-size:15px;color:#555">Raw composite: {raw:.1f}/100</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    col_axes, col_radar = st.columns(2)

    with col_axes:
        st.subheader("Axis Breakdown")
        for axis, score in scores.items():
            color     = AXIS_COLORS[axis]
            reasoning = str(eval_data.get("reasoning", {}).get(axis, ""))
            snippet   = f"<br><small>{reasoning[:220]}...</small>" if reasoning else ""
            st.markdown(
                f'<div style="background:#f8f9fa;border-radius:10px;padding:14px;margin:6px 0">'
                f'<span style="font-weight:700;color:{color}">{axis.replace("_"," ")}</span>'
                f'&nbsp;&nbsp;<span style="font-size:26px;font-weight:800;color:{color}">{score:.0f}</span>/100'
                f'{snippet}</div>',
                unsafe_allow_html=True,
            )

    with col_radar:
        st.subheader("Radar Profile")
        labels = [a.replace("_", " ") for a in scores]
        vals   = list(scores.values())
        fig = go.Figure(go.Scatterpolar(
            r=vals + [vals[0]], theta=labels + [labels[0]],
            fill="toself", fillcolor="rgba(52,152,219,0.25)",
            line=dict(color="royalblue", width=2),
        ))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                          showlegend=False, height=340)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("📋 LLM Critique")
    if eval_data.get("overall_critique"):
        st.info(eval_data["overall_critique"])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("✅ Strengths")
        for s in eval_data.get("strengths", []):
            st.markdown(f"- {s}")
    with c2:
        st.subheader("⚠️ Gaps")
        for g in eval_data.get("gaps", []):
            st.markdown(f"- {g}")

    st.markdown("---")
    st.subheader("🏛️ Nearest Historical Figures")
    nearest  = nearest_anchors(siq, 5)
    all_vals = [r[3] for r in nearest] + [siq]
    all_names= [r[0].split()[-1] for r in nearest] + ["YOU"]
    fig2 = go.Figure(go.Bar(
        y=all_names, x=all_vals, orientation="h",
        marker_color=["#95a5a6"] * len(nearest) + ["#e74c3c"],
        text=[f"{v:.1f}" for v in all_vals], textposition="outside",
    ))
    fig2.update_layout(xaxis_title="SIQ Score",
                       xaxis=dict(range=[min(all_vals)-10, max(all_vals)+20]),
                       height=280)
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("📖 Details on nearest matches"):
        for name, era, field, nsiq, notes in nearest:
            st.markdown(f"**{name}** ({era}) — *{field}* — SIQ ≈ {nsiq:.1f}")
            st.caption(notes)
            st.markdown("---")

    st.markdown("---")
    export = {"siq": round(siq, 1), "percentile": round(pct, 2), "label": siq_label(siq),
              "ci": [round(ci_lo, 1), round(ci_hi, 1)], "axis_scores": scores,
              "evaluation": eval_data, "provider": st.session_state.get("provider", "?")}
    st.download_button("⬇️ Download Report (JSON)", data=json.dumps(export, indent=2),
                       file_name="siq_report.json", mime="application/json")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE SETUP
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(page_title="SIQ — Scientific Insight Quotient",
                   page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")

# ── Initialise session state keys on very first load ─────────────────────────
if "siq_initialized" not in st.session_state:
    st.session_state["siq_initialized"] = True
    st.session_state["provider"]    = "groq"
    st.session_state["groq_key"]    = ""
    st.session_state["gemini_key"]  = ""
    st.session_state["openai_key"]  = ""
    # Load from Streamlit secrets (Cloud) or env vars
    for env_name, ss_key in [("GROQ_API_KEY","groq_key"),
                               ("GEMINI_API_KEY","gemini_key"),
                               ("OPENAI_API_KEY","openai_key")]:
        try:
            val = st.secrets.get(env_name, "")
        except Exception:
            val = ""
        if not val:
            val = os.environ.get(env_name, "")
        if val:
            st.session_state[ss_key] = val

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown("---")

    PROVIDER_OPTIONS = {
        "🟠 Groq — Free (Llama 3.3 70B)":   "groq",
        "🔵 Gemini — Free Tier (Flash 1.5)": "gemini",
        "🟢 Ollama — Local only":             "ollama",
        "🟩 OpenAI — GPT-4o-mini (paid)":    "openai",
    }
    chosen = st.selectbox("LLM Backend", list(PROVIDER_OPTIONS.keys()),
                          index=list(PROVIDER_OPTIONS.values()).index(
                              st.session_state.get("provider", "groq")))
    st.session_state["provider"] = PROVIDER_OPTIONS[chosen]

    st.markdown("**API Key:**")
    provider = st.session_state["provider"]

    if provider == "groq":
        k = st.text_input("Groq API Key", type="password", placeholder="gsk_...",
                           value=st.session_state["groq_key"], key="groq_input")
        if k != st.session_state["groq_key"]:
            st.session_state["groq_key"] = k
        st.caption("Free — [console.groq.com](https://console.groq.com)")
        active = st.session_state["groq_key"]

    elif provider == "gemini":
        k = st.text_input("Gemini API Key", type="password", placeholder="AIza...",
                           value=st.session_state["gemini_key"], key="gemini_input")
        if k != st.session_state["gemini_key"]:
            st.session_state["gemini_key"] = k
        st.caption("Free tier — [ai.google.dev](https://ai.google.dev)")
        active = st.session_state["gemini_key"]

    elif provider == "ollama":
        st.warning("⚠️ Ollama requires local Streamlit — not supported on Cloud.")
        st.info("```\nollama serve\nollama pull mistral\nstreamlit run app.py\n```")
        active = "local"

    elif provider == "openai":
        k = st.text_input("OpenAI API Key", type="password", placeholder="sk-...",
                           value=st.session_state["openai_key"], key="openai_input")
        if k != st.session_state["openai_key"]:
            st.session_state["openai_key"] = k
        st.caption("~$0.03/eval — [platform.openai.com](https://platform.openai.com)")
        active = st.session_state["openai_key"]

    if provider != "ollama":
        if active:
            st.success(f"🔑 Key loaded ({active[:6]}...)")
        else:
            st.error("🔑 No key — enter above or add to Streamlit Secrets")

    st.markdown("---")
    if st.button("🔌 Test Connection"):
        with st.spinner("Pinging..."):
            r = ping_llm()
            if r["ok"]:
                st.success(f"✅ {r['msg']}")
            else:
                st.error(f"❌ {r['msg']}")

    st.markdown("---")
    use_quick = st.radio("Battery length",
                         ["Quick (4 questions)", "Full (18 questions)"],
                         index=0) == "Quick (4 questions)"
    st.markdown("---")
    st.caption("SIQ Suite v1.1 · Mean=100 · SD=15")


# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════

tab_home, tab_test, tab_upload, tab_ref, tab_about = st.tabs([
    "🏠 Home", "📝 Diagnostic Test", "📄 Upload & Evaluate",
    "📊 Reference Scale", "ℹ️ About"
])

# ── HOME ──────────────────────────────────────────────────────────────────────
with tab_home:
    st.title("🧠 Scientific Insight Quotient (SIQ)")
    st.markdown("""
    **SIQ** measures the quality of scientific thinking across four dimensions that distinguish
    paradigm-shifting scientists from competent practitioners.
    > *"The measure of intelligence is the ability to change."* — Einstein
    ---
    """)
    cols = st.columns(4)
    for col, (axis, w) in zip(cols, AXIS_WEIGHTS.items()):
        with col:
            st.markdown(f"### {AXIS_ICONS[axis]} {axis.replace('_',' ')}")
            st.markdown(f"**Weight: {int(w*100)}%**")
            st.markdown(AXIS_DESCRIPTIONS[axis][:160] + "...")

    st.markdown("---")
    st.subheader("How to use")
    st.markdown("""
    **Option 1 — Diagnostic Test:** Take the question battery. Each answer is LLM-evaluated
    on all four axes and aggregated into a final SIQ score.

    **Option 2 — Upload Your Work:** Paste or upload any scientific text (paper, abstract,
    hypothesis). The LLM evaluates it on the rubric and gives structured critique.

    **Scale:** Mean=100 (average educated adult), SD=15. Top historical figures cluster 145–155.
    """)

    st.markdown("---")
    st.subheader("Reference Scale Preview")
    reft = ref_table()
    fig_ref = px.bar(x=[r[4] for r in reft[:12]], y=[r[0] for r in reft[:12]],
                     orientation="h", color=[r[4] for r in reft[:12]],
                     color_continuous_scale="plasma", labels={"x":"SIQ Score","y":""})
    fig_ref.update_layout(showlegend=False, coloraxis_showscale=False, height=380)
    fig_ref.update_xaxes(range=[130, 165])
    st.plotly_chart(fig_ref, use_container_width=True)


# ── DIAGNOSTIC TEST ───────────────────────────────────────────────────────────
with tab_test:
    st.header("📝 Diagnostic Test")
    st.caption("Answer questions, then click **Evaluate All** to get your SIQ score.")

    battery = [q for q in QUESTIONS if q["id"] in ("S01","P01","C01","H02")] \
              if use_quick else QUESTIONS

    if "test_responses" not in st.session_state:
        st.session_state["test_responses"] = {}

    for i, q in enumerate(battery):
        with st.expander(f"Q{i+1} [{q['id']}] {q['domain']} · {'⭐'*q['difficulty']} · ~{q['time_min']} min",
                         expanded=(i == 0)):
            st.markdown(f"**{q['question']}**")
            if q.get("context"):
                st.info(f"📌 {q['context']}")
            st.caption(f"Axes: {', '.join(q['axes'])} | Type: {q['type']}")
            resp = st.text_area("Your response:", key=f"resp_{q['id']}", height=190,
                                placeholder="Be precise — depth, specificity, and originality are scored.")
            st.session_state["test_responses"][q["id"]] = resp

    st.markdown("---")
    bcol, icol = st.columns([1, 3])
    with bcol:
        run_eval = st.button("🚀 Evaluate All", type="primary")
    with icol:
        n_done = sum(1 for v in st.session_state["test_responses"].values() if v.strip())
        st.markdown(f"*{n_done}/{len(battery)} answered*")

    if run_eval:
        answered = [(q, st.session_state["test_responses"].get(q["id"], ""))
                    for q in battery
                    if st.session_state["test_responses"].get(q["id"], "").strip()]
        if not answered:
            st.warning("Please answer at least one question first.")
        else:
            evals = []
            prog   = st.progress(0)
            status = st.empty()
            for idx, (q, resp) in enumerate(answered):
                status.text(f"Evaluating {q['id']} ({idx+1}/{len(answered)})...")
                try:
                    evals.append(evaluate_answer(q, resp))
                except Exception as e:
                    st.error(f"Error on {q['id']}: {e}")
                prog.progress((idx + 1) / len(answered))
            prog.empty(); status.empty()

            agg  = aggregate(evals)
            raw  = weighted_composite(agg["axis_scores"])
            siq  = raw_to_siq(raw)
            pct  = siq_percentile(siq)
            lo, hi = siq_ci(agg["axis_scores"])
            st.session_state["test_result"] = (agg["axis_scores"], raw, siq, pct, lo, hi, agg)
            st.success("Done!")

    if "test_result" in st.session_state:
        render_results(*st.session_state["test_result"])


# ── UPLOAD & EVALUATE ─────────────────────────────────────────────────────────
with tab_upload:
    st.header("📄 Upload & Evaluate Scientific Work")
    st.markdown("Paste or upload scientific text. The LLM evaluates it on the four-axis rubric.")

    method    = st.radio("Input:", ["Paste text", "Upload file"], horizontal=True)
    work_text = ""

    if method == "Paste text":
        work_text = st.text_area("Scientific text:", height=340,
                                 placeholder="Paste your paper, abstract, or derivation here...")
    else:
        f = st.file_uploader("Upload .txt / .md / .tex / .py", type=["txt","md","tex","py"])
        if f:
            work_text = f.read().decode("utf-8", errors="replace")
            st.success(f"Loaded: {f.name} ({len(work_text):,} chars)")
            with st.expander("Preview"):
                st.code(work_text[:1000])

    n = len(work_text.strip())
    st.caption(f"Characters: {n:,} (first 4,000 sent to LLM)")

    if st.button("🔬 Evaluate Work", type="primary", disabled=(n < 50)):
        with st.spinner("Evaluating..."):
            try:
                ev  = evaluate_text(work_text)
                raw = weighted_composite(ev["axis_scores"])
                siq = raw_to_siq(raw)
                pct = siq_percentile(siq)
                lo, hi = siq_ci(ev["axis_scores"])
                render_results(ev["axis_scores"], raw, siq, pct, lo, hi, ev)
            except Exception as e:
                st.error(f"Evaluation failed: {e}")
    elif 0 < n < 50:
        st.warning("Please provide at least 50 characters.")


# ── REFERENCE SCALE ───────────────────────────────────────────────────────────
with tab_ref:
    st.header("📊 Historical Reference Scale")
    st.markdown("Calibration anchors estimated from scholarly assessments. Scale: Mean=100, SD=15.")

    reft = ref_table()
    df   = pd.DataFrame(reft, columns=["Name","Era","Field","Raw","SIQ","Pct (%)","Notes"])
    df["SIQ"]    = df["SIQ"].map(lambda x: f"{x:.1f}")
    df["Pct (%)"]= df["Pct (%)"].map(lambda x: f"{x:.3f}%")
    st.dataframe(df.drop(columns=["Notes"]), use_container_width=True, height=480)

    st.markdown("---")
    siq_vals = [r[4] for r in reft]
    names    = [r[0].split()[-1] for r in reft]
    x_range  = np.linspace(50, 175, 500)
    y_norm   = (1/(SIQ_STD*np.sqrt(2*np.pi))) * np.exp(-0.5*((x_range-SIQ_MEAN)/SIQ_STD)**2)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_range, y=y_norm, fill="tozeroy",
                             fillcolor="rgba(100,149,237,0.18)",
                             line=dict(color="royalblue", width=2), name="Population"))
    for siq, name in zip(siq_vals, names):
        yp = (1/(SIQ_STD*np.sqrt(2*np.pi))) * np.exp(-0.5*((siq-SIQ_MEAN)/SIQ_STD)**2)
        fig.add_trace(go.Scatter(x=[siq], y=[yp], mode="markers+text",
                                 text=[name], textposition="top center",
                                 marker=dict(size=9, color="crimson"), showlegend=False))
    fig.update_layout(title="SIQ Distribution with Historical Anchors",
                      xaxis_title="SIQ Score", xaxis=dict(range=[50,175]), height=480)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    for axis in AXIS_WEIGHTS:
        with st.expander(f"{axis.replace('_',' ')} — {int(AXIS_WEIGHTS[axis]*100)}%"):
            st.write(AXIS_DESCRIPTIONS[axis])
            st.code(RUBRICS[axis])


# ── ABOUT ─────────────────────────────────────────────────────────────────────
with tab_about:
    st.header("ℹ️ About SIQ")
    st.markdown(r"""
    ### Mathematical Framework

    **Weighted composite** from axis scores $r_i \in [0,100]$:
    $$C = \sum_i w_i r_i$$

    **SIQ scale** ($\mu=100$, $\sigma=15$):
    $$\text{SIQ} = 100 + 15 \cdot \frac{C - 40}{18}$$

    **Percentile:**
    $$P = \Phi\!\left(\frac{\text{SIQ}-100}{15}\right)\times 100$$

    **Uncertainty** (LLM noise $\sigma_\text{noise}=10$ per axis):
    $$\sigma_\text{SIQ} \approx \pm 7 \text{ pts}$$

    ---

    ### Provider Setup

    | Provider | Cost | Sign Up | Model |
    |----------|------|---------|-------|
    | Groq | Free | [console.groq.com](https://console.groq.com) | Llama 3.3 70B |
    | Gemini | Free (15 rpm) | [ai.google.dev](https://ai.google.dev) | Gemini 1.5 Flash |
    | Ollama | Free (local only) | [ollama.ai](https://ollama.ai) | Mistral 7B |
    | OpenAI | ~$0.03/eval | [platform.openai.com](https://platform.openai.com) | GPT-4o-mini |

    ### For Streamlit Cloud
    Add keys in **App Settings → Secrets**:
    ```toml
    GROQ_API_KEY = "gsk_..."
    GEMINI_API_KEY = "AIza_..."
    OPENAI_API_KEY = "sk-..."
    ```

    ### Limitations
    - LLM evaluators introduce ~10-point axis-level noise
    - SIQ probes scientific creativity — not general intelligence
    - Historical calibration scores are consensus estimates, not ground truth
    """)
