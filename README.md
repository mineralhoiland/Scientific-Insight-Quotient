# SIQ Suite — Scientific Insight Quotient

A diagnostic framework for measuring scientific creativity and original insight.
Calibrated against ~20 historical scientists (Von Neumann, Newton, Feynman, Einstein...).

## Quick Start

```bash
# 1. Install dependencies
pip install streamlit numpy scipy matplotlib plotly pandas requests

# 2. Set your LLM API key (pick one):
export GROQ_API_KEY="your_groq_key"          # Free — console.groq.com
export GEMINI_API_KEY="your_gemini_key"      # Free tier — ai.google.dev
# OR run Ollama locally (no key needed): ollama pull mistral

# 3. Launch the app
streamlit run app.py
```

## LLM Backends

| Provider | Cost  | Sign Up | Model Used |
|----------|-------|---------|------------|
| Groq     | Free  | [console.groq.com](https://console.groq.com) | Llama 3.3 70B |
| Gemini   | Free (15 rpm) | [ai.google.dev](https://ai.google.dev) | Gemini 1.5 Flash |
| Ollama   | Free (local)  | [ollama.ai](https://ollama.ai) | Mistral 7B |
| OpenAI   | ~$0.03/eval   | [platform.openai.com](https://platform.openai.com) | GPT-4o-mini |

To switch providers: edit `ACTIVE_PROVIDER` in `config.py` or use the sidebar dropdown.

## Files

```
SIQ_Suite/
├── app.py            — Streamlit main application
├── config.py         — Provider config, API keys, scoring weights, reference anchors
├── llm_backend.py    — Unified LLM abstraction (Groq / Gemini / Ollama / OpenAI)
├── evaluator.py      — Rubric prompt builder + JSON parser
├── scoring_engine.py — SIQ math: z-score transform, CI, percentile
├── question_bank.py  — 18 diagnostic questions across 5 types
└── requirements.txt
```

## Mathematical Framework

**Weighted composite:**
$$C = \sum_i w_i \cdot r_i \quad \in [0, 100]$$

**SIQ (IQ-like scale, μ=100, σ=15):**
$$\text{SIQ} = 100 + 15 \cdot \frac{C - 40}{18}$$

**Percentile:**
$$P = \Phi\!\left(\frac{\text{SIQ} - 100}{15}\right) \times 100$$

**Axis weights:**  Novelty 30% · Depth 25% · Synthesis 25% · Predictive Power 20%
