"""
SIQ Suite — Configuration
=========================
Edit this file to switch LLM backends, adjust API keys, and tune scoring weights.

PROVIDER options: "groq" | "gemini" | "ollama" | "openai"
"""

# ─────────────────────────────────────────────────────────────────────────────
# Active provider: change this one line to switch backends
# ─────────────────────────────────────────────────────────────────────────────
ACTIVE_PROVIDER = "groq"   # "groq" | "gemini" | "ollama" | "openai"

# ─────────────────────────────────────────────────────────────────────────────
# API Keys — paste yours here, or set as environment variables (preferred)
# ─────────────────────────────────────────────────────────────────────────────
import os

GROQ_API_KEY    = os.getenv("GROQ_API_KEY",    "YOUR_GROQ_API_KEY_HERE")
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY",  "YOUR_GEMINI_API_KEY_HERE")
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY",  "YOUR_OPENAI_API_KEY_HERE")

# ─────────────────────────────────────────────────────────────────────────────
# Model selection per provider
# ─────────────────────────────────────────────────────────────────────────────
MODELS = {
    "groq":   "llama-3.3-70b-versatile",      # Free tier, fast, strong reasoning
    "gemini": "gemini-1.5-flash",              # Free tier (15 req/min)
    "ollama": "mistral",                       # Local — run: ollama pull mistral
    "openai": "gpt-4o-mini",                   # Cheapest GPT-4 class
}

# Ollama host (change if running on a different port)
OLLAMA_HOST = "http://localhost:11434"

# ─────────────────────────────────────────────────────────────────────────────
# Scoring axis weights — must sum to 1.0
# Each axis is scored 0–100 by the LLM evaluator
# ─────────────────────────────────────────────────────────────────────────────
AXIS_WEIGHTS = {
    "Novelty":          0.30,   # How original/unprecedented is the idea?
    "Depth":            0.25,   # How rigorously is the reasoning developed?
    "Synthesis":        0.25,   # Cross-domain connection-making ability
    "Predictive_Power": 0.20,   # Does the work generate falsifiable predictions?
}

# ─────────────────────────────────────────────────────────────────────────────
# Statistical calibration — reference anchors for the SIQ scale
# Scores are estimated consensus academic assessments, NOT objective truth.
# These anchor the percentile distribution (mean=100, std=15, IQ-like scale).
# ─────────────────────────────────────────────────────────────────────────────
REFERENCE_ANCHORS = [
    # (Name, Era, Field, estimated_raw_composite [0–100], notes)
    ("John von Neumann",      "1903–1957", "Math/CS/Physics",    98.5, "QM axiomatization, game theory, stored-program architecture, operator algebras — unprecedented breadth"),
    ("Isaac Newton",          "1643–1727", "Physics/Math",       98.0, "Invented calculus, mechanics, optics, gravity — unified celestial/terrestrial physics"),
    ("Carl Friedrich Gauss",  "1777–1855", "Math/Physics",       97.5, "Disquisitiones, least squares, differential geometry, electromagnetism"),
    ("Leonhard Euler",        "1707–1783", "Math/Physics",       97.0, "Graph theory, complex analysis, mechanics — most prolific mathematician ever"),
    ("Albert Einstein",       "1879–1955", "Physics",            97.0, "Special/general relativity, photoelectric effect, Brownian motion — simultaneous paradigm shifts"),
    ("Richard Feynman",       "1918–1988", "Physics",            96.5, "Path integrals, QED, Feynman diagrams — plus extraordinary pedagogical synthesis"),
    ("Emmy Noether",          "1882–1935", "Math/Physics",       96.0, "Noether's theorem — symmetry↔conservation laws, abstract algebra"),
    ("Niels Bohr",            "1885–1962", "Physics",            95.5, "Atomic model, complementarity, Copenhagen interpretation — foundational QM"),
    ("Henri Poincaré",        "1854–1912", "Math/Physics",       95.5, "Topology, chaos theory, special relativity precursor, celestial mechanics"),
    ("Paul Dirac",            "1902–1984", "Physics",            95.0, "Dirac equation, antimatter prediction, quantum field theory foundations"),
    ("Werner Heisenberg",     "1901–1976", "Physics",            94.5, "Matrix mechanics, uncertainty principle, S-matrix theory"),
    ("Erwin Schrödinger",     "1887–1961", "Physics/Biology",    94.0, "Wave equation, 'What is Life?' — QM + biological synthesis"),
    ("Alan Turing",           "1912–1954", "CS/Math/Biology",    94.0, "Computability, Turing machine, morphogenesis — three unconnected paradigms"),
    ("Gottfried Leibniz",     "1646–1716", "Math/Philosophy",    93.5, "Calculus (independent), binary arithmetic, metaphysics"),
    ("James Clerk Maxwell",   "1831–1879", "Physics",            93.0, "Unified electricity/magnetism/light — predicted EM waves"),
    ("Marie Curie",           "1867–1934", "Chemistry/Physics",  91.5, "Radioactivity theory, two Nobel prizes, pioneered atomic decay"),
    ("Charles Darwin",        "1809–1882", "Biology",            91.0, "Natural selection — unified all of biology under one mechanism"),
    ("Linus Pauling",         "1901–1994", "Chemistry/Biology",  90.0, "Chemical bond theory, protein alpha-helix, Nobel Peace prize"),
    ("John Nash",             "1928–2015", "Math/Economics",     89.0, "Nash equilibrium — transformed game theory and economics"),
    ("Srinivasa Ramanujan",   "1887–1920", "Math",               96.0, "Intuitive leaps in number theory — theorems without proofs, later all verified"),
]

# ─────────────────────────────────────────────────────────────────────────────
# SIQ scale parameters (IQ-like: mean=100, std=15)
# ─────────────────────────────────────────────────────────────────────────────
SIQ_MEAN = 100.0
SIQ_STD  = 15.0

# The reference population raw composite for SIQ=100 (average educated adult)
# Raw composite of ~40/100 maps to SIQ=100 in our calibration
POPULATION_MEAN_RAW = 40.0
POPULATION_STD_RAW  = 18.0
