"""
SIQ Suite — Question Bank
==========================
18 diagnostic questions probing Novelty, Depth, Synthesis, and Predictive Power.

Each question is a dict:
    {
      "id":        str          — unique identifier
      "type":      str          — "open_synthesis" | "prediction" | "analogy" | "critique" | "design"
      "axes":      list[str]    — which SIQ axes this primarily probes
      "domain":    str          — field context
      "question":  str          — the prompt shown to the test-taker
      "context":   str          — background info given alongside (may be empty)
      "time_min":  int          — suggested minutes
      "difficulty": int         — 1=easy, 2=medium, 3=hard
    }

QUESTION TAXONOMY
─────────────────
open_synthesis  — No single right answer; tests cross-domain bridging
prediction      — Asks for a concrete testable claim about unknown outcomes
analogy         — Maps a structure in one domain onto another
critique        — Expose the flaw or gap in a presented argument
design          — Design an experiment or formalism to test something

CALIBRATION NOTE
────────────────
A score of 90+ on any question requires genuine originality — an idea the
evaluator has not seen proposed in the open literature. Treat these like
a research interview, not a textbook exam.
"""

QUESTIONS = [

    # ── TIER 1: SYNTHESIS ────────────────────────────────────────────────────

    {
        "id":       "S01",
        "type":     "open_synthesis",
        "axes":     ["Novelty", "Synthesis"],
        "domain":   "Cross-domain",
        "difficulty": 2,
        "time_min": 15,
        "question": (
            "Both thermodynamic entropy and Shannon information entropy share the same "
            "mathematical form: S = −Σ p_i log p_i.  "
            "Propose a physical system or phenomenon where this shared structure implies "
            "a non-obvious, testable connection between heat flow and information processing. "
            "Be specific: name the system, the predicted effect, and how you would measure it."
        ),
        "context": (
            "Landauer's principle (1961) establishes a minimum energy cost for bit erasure. "
            "Maxwell's demon thought experiment links information and thermodynamics. "
            "Your proposal should go beyond restating either of these."
        ),
    },

    {
        "id":       "S02",
        "type":     "open_synthesis",
        "axes":     ["Novelty", "Synthesis", "Predictive_Power"],
        "domain":   "Physics / Biology",
        "difficulty": 3,
        "time_min": 20,
        "question": (
            "Protein folding and quantum tunneling both involve a system finding a low-energy "
            "configuration through a high-dimensional landscape. "
            "Propose a rigorous analogy (not a metaphor) between the two: define a correspondence "
            "between specific mathematical objects in each framework. "
            "What does this analogy predict that could be experimentally falsified?"
        ),
        "context": (
            "Levinthal's paradox (1969): proteins fold in microseconds despite an astronomically "
            "large conformational space — implying a biased search mechanism. "
            "The WKB approximation describes quantum tunneling through classically forbidden regions."
        ),
    },

    {
        "id":       "S03",
        "type":     "open_synthesis",
        "axes":     ["Synthesis", "Depth"],
        "domain":   "Mathematics / Physics",
        "difficulty": 3,
        "time_min": 20,
        "question": (
            "Noether's theorem states that every continuous symmetry of the action of a physical "
            "system corresponds to a conserved quantity.  "
            "Can you identify a domain outside of physics — economics, biology, information theory, "
            "or social systems — where an analogous 'Noether-like' theorem might hold? "
            "State the symmetry, the conserved quantity, and the action-like functional explicitly."
        ),
        "context": "",
    },

    # ── TIER 2: PREDICTION ───────────────────────────────────────────────────

    {
        "id":       "P01",
        "type":     "prediction",
        "axes":     ["Predictive_Power", "Depth"],
        "domain":   "Condensed Matter Physics",
        "difficulty": 2,
        "time_min": 15,
        "question": (
            "A new two-dimensional material is discovered with a honeycomb lattice but with "
            "asymmetric sublattice potential — one sublattice has a higher on-site energy by Δ. "
            "Predict: (a) how this affects the linear Dirac spectrum of graphene, "
            "(b) what happens to the Berry phase, and (c) propose one experiment to confirm prediction (a)."
        ),
        "context": (
            "In pristine graphene, the two sublattices are equivalent, producing a zero-gap Dirac cone "
            "and a Berry phase of π around each valley. Breaking sublattice symmetry opens a gap."
        ),
    },

    {
        "id":       "P02",
        "type":     "prediction",
        "axes":     ["Predictive_Power", "Novelty"],
        "domain":   "Quantum Optics / Many-Body",
        "difficulty": 3,
        "time_min": 20,
        "question": (
            "You have a Bose-Einstein condensate in a cavity with a red-detuned laser driving the "
            "cavity mode. As the atom-photon coupling g increases, what sequence of phase transitions "
            "do you expect, and what order parameters characterize each? "
            "Predict a specific, measurable signature in the photon statistics that changes at the "
            "first transition."
        ),
        "context": (
            "The Dicke model describes N two-level atoms coupled to a single cavity mode. "
            "The superradiant quantum phase transition occurs at g_c = √(ωₐ ω_c)/2 "
            "where ωₐ and ω_c are the atomic and cavity frequencies."
        ),
    },

    {
        "id":       "P03",
        "type":     "prediction",
        "axes":     ["Predictive_Power", "Depth"],
        "domain":   "General Relativity / Cosmology",
        "difficulty": 2,
        "time_min": 12,
        "question": (
            "If the dark energy equation of state w = P/ρc² is not exactly −1 but instead "
            "w = −1 + ε for small ε > 0 (quintessence), propose three observational signatures "
            "that would distinguish this from a pure cosmological constant Λ. "
            "Rank them by current observational feasibility."
        ),
        "context": (
            "A cosmological constant has w = −1 exactly and is spatially and temporally uniform. "
            "Quintessence models allow w to evolve with the scale factor."
        ),
    },

    # ── TIER 3: ANALOGY ──────────────────────────────────────────────────────

    {
        "id":       "A01",
        "type":     "analogy",
        "axes":     ["Synthesis", "Novelty"],
        "domain":   "Mathematics",
        "difficulty": 2,
        "time_min": 12,
        "question": (
            "The Fourier transform decomposes a signal into frequency components — an eigenfunction "
            "expansion in a particular basis. "
            "Describe a physical or mathematical situation where a non-sinusoidal basis (wavelets, "
            "Hermite polynomials, Bessel functions, etc.) is not just computationally convenient "
            "but *physically necessary* in a deep sense — where the physics itself selects that basis. "
            "Explain why the basis is privileged."
        ),
        "context": "",
    },

    {
        "id":       "A02",
        "type":     "analogy",
        "axes":     ["Synthesis", "Novelty", "Depth"],
        "domain":   "Physics / Computer Science",
        "difficulty": 3,
        "time_min": 20,
        "question": (
            "Renormalization group (RG) flow in quantum field theory describes how a system's "
            "effective description changes with scale. "
            "Machine learning models (especially deep networks) also perform a kind of "
            "'coarse-graining' of data at each layer. "
            "Develop the analogy: what corresponds to the RG beta function in a deep neural network? "
            "What corresponds to fixed points, relevant/irrelevant operators, and universality classes? "
            "Are these mere metaphors, or can you formalize a specific mathematical equivalence?"
        ),
        "context": (
            "Mehta & Schwab (2014) showed a formal equivalence between the variational RG of "
            "Kadanoff and a particular restricted Boltzmann machine architecture. "
            "Go beyond restating this result."
        ),
    },

    {
        "id":       "A03",
        "type":     "analogy",
        "axes":     ["Synthesis", "Predictive_Power"],
        "domain":   "Economics / Statistical Mechanics",
        "difficulty": 2,
        "time_min": 15,
        "question": (
            "Market crashes and phase transitions in statistical mechanics share some phenomenological "
            "features: rapid state changes, diverging fluctuations near the transition, and "
            "long-range correlations. "
            "Identify the most precise formal analogy you can between the two. "
            "What quantity in finance corresponds to the order parameter? "
            "What corresponds to the control parameter approaching the critical point? "
            "State one quantitative prediction that follows from taking the analogy seriously."
        ),
        "context": "",
    },

    # ── TIER 4: CRITIQUE ─────────────────────────────────────────────────────

    {
        "id":       "C01",
        "type":     "critique",
        "axes":     ["Depth", "Novelty"],
        "domain":   "Quantum Mechanics",
        "difficulty": 2,
        "time_min": 12,
        "question": (
            "A student argues: 'Schrödinger's cat shows that quantum superposition extends to "
            "macroscopic objects. Since a cat can be simultaneously alive and dead, quantum "
            "mechanics invalidates classical logic entirely — there are no definite facts until "
            "observed.' "
            "Identify the precise logical and physical errors in this argument. "
            "Then state what the experiment *actually* implies about the measurement problem."
        ),
        "context": "",
    },

    {
        "id":       "C02",
        "type":     "critique",
        "axes":     ["Depth", "Predictive_Power"],
        "domain":   "Cosmology",
        "difficulty": 2,
        "time_min": 15,
        "question": (
            "A paper claims: 'The fine-tuning of the cosmological constant proves the multiverse, "
            "because only in an ensemble of universes with different Λ values would observers "
            "exist to measure Λ ≈ 10⁻¹²² (in Planck units).' "
            "What is the strongest scientific objection to this argument? "
            "Is this argument falsifiable? What would count as evidence against the multiverse hypothesis?"
        ),
        "context": "",
    },

    {
        "id":       "C03",
        "type":     "critique",
        "axes":     ["Depth", "Synthesis"],
        "domain":   "Biology / Information Theory",
        "difficulty": 3,
        "time_min": 20,
        "question": (
            "A biophysicist argues: 'DNA is just a physical storage medium, and evolution is "
            "just a compression algorithm that minimizes description length of the organism. "
            "Therefore, the second law of thermodynamics means complex life cannot spontaneously "
            "arise — it would violate entropy increase.' "
            "Identify every error in this argument. Explain precisely why life does not violate "
            "the second law, invoking the correct thermodynamic formalism."
        ),
        "context": "",
    },

    # ── TIER 5: DESIGN ───────────────────────────────────────────────────────

    {
        "id":       "D01",
        "type":     "design",
        "axes":     ["Predictive_Power", "Depth", "Novelty"],
        "domain":   "Quantum Physics / Experiment",
        "difficulty": 3,
        "time_min": 25,
        "question": (
            "Design an experiment — using currently feasible technology — to measure "
            "the Casimir force between two metamaterial plates whose permittivity has been "
            "engineered to be negative at specific frequencies. "
            "Specify: (a) the geometry, (b) the expected force sign and magnitude, "
            "(c) the primary systematic errors, (d) how you would confirm a repulsive Casimir regime."
        ),
        "context": (
            "The standard Casimir force between parallel perfect conductors at separation d is "
            "F/A = −ℏcπ²/(240 d⁴), attractive. Lifshitz theory extends this to real dielectrics. "
            "Boyer (1974) showed that a conducting plate facing a permeable plate produces repulsion."
        ),
    },

    {
        "id":       "D02",
        "type":     "design",
        "axes":     ["Novelty", "Predictive_Power", "Synthesis"],
        "domain":   "Condensed Matter / Topology",
        "difficulty": 3,
        "time_min": 25,
        "question": (
            "Propose a minimal physical system — specifying the Hamiltonian — that exhibits "
            "a topological phase transition driven by a non-thermal control parameter. "
            "Identify the topological invariant that changes, state what experimentally "
            "accessible quantity serves as its proxy, and name the edge/surface state that "
            "appears at the transition."
        ),
        "context": (
            "The Haldane model (1988) and the Kitaev chain (2001) are classic examples. "
            "Your proposal should be distinct from these and experimentally motivated."
        ),
    },

    {
        "id":       "D03",
        "type":     "design",
        "axes":     ["Synthesis", "Predictive_Power", "Depth"],
        "domain":   "Theoretical Physics",
        "difficulty": 3,
        "time_min": 25,
        "question": (
            "Formulate a Lagrangian (or effective field theory) for a system of your choosing "
            "that unifies two phenomena currently treated with separate formalisms. "
            "Explain: (a) the field content, (b) the symmetries, (c) how each original formalism "
            "emerges as a limit of your unified theory, (d) one new prediction that neither "
            "original theory makes."
        ),
        "context": (
            "Example of the kind of unification intended: the Landau-Ginzburg theory unifies "
            "superconductivity and phase transitions under a single ψ⁴ action. "
            "You are not constrained to condensed matter."
        ),
    },

    # ── TIER 6: OPEN HORIZON ─────────────────────────────────────────────────

    {
        "id":       "H01",
        "type":     "open_synthesis",
        "axes":     ["Novelty", "Depth", "Synthesis", "Predictive_Power"],
        "domain":   "Open",
        "difficulty": 3,
        "time_min": 30,
        "question": (
            "Identify what you believe is the deepest open problem in your primary field. "
            "State it precisely, explain why existing approaches have failed, "
            "propose a novel angle of attack (not previously published), "
            "and derive at least one consequence of your approach that is independently testable."
        ),
        "context": (
            "There is no correct answer. This question is scored entirely on originality, "
            "precision, and the quality of reasoning — not on whether your approach ultimately works."
        ),
    },

    {
        "id":       "H02",
        "type":     "prediction",
        "axes":     ["Novelty", "Predictive_Power"],
        "domain":   "Open",
        "difficulty": 3,
        "time_min": 20,
        "question": (
            "State three predictions about nature that you believe are true, "
            "are not yet experimentally confirmed, and are not widely held in the scientific community. "
            "For each: give your reasoning, estimate the probability you assign, "
            "and describe how the prediction could be tested within the next 10 years."
        ),
        "context": "",
    },

    {
        "id":       "H03",
        "type":     "open_synthesis",
        "axes":     ["Synthesis", "Novelty", "Depth"],
        "domain":   "Meta-science",
        "difficulty": 2,
        "time_min": 15,
        "question": (
            "Von Neumann said: 'In mathematics you don't understand things. You just get used to them.' "
            "Feynman said: 'If you can't explain it simply, you don't understand it.' "
            "These positions appear contradictory. Resolve the apparent contradiction — "
            "and in doing so, articulate your own theory of what mathematical/physical understanding "
            "actually is."
        ),
        "context": "",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def get_question_by_id(qid: str) -> dict:
    for q in QUESTIONS:
        if q["id"] == qid:
            return q
    raise KeyError(f"Question ID not found: {qid}")


def get_questions_by_type(qtype: str) -> list:
    return [q for q in QUESTIONS if q["type"] == qtype]


def get_questions_by_difficulty(level: int) -> list:
    return [q for q in QUESTIONS if q["difficulty"] == level]


def quick_battery() -> list:
    """Return a 4-question quick diagnostic (one per axis focus, ~1 hour total)."""
    return [
        get_question_by_id("S01"),   # Synthesis focus
        get_question_by_id("P01"),   # Predictive Power focus
        get_question_by_id("C01"),   # Depth/critique focus
        get_question_by_id("H02"),   # Novelty focus
    ]


def full_battery() -> list:
    """Return the full 18-question diagnostic battery."""
    return QUESTIONS
