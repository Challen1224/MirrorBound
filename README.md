# MirrorBound

[![DOI](https://zenodo.org/badge/github/1519160701.svg)](https://doi.org/10.5281/zenodo.25826834)

**A Mathematical Separation Between Adaptive Control and Policy-Reflexive Self-Modeling**

MirrorBound is a minimal, zero-dependency Python benchmark and analytical framework that establishes a strict three-tier separation across:
- **Level 0:** Myopic exogenous adaptive control
- **Level 1:** Certainty-equivalent Adaptive LQR (RLS + DARE)
- **Level 2:** Policy-reflexive self-modeling (modeling how one's own control gain $k_t$ alters internal dynamics $b(k_t) = b_0 + \alpha k_t$)

## Core Results

| Benchmark | Baseline Defeated | Baseline Regret | MirrorBound Regret | Separation |
| :--- | :--- | :---: | :---: | :---: |
| `mirrorbound_02.py` | Level 0 (Myopic Adaptive) | 3,462,647.86 | **25.72** | **134,623x** |
| `mirrorbound_03.py` | Level 1 (Adaptive LQR) | 11,981,959.71 | **32.29** | **371,022x** |
| `mirrorbound_04.py` | Model-Free SPSA (Regime Shift) | 44,128.03 | **43.28** | **1,020x** |
| `mirrorbound_05.py` | Phase-Transition Sweep ($\alpha \in [0, -2.0]$) | 9,376,736.85 | **29.75** | **315,178x** |

## Quickstart

All core experiments use only the Python 3 standard library:

    python3 mirrorbound_02.py
    python3 mirrorbound_03.py
    python3 mirrorbound_04.py
    python3 mirrorbound_05.py

To regenerate the publication figures (`fig1_cobweb`, `fig2_phase_transition`, `fig3_regime_shift`):

    python3 -m venv .venv
    source .venv/bin/activate
    pip install matplotlib
    python3 generate_figures.py

## Paper
The LaTeX source is in `mirrorbound.tex`. Upload `mirrorbound.tex` alongside the three `.pdf` figures to Overleaf (or compile locally with `pdflatex mirrorbound.tex`) to build the full preprint.

## Information of v1
v1 erratum: A zero-action policy achieves lower regret than MirrorBound in benchmarks 02–04, and the 02 result labeled MirrorBound is the Level 1 agent. v1 does not establish that reflexive self-modeling is necessary. A revised benchmark is in progress.
