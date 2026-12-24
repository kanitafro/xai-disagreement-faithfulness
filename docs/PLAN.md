# Project Master Guide & Execution Blueprint

**Title:** When Explanation Methods Disagree: Can Disagreement Signal Unreliable Explanations?  
**Course:** Responsible AI — Faculty of Electrical Engineering, University of Sarajevo (December 2026)  
**Team:** Kanita Tafro, Suzan Alsayek, Džana Kopić  
**Deliverables:** Reproducible GitHub Repository + Project Page + IEEE Double-Column Paper (6–8 pages) + 12–15 min Presentation  

---

## 1. Project Overview & Professor's Expectations

This is a **research study**, not just a coding assignment. Our goal is to test whether **per-instance disagreement between LIME and SHAP** can serve as a reliable warning signal for **low explanation faithfulness**—and how **feature correlation** and **model class** affect that relationship.

### Key Expectations Checklist
* **Literature Review:** Ground the work in existing XAI disagreement, correlation, and faithfulness research; clearly explain the gap we fill.
* **Research Questions & Hypotheses:** Clearly defined, testable hypotheses with explicit baselines.
* **Methodological Rigor:** Systematic experiments, multiple seeds ($\ge 5$), pre-registered thresholds, confidence intervals, and robustness/failure-case analyses.
* **Responsible AI Implications:** Discuss what the findings mean for practitioners relying on post-hoc explanations in high-stakes decisions. *(Well-supported negative or inconclusive results are explicitly valid outcomes.)*
* **Reproducible GitHub Repo & Project Page:** Overview, methodology, setup/reproduction instructions, clean code, automated tests, results, and data access instructions.
* **IEEE Conference Paper (6–8 pages, double-column):** Abstract, Introduction, Related Work, Methodology, Experimental Setup, Results, Discussion, Limitations, Conclusion, References.
* **Presentation:** 12–15 minute talk presenting main findings.

---

## 2. Research Questions & Hypotheses

| ID | Research Question | Hypothesis | Status / Note |
| :--- | :--- | :--- | :--- |
| **H1** | Is higher disagreement linked to lower faithfulness? | Yes: the more LIME and SHAP disagree on an instance, the lower the faithfulness of the explanation. | Primary test: AUROC for detecting bottom 25% faithful explanations. |
| **H2** | Is disagreement more useful than simpler warning signs? | Disagreement detects low-faithfulness explanations better than **model confidence** or **LIME's own randomness (seed variance)**. | Pilot showed model confidence beat disagreement for LIME at $\rho = 0.9$. |
| **H3** | Does this depend on feature correlation and model class? | The strength of disagreement as a warning signal changes with feature correlation ($\rho$) and differs between linear models and tree models. | Test across $\rho \in \{0.0, 0.3, 0.6, 0.9\}$ and additive vs. pairwise interactions. |

### Crucial Distinction (Core to Methodology)
We explicitly separate two things that are often confused under feature correlation:
1. **Model faithfulness:** Does the explanation accurately reflect what the *trained model* actually does?
2. **Data-generating recovery:** Does the explanation recover the *true underlying rule* that created the synthetic data?

*(An explanation can be 100% faithful to a trained model that uses a shortcut, while still failing to match the true real-world rule.)*

---

## 3. Repository Setup (Start Here — Day 1)

Since we do not have the GitHub repo yet, create it with the following structure:

```text
xai-disagreement-faithfulness/
├── README.md                 # Project overview, setup, and exact reproduction commands
├── requirements.txt          # Pinned Python dependencies
├── config/
│   └── experiment.yaml       # Fixed seeds, correlation grid, pre-registered thresholds
├── data/
│   ├── raw/                  # Downloaded public dataset (HELOC or Adult) + access instructions
│   ├── synthetic/            # Generated synthetic CSVs/NPZs (or script outputs)
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data_gen.py           # Synthetic tabular generator (controlled rho & interactions)
│   ├── real_data.py          # Loader/preprocessor for HELOC or Adult Income
│   ├── models.py             # Logistic Regression & GBDT (XGBoost/LightGBM) training
│   ├── explainers.py         # LIME & SHAP wrappers (fixed targets & shared background)
│   ├── disagreement.py       # Top-k overlap, rank agreement, sign agreement, LIME variance
│   ├── faithfulness.py       # Simple (marginal) & realistic (conditional) masking metrics
│   └── evaluation.py         # AUROC, bootstrap CIs, baseline comparisons, statistical tests
├── tests/
│   ├── test_data_gen.py      # Verify correlation matrices & shapes
│   ├── test_disagreement.py  # Unit tests for rank/sign/top-k math
│   └── test_faithfulness.py  # Unit tests for masking & monotonicity logic
├── scripts/
│   ├── run_synthetic.py      # Full synthetic grid runner
│   ├── run_real.py           # Real dataset experiment runner
│   └── make_figures.py       # Regenerate all paper plots from saved results
├── results/
│   ├── tables/               # CSV summary tables
│   └── figures/              # High-res PDF/PNG plots for IEEE paper
└── docs/                     # GitHub Pages project page (index.md or HTML)
```

Recommended `requirements.txt`

```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
xgboost>=2.0
lightgbm>=4.0
lime>=0.2.0.1
shap>=0.43
scipy>=1.11
statsmodels>=0.14
matplotlib>=3.7
seaborn>=0.12
pyyaml>=6.0
pytest>=7.4
```

Initial Git Setup Commands
```bash
git init
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/
```

## 4. Experimental Design & Technical Specifications

### A. Datasets
1. **Synthetic Tabular Data (Primary):**
   * Features: $d = 8$ continuous features drawn from a multivariate normal distribution $\mathcal{N}(0, \boldsymbol{\Sigma})$ with controllable pairwise correlation $\rho \in \{0.0, 0.3, 0.6, 0.9\}$.
   * Target rules (known ground truth):
     * **No interactions (additive):** $y = \mathbf{1}(\beta^\top x + \epsilon > 0)$
     * **Pairwise interactions:** $y = \mathbf{1}(\beta^\top x + \sum_{(i,j)} \gamma_{ij} x_i x_j + \epsilon > 0)$
   * Held-out test set per setting: e.g., 250–500 instances per seed.
2. **Real-World Public Dataset (Final Validation):**
   * **HELOC** or **Adult Income** (choose one, document download link and preprocessing clearly in `data/raw/README.md`).
3. **Semi-Synthetic Data (Optional / Stretch Goal):**
   * Real feature distributions from HELOC/Adult with a synthetic label generated from our known rule. Only pursue after synthetic and real-data pipelines are complete.

### B. Models
* **Logistic Regression** (linear baseline)
  * *Pilot Fix Required:* In the pilot, LIME and SHAP gave identical rankings on logistic regression by design. Fix this by **explaining predicted probabilities** (instead of log-odds) and/or documenting this exact degenerate regime as a model-class finding.
* **Gradient-Boosted Trees (GBDT)** (XGBoost or LightGBM — non-linear model).

### C. Explainers & Fairness Constraints
* **LIME (`LimeTabularExplainer`)** and **SHAP (`TreeExplainer` / `KernelExplainer`)**
* **Shared target:** Explain the exact same model output function (e.g., probability of class 1) for both explainers.
* **Shared background data:** Use the same background/training sample distribution so disagreement is not caused by configuration mismatches.
* **Repetitions:** At least **5 random seeds** per experimental configuration.

### D. Metrics

#### 1. Disagreement Metrics (Per Instance $i$)
* **Top-$k$ overlap:** Fraction of shared features in the top-$k$ most important features by $|a_j|$ (e.g., $k = 3$ or Jaccard similarity).
* **Rank agreement:** Spearman's $\rho$ or Kendall's $\tau$ between LIME and SHAP feature rankings (disagreement $= 1 - \text{agreement}$).
* **Sign agreement:** Fraction of features (or top-$k$ features) where LIME and SHAP agree on the sign ($\text{sign}(a_j^{\text{LIME}}) = \text{sign}(a_j^{\text{SHAP}})$).

#### 2. Baseline Warning Signals (For H2)
* **Model confidence:** Distance from decision boundary (e.g., $|p(x) - 0.5|$ or entropy).
* **LIME seed variance:** Average disagreement across repeated LIME runs with different random seeds on the *same* instance.

#### 3. Faithfulness Metrics (Multi-Metric Fairness)
* **Simple masking (Marginal/Baseline deletion):** Replace top-$k$ features with training mean/baseline and measure output change $\Delta f$.
* **Realistic masking (Conditional imputation):** Replace masked features by sampling from $p(x_S \mid x_{\bar{S}})$ so correlated rows stay on-manifold (fixes the $\rho = 0.9$ issue).
* **Single-feature monotonicity:** Rank correlation between $|a_j|$ and actual output drop when feature $j$ alone is masked.
* **Sufficiency (keep-top-$k$):** Keep only top-$k$ features and mask all others; measure closeness to the original prediction.
* **Synthetic ground-truth check:** Compare attribution rankings against the *true data-generating rule* separately from *model faithfulness*.

#### 4. Evaluation Endpoint
* Pre-register the **"low faithfulness" label** as the **bottom 25% quantile** of the faithfulness score (run sensitivity checks at 10% and 20% if useful).
* Compute **AUROC with bootstrap 95% confidence intervals** on **held-out instances** for predicting low faithfulness using:
  1. LIME–SHAP disagreement
  2. Model confidence
  3. LIME seed variance
  4. *(Optional)* Simple combined score (disagreement + confidence)

---

## 5. Team Division of Work (3 Students)

| Member | Primary Role | Core Code Ownership | Paper Sections |
| :--- | :--- | :--- | :--- |
| **Student 1** | **Data, Models & Reproducibility** | `data_gen.py`, `real_data.py`, `models.py`, `tests/test_data_gen.py`, `README.md`, GitHub repo & project page | Experimental Setup (Data & Models), Reproducibility details |
| **Student 2** | **Explainers & Disagreement** | `explainers.py`, `disagreement.py`, `tests/test_disagreement.py`, Logistic Regression fix, `run_synthetic.py` | Methodology (Explainers & Disagreement), Results (Pilot + Full Disagreement) |
| **Student 3** | **Faithfulness, Stats & Paper Lead** | `faithfulness.py`, `evaluation.py`, `tests/test_faithfulness.py`, `make_figures.py`, statistical CIs | Related Work, Results (Faithfulness & AUROC), Discussion, Limitations, Conclusion |

*(All three team members review each other's PRs, help with the IEEE LaTeX formatting, and present ~4–5 minutes each in the 12–15 min talk.)*

---

## 6. 3-Week Execution Plan

### Week 1: Repo Setup, Fixes & Working Pipeline
* **Day 1–2:** Student 1 creates the GitHub repo, directory structure, `requirements.txt`, and `config/experiment.yaml`.
* **Day 3–4:**
  * Student 1 finishes `data_gen.py` ($\rho \in \{0.0, 0.3, 0.6, 0.9\}$, additive + pairwise interactions) and `models.py` (Logistic Regression + GBDT).
  * Student 2 implements `explainers.py` (fixed targets/background), tests the Logistic Regression probability vs. log-odds fix, and writes `disagreement.py`.
  * Student 3 implements `faithfulness.py` (both simple marginal and realistic conditional masking) and `evaluation.py` (pre-registered bottom-25% AUROC + CIs).
* **Day 5–7:** Write unit tests in `tests/` (`pytest` passing), run a 1–2 seed end-to-end smoke test on synthetic data, and push clean code.

### Week 2: Full Experiments, Real Dataset & Analysis
* **Day 8–10:**
  * Student 1 downloads and preprocesses the real-world dataset (**HELOC** or **Adult**) and trains models across $\ge 5$ seeds.
  * Student 2 runs the full synthetic grid ($\rho \times \text{interactions} \times \text{models} \times \ge 5\text{ seeds}$) and saves explanations + disagreement metrics.
* **Day 11–12:**
  * Student 2 runs LIME & SHAP on the real-world dataset.
  * Student 3 runs simple vs. realistic faithfulness evaluations across all synthetic and real runs, plus the **model faithfulness vs. data-generating recovery** comparison.
* **Day 13–14:**
  * Student 3 generates all summary CSV tables and publication-quality figures (`results/figures/`).
  * Team reviews findings together (especially failure cases, negative results, and H1–H3 outcomes).

### Week 3: IEEE Paper, Project Page & Presentation
* **Day 15–17:** Draft the **6–8 page IEEE double-column paper** in Overleaf/LaTeX:
  * **Abstract** (concise summary of question, setup, key result, takeaway)
  * **I. Introduction** (motivation, problem, contributions)
  * **II. Related Work** (Krishna et al. 2022, Neely et al. 2021, Schwarzschild et al. 2023, Chen et al. 2020, Janzing et al. 2020, etc.)
  * **III. Methodology** (RQs, H1–H3, synthetic rules, disagreement & dual faithfulness metrics)
  * **IV. Experimental Setup** (datasets, models, seeds, thresholds, baselines)
  * **V. Results** (disagreement vs. $\rho$, AUROC comparisons, simple vs. realistic masking, model vs. DGP recovery, real dataset)
  * **VI. Discussion & Responsible AI Implications** (when practitioners should/shouldn't trust disagreement, why model confidence matters)
  * **VII. Limitations & Failure Cases** (dataset scope, surrogate assumptions, correlation estimation)
  * **VIII. Conclusion & References**
* **Day 18–19:** Build the GitHub Pages **project page** (`docs/`), finalize `README.md` with exact reproduction steps, and verify a fresh-environment run.
* **Day 20–21:** Create slides for the **12–15 minute talk** (~4–5 min per student), run 2 timed rehearsals, polish final PDF and repo, and submit.

---

## 7. Quick Pre-Submission Quality Checklist
- [ ] `pytest tests/` passes with zero errors.
- [ ] `README.md` reproduces main tables/figures with documented commands and random seeds.
- [ ] GitHub Pages project page is live and links to the repo, paper PDF, and key figures.
- [ ] IEEE paper is **6–8 pages**, double-column, with all required sections and verified citations.
- [ ] Responsible AI implications and limitations are explicitly discussed (including negative/nuanced results).
- [ ] 12–15 minute presentation is timed and rehearsed.

