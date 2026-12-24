## 1. Status Summary

| Item | Status | Notes |
| :--- | :--- | :--- |
| GitHub repo skeleton | ✅ Done | Directory structure, `requirements.txt`, `.venv` |
| `src/data_gen.py` (SynthGauss-style) | ✅ Done | Controlled `rho`, additive + pairwise labels |
| Synthetic grid manifest (40 configs) | ✅ Done | See Section 3 — all configs pass balance check |
| `src/models.py` (LR + GBDT) | ⏳ Pending | Next step in Week 1 |
| `src/explainers.py` (LIME + Linear/TreeSHAP) | ⏳ Pending | Config locked in Section 4 |
| `src/disagreement.py` | ⏳ Pending | Week 1 Day 5–7 per plan |
| `src/faithfulness.py` | ⏳ Pending | Week 1 Day 5–7 per plan |
| `tests/` (pytest) | ⏳ Pending | After explainers + disagreement |
| `data/raw/` HELOC loader | ⏳ Pending | HELOC only, per Week 1 decision |
| Smoke test end-to-end (1 seed) | ⏳ Pending | After models + explainers land |

**Conclusion for Week 1:** the synthetic backbone is stable and reproducible. The grid manifest below confirms that every `(rho, interaction, seed)` cell produces a well-balanced, correctly sized dataset. No degenerate cells, no crashes.

---

## 2. Generator Design (OpenXAI SynthGauss-Grounded)

Feature generation follows the **OpenXAI SynthGauss** mechanism [@agarwal2022openxai]:

- Features are drawn from a multivariate Gaussian with a **controlled equicorrelation matrix**  
  $\Sigma_{ij} = \rho$ for $i \neq j$, $\Sigma_{ii} = 1$.
- `d = 8` features, `n_samples = 500` per configuration, `test_size = 0.25` → `n_train = 375`, `n_test = 125`.
- **Sparsity:** masked weight vector $w_{\text{eff}} = m \odot w$, mirroring SynthGauss's sparse ground-truth weight structure.
- **Label rules:**
  - `additive`: $y = \mathbf{1}(\sigma(\beta^\top x) > \tau)$
  - `pairwise`: $y = \mathbf{1}(\sigma(\beta^\top x + \sum_{(i,j)} \gamma x_i x_j) > \tau)$ with $\gamma = 0.5$, pairs (0,1) and (2,3).
- $\tau$ is chosen by a **balanced-threshold search** so each dataset is approximately 50/50 class-balanced (mirrors SynthGauss's built-in thresholding).

**Compatibility note:** we do not adopt the full OpenXAI package because its source install pulls in PyTorch/torchvision, which triggers a Windows `Bad Image (0xc0e90002)` error on Python 3.13. Our `data_gen.py` reproduces the SynthGauss **feature + sparsity mechanism** and adds an interaction layer, which is exactly the “SynthGauss for correlation, custom interaction layer” strategy agreed in Week 1. Synthetic benchmark justification is anchored to XAI-Bench [@liu2021xai].

---

## 3. Synthetic Grid Manifest — Evidence

**Grid:** $\rho \in \{0.0, 0.3, 0.6, 0.9\} \times \{\text{additive}, \text{pairwise}\} \times \{0,1,2,3,4\} = 40$ configurations.  
**Command:** `python -m scripts.run_synthetic`  
**Output:** `results/tables/synthetic_grid_manifest.csv`

### Aggregate verification

| Check | Expected | Observed | Verdict |
| :--- | :--- | :--- | :--- |
| Total rows | 40 | 40 | ✅ |
| `n_train` | 375 | 375 across all rows | ✅ |
| `n_test` | 125 | 125 across all rows | ✅ |
| Class balance range | 0.45–0.55 | 0.461–0.525 | ✅ |
| Mean class balance | ≈ 0.50 | ≈ 0.498 | ✅ |
| Max deviation from 0.5 | ≤ 0.05 | 0.039 | ✅ |
| Missing / NaN cells | 0 | 0 | ✅ |

### Per-condition summary (mean across 5 seeds)

| rho | interaction | mean train_balance |
| :--- | :--- | :--- |
| 0.0 | additive | 0.507 |
| 0.0 | pairwise | 0.513 |
| 0.3 | additive | 0.502 |
| 0.3 | pairwise | 0.499 |
| 0.6 | additive | 0.496 |
| 0.6 | pairwise | 0.496 |
| 0.9 | additive | 0.494 |
| 0.9 | pairwise | 0.499 |

**Interpretation:** the balanced-threshold search is doing its job — every condition sits within ±0.02 of 0.50 on average. No correlation level or interaction type systematically biases the label distribution. This is the precondition for the next week's disagreement/faithfulness analysis.

---

## 4. Explainer Decision 

* **LIME**
    * Use the Python `lime` package, class `LimeTabularExplainer`.
    * **Citation**: `ribeiro2016why` — the original LIME paper.
    * **Configuration**: `discretize_continuous=False, num_samples=1000–2000`, fixed `random_state` per run. For seed-variance experiments, vary `random_state` and keep everything else fixed.
    * **Why**: This is the standard tabular LIME implementation. Reducing num_samples from the default 5000 keeps runtime manageable without changing the method’s logic.

* **SHAP for Logistic Regression**
    * Use `shap.LinearExplainer`, not KernelExplainer.
    * **Citations**: `lundberg2017unified` for the *SHAP framework*; `lundberg2020local` for the *SHAP implementation lineage* and the linear/tree explainer family.
    * **Why**: `LinearExplainer` computes exact SHAP values for linear models. KernelSHAP is model-agnostic but computationally prohibitive for your full grid. The SHAP paper explicitly presents model-specific explainers as part of the unified framework; `LinearExplainer` is the correct exact option for logistic regression.

* **SHAP for Gradient-Boosted Trees**
    * Use `shap.TreeExplainer` with `feature_perturbation="interventional"` and a shared background sample.
    * **Citations**: `lundberg2020local` for TreeSHAP; `janzing2020feature` for the interventional/observational distinction.
    * **Why**: `TreeSHAP` is exact for tree ensembles and fast. Interventional `TreeSHAP` is the appropriate choice when you want to hold a fixed background distribution and avoid the observational/conditional path-dependent ambiguity discussed by Janzing et al.

* **Do not use**
    * `KernelExplainer` / `KernelSHAP` as the **main explainer**: too slow for the full synthetic grid and LIME seed-variance runs.
    * `TreeExplainer` for **logistic regression**: not applicable.
    * `LinearExplainer` for **GBDT**: not applicable.

| Model | SHAP | LIME | Citations |
| :--- | :--- | :--- | :--- |
| Logistic Regression | `shap.LinearExplainer` (exact) | `LimeTabularExplainer`, `num_samples=1000`, `discretize_continuous=False`, fixed `random_state` | [@lundberg2017unified; @lundberg2020local; @ribeiro2016why] |
| GBDT (XGBoost / LightGBM) | `shap.TreeExplainer(feature_perturbation="interventional", data=background_100_to_1000)` | Same LIME configuration | [@lundberg2020local; @janzing2020feature; @ribeiro2016why] |

**Shared constraints:**
- Same target output for both explainers: **class-1 predicted probability**.
- Same background / training sample distribution.
- `KernelExplainer` is **not** used — too slow for the full grid.
- A known degenerate regime is expected on Logistic Regression: LIME's local surrogate and LinearSHAP can agree by construction. This is a **model-class finding** for H3, not a bug.

---

## 5. Storytelling Block (Week 1)

### 5.1 One-sentence hook
LIME and SHAP disagree not only when something is broken, but because they answer different questions about the same prediction — and feature correlation plus non-linear model geometry turn those theoretical differences into visible conflicts on individual rows [@krishna2024disagreement; @ribeiro2016why; @lundberg2017unified].

### 5.2 Two auditors, one decision
Imagine a HELOC applicant is denied credit. Two auditors — LIME and SHAP — are asked to explain why. They see the same model and the same applicant, but they return different memos. This is the disagreement problem in practice: practitioners face conflicting explanations and often lack a principled rule for choosing one [@krishna2024disagreement]. Our project asks whether that conflict can be used as a warning signal: when LIME and SHAP disagree on an instance, is the explanation less faithful to the model?

### 5.3 Four types of disagreement
We decompose disagreement into four measurable forms, following the practitioner-oriented taxonomy of Krishna et al. and the empirical disagreement analysis of Roy et al. [@krishna2024disagreement; @roy2022why]:

1. **Membership (top-k):** the methods choose different top reasons.
2. **Ranking (order):** same reasons, different priority.
3. **Direction (sign):** opposite claims about whether a feature helped or hurt.
4. **Magnitude (scale):** same direction, wildly different weight.

A rank swap between two nearly tied features is less dangerous than a sign flip. That is why we report top-k overlap, rank agreement, sign agreement, and attribution distance separately.

### 5.4 Why disagreement happens
1. **Different mathematical questions.** LIME fits a local surrogate; SHAP allocates coalition credit relative to a baseline [@ribeiro2016why; @lundberg2017unified].
2. **Off-manifold “unicorn” perturbations.** When features are correlated, mutating one while holding the others fixed creates unrealistic inputs — this is exactly the mechanism controlled by \$rho \in \{0.0, 0.3, 0.6, 0.9\}$.
3. **Smooth surfaces vs. jagged cliffs.** Linear/additive models are forgiving; gradient-boosted trees with thresholds and interactions create sharp kinks where local approximations split.
4. **Measurement artifacts.** Background choice, output scale, and LIME's own sampling randomness can manufacture disagreement unrelated to model unreliability — hence fixed targets, shared background, and LIME seed variance as a baseline.

The synthetic design is anchored in OpenXAI's SynthGauss-style correlation-controlled Gaussian generation and XAI-Bench's synthetic benchmark logic [@agarwal2022openxai; @liu2021xai].

### 5.5 Punchline for Week 1
Disagreement is **not** a standalone truth detector. If it is mostly measurement artifact, the audit setup must be fixed first. If it is driven by correlation and model geometry, it may warn us — but only conditionally. In high-correlation regimes, both explainers can be fooled by the same off-manifold region and still agree, producing **low disagreement with low faithfulness**. This is exactly the nuance our HELOC and synthetic experiments are designed to test, and it aligns with the theoretical limits of feature attribution [@bilodeau2024impossibility].

---

## 6. Real Dataset Decision — HELOC

- **Dataset:** FICO HELOC, OpenML ID `45023` [@fico2018heloc; @openml2024heloc; @vanschoren2013openml].
- **Why:** tangible high-stakes credit decision; strong bureau-history collinearity; already a standard tabular XAI benchmark in OpenXAI [@agarwal2022openxai].
- **Preprocessing policy (documented in `data/raw/README.md`):** treat HELOC special values (`-7`, `-8`, `-9`) explicitly; do not silently impute. Report the exact policy.
- **Scope for course project:** HELOC only. A second domain (e.g., Breast Cancer Wisconsin) is deferred to the publication extension.
    - **Second dataset**: Keep it as a publication extension, not a Week 1–3 requirement. Add it only after the course submission, when the synthetic grid and HELOC pipeline are stable.


## 7. Citations (Week 1 Reference List)

```bibtex
@article{krishna2024disagreement,
  title   = {The Disagreement Problem in Explainable Machine Learning: A Practitioner's Perspective},
  author  = {Krishna, Satyapriya and Han, Tessa and Gu, Alex and Wu, Steven and Jabbari, Shahin and Lakkaraju, Himabindu},
  journal = {Transactions on Machine Learning Research},
  year    = {2024},
  url     = {https://openreview.net/forum?id=jESY2WTZCe}
}

@article{agarwal2022openxai,
  title   = {OpenXAI: Towards a Transparent Evaluation of Model Explanations},
  author  = {Agarwal, Chirag and Krishna, Satyapriya and Saxena, Eshika and Pawelczyk, Martin and Johnson, Nari and Puri, Isha and Zitnik, Marinka and Lakkaraju, Himabindu},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {35},
  pages   = {15784--15799},
  year    = {2022}
}

@article{bilodeau2024impossibility,
  title   = {Impossibility theorems for feature attribution},
  author  = {Bilodeau, Blair and Jaques, Natasha and Koh, Pang Wei and Kim, Been},
  journal = {Proceedings of the National Academy of Sciences},
  volume  = {121},
  number  = {2},
  pages   = {e2304406120},
  year    = {2024},
  doi     = {10.1073/pnas.2304406120}
}

@inproceedings{roy2022why,
  title        = {Why Don't XAI Techniques Agree? Characterizing the Disagreements Between Post-hoc Explanations of Defect Predictions},
  author       = {Roy, Saumendu and Laberge, Gabriel and Roy, Banani and Khomh, Foutse and Nikanjam, Amin and Mondal, Saikat},
  booktitle    = {2022 IEEE International Conference on Software Maintenance and Evolution (ICSME)},
  pages        = {444--448},
  year         = {2022},
  organization = {IEEE}
}

@inproceedings{liu2021xai,
  title     = {Synthetic Benchmarks for Scientific Research in Explainable Machine Learning},
  author    = {Liu, Yang and Khandagale, Sujay and White, Colin and Neiswanger, Willie},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  volume    = {1},
  year      = {2021}
}

@inproceedings{ribeiro2016why,
  title     = {``Why Should I Trust You?'': Explaining the Predictions of Any Classifier},
  author    = {Ribeiro, Marco Tulio and Singh, Sameer and Guestrin, Carlos},
  booktitle = {Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages     = {1135--1144},
  year      = {2016},
  doi       = {10.1145/2939672.2939778}
}

@inproceedings{lundberg2017unified,
  title     = {A Unified Approach to Interpreting Model Predictions},
  author    = {Lundberg, Scott M. and Lee, Su-In},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  pages     = {4765--4774},
  year      = {2017}
}

@article{lundberg2020local,
  title   = {From local explanations to global understanding with explainable AI for trees},
  author  = {Lundberg, Scott M. and Erion, Gabriel and Chen, Hugh and DeGrave, Alex and Prutkin, Jordan M. and Nair, Bala and Katz, Ronit and Himmelfarb, Jonathan and Bansal, Nisha and Lee, Su-In},
  journal = {Nature Machine Intelligence},
  volume  = {2},
  number  = {1},
  pages   = {56--67},
  year    = {2020},
  doi     = {10.1038/s42256-019-0138-9}
}

@inproceedings{janzing2020feature,
  title        = {Feature relevance quantification in explainable AI: A causal problem},
  author       = {Janzing, Dominik and Minorics, Lenon and Bl{\"o}baum, Patrick},
  booktitle    = {International Conference on Artificial Intelligence and Statistics},
  pages        = {2907--2916},
  year         = {2020},
  organization = {PMLR}
}

@misc{fico2018heloc,
  title        = {FICO Explainable Machine Learning Challenge: HELOC Dataset},
  author       = {{Fair Isaac Corporation}},
  year         = {2018},
  howpublished = {[Data set]},
  note         = {Available at \url{https://community.fico.com/s/explainable-machine-learning-challenge}}
}

@misc{openml2024heloc,
  title        = {HELOC (Home Equity Line of Credit)},
  author       = {{OpenML}},
  year         = {2024},
  howpublished = {[Data set]},
  note         = {OpenML ID 45023. \url{https://www.openml.org/d/45023}}
}

@article{vanschoren2013openml,
  title   = {OpenML: Networked science in machine learning},
  author  = {Vanschoren, Joaquin and van Rijn, Jan N. and Bischl, Bernd and Torgo, Luis},
  journal = {ACM SIGKDD Explorations Newsletter},
  volume  = {15},
  number  = {2},
  pages   = {49--60},
  year    = {2013},
  doi     = {10.1145/2641190.2641192}
}
```

| Week 1 component | Citation keys |
|---|---|
| Disagreement problem and taxonomy | `krishna2024disagreement`, `roy2022why` |
| OpenXAI benchmark and SynthGauss anchor | `agarwal2022openxai` |
| XAI-Bench synthetic benchmark anchor | `liu2021xai` |
| LIME explainer | `ribeiro2016why` |
| SHAP framework | `lundberg2017unified` |
| TreeSHAP / linear-model SHAP implementation | `lundberg2020local` |
| Interventional vs. observational SHAP | `janzing2020feature` |
| Theoretical limits / why faithfulness checks matter | `bilodeau2024impossibility` |
| HELOC dataset | `fico2018heloc`, `openml2024heloc` |
| Optional recent unit-test benchmark | `lee2025xaiunits` |

## 8. Next Steps (Week 1 remaining → Week 2)
* `src/models.py` — Logistic Regression + XGBoost/LightGBM, deterministic seeds.
* `src/explainers.py` — implement the locked configuration (Section 4); shared background, shared probability target.
* `src/disagreement.py` — top-k overlap, Spearman/Kendall rank agreement, sign agreement, LIME seed variance.
* `src/faithfulness.py` — marginal deletion + conditional-imputation deletion, monotonicity, sufficiency.
* `tests/` — unit tests for disagreement math and masking logic.
* **End-to-end smoke test** — one seed, one rho, one interaction type, LR + GBDT, both explainers, both disagreement and faithfulness.
* **Timing benchmark** — confirm LIME + TreeSHAP run within budget before launching the full 40-config grid.
* **HELOC loader** — src/real_data.py with documented special-value policy.

**Week 1 exit criterion**: smoke test passes end-to-end on 1 seed, pytest `tests/` green, and the timing benchmark gives a green light for the Week 2 full grid.

