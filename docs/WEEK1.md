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
    * **Configuration**: `discretize_continuous=False, num_samples=2000, sample_around_instance=False` (the library default, stated explicitly), fixed `random_state` per run. `sample_around_instance` matters: by default LIME samples around the training mean, not the applicant. In a quick synthetic check (tree model, 23 features) switching it changed LIME–SHAP rank agreement from 0.64 to 0.42, so `sample_around_instance=True` and the kernel width are a pre-registered sensitivity check on the exploration split. For seed-variance experiments, vary `random_state` and keep everything else fixed.
    * **Why**: This is the standard tabular LIME implementation. Reducing num_samples from the default 5000 keeps runtime manageable without changing the method’s logic.

* **SHAP for Logistic Regression**
    * Explain the class-1 **probability** (`predict_proba(X)[:, 1]`) with a model-agnostic SHAP explainer and the shared background sample (`shap.maskers.Independent`, same 100 rows as TreeSHAP). Do **not** use `LinearExplainer`.
    * **Synthetic data (d = 8)**: `shap.explainers.Exact` — exact interventional SHAP values (2^8 = 256 coalitions), no sampling noise, and fast (~0.4 s per 200 rows in our check).
    * **HELOC (d ≈ 23)**: exact is infeasible (2^23 coalitions), so use `shap.PermutationExplainer` with `max_evals >= 3000` and a fixed `seed`.
    * **Citations**: `lundberg2017unified` for the *SHAP framework*; `strumbelj2014explaining` for the permutation-sampling estimate of Shapley values that `PermutationExplainer` implements.
    * **Why not `LinearExplainer`**: it explains the model's **log-odds**, not the probability (checked: its SHAP values + base value equal `decision_function`, not `predict_proba`). With a probability target it would make LIME and SHAP explain different outputs and create artificial disagreement.
    * **Sampling noise (important)**: `PermutationExplainer` is an approximation, so its own randomness can look like LIME–SHAP disagreement. In our check (d = 23, 100 background rows), the mean difference between two seeds, relative to the mean |SHAP value|, was 6.5% with the default `max_evals`, 4.0% at 1000, 2.5% at 3000 and 1.3% at 10000 (about 5 s per 100 rows at 3000). We therefore (1) use at least 3000 evaluations and (2) run SHAP with two seeds on HELOC and report this SHAP seed noise next to LIME's seed variance as a noise floor. TreeSHAP and Exact have no such noise.
    * **Side effect (wanted)**: on the probability scale logistic regression is no longer linear, so LIME and SHAP no longer agree by construction. The pilot's degenerate LR result came from explaining log-odds.

* **SHAP for Gradient-Boosted Trees**
    * Use `shap.TreeExplainer` with `feature_perturbation="interventional"` and a shared background sample.
    * **Citations**: `lundberg2020local` for TreeSHAP; `janzing2020feature` for the interventional/observational distinction.
    * **Why**: `TreeSHAP` is exact for tree ensembles and fast. Interventional `TreeSHAP` is the appropriate choice when you want to hold a fixed background distribution and avoid the observational/conditional path-dependent ambiguity discussed by Janzing et al.

* **Do not use**
    * `KernelExplainer` / `KernelSHAP` as the **main explainer**: too slow for the full synthetic grid and LIME seed-variance runs.
    * `TreeExplainer` for **logistic regression**: not applicable.
    * `LinearExplainer` for **GBDT**: not applicable.
    * `LinearExplainer` for **logistic regression** when the target is the probability: it explains log-odds (see above).

| Model | SHAP | LIME | Citations |
| :--- | :--- | :--- | :--- |
| Logistic Regression | Synthetic: `shap.explainers.Exact(f_proba, shap.maskers.Independent(background))`; HELOC: `shap.PermutationExplainer(f_proba, shap.maskers.Independent(background), seed=s)` with `max_evals>=3000` | `LimeTabularExplainer`, `num_samples=1000`, `discretize_continuous=False`, fixed `random_state` | [@lundberg2017unified; @strumbelj2014explaining; @ribeiro2016why] |
| GBDT (XGBoost / LightGBM) | `shap.TreeExplainer(model, data=background, feature_perturbation="interventional", model_output="probability")` (same 100 background rows) | Same LIME configuration | [@lundberg2020local; @janzing2020feature; @ribeiro2016why] |

**Shared constraints:**
- Same target output for both explainers: **class-1 predicted probability**.
- Same background sample for all SHAP explainers (the same 100 training rows; the `Independent` masker uses at most 100 rows by default).
- `KernelExplainer` is **not** used — too slow for the full grid.
- LIME and SHAP agree by construction on logistic regression **only on the log-odds scale** (the pilot's degenerate result). On the probability scale this no longer holds, so LR becomes a real comparison. We can report the log-odds case as a robustness check.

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
2. **Off-manifold “unicorn” perturbations.** When features are correlated, mutating one while holding the others fixed creates unrealistic inputs — this is exactly the mechanism controlled by $\rho \in \{0.0, 0.3, 0.6, 0.9\}$.
3. **Smooth surfaces vs. jagged cliffs.** Linear/additive models are forgiving; gradient-boosted trees with thresholds and interactions create sharp kinks where local approximations split.
4. **Measurement artifacts.** Background choice, output scale, and LIME's own sampling randomness can manufacture disagreement unrelated to model unreliability — hence fixed targets, shared background, and LIME seed variance as a baseline.

The synthetic design is anchored in OpenXAI's SynthGauss-style correlation-controlled Gaussian generation and XAI-Bench's synthetic benchmark logic [@agarwal2022openxai; @liu2021xai].

### 5.5 Punchline for Week 1
Disagreement is **not** a standalone truth detector. If it is mostly measurement artifact, the audit setup must be fixed first. If it is driven by correlation and model geometry, it may warn us — but only conditionally. In high-correlation regimes, both explainers can be fooled by the same off-manifold region and still agree, producing **low disagreement with low faithfulness**. This is exactly the nuance our HELOC and synthetic experiments are designed to test, and it aligns with the theoretical limits of feature attribution [@bilodeau2024impossibility].

---

## 6. Real Dataset Decision — HELOC

- **Dataset:** FICO HELOC, OpenML ID `45553` (FICO-HELOC-cleaned: all 23 features; rows that are entirely `-9` removed; special values `-7`, `-8`, `-9` encoded as missing) [@fico2018heloc; @openml2024heloc; @vanschoren2013openml]. Not ID `45023`: that copy was transformed for a tabular benchmark (10,000 rows, 22 features).
- **Why:** tangible high-stakes credit decision; strong bureau-history collinearity; already a standard tabular XAI benchmark in OpenXAI [@agarwal2022openxai].
- **Preprocessing policy (documented in `data/raw/README.md`):** special values arrive as missing in `45553`; impute with the training-fold median and add a missing-indicator only for features where missing values exceed 5%, so LIME and mean replacement never create impossible values. Report the exact policy and the final row count.
- **Scope for course project:** HELOC only. A second domain (e.g., Breast Cancer Wisconsin) is deferred to the publication extension.
    - **Second dataset**: Keep it as a publication extension, not a Week 1–3 requirement. Add it only after the course submission, when the synthetic grid and HELOC pipeline are stable.


## 7. Adding a Third Model Class — Multi-Layer Perceptron (MLP)

### 7.1 Rationale and research question link

Our current design compares **Logistic Regression** (linear, interpretable) and **GBDT** (non-linear, tree-based, discontinuous) [@lundberg2020local]. Adding an **MLP** gives a third, fundamentally different model geometry:

- **Smooth but highly non-linear:** no axis-aligned splits; gradients are defined everywhere.
- **Dense interactions:** every output depends on every input, unlike sparse trees or linear additive terms.
- **Different attribution behavior:** SHAP requires gradient-based approximation (`DeepExplainer` / `GradientExplainer`) rather than `TreeExplainer` or `LinearExplainer`.

This directly strengthens **H3** (“model class matters”): we can test whether LIME–SHAP disagreement behaves differently on a smooth neural surface versus a jagged tree surface, and whether disagreement-as-warning is model-class-dependent.

### 7.2 Architecture (compact tabular MLP)

Keep the network small and deterministic — a large network is unnecessary for `d = 8` and would add variance without benefit.

| Component | Specification |
| :--- | :--- |
| Input | \(d = 8\) continuous features (standardized) |
| Hidden layers | 2 layers × 64 units, ReLU activation |
| Output | 1 unit, sigmoid (class-1 probability) |
| Dropout | 0.0 (no dropout — keeps explanations stable) |
| Regularization | L2 weight decay \(10^{-4}\) |
| Loss | Binary cross-entropy |
| Optimizer | Adam, lr \(= 10^{-3}\), weight decay \(10^{-4}\) |
| Batch size | 64 |
| Epochs | 100 with early stopping on validation loss (patience 10) |
| Seeds | 5 seeds per configuration, matching LR and GBDT |

**Why this size:** the synthetic grid is \(d = 8\) and HELOC is \(\approx 23\) features after preprocessing. A 2×64 MLP has enough capacity to represent the pairwise interaction structure \(x_i x_j\) but remains small enough for per-instance gradient-based SHAP to be fast. Recent tabular benchmarks show compact MLPs are competitive with tree ensembles on tabular data while being simpler to explain with `DeepExplainer`.

### 7.3 Hardware and training budget (NVIDIA L40S, 48 GB)

- **Device:** single NVIDIA L40S, 48 GB GDDR6, Ada Lovelace. The MLP is tiny relative to VRAM; the L40S is used for **training speed and parallel seed runs**, not for capacity.
- **Per-configuration training time:** < 2 minutes for 500 samples (synthetic) and < 5 minutes for HELOC (≈ 10.5k rows), including 5 seeds.
- **Explainability compute:** `DeepExplainer` is a backward-pass method — roughly **one backward pass per background sample** instead of thousands of forward passes. With a 100–200 row background, per-instance explanation is on the order of milliseconds to a few hundred milliseconds .
- **Total MLP overhead:** the MLP adds a third model class to the existing \(4 \rho \times 2 \text{interaction} \times 5 \text{seed} = 40\)-config synthetic grid plus HELOC. This is well within the 21-day budget and does not require reducing the LR/GBDT grid.

### 7.4 Explainer decision for the MLP

| Explainer | Implementation | Why |
| :--- | :--- | :--- |
| **SHAP** | `shap.DeepExplainer` with a **fixed background of 100–200 training rows** | Fast gradient-based SHAP approximation for neural networks; averages over the background distribution so attributions sum approximately to $f(x) - E[f(x)]$ |
| **LIME** | Same `LimeTabularExplainer` configuration as LR/GBDT: `num_samples=2000`, `discretize_continuous=False`, `sample_around_instance=False`, fixed `random_state` | Keeps the explainer configuration identical across model classes, so disagreement is attributable to model geometry, not explainer settings |

**Why not `KernelExplainer` for the MLP:** `KernelExplainer` is model-agnostic but requires thousands of forward passes per instance; it is too slow for the full grid and LIME seed-variance runs. `DeepExplainer` is the standard neural-network SHAP path in the `shap` library.

**Why not `GradientExplainer` as primary:** `GradientExplainer` (Expected Gradients) is a valid alternative and sometimes more stable for MLPs, but `DeepExplainer` is the more widely used default for tabular neural networks and is directly comparable to the `TreeExplainer` / `LinearExplainer` setup via the shared background-sample protocol. We document `GradientExplainer` as a robustness check in the limitations/future-work section, not as the main explainer.

### 7.5 Updated experimental grid

| Dimension | LR | GBDT | MLP |
| :--- | :--- | :--- | :--- |
| Synthetic $\rho$ grid | 0.0, 0.3, 0.6, 0.9 | same | same |
| Interaction | additive, pairwise | same | same |
| Seeds | 5 | 5 | 5 |
| SHAP explainer | `Exact` (synthetic) / `PermutationExplainer` (HELOC), probability target | `TreeExplainer` (interventional, probability) | `DeepExplainer` (fixed background) |
| LIME explainer | `LimeTabularExplainer` | same | same |
| HELOC | yes | yes | yes |
| Faithfulness metrics | marginal + conditional masking | same | same |

The MLP is **not** a replacement for LR or GBDT — it is a third model class that lets us answer whether the disagreement–faithfulness relationship is specific to tree geometry or generalizes to smooth neural surfaces.


## 8. Citations (Week 1 Reference List)

```bibtex
@article{krishna2024disagreement,
  title   = {{The Disagreement Problem in Explainable Machine Learning: A Practitioner's Perspective}},
  author  = {Krishna, Satyapriya and Han, Tessa and Gu, Alex and Wu, Steven and Jabbari, Shahin and Lakkaraju, Himabindu},
  journal = {Transactions on Machine Learning Research},
  year    = {2024},
  url     = {https://openreview.net/forum?id=jESY2WTZCe}
}

@article{agarwal2022openxai,
  title   = {{OpenXAI: Towards a Transparent Evaluation of Model Explanations}},
  author  = {Agarwal, Chirag and Krishna, Satyapriya and Saxena, Eshika and Pawelczyk, Martin and Johnson, Nari and Puri, Isha and Zitnik, Marinka and Lakkaraju, Himabindu},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {35},
  pages   = {15784--15799},
  year    = {2022}
}

@article{bilodeau2024impossibility,
  title   = {{Impossibility theorems for feature attribution}},
  author  = {Bilodeau, Blair and Jaques, Natasha and Koh, Pang Wei and Kim, Been},
  journal = {Proceedings of the National Academy of Sciences},
  volume  = {121},
  number  = {2},
  pages   = {e2304406120},
  year    = {2024},
  doi     = {10.1073/pnas.2304406120}
}

@inproceedings{roy2022why,
  title        = {{Why Don't XAI Techniques Agree? Characterizing the Disagreements Between Post-hoc Explanations of Defect Predictions}},
  author       = {Roy, Saumendu and Laberge, Gabriel and Roy, Banani and Khomh, Foutse and Nikanjam, Amin and Mondal, Saikat},
  booktitle    = {2022 IEEE International Conference on Software Maintenance and Evolution (ICSME)},
  pages        = {444--448},
  year         = {2022},
  organization = {IEEE}
}

@inproceedings{liu2021xai,
  title     = {{Synthetic Benchmarks for Scientific Research in Explainable Machine Learning}},
  author    = {Liu, Yang and Khandagale, Sujay and White, Colin and Neiswanger, Willie},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  volume    = {1},
  year      = {2021}
}

@inproceedings{ribeiro2016why,
  title     = {{``Why Should I Trust You?'': Explaining the Predictions of Any Classifier}},
  author    = {Ribeiro, Marco Tulio and Singh, Sameer and Guestrin, Carlos},
  booktitle = {Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages     = {1135--1144},
  year      = {2016},
  doi       = {10.1145/2939672.2939778}
}

@inproceedings{lundberg2017unified,
  title     = {{A Unified Approach to Interpreting Model Predictions}},
  author    = {Lundberg, Scott M. and Lee, Su-In},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  pages     = {4765--4774},
  year      = {2017}
}

@article{lundberg2020local,
  title   = {{From local explanations to global understanding with explainable AI for trees}},
  author  = {Lundberg, Scott M. and Erion, Gabriel and Chen, Hugh and DeGrave, Alex and Prutkin, Jordan M. and Nair, Bala and Katz, Ronit and Himmelfarb, Jonathan and Bansal, Nisha and Lee, Su-In},
  journal = {Nature Machine Intelligence},
  volume  = {2},
  number  = {1},
  pages   = {56--67},
  year    = {2020},
  doi     = {10.1038/s42256-019-0138-9}
}

@inproceedings{janzing2020feature,
  title        = {{Feature relevance quantification in explainable AI: A causal problem}},
  author       = {Janzing, Dominik and Minorics, Lenon and Bl{\"o}baum, Patrick},
  booktitle    = {International Conference on Artificial Intelligence and Statistics},
  pages        = {2907--2916},
  year         = {2020},
  organization = {PMLR}
}

@article{strumbelj2014explaining,
  title   = {{Explaining prediction models and individual predictions with feature contributions}},
  author  = {{\v{S}}trumbelj, Erik and Kononenko, Igor},
  journal = {Knowledge and Information Systems},
  volume  = {41},
  number  = {3},
  pages   = {647--665},
  year    = {2014},
  doi     = {10.1007/s10115-013-0679-x}
}

@misc{fico2018heloc,
  title        = {{FICO Explainable Machine Learning Challenge: HELOC Dataset}},
  author       = {{Fair Isaac Corporation}},
  year         = {2018},
  howpublished = {[Data set]},
  note         = {Available at \url{https://community.fico.com/s/explainable-machine-learning-challenge}}
}

@misc{openml2024heloc,
  title        = {{FICO-HELOC-cleaned}},
  author       = {{OpenML}},
  year         = {2023},
  howpublished = {[Data set]},
  note         = {OpenML ID 45553. \url{https://www.openml.org/d/45553}}
}

@article{vanschoren2013openml,
  title   = {{OpenML: Networked science in machine learning}},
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
| PermutationExplainer (permutation-sampling Shapley values) | `strumbelj2014explaining` |
| Interventional vs. observational SHAP | `janzing2020feature` |
| Theoretical limits / why faithfulness checks matter | `bilodeau2024impossibility` |
| HELOC dataset | `fico2018heloc`, `openml2024heloc` |
| Optional recent unit-test benchmark | `lee2025xaiunits` |


### 8.1 Additional citations for the MLP section

```bibtex
@article{lundberg2020local,
  title   = {{From local explanations to global understanding with explainable AI for trees}},
  author  = {Lundberg, Scott M. and Erion, Gabriel and Chen, Hugh and DeGrave, Alex and Prutkin, Jordan M. and Nair, Bala and Katz, Ronit and Himmelfarb, Jonathan and Bansal, Nisha and Lee, Su-In},
  journal = {Nature Machine Intelligence},
  volume  = {2},
  number  = {1},
  pages   = {56--67},
  year    = {2020},
  doi     = {10.1038/s42256-019-0138-9}
}

@inproceedings{shrikumar2017learning,
  title     = {{Learning Important Features Through Propagating Activation Differences}},
  author    = {Shrikumar, Avanti and Greenside, Peyton and Kundaje, Anshul},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning},
  pages     = {3145--3153},
  year      = {2017},
  series    = {Proceedings of Machine Learning Research},
  volume    = {70}
}
```

`shrikumar2017learning` is the **DeepLIFT** paper — the per-node attribution rules that **DeepExplainer** builds on . Cite it alongside `lundberg2017unified` when describing how **DeepExplainer** produces neural-network SHAP values

---

### Summary of what this adds

- **Model:** 2×64 ReLU MLP, 5 seeds, same grid and HELOC as LR/GBDT.
- **Explainer:** `shap.DeepExplainer` (fixed 100–200 row background) + the same LIME configuration as the other models.
- **Hardware:** L40S is more than sufficient; training is minutes per configuration, and `DeepExplainer` is a backward-pass approximation, not a sampling method.
- **Why it matters:** it gives a third, smooth non-linear geometry to test H3, with a literature-grounded explainer choice rather than `KernelExplainer`.

## 9. Next Steps (Week 1 remaining → Week 2)
* `src/models.py` — Logistic Regression + XGBoost/LightGBM, deterministic seeds.
* `src/explainers.py` — implement the locked configuration (Section 4); shared background, shared probability target.
* `src/disagreement.py` — top-k overlap, Spearman/Kendall rank agreement, sign agreement, LIME seed variance.
* `src/faithfulness.py` — marginal deletion + conditional-imputation deletion, monotonicity, sufficiency.
* `tests/` — unit tests for disagreement math and masking logic.
* **End-to-end smoke test** — one seed, one rho, one interaction type, LR + GBDT, both explainers, both disagreement and faithfulness.
* **Timing benchmark** — confirm LIME + TreeSHAP run within budget before launching the full 40-config grid.
* **HELOC loader** — src/real_data.py with documented special-value policy.

**Week 1 exit criterion**: smoke test passes end-to-end on 1 seed, pytest `tests/` green, and the timing benchmark gives a green light for the Week 2 full grid.
