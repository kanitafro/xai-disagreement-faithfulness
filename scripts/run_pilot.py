"""End-to-end run on one split: data -> models -> explanations -> faithfulness -> evaluation.

  python scripts/run_pilot.py --data fake  --n-explain 30     # 1-minute smoke test
  python scripts/run_pilot.py --data heloc --n-explain 500    # the split-1 pilot

Split 1 is the EXPLORATION split: look at its results freely, then freeze the
pre-registration before splits 2-5 are run.

Writes to --out:
  applicants_<model>.csv : one row per explained applicant (signals, faithfulness,
                           disagreement, EBM truth checks)
  summary.json           : AUROCs, the RQ2 test, model AUCs, runtime, the full
                           config and package versions (so every number is traceable)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import disagreement as D          # noqa: E402
from src import evaluation as V            # noqa: E402
from src import explainers as E            # noqa: E402
from src import faithfulness as F          # noqa: E402
from src import models as M                # noqa: E402
from src import real_data as R             # noqa: E402


def fake_heloc(n=3000, d=23, seed=0):
    """HELOC-shaped stand-in: 23 correlated features, ~5-15% missing in a few,
    nonlinear rule with an interaction. Only for testing that the code runs."""
    rng = np.random.default_rng(seed)
    C = 0.4 * np.ones((d, d)) + 0.6 * np.eye(d)
    X = rng.multivariate_normal(np.zeros(d), C, n)
    logit = (1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2] * X[:, 3]
             + 0.5 * np.tanh(2 * X[:, 4]) - 0.4 * X[:, 5])
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Bad", "Good")
    df = pd.DataFrame(X, columns=[f"feature_{j:02d}" for j in range(d)])
    for j, share in [(6, 0.15), (7, 0.08), (8, 0.03)]:
        df.loc[rng.random(n) < share, f"feature_{j:02d}"] = np.nan
    return df.assign(RiskPerformance=y)


def versions():
    import interpret
    import lime
    import shap
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "shap": shap.__version__, "lime": getattr(lime, "__version__", "unknown"),
            "interpret": interpret.__version__}


def explain_one_model(kind, split, cfg, out_dir):
    t0 = time.time()
    model = M.train_model(kind, split.X_train, split.y_train, seed=cfg["seed"])
    auc = M.test_auc(model, split.X_test, split.y_test)
    bg = E.background_rows(split.X_train, cfg["n_background"], seed=cfg["seed"])
    X = split.X_test
    # The EBM is explained on log-odds (where its truth is exact); LR and GBT on probability.
    f = M.logit_fn(model) if kind == "ebm" else M.proba_fn(model)

    lime1, lime_r2 = E.lime_contributions(f, split.X_train, X, seed=cfg["seed"],
                                          num_samples=cfg["lime_samples"], return_scores=True)
    lime2 = E.lime_contributions(f, split.X_train, X, seed=cfg["seed"] + 1,
                                 num_samples=cfg["lime_samples"])
    if kind == "gbt":
        shap_v = E.shap_tree(model, bg, X)
    else:
        shap_v = E.shap_permutation(f, bg, X, max_evals=cfg["shap_max_evals"], seed=cfg["seed"])

    # Faithfulness of both explanations, under both definitions.
    knn = F.KNNConditionalSampler(split.X_train, k=cfg["knn_k"])
    faith = {}
    for name, attr in [("shap", shap_v), ("lime", lime1)]:
        faith[f"{name}_marginal"], _ = F.faithfulness_for_dataset(
            f, X, attr, "marginal", background=bg, n_samples=cfg["faith_samples"],
            seed=cfg["seed"])
        faith[f"{name}_knn"], _ = F.faithfulness_for_dataset(
            f, X, attr, "knn", knn_sampler=knn, n_samples=cfg["faith_samples"],
            seed=cfg["seed"])

    dis = D.disagreement_table(lime1, shap_v, k=4)
    cal = M.Calibrator().fit(model, split.X_val, split.y_val)
    rows = pd.DataFrame({
        "applicant": split.test_index, "y": split.y_test,
        "p_bad": M.proba_fn(model)(X),
        "denied": (M.proba_fn(model)(X) > cfg["deny_cutoff"]).astype(int),
        "dis_topk_abs": dis["topk_abs"], "dis_topk_denial": dis["topk_denial"],
        "dis_rank": dis["rank"], "dis_sign": dis["sign"],
        "sig_confidence": V.confidence_signal(cal.predict(X)),
        "sig_distance": D.distance_to_training(split.X_train, X),
        "sig_seed_noise": D.seed_noise(lime1, lime2),
        "sig_nonlinearity": -lime_r2,                 # low R^2 = suspicious
        **{f"faith_{k}": v for k, v in faith.items()},
    })
    if kind == "ebm":
        truth = E.ebm_contributions(model, X, bg)
        rows["shap_vs_truth_maxerr"] = np.abs(shap_v - truth).max(axis=1)
        rows["lime_wrong_top4"] = [V.wrong_top_k(l, t) for l, t in zip(lime1, truth)]
        rows["shap_wrong_top4"] = [V.wrong_top_k(s, t) for s, t in zip(shap_v, truth)]
    rows.to_csv(out_dir / f"applicants_{kind}.csv", index=False)

    # Primary target: is the SHAP explanation (what a lender would deploy) faithful?
    label = V.low_faithfulness_label(rows["faith_shap_marginal"], cfg["low_quantile"])
    signals = ["dis_rank", "dis_topk_abs", "sig_confidence", "sig_distance",
               "sig_seed_noise", "sig_nonlinearity"]
    summary = {
        "test_auc": auc,
        "n_explained": int(len(X)),
        "n_faithfulness_nan": int(np.isnan(rows["faith_shap_marginal"]).sum()),
        "realised_low_share": float(np.nanmean(label)),
        "auroc": {s: V.bootstrap_auroc(rows[s], label, n_boot=cfg["n_boot"],
                                       seed=cfg["seed"]) for s in signals},
        "rq2_added_value_of_disagreement": V.added_value_of_disagreement(
            rows[["sig_confidence", "sig_distance", "sig_seed_noise", "sig_nonlinearity"]],
            rows["dis_rank"], label, n_folds=cfg["cv_folds"], n_boot=cfg["n_boot"],
            seed=cfg["seed"]),
        "review_curve_dis_rank": V.review_curve(rows["dis_rank"], label),
        "mean_disagreement_topk_denial": float(np.nanmean(rows["dis_topk_denial"])),
        "seconds": round(time.time() - t0, 1),
    }
    if kind == "ebm":
        summary["ebm_shap_max_abs_error_vs_truth"] = float(rows["shap_vs_truth_maxerr"].max())
        summary["ebm_lime_wrong_top4_share"] = float(rows["lime_wrong_top4"].mean())
        summary["ebm_shap_wrong_top4_share"] = float(rows["shap_wrong_top4"].mean())
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", choices=["heloc", "fake"], default="fake")
    ap.add_argument("--csv", default=None, help="local HELOC CSV instead of OpenML")
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--n-explain", type=int, default=30)
    ap.add_argument("--models", default="lr,gbt,ebm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = {"data": args.data, "openml_id": R.OPENML_ID if args.data == "heloc" else None,
           "split": args.split, "n_explain": args.n_explain, "seed": args.seed,
           "lime_samples": 2000, "lime_sample_around_instance": False,
           "shap_max_evals": 3000, "n_background": 100, "faith_samples": 50, "knn_k": 30,
           "low_quantile": 0.25, "deny_cutoff": 0.5, "n_boot": 1000, "cv_folds": 5}
    out_dir = Path(args.out or ROOT / "results" / f"pilot_{args.data}_split{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.data == "heloc":
        X, y = R.load_heloc(path=args.csv)
    else:
        X, y = R.split_target(fake_heloc(seed=args.seed))
    split = R.make_splits(X, y, n_explain=args.n_explain, seed=args.seed)[args.split - 1]
    print(f"split {split.number} ({'exploratory' if split.exploratory else 'confirmatory'}): "
          f"{len(split.X_train)} train, {len(split.X_test)} explained, "
          f"{len(split.feature_names)} features")

    results = {"config": cfg, "versions": versions(), "rows_total": int(len(y)),
               "features": split.feature_names, "models": {}}
    for kind in args.models.split(","):
        print(f"  {kind} ...", flush=True)
        results["models"][kind] = explain_one_model(kind, split, cfg, out_dir)
        r = results["models"][kind]
        print(f"    test AUC {r['test_auc']:.3f} | AUROC(disagreement) "
              f"{r['auroc']['dis_rank']['auroc']:.2f} | AUROC(confidence) "
              f"{r['auroc']['sig_confidence']['auroc']:.2f} | {r['seconds']} s")
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
