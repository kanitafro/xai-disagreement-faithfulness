import sys
sys.path.insert(0, "src")

from data_gen import generate_synthetic_dataset
import numpy as np
import pandas as pd

RHOS = [0.0, 0.3, 0.6, 0.9]
INTERACTIONS = ["additive", "pairwise"]
SEEDS = [0, 1, 2, 3, 4]

rows = []
for rho in RHOS:
    for interaction in INTERACTIONS:
        for seed in SEEDS:
            data = generate_synthetic_dataset(
                rho=rho,
                interaction_type=interaction,
                seed=seed,
                n_samples_per_cluster=500,
                d=8,
            )
            rows.append({
                "rho": rho,
                "interaction": interaction,
                "seed": seed,
                "n_train": data["X_train"].shape[0],
                "n_test": data["X_test"].shape[0],
                "train_balance": data["y_train"].mean(),
            })

df = pd.DataFrame(rows)
df.to_csv("results/tables/synthetic_grid_manifest.csv", index=False)
print(df.to_string())