"""
Explainability demo on the SECOM MLP

Same loader, model, and seed as the pruning example.  Trains the MLP
once with weight tracking (``HiddenWeightTracker``), then:

1. RAEX global feature importance (network-science flow).
2. RAEX vs LIME vs SHAP global importance — Spearman rank agreement,
   deletion faithfulness (accuracy drop after zeroing the top 25%
   features), runtime.

LIME / SHAP are optional: the RAEX part runs without them.

Run from the repo root:
    python examples/secom_mlp_explainer_example.py
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from imblearn.over_sampling import SMOTE
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Input, Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

from src.mlp.keras.explainer import (
    HiddenWeightTracker,
    RelationshipExplainer,
    deletion_faithfulness,
)

# --- SECOM MLP model config (matches the pruning example) ---
BATCH_SIZE = 128
EPOCHS = 20
SEED = 1
N_COMPARE_SAMPLES = 50
DATASET_DIR = "/dataset/stat/40"


def load_secom(seed):
    if not os.path.exists(DATASET_DIR):
        snapshot_download(
            repo_id="zdanielm/secom_umap", repo_type="dataset", local_dir="/dataset/"
        )
    train_X = pd.read_parquet(f"{DATASET_DIR}/X_train_40.parquet")
    train_y = pd.read_parquet(f"{DATASET_DIR}/y_train_40.parquet")
    test_X = pd.read_parquet(f"{DATASET_DIR}/X_test_40.parquet")
    test_y = pd.read_parquet(f"{DATASET_DIR}/y_test_40.parquet")
    X = pd.concat([train_X, test_X])
    y = pd.concat([train_y, test_y])
    y = y["Pass/Fail"].map({-1: 0, 1: 1})
    X, y = SMOTE(random_state=seed).fit_resample(X, y)
    train_X, X_hold, train_y, y_hold = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    val_X, test_X, val_y, test_y = train_test_split(
        X_hold, y_hold, test_size=0.5, stratify=y_hold, random_state=seed
    )
    return train_X, val_X, test_X, train_y, val_y, test_y


def build_model(input_size):
    m = Sequential(
        [
            Input(shape=(input_size,)),
            Dense(32, activation="relu"),
            Dense(64, activation="relu"),
            Dense(32, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    m.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return m


def lime_importance(model, x_train, x_sample, feature_names):
    """Mean |LIME weight| per feature for P(pass=1)."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        print("lime not installed -> skipping LIME (see requirements.txt)")
        return None
    lime_exp = LimeTabularExplainer(
        x_train,
        feature_names=feature_names,
        discretize_continuous=False,
        mode="regression",
        verbose=False,
    )
    scores = np.zeros(x_train.shape[1])
    for i in range(len(x_sample)):
        exp = lime_exp.explain_instance(
            x_sample[i],
            lambda X: model.predict(X, verbose=0).ravel(),
            num_features=x_train.shape[1],
            num_samples=1000,
        )
        for feat_idx, weight in next(iter(exp.as_map().values())):
            scores[feat_idx] += abs(weight)
    return scores / len(x_sample)


def shap_importance(model, x_train, x_sample):
    """Mean |SHAP value| per feature for P(pass=1)."""
    try:
        import shap
    except ImportError:
        print("shap not installed -> skipping SHAP (see requirements.txt)")
        return None
    background = shap.kmeans(x_train, 10)
    explainer = shap.KernelExplainer(
        lambda X: model.predict(X, verbose=0).ravel(), background
    )
    values = explainer.shap_values(x_sample, nsamples=200)
    if isinstance(values, list):
        values = values[0]
    return np.mean(np.abs(np.asarray(values)), axis=0)


def plot_comparison(feature_names, importances, out_path, top_n=15):
    """Grouped bar chart of each method's importance on the top-RAEX features."""
    base = np.argsort(importances["RAEX"])[::-1][:top_n]
    width = 0.8 / len(importances)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(base))
    for m, (name, imp) in enumerate(importances.items()):
        vals = np.asarray(imp)[base]
        vmax = vals.max() or 1.0
        ax.bar(x + (m - (len(importances) - 1) / 2) * width, vals / vmax, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([feature_names[i] for i in base], rotation=45, ha="right")
    ax.set_ylabel("importance (normalized)")
    ax.set_title("RAEX vs LIME vs SHAP feature importance (SECOM)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(seed, epochs, n_samples):
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)

    train_X, val_X, test_X, train_y, val_y, test_y = load_secom(seed)
    feature_names = [str(c) for c in train_X.columns]
    train_y = np.asarray(train_y).ravel()
    test_y = np.asarray(test_y).ravel()
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_X)
    test_X = scaler.transform(test_X)

    model = build_model(train_X.shape[1])
    tracker = HiddenWeightTracker()
    model.fit(
        train_X,
        train_y,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=[tracker],
        verbose=0,
    )
    preds = (model.predict(test_X, verbose=0) > 0.5).astype(int).ravel()
    print(f"SECOM MLP test accuracy: {np.mean(preds == test_y):.4f}\n")

    # --- RAEX global feature importance ---
    t0 = time.perf_counter()
    explainer = RelationshipExplainer().fit(model, tracker.snapshots)
    raex = explainer.feature_importance_
    raex_runtime = time.perf_counter() - t0
    print(f"RAEX fit: {raex_runtime:.2f}s")
    print("RAEX top-10:", explainer.top_features(feature_names, k=10))

    # --- RAEX vs LIME vs SHAP ---
    rng = np.random.RandomState(seed)
    sample_idx = rng.choice(len(test_X), size=min(n_samples, len(test_X)), replace=False)
    x_sample = test_X[sample_idx]

    importances = {}
    runtimes = {"RAEX": raex_runtime}

    t0 = time.perf_counter()
    lime = lime_importance(model, train_X, x_sample, feature_names)
    if lime is not None:
        importances["LIME"] = lime
        runtimes["LIME"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    shap = shap_importance(model, train_X, x_sample)
    if shap is not None:
        importances["SHAP"] = shap
        runtimes["SHAP"] = time.perf_counter() - t0

    rows = []
    for name in ["RAEX", "LIME", "SHAP"]:
        if name == "RAEX":
            imp = raex
        elif name not in importances:
            continue
        else:
            imp = importances[name]
        rows.append(
            {
                "method": name,
                "runtime_s": round(runtimes[name], 2),
                "faithfulness_drop@25%": round(
                    deletion_faithfulness(model, test_X, test_y, imp, k_frac=0.25), 4
                ),
                "spearman_vs_raex": 1.0
                if name == "RAEX"
                else round(float(spearmanr(raex, imp).statistic), 4),
            }
        )
    comparison = pd.DataFrame(rows)
    print("\n=== RAEX vs LIME vs SHAP (SECOM) ===")
    print(comparison.to_string(index=False))
    comparison.to_csv(
        "secom_explainer_comparison.csv",
        mode="a",
        header=not os.path.exists("secom_explainer_comparison.csv"),
        index=False,
    )

    plot_comparison(
        feature_names,
        {"RAEX": raex, **importances},
        "secom_explainer_importance.png",
    )
    print("Saved secom_explainer_comparison.csv and secom_explainer_importance.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--n-samples", type=int, default=N_COMPARE_SAMPLES)
    args = parser.parse_args()
    main(args.seed, args.epochs, args.n_samples)
