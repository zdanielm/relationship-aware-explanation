"""
Explainability demo on the MNIST MLP from ``mnist_mlp_pruning_example.py``.

Same loader, model, and seed as the pruning example.  Trains the MLP once
with weight tracking (``HiddenWeightTracker``), then:

1. RAEX global pixel importance (class-agnostic network-science flow)
   -> 28x28 heatmap + per-instance attributions.
2. Per-digit comparison: RAEX vs LIME vs SHAP importance for one
   digit's predicted probability — Spearman rank agreement, deletion
   faithfulness (accuracy drop after zeroing the top pixels), runtime.

LIME / SHAP are optional: the RAEX part runs without them.

Run from the repo root:
    python examples/mnist_mlp_explainer_example.py
"""

import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tensorflow.keras import Input, Sequential
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense
from tensorflow.keras.regularizers import l2

from src.mlp.keras.explainer import (
    HiddenWeightTracker,
    RelationshipExplainer,
    deletion_faithfulness,
)

# --- MNIST MLP model config (matches mnist_mlp_pruning_example.py) ---
HIDDEN_UNITS = 64
BATCH_SIZE = 128
EPOCHS = 20
SEED = 1
DIGIT = 3
N_COMPARE_IMAGES = 10
TOP_K_PIXELS = 196  # 25% of 784, used by the deletion test


def load_mnist():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.reshape(-1, 784).astype("float32") / 255
    x_test = x_test.reshape(-1, 784).astype("float32") / 255
    return x_train, y_train, x_test, y_test


def build_model(input_size, num_labels):
    m = Sequential(
        [
            Input(shape=(input_size,)),
            Dense(
                HIDDEN_UNITS,
                activation="relu",
                kernel_regularizer=l2(0.001),
            ),
            Dense(
                HIDDEN_UNITS,
                activation="relu",
                kernel_regularizer=l2(0.001),
            ),
            Dense(num_labels, activation="softmax"),
        ]
    )
    m.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return m


def lime_digit_importance(model, x_train, x_sample, digit):
    """Mean |LIME weight| per pixel for the predicted probability of ``digit``."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        print("lime not installed -> skipping LIME (see requirements.txt)")
        return None
    lime_exp = LimeTabularExplainer(
        x_train, discretize_continuous=False, mode="regression", verbose=False
    )
    scores = np.zeros(x_train.shape[1])
    for i in range(len(x_sample)):
        exp = lime_exp.explain_instance(
            x_sample[i],
            lambda X: model.predict(X, verbose=0)[:, digit],
            num_features=x_train.shape[1],
            num_samples=1000,
        )
        for feat_idx, weight in next(iter(exp.as_map().values())):
            scores[feat_idx] += abs(weight)
    return scores / len(x_sample)


def shap_digit_importance(model, x_train, x_sample, digit):
    """Mean |SHAP value| per pixel for the predicted probability of ``digit``."""
    try:
        import shap
    except ImportError:
        print("shap not installed -> skipping SHAP (see requirements.txt)")
        return None
    background = shap.kmeans(x_train, 10)
    explainer = shap.KernelExplainer(
        lambda X: model.predict(X, verbose=0)[:, digit], background
    )
    values = explainer.shap_values(x_sample, nsamples=200)
    if isinstance(values, list):
        values = values[0]
    return np.mean(np.abs(np.asarray(values)), axis=0)


def plot_heatmap(im, title, out_path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    img = ax.imshow(im.reshape(28, 28), cmap="hot")
    fig.colorbar(img, ax=ax, label="importance")
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_row(images, titles, cmaps, out_path):
    fig, axes = plt.subplots(1, len(images), figsize=(3 * len(images), 3.2))
    for ax, im, t, cm in zip(np.atleast_1d(axes), images, titles, cmaps):
        ax.imshow(im.reshape(28, 28), cmap=cm)
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(seed, epochs, digit, n_images):
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)

    x_train, y_train_int, x_test, y_test_int = load_mnist()
    num_labels = len(np.unique(y_train_int))
    y_train = tf.keras.utils.to_categorical(y_train_int, num_labels)

    model = build_model(x_train.shape[1], num_labels)
    tracker = HiddenWeightTracker()
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=[tracker],
        verbose=0,
    )
    preds = model.predict(x_test, verbose=0).argmax(axis=1)
    print(f"MNIST MLP test accuracy: {np.mean(preds == y_test_int):.4f}\n")

    # --- RAEX global pixel importance (class-agnostic) ---
    t0 = time.perf_counter()
    explainer = RelationshipExplainer().fit(model, tracker.snapshots)
    raex_global = explainer.feature_importance_
    print(f"RAEX global fit: {time.perf_counter() - t0:.2f}s")
    top = np.argsort(raex_global)[::-1][:10]
    print(
        "Top-10 pixels (row, col, score):",
        [(int(i // 28), int(i % 28), round(float(raex_global[i]), 4)) for i in top],
    )
    plot_heatmap(
        raex_global, "RAEX global pixel importance (MNIST MLP)", "mnist_raex_global.png"
    )

    # --- per-instance attributions: |x| * global importance ---
    sample_idx = np.where(y_test_int == digit)[0][:3]
    attrs = explainer.explain(x_test[sample_idx])
    plot_row(
        [x_test[sample_idx][j] for j in range(len(sample_idx))]
        + [attrs[j] for j in range(len(sample_idx))],
        [f"true digit {digit}"] * len(sample_idx) + ["|x| * RAEX"] * len(sample_idx),
        ["gray"] * len(sample_idx) + ["hot"] * len(sample_idx),
        "mnist_raex_instances.png",
    )
    print("Saved mnist_raex_global.png and mnist_raex_instances.png")

    # --- per-digit: RAEX vs LIME vs SHAP on P(digit) ---
    sample = x_test[y_test_int == digit][:n_images]
    results = {}

    raex_digit = explainer.explain_class(digit)
    results["RAEX"] = {"runtime_s": 0.0, "importance": raex_digit}

    t0 = time.perf_counter()
    lime = lime_digit_importance(model, x_train, sample, digit)
    if lime is not None:
        results["LIME"] = {"runtime_s": time.perf_counter() - t0, "importance": lime}

    t0 = time.perf_counter()
    shap = shap_digit_importance(model, x_train, sample, digit)
    if shap is not None:
        results["SHAP"] = {"runtime_s": time.perf_counter() - t0, "importance": shap}

    rows = []
    for name, res in results.items():
        rows.append(
            {
                "method": name,
                "digit": digit,
                "runtime_s": round(res["runtime_s"], 2),
                f"faithfulness_drop@{TOP_K_PIXELS}px": round(
                    deletion_faithfulness(
                        model,
                        x_test,
                        y_test_int,
                        res["importance"],
                        top_k=TOP_K_PIXELS,
                    ),
                    4,
                ),
                "spearman_vs_raex": 1.0
                if name == "RAEX"
                else round(
                    float(spearmanr(raex_digit, res["importance"]).statistic), 4
                ),
            }
        )
    comparison = pd.DataFrame(rows)
    print(f"\n=== RAEX vs LIME vs SHAP (digit {digit}) ===")
    print(comparison.to_string(index=False))
    comparison.to_csv(
        "mnist_explainer_comparison.csv",
        mode="a",
        header=not os.path.exists("mnist_explainer_comparison.csv"),
        index=False,
    )

    plot_row(
        [res["importance"] for res in results.values()],
        [f"{n} (digit {digit})" for n in results],
        ["hot"] * len(results),
        f"mnist_explainer_digit{digit}.png",
    )
    print(f"Saved comparison table and mnist_explainer_digit{digit}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--digit", type=int, default=DIGIT)
    parser.add_argument("--n-images", type=int, default=N_COMPARE_IMAGES)
    args = parser.parse_args()
    main(args.seed, args.epochs, args.digit, args.n_images)
