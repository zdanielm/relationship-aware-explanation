"""
RAEX (Relationship-Aware EXplanation) for Keras Sequential MLPs.

Self-contained explainability module.  Hidden neurons are scored with
network-science metrics (temporal strength, centrality mix, weight
concentration, plasticity, stability) computed over per-epoch weight
snapshots, then importance is *flowed backwards* through the
epoch-averaged absolute kernels so every input feature receives the
product of connection strengths along all paths into important
downstream neurons.

Pruning-only utilities (edge pruning, hard masking, model
reconstruction, the seeded pruning benchmark) live in ``sandbox/``.

Entry points:
--------------
+ ``HiddenWeightTracker``  – Keras callback recording hidden-layer
  kernels at every (or selected) epoch(s).
+ ``RelationshipExplainer`` – main class.  ``fit`` consumes the model
  (and optional tracker snapshots), ``explain`` returns global or
  per-instance feature attributions, ``explain_class`` returns
  per-output-class attributions (multiclass models).
+ ``deletion_faithfulness`` – deletion test (zero top-k features,
  measure the accuracy drop) to pit RAEX against LIME / SHAP.

Single-snapshot mode: pass ``snapshots=None`` to ``fit`` to score the
*current* weights of a trained model (no retraining / tracking needed).
"""

from __future__ import annotations

from collections.abc import Sequence

import networkx as nx
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

try:
    from utils.logging_utils import log_or_print
except ImportError:
    from src.utils.logging_utils import log_or_print

_CENTRALITY_METRIC_KEYS = frozenset({"ec_weight", "dc_weight", "bc_weight"})


class HiddenWeightTracker(tf.keras.callbacks.Callback):
    """Records hidden-layer kernel snapshots during training.

    Parameters:
    -----------
    record_epochs : int or None
        If given, only the first *record_epochs* epochs are recorded.
        ``None`` records every epoch.
    """

    def __init__(self, record_epochs: int | None = None):
        super().__init__()
        self.record_epochs = record_epochs
        self.snapshots: list[list[np.ndarray]] = []

    def on_epoch_end(self, epoch, logs=None):
        if self.record_epochs is not None and epoch >= self.record_epochs:
            return
        hidden = _hidden_dense_layers(self.model)
        self.snapshots.append([l.get_weights()[0].copy() for l in hidden])


def _hidden_dense_layers(model: Sequential) -> list[tf.keras.layers.Layer]:
    """
    Return only the hidden Dense layers (skip input & output).

    Parameters:
    -----------
    model : Sequential
        The Keras model to extract hidden Dense layers from.

    Returns:
    --------
    List[tf.keras.layers.Layer]
        The hidden Dense layers.

    Raises:
    -------
    ValueError
        If the model does not have at least two Dense layers (hidden + output).
    """

    dense_layers = [l for l in model.layers if isinstance(l, Dense) and l.get_weights()]
    if len(dense_layers) < 2:
        log_or_print(
            "Model must have at least two Dense layers (hidden + output).",
            level="error",
        )
        raise ValueError("Model must have at least two Dense layers (hidden + output).")
    return dense_layers[:-1]


def build_digraph(kernels: Sequence[np.ndarray]) -> nx.DiGraph:
    """Build a weighted DiGraph from a list of weight matrices.

    Parameters:
    -----------
    kernels : Sequence[np.ndarray]
        A sequence of weight matrices, one for each layer.

    Returns:
    --------
    nx.DiGraph
        The weighted DiGraph representing the model's connectivity.
    """

    G = nx.DiGraph()
    prev_prefix = "in"
    for layer_idx, W in enumerate(kernels):
        cur_prefix = f"h{layer_idx}"
        n_src, n_dst = W.shape
        for i in range(n_src):
            for j in range(n_dst):
                w = abs(float(W[i, j]))
                if w > 0:
                    G.add_edge(f"{prev_prefix}_{i}", f"{cur_prefix}_{j}", weight=w)
        prev_prefix = cur_prefix
    return G


def _minmax(x: np.ndarray) -> np.ndarray:
    """
    Min–max normalizes the array x to the [0, 1] interval.

    If all elements are equal (max == min), returns an array of zeros
    with the same shape as x.

    Parameters:
    -----------
    x : np.ndarray
        Input array to normalize.

    Returns:
    --------
    np.ndarray
        The normalized array, with values scaled to [0, 1].
    """

    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def _incident_abs_weights(G: nx.DiGraph, node: str) -> list[float]:
    """
    Absolute weights on all edges incident to ``node`` (in + out).

    Parameters:
    -----------
    G : nx.DiGraph
        The graph to query.
    node : str
        The node to find incident edges for.

    Returns:
    --------
    List[float]
        The absolute weights of all incident edges.
    """

    if node not in G:
        return []
    ws: list[float] = []
    for u in G.predecessors(node):
        ws.append(abs(float(G[u][node]["weight"])))
    for v in G.successors(node):
        ws.append(abs(float(G[node][v]["weight"])))
    return ws


def _strength_and_concentration(
    G: nx.DiGraph, prefix: str, j: int
) -> tuple[float, float]:
    """
    Total incident absolute weight (strength) and max/sum concentration.

    Parameters:
    -----------
    G : nx.DiGraph
        The graph to query.
    prefix : str
        The node prefix (e.g., "in" or "hL").
    j : int
        The node index.

    Returns:
    --------
    Tuple[float, float]
        The total incident weight and max/sum concentration.
    """

    node = f"{prefix}_{j}"
    ws = _incident_abs_weights(G, node)
    if not ws:
        return 0.0, 0.0
    total = float(sum(ws))
    mx = float(max(ws))
    rho = mx / total if total > 0.0 else 0.0
    return total, rho


def temporal_metrics(
    snapshots: list[list[np.ndarray]],
    ec_weight: float = 0.50,
    dc_weight: float = 0.25,
    bc_weight: float = 0.25,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Computes per-hidden-layer strength, concentration, and centrality trajectories.

    Parameters:
    -----------
    snapshots : list[list[ndarray]]
        Outer list = epochs, inner list = kernel per hidden layer.
    ec_weight, dc_weight, bc_weight :
        Mixing coefficients for eigenvector / degree / betweenness
        centrality (must sum to 1).

    Returns:
    --------
    dict mapping *hidden-layer index* -> (strengths, centralities, concentrations)
        Each value is a triple of ``(T, n_units)`` arrays.  **concentrations**
        holds the max-to-sum ratio of absolute incident edge weights per
        neuron per epoch (0 if no incident edges).
    """

    n_hidden = len(snapshots[0])
    per_layer: dict[int, tuple[list, list, list]] = {
        i: ([], [], []) for i in range(n_hidden)
    }

    for epoch_kernels in snapshots:
        G = build_digraph(epoch_kernels)

        ec = nx.eigenvector_centrality(G, max_iter=1000, tol=1e-06, weight="weight")
        dc = nx.degree_centrality(G)
        bc = nx.betweenness_centrality(G)

        for layer_idx in range(n_hidden):
            prefix = f"h{layer_idx}"
            n_units = epoch_kernels[layer_idx].shape[1]

            strength_rho = [
                _strength_and_concentration(G, prefix, j) for j in range(n_units)
            ]
            strength = np.array([sr[0] for sr in strength_rho], dtype=float)
            concentration = np.array([sr[1] for sr in strength_rho], dtype=float)
            per_layer[layer_idx][0].append(strength)
            per_layer[layer_idx][2].append(concentration)

            ec_vals = np.array([ec.get(f"{prefix}_{j}", 0.0) for j in range(n_units)])
            dc_vals = np.array([dc.get(f"{prefix}_{j}", 0.0) for j in range(n_units)])
            bc_vals = np.array([bc.get(f"{prefix}_{j}", 0.0) for j in range(n_units)])

            combined = (
                ec_weight * _minmax(ec_vals)
                + dc_weight * _minmax(dc_vals)
                + bc_weight * _minmax(bc_vals)
            )
            per_layer[layer_idx][1].append(combined)

    return {
        idx: (np.array(s), np.array(c), np.array(z))
        for idx, (s, c, z) in per_layer.items()
    }


def temporal_importance(
    strengths: np.ndarray,
    centralities: np.ndarray,
    concentrations: np.ndarray | None = None,
    w_strength: float = 0.2,
    w_plasticity: float = 0.3,
    w_centrality: float = 0.2,
    w_stability: float = 0.1,
    w_concentration: float = 0.2,
    normalize: bool = True,
) -> np.ndarray:
    """
    Collapse temporal trajectories into one importance per neuron.

    Parameters:
    -----------
    strengths : np.ndarray
        Per-epoch strength trajectory (``T`` x ``n_units``).
    centralities : np.ndarray
        Per-epoch centrality trajectory (``T`` x ``n_units``).
    concentrations : Optional[np.ndarray], optional
        Per-epoch concentration trajectory (``T`` x ``n_units``), by default None.
    w_strength : float, optional
        Weight for strength term, by default 0.2.
    w_plasticity : float, optional
        Weight for plasticity term, by default 0.3.
    w_centrality : float, optional
        Weight for centrality term, by default 0.2.
    w_stability : float, optional
        Weight for stability term, by default 0.1.
    w_concentration : float, optional
        Weight for concentration term, by default 0.2.
    normalize : bool, optional
        Whether to normalize each feature vector to ``[0, 1]`` across neurons, by default True.

    Returns:
    --------
    np.ndarray
        1-D array of length ``n_units``.
    """

    if concentrations is None:
        concentrations = np.zeros_like(strengths)
    supra_strength = np.sum(strengths, axis=0)
    plasticity = np.sum(np.abs(np.diff(strengths, axis=0)), axis=0)
    total_centrality = np.sum(centralities, axis=0)
    stability = np.std(strengths, axis=0)
    mean_concentration = np.mean(concentrations, axis=0)
    if normalize:
        supra_strength = _minmax(supra_strength)
        plasticity = _minmax(plasticity)
        total_centrality = _minmax(total_centrality)
        stability = _minmax(stability)
        mean_concentration = _minmax(mean_concentration)
    return (
        w_strength * supra_strength
        + w_plasticity * plasticity
        + w_centrality * total_centrality
        - w_stability * stability
        + w_concentration * mean_concentration
    )


def compute_all_importance(
    snapshots: list[list[np.ndarray]],
    **kwargs,
) -> dict[int, np.ndarray]:
    """
    Computes importance for each hidden layer, returning ``{hidden_layer_idx: importance_vector}``.

    Parameters:
    -----------
    snapshots : List[List[np.ndarray]]
        List of snapshots, where each snapshot is a list of layer activations.
    **kwargs
        Keyword arguments for ``temporal_metrics`` and ``temporal_importance``.

    Returns:
    --------
    Dict[int, np.ndarray]
        Dictionary mapping hidden layer index to importance vector.
    """

    metric_kw = {k: v for k, v in kwargs.items() if k in _CENTRALITY_METRIC_KEYS}
    importance_kw = {
        k: v for k, v in kwargs.items() if k not in _CENTRALITY_METRIC_KEYS
    }
    metrics = temporal_metrics(snapshots, **metric_kw)
    return {
        idx: temporal_importance(s, c, conc, **importance_kw)
        for idx, (s, c, conc) in metrics.items()
    }


class RelationshipExplainer:
    """
    RAEX explainer for a Keras Sequential MLP.

    Parameters:
    -----------
    ec_weight, dc_weight, bc_weight : float
        Mixing coefficients for eigenvector / degree / betweenness
        centrality (must sum to 1; forwarded to ``compute_all_importance``).
    importance_kw : dict, optional
        Extra kwargs for ``temporal_importance`` (``w_strength``,
        ``w_plasticity``, ...).  Keys colliding with centrality weights
        are not allowed.

    Attributes (after ``fit``):
    ---------------------------
    importance_ : dict[int, np.ndarray]
        ``{hidden_layer_idx: neuron importance}`` (same as pruning).
    flow_ : dict[int, np.ndarray]
        Per-hidden-neuron *downstream importance* (own importance
        times importance flowing to the output through successors).
    feature_importance_ : np.ndarray
        Normalized [0, 1] global importance per input feature.
    """

    def __init__(
        self,
        *,
        ec_weight: float = 0.50,
        dc_weight: float = 0.25,
        bc_weight: float = 0.25,
        importance_kw: dict[str, float] | None = None,
    ):
        self.ec_weight = ec_weight
        self.dc_weight = dc_weight
        self.bc_weight = bc_weight
        self.importance_kw = dict(importance_kw or {})

    # ------------------------------------------------------------------ fit

    def fit(
        self,
        model: Sequential,
        snapshots: list[list[np.ndarray]] | None = None,
    ) -> "RelationshipExplainer":
        """
        Score neurons and flow importance back to the input features.

        Parameters:
        -----------
        model : Sequential
            Trained Keras Sequential model (Dense layers only).
        snapshots : list[list[np.ndarray]], optional
            Per-epoch hidden kernels from ``HiddenWeightTracker``.
            ``None`` uses the model's current weights as one snapshot
            (static, non-temporal mode).

        Returns:
        --------
        RelationshipExplainer
            ``self`` (fitted).
        """

        hidden = _hidden_dense_layers(model)
        dense_layers = [
            l for l in model.layers if isinstance(l, Dense) and l.get_weights()
        ]
        output_layer = dense_layers[-1]
        n_hidden = len(hidden)

        if snapshots is None:
            snapshots = [[l.get_weights()[0].copy() for l in hidden]]
        if not snapshots:
            log_or_print("snapshots is empty — nothing to explain.", level="error")
            raise ValueError("snapshots is empty — nothing to explain.")

        metric_kw = {
            "ec_weight": self.ec_weight,
            "dc_weight": self.dc_weight,
            "bc_weight": self.bc_weight,
        }
        self.importance_ = compute_all_importance(
            snapshots, **metric_kw, **self.importance_kw
        )

        # Epoch-averaged |W| per hidden kernel (paths get weaker as
        # connections weaken over training, stronger as they strengthen).
        self.Z_ = [
            np.mean([np.abs(ep[i]) for ep in snapshots], axis=0)
            for i in range(n_hidden)
        ]
        # Output kernel is not tracked by HiddenWeightTracker; use current.
        self.Z_out_ = np.abs(output_layer.get_weights()[0])

        # Backward flow: v[l] = imp[l] * (Z[l+1] @ v[l+1]),
        # seeded with the output layer (neutral importance 1 per unit).
        v = self.importance_[n_hidden - 1] * (self.Z_out_ @ np.ones(self.Z_out_.shape[1]))
        self.flow_ = {n_hidden - 1: v}
        for l in range(n_hidden - 2, -1, -1):
            v = self.importance_[l] * (self.Z_[l + 1] @ v)
            self.flow_[l] = v

        # Global feature importance = total |W|-flow into layer-0 neurons.
        self.feature_importance_ = _minmax(self.Z_[0] @ self.flow_[0])
        return self

    # ------------------------------------------------------------- explain

    def explain(self, X: np.ndarray | None = None) -> np.ndarray:
        """
        Feature attributions.

        Parameters:
        -----------
        X : np.ndarray, optional
            ``None`` -> global ``feature_importance_`` (length n_features).
            Given -> per-instance attributions, ``|x_i| * global_i``
            (shape ``(n_samples, n_features)``): a feature contributes
            proportionally to how strongly it is *activated* in that
            instance.

        Returns:
        --------
        np.ndarray
            Global vector or per-instance attribution matrix
            (all non-negative).
        """

        if not hasattr(self, "feature_importance_"):
            log_or_print("Explainer not fitted — call fit() first.", level="error")
            raise RuntimeError("Explainer not fitted — call fit() first.")
        if X is None:
            return self.feature_importance_
        X = np.asarray(X, dtype=float)
        return np.abs(X) * self.feature_importance_

    def explain_neurons(self) -> dict[int, np.ndarray]:
        """
        Pruning-style neuron importance per hidden layer.

        Returns:
        --------
        Dict[int, np.ndarray]
            ``{hidden_layer_idx: importance vector}``.
        """

        return dict(self.importance_)

    def explain_class(self, class_index: int) -> np.ndarray:
        """
        Per-class feature importance, reusing the fitted neuron
        importances (no metric recomputation — cheap).

        Same backward flow as ``fit`` but seeded only with the output
        column of ``class_index`` instead of all output units.

        Parameters:
        -----------
        class_index : int
            Output class (column of the output kernel).

        Returns:
        --------
        np.ndarray
            Normalized [0, 1] importance per input feature.
        """

        if not hasattr(self, "feature_importance_"):
            log_or_print("Explainer not fitted — call fit() first.", level="error")
            raise RuntimeError("Explainer not fitted — call fit() first.")
        n_out = self.Z_out_.shape[1]
        if not 0 <= class_index < n_out:
            log_or_print(
                f"class_index={class_index} out of range [0, {n_out}).",
                level="error",
            )
            raise ValueError(f"class_index={class_index} out of range [0, {n_out}).")

        n_hidden = len(self.Z_)
        v = self.importance_[n_hidden - 1] * self.Z_out_[:, class_index]
        for l in range(n_hidden - 2, -1, -1):
            v = self.importance_[l] * (self.Z_[l + 1] @ v)
        return _minmax(self.Z_[0] @ v)

    def top_features(
        self,
        feature_names: Sequence[str] | None = None,
        k: int | None = None,
    ) -> list[tuple[str, float]]:
        """
        Features ranked by importance, descending.

        Parameters:
        -----------
        feature_names : Sequence[str], optional
            Column names; defaults to ``x0..x{n-1}``.
        k : int, optional
            Keep only the top-k (``None`` keeps all).

        Returns:
        --------
        List[Tuple[str, float]]
            ``(name, importance)`` pairs, best first.
        """

        names = list(feature_names or [f"x{i}" for i in range(len(self.feature_importance_))])
        order = np.argsort(self.feature_importance_)[::-1]
        k = len(order) if k is None else min(k, len(order))
        return [(names[i], float(self.feature_importance_[i])) for i in order[:k]]

    def to_frame(self, feature_names: Sequence[str] | None = None) -> pd.DataFrame:
        """
        Feature importance as a DataFrame, sorted descending.

        Parameters:
        -----------
        feature_names : Sequence[str], optional
            Column names; defaults to ``x0..x{n-1}``.

        Returns:
        --------
        pd.DataFrame
            Columns: ``feature``, ``importance``.
        """

        rows = self.top_features(feature_names)
        return pd.DataFrame(rows, columns=["feature", "importance"])


def _predict_labels(model: Sequential, X: np.ndarray) -> np.ndarray:
    """
    Predictions of ``model`` on ``X``, flattened.

    Binary single-unit output -> thresholded at 0.5; multiclass output
    -> argmax.

    Parameters:
    -----------
    model : Sequential
        The model to predict with.
    X : np.ndarray
        Input data.

    Returns:
    --------
    np.ndarray
        1-D integer predictions.
    """

    probs = np.asarray(model.predict(X, verbose=0))
    if probs.ndim == 2 and probs.shape[1] > 1:
        return probs.argmax(axis=1)
    return (probs > 0.5).astype(int).ravel()


def deletion_faithfulness(
    model: Sequential,
    X: np.ndarray,
    y: np.ndarray,
    importance: np.ndarray,
    top_k: int | None = None,
    k_frac: float = 0.25,
) -> float:
    """
    Deletion test: zero the top-k features by ``importance`` and return
    the accuracy drop (bigger = more faithful explanation).

    Parameters:
    -----------
    model : Sequential
        Trained classifier (binary or multiclass).
    X, y : np.ndarray
        Evaluation data and labels (integer class labels).
    importance : np.ndarray
        Per-feature importance (any method: RAEX / LIME / SHAP).
    top_k : int, optional
        Number of top features to delete; ``None`` uses ``k_frac``.
    k_frac : float, optional
        Fraction of features to delete when ``top_k`` is None.

    Returns:
    --------
    float
        ``accuracy(intact) - accuracy(deleted)``.
    """

    X = np.asarray(X, dtype=float).copy()
    y = np.asarray(y).ravel()
    order = np.argsort(np.asarray(importance))[::-1]
    k = top_k if top_k is not None else max(1, int(len(order) * k_frac))
    k = min(k, len(order))

    base_acc = float(np.mean(_predict_labels(model, X) == y))
    X[:, order[:k]] = 0.0
    deleted_acc = float(np.mean(_predict_labels(model, X) == y))
    return base_acc - deleted_acc


__all__ = [
    "HiddenWeightTracker",
    "RelationshipExplainer",
    "deletion_faithfulness",
    "build_digraph",
    "temporal_metrics",
    "temporal_importance",
    "compute_all_importance",
]
