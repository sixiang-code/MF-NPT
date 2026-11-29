from __future__ import annotations
import csv
import hashlib
import json
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.exceptions import DataDimensionalityWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection

METHOD_NAME = "Source-Anchored Selective Normality Transfer"
SOURCE_FLOOR = 0.25
SCORING_VARIANT = "undirected_spectrum_original_graph_routing_25_50"
VERSION = "2.1.0"

PAPER_TARGETS = (
    "cora", "flickr", "acm", "blogcatalog",
    "facebook", "reddit", "weibo", "amazon",
)


DEFAULT_SOURCES = ("pubmed", "citeseer", "questions", "yelpchi")

@dataclass
class GraphBatch:

    x: torch.Tensor
    adj: torch.Tensor
    signature_adj: torch.Tensor
    one_node_features: torch.Tensor
    raw_x: torch.Tensor | None = None

@dataclass
class DomainGraph:
    name: str
    x: torch.Tensor
    y: Optional[torch.Tensor]
    adj: torch.Tensor
    raw_adj: torch.Tensor
    raw_edge_index: torch.Tensor
    raw_x: torch.Tensor
    feature_harmonization_strength: float = 0.0
    feature_harmonization_confidence: float = 0.0
    magnitude_dispersion_cv: float = 0.0
    preserve_magnitude_geometry: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _mat_path(raw_dir: Path, name: str) -> Path:
    matches = {path.stem.lower(): path for path in raw_dir.glob("*.mat")}
    try:
        return matches[name.lower()]
    except KeyError as exc:
        raise FileNotFoundError(f"Missing {name}.mat in {raw_dir}") from exc


def _dense(value: object) -> np.ndarray:
    if sp.issparse(value):
        value = value.toarray()
    return np.asarray(value, dtype=np.float32)


def _torch_sparse(matrix: sp.spmatrix) -> torch.Tensor:
    coo = matrix.tocoo().astype(np.float32)
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


def _normalize_adj(matrix: sp.spmatrix) -> torch.Tensor:
    """Apply OWLEYE's ``D^{-1/2} A^T D^{-1/2}`` normalization.

    ``D`` is computed from the row sums of the input adjacency.  This path
    deliberately does not add or remove self-loops; any diagonal entries
    already present in the raw graph are preserved.
    """
    matrix = sp.coo_matrix(matrix, dtype=np.float32)
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.zeros_like(degree, dtype=np.float32)
    np.power(degree, -0.5, where=degree > 0, out=inverse)
    diagonal = sp.diags(inverse)
    normalized = matrix.dot(diagonal).transpose().dot(diagonal)
    return _torch_sparse(normalized)


def load_original_routing_gini(
    raw_dir: Path, name: str, device: torch.device,
) -> float:
    """Legacy diffusion-row Gini from the original graph; never read labels.

    This scalar is used only for inference routing. The graph tensors consumed
    by the encoder and native score calculations remain symmetrized.
    """
    payload = sio.loadmat(_mat_path(raw_dir, name), variable_names=["Network"])
    network = sp.coo_matrix(payload["Network"])
    original_operator = _normalize_adj(network).to(device)
    return degree_gini(graph_degree(original_operator))


def _preprocess_features(
    x: np.ndarray, name: str, out_dim: int,
    harmonization_override: Optional[float] = None,
    preserve_magnitude_override: Optional[bool] = None,
) -> tuple[torch.Tensor, float, float, float, bool]:
    original_dim = int(x.shape[1])
    row_magnitude = np.abs(x).sum(axis=1)
    magnitude_cv = float(
        np.std(row_magnitude) / max(float(np.mean(row_magnitude)), 1e-12)
    )
    low_dimensional = original_dim <= 32
    if low_dimensional:
        x = x / np.maximum(np.abs(x).sum(axis=1, keepdims=True), 1e-12)

    preserve_magnitude_dispersion = bool(
        low_dimensional
        and (
            magnitude_cv > 1.0
            if preserve_magnitude_override is None
            else preserve_magnitude_override
        )
    )
    if not preserve_magnitude_dispersion:
        x = StandardScaler().fit_transform(x)
    if x.shape[1] < out_dim:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DataDimensionalityWarning)
            x = GaussianRandomProjection(n_components=256, random_state=0).fit_transform(x)
    if x.shape[0] <= out_dim:
        raise ValueError(f"{name} has too few nodes for PCA({out_dim}).")
    x = PCA(n_components=out_dim, random_state=0).fit_transform(x)

    variance = np.maximum(np.var(x, axis=0), 1e-12)
    probability = variance / np.maximum(variance.sum(), 1e-12)
    effective_rank = float(np.exp(-np.sum(probability * np.log(probability))))
    rank_gate = 1.0 / (1.0 + np.exp(-(effective_rank - 59.5) / 1.0))
    sample_gate = 1.0 / (1.0 + np.exp(-(np.log(max(x.shape[0], 1)) - 8.8) / 0.3))
    eligible = float(original_dim > out_dim)
    confidence = float(eligible * rank_gate * sample_gate)

    harmonization = (
        float(confidence >= 0.70)
        if harmonization_override is None
        else float(harmonization_override)
    )
    x = x / np.power(np.sqrt(variance), harmonization)[None, :]

    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return (
        torch.tensor(x, dtype=torch.float32), harmonization, confidence,
        magnitude_cv, preserve_magnitude_dispersion,
    )


def load_graph(
    raw_dir: Path, name: str, feature_dim: int,
    harmonization_override: Optional[float] = None,
    include_labels: bool = True,
    preserve_magnitude_override: Optional[bool] = None,
) -> DomainGraph:
    path = _mat_path(raw_dir, name)
    variables = ["Attributes", "Network", "Label"] if include_labels else ["Attributes", "Network"]
    payload = sio.loadmat(path, variable_names=variables)
    if "Attributes" not in payload or "Network" not in payload:
        raise ValueError(f"{path} must contain Attributes and Network")
    raw_x = _dense(payload["Attributes"])
    network = sp.coo_matrix(payload["Network"]).tocoo()

    if (network != network.transpose()).nnz:
        network = network.maximum(network.transpose()).tocoo()
    labels = payload.get("Label")
    y = None if labels is None else torch.tensor((np.asarray(labels).reshape(-1) != 0).astype(np.float32))
    edge_index = torch.tensor(np.vstack([network.row, network.col]), dtype=torch.long)
    features, harmonization, confidence, magnitude_cv, preserve_magnitude = _preprocess_features(
        raw_x, name, feature_dim, harmonization_override,
        preserve_magnitude_override,
    )
    return DomainGraph(
        name.lower(), features, y, _normalize_adj(network), _torch_sparse(network),
        edge_index, torch.tensor(raw_x, dtype=torch.float32), harmonization, confidence,
        magnitude_cv, preserve_magnitude,
    )


def load_evaluation_labels(raw_dir: Path, name: str) -> torch.Tensor:
    """Load only the label vector for the post-training evaluator."""
    payload = sio.loadmat(_mat_path(raw_dir, name), variable_names=["Label"])
    if "Label" not in payload:
        raise ValueError(f"{name} has no Label field for final evaluation")
    labels = (np.asarray(payload["Label"]).reshape(-1) != 0).astype(np.float32)
    return torch.tensor(labels, dtype=torch.float32)


def propagate(adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.sparse.mm(adj, x) if adj.is_sparse else adj @ x


def add_sparse_self_loops(adj: torch.Tensor) -> torch.Tensor:
    n = int(adj.size(0))
    if adj.is_sparse:
        adj = adj.coalesce()
        diagonal = torch.arange(n, device=adj.device)
        loop_indices = torch.stack([diagonal, diagonal])
        indices = torch.cat([adj.indices(), loop_indices], dim=1)
        values = torch.cat([adj.values(), torch.ones(n, device=adj.device)])
        return torch.sparse_coo_tensor(indices, values, adj.shape, device=adj.device).coalesce()
    return adj + torch.eye(n, device=adj.device, dtype=adj.dtype)


def row_normalize_adjacency(adj: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    adj = add_sparse_self_loops(adj)
    if adj.is_sparse:
        adj = adj.coalesce()
        rows = adj.indices()[0]
        degree = torch.sparse.sum(adj, dim=1).to_dense().clamp_min(eps)
        values = adj.values() / degree[rows]
        return torch.sparse_coo_tensor(adj.indices(), values, adj.shape, device=adj.device).coalesce()
    return adj / adj.sum(dim=1, keepdim=True).clamp_min(eps)


def topology_signal_features(raw_adj: torch.Tensor, norm_adj: torch.Tensor, order: int) -> torch.Tensor:
    """Archived C1 topology signals ``[q, Lq..., Pq...]``."""
    k = max(1, int(order))
    raw_adj, norm_adj = raw_adj.float(), norm_adj.float()
    raw_loop = add_sparse_self_loops(raw_adj)
    degree = (torch.sparse.sum(raw_loop.coalesce(), dim=1).to_dense()
              if raw_loop.is_sparse else raw_loop.sum(dim=1))
    q = torch.log1p(degree.clamp_min(0.0)).view(-1, 1)
    p_adj = row_normalize_adjacency(raw_adj)
    features = [q]
    laplacian_current = q
    for _ in range(k):
        laplacian_current = laplacian_current - propagate(norm_adj, laplacian_current)
        features.append(laplacian_current)
    walk_current = q
    for _ in range(k):
        walk_current = propagate(p_adj, walk_current)
        features.append(walk_current)
    out = torch.cat(features, dim=1)
    mean = out.mean(dim=0, keepdim=True)
    std = out.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return torch.nan_to_num((out - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)


def _undirected_unique_edges(adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if adj.is_sparse:
        source, destination = adj.coalesce().indices()
    else:
        nonzero = torch.nonzero(adj != 0, as_tuple=False)
        if nonzero.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=adj.device)
            return empty, empty
        source, destination = nonzero[:, 0].long(), nonzero[:, 1].long()
    mask = source != destination
    source, destination = source[mask], destination[mask]
    if source.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=adj.device)
        return empty, empty
    pairs = torch.stack([torch.minimum(source, destination), torch.maximum(source, destination)], dim=1)
    pairs = torch.unique(pairs.detach().cpu(), dim=0).to(adj.device)
    return pairs[:, 0], pairs[:, 1]


def arc_smoothness_feature_order(adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    x_min, x_max = x.min(dim=0).values, x.max(dim=0).values
    span = x_max - x_min
    scaled = (x - x_min) / span.clamp_min(1e-12)
    scaled[:, span <= 1e-12] = 0.0
    source, destination = _undirected_unique_edges(adj)
    if source.numel() == 0:
        scores = torch.zeros(x.size(1), dtype=x.dtype, device=x.device)
    else:
        scores = (scaled[source] - scaled[destination]).square().mean(dim=0)
    return torch.argsort(scores, descending=False)


def apply_c1_feature_ranking(graph: DomainGraph) -> DomainGraph:
    order = arc_smoothness_feature_order(graph.adj, graph.x)
    return DomainGraph(graph.name, graph.x[:, order].contiguous(), graph.y, graph.adj,
                       graph.raw_adj, graph.raw_edge_index, graph.raw_x,
                       graph.feature_harmonization_strength,
                       graph.feature_harmonization_confidence,
                       graph.magnitude_dispersion_cv,
                       graph.preserve_magnitude_geometry)


def to_batch(graph: DomainGraph, device: torch.device, topology_order: int) -> GraphBatch:
    return GraphBatch(
        x=graph.x.to(device), adj=graph.adj.to(device),
        signature_adj=graph.adj.to(device),
        one_node_features=topology_signal_features(graph.adj, graph.adj, topology_order).to(device),
        raw_x=graph.raw_x,
    )


def graph_degree(adj: torch.Tensor) -> torch.Tensor:
    degree = torch.sparse.sum(adj.coalesce(), dim=1).to_dense() if adj.is_sparse else adj.sum(dim=1)
    return torch.nan_to_num(degree.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)


def normalize01(value: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    return (value - value.min()) / (value.max() - value.min() + eps)


def empirical_rank01(values: torch.Tensor) -> torch.Tensor:
    """Empirical-CDF calibration; preserves ordering and removes score scale."""
    order = torch.argsort(values.detach())
    ranks = torch.empty_like(values, dtype=torch.float32)
    ranks[order] = torch.arange(
        values.numel(), device=values.device, dtype=torch.float32)
    return ranks / max(values.numel() - 1, 1)


def score_correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left.float() - left.float().mean()
    right = right.float() - right.float().mean()
    return (left * right).mean() / (
        left.square().mean().sqrt() * right.square().mean().sqrt()
    ).clamp_min(1e-8)


def degree_gini(degree: torch.Tensor, eps: float = 1e-12) -> float:
    values = torch.nan_to_num(degree.detach().float().view(-1).cpu(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if values.numel() == 0 or float(values.sum()) <= eps:
        return 0.0
    values = torch.sort(values).values
    n = float(values.numel())
    indices = torch.arange(1, values.numel() + 1, dtype=values.dtype)
    gini = 2.0 * (indices * values).sum() / (n * values.sum().clamp_min(eps)) - (n + 1.0) / n
    return float(torch.clamp(gini, 0.0, 1.0))


def auc_ap(scores: torch.Tensor, labels: Optional[torch.Tensor]) -> tuple[float, float]:
    if labels is None:
        return float("nan"), float("nan")
    y, score = labels.detach().cpu().numpy(), scores.detach().cpu().numpy()
    if np.unique(y).size < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, score)), float(average_precision_score(y, score))


def f1_at_true_ratio(scores: torch.Tensor, labels: Optional[torch.Tensor]) -> float:
    if labels is None:
        return float("nan")
    y, score = labels.detach().cpu(), scores.detach().cpu()
    anomaly_count = int(y.sum())
    if anomaly_count == 0:
        return 0.0
    predicted = torch.zeros_like(y)
    predicted[torch.topk(score, min(anomaly_count, score.numel())).indices] = 1
    true_positive = (predicted * y).sum()
    return float((2 * true_positive / (predicted.sum() + y.sum()).clamp_min(1)).item())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    return torch.device(requested)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def load_source(raw_data_dir: Path, name: str, feature_dim: int) -> DomainGraph:
    graph = apply_c1_feature_ranking(
        load_graph(raw_data_dir, name, feature_dim, include_labels=True)
    )
    if graph.y is None:
        raise ValueError(f"Source graph {name!r} has no labels.")
    return graph


def load_unlabelled_target(
    raw_data_dir: Path, name: str, feature_dim: int,
) -> DomainGraph:
    graph = apply_c1_feature_ranking(
        load_graph(raw_data_dir, name, feature_dim, include_labels=False)
    )
    if graph.y is not None:
        raise RuntimeError("Target labels crossed the adaptation data boundary.")
    return graph


def prepare_batch(
    graph: DomainGraph, device: torch.device, topology_order: int,
) -> GraphBatch:
    prepared = to_batch(graph, device, topology_order)
    return GraphBatch(
        x=prepared.x,
        adj=prepared.adj,
        signature_adj=prepared.signature_adj,
        one_node_features=prepared.one_node_features,
        raw_x=prepared.raw_x,
    )

def compare_artifacts(
    candidate_path: Path,
    reference_path: Path,
    absolute_tolerance: float = 0.0,
) -> dict:
    if absolute_tolerance < 0.0:
        raise ValueError("absolute_tolerance must be non-negative")
    with np.load(candidate_path, allow_pickle=False) as candidate, np.load(
        reference_path, allow_pickle=False,
    ) as reference:
        candidate_keys = set(candidate.files)
        reference_keys = set(reference.files)
        if candidate_keys != reference_keys:
            raise ValueError(
                f"Artifact keys differ: candidate_only={sorted(candidate_keys - reference_keys)}, "
                f"reference_only={sorted(reference_keys - candidate_keys)}"
            )
        maximum_absolute_error = {
            key: float(np.max(np.abs(candidate[key] - reference[key])))
            for key in sorted(candidate_keys)
        }
    global_maximum_absolute_error = max(maximum_absolute_error.values(), default=0.0)
    report = {
        "schema": "sa_snt_standalone_artifact_equivalence_v1",
        "candidate": str(candidate_path.resolve()),
        "reference": str(reference_path.resolve()),
        "target_labels_used": False,
        "maximum_absolute_error": maximum_absolute_error,
        "global_maximum_absolute_error": global_maximum_absolute_error,
        "exactly_equal": all(value == 0.0 for value in maximum_absolute_error.values()),
        "absolute_tolerance": absolute_tolerance,
        "within_absolute_tolerance": global_maximum_absolute_error <= absolute_tolerance,
    }
    return report
