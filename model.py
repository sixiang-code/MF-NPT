from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Mapping
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import (GraphBatch, SOURCE_FLOOR, degree_gini, empirical_rank01,
                   graph_degree, normalize01, propagate, score_correlation)

@dataclass(frozen=True)
class ModelConfig:
    feature_dim: int = 64
    hidden_dim: int = 128
    classifier_dim: int = 64
    spectral_order: int = 4
    topology_order: int = 3
    num_bands: int = 3
    prototypes_per_band: int = 3
    dropout: float = 0.3
    learning_rate: float = 1e-3
    minimum_learning_rate: float = 1e-5
    weight_decay: float = 5e-4
    prototype_ema: float = 0.9
    epochs: int = 200

    def validate(self) -> None:
        if self.feature_dim < 1 or self.hidden_dim < 1 or self.classifier_dim < 1:
            raise ValueError("Representation dimensions must be positive.")
        if self.spectral_order < 1 or self.topology_order < 1:
            raise ValueError("Spectral and topology orders must be positive.")
        if self.num_bands != 3:
            raise ValueError("The registered method uses exactly three frequency bands.")
        if self.prototypes_per_band < 1 or self.epochs < 1:
            raise ValueError("Prototype count and epochs must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1).")
        if not 0.0 <= self.minimum_learning_rate <= self.learning_rate:
            raise ValueError("minimum_learning_rate must lie in [0, learning_rate].")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ArbitrationPolicy:
    clip_quantile: float = 0.01
    native_density_min: float = 0.30
    near_dense_min: float = 0.80
    high_gini_min: float = 0.60
    small_graph_log_n_max: float = 7.50

    def validate(self) -> None:
        if not 0.0 <= self.clip_quantile < 0.5:
            raise ValueError("clip_quantile must lie in [0, 0.5).")
        if not 0.0 < self.native_density_min < self.near_dense_min <= 1.0:
            raise ValueError("Density boundaries must be ordered in (0, 1].")
        if not 0.0 < self.high_gini_min < 1.0:
            raise ValueError("high_gini_min must lie in (0, 1).")
        if self.small_graph_log_n_max <= 0.0:
            raise ValueError("small_graph_log_n_max must be positive.")

    def to_dict(self) -> dict:
        return asdict(self)

class ChebyshevBasis(nn.Module):
    def __init__(self, order: int) -> None:
        super().__init__()
        self.order = order

    def forward(self, adjacency: torch.Tensor, features: torch.Tensor) -> list[torch.Tensor]:
        basis = [features]
        if self.order == 0:
            return basis
        basis.append(-propagate(adjacency, features))
        for _ in range(2, self.order + 1):
            basis.append(-2.0 * propagate(adjacency, basis[-1]) - basis[-2])
        return basis


class DesignedSpectralFilter(nn.Module):
    def __init__(self, hidden_dim: int, order: int, num_bands: int) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(num_bands, order + 1, hidden_dim))
        frequency = torch.linspace(0, 2, 100)
        coordinate = frequency - 1.0
        basis = [torch.ones_like(coordinate), coordinate]
        for _ in range(2, order + 1):
            basis.append(2 * coordinate * basis[-1] - basis[-2])
        basis_matrix = torch.stack(basis[: order + 1])
        targets = torch.stack([
            torch.exp(-3 * frequency),
            torch.exp(-((frequency - 1) / 0.3).square()),
            1 - torch.exp(-0.5 * frequency),
        ])
        gram = basis_matrix @ basis_matrix.T + 1e-3 * torch.eye(order + 1)
        values = targets @ basis_matrix.T @ torch.linalg.inv(gram)
        with torch.no_grad():
            self.coefficients.copy_(values.unsqueeze(-1).expand_as(self.coefficients))

    def forward(self, basis: list[torch.Tensor]) -> torch.Tensor:
        coefficient = self.coefficients / self.coefficients.norm(
            dim=1, keepdim=True,
        ).clamp_min(1e-8)
        return torch.einsum("bkd,knd->nbd", coefficient, torch.stack(basis))


class ViewGate(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.structure_projection = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self, attribute: torch.Tensor, structure: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        structure = self.structure_projection(structure)
        weight = torch.sigmoid(self.gate(torch.cat([attribute, structure], dim=1)))
        return weight * attribute + (1.0 - weight) * structure, weight.squeeze(-1)


class StructureReferencedEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        structure_dim: int,
        hidden_dim: int,
        order: int,
        num_bands: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attribute_input = nn.Linear(input_dim, hidden_dim)
        self.structure_input = nn.Linear(structure_dim, hidden_dim)
        self.basis = ChebyshevBasis(order)
        self.attribute_filter = DesignedSpectralFilter(hidden_dim, order, num_bands)
        self.structure_filter = DesignedSpectralFilter(hidden_dim, order, num_bands)
        self.view_gates = nn.ModuleList([
            ViewGate(hidden_dim, dropout) for _ in range(num_bands)
        ])
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: GraphBatch) -> dict[str, torch.Tensor]:
        attribute_base = self.dropout(self.activation(self.attribute_input(graph.x)))
        structure_base = self.dropout(
            self.activation(self.structure_input(graph.one_node_features))
        )
        attribute = self.attribute_filter(self.basis(graph.adj, attribute_base))
        structure = self.structure_filter(self.basis(graph.adj, structure_base))
        attribute = attribute + attribute_base.unsqueeze(1)
        structure = structure + structure_base.unsqueeze(1)
        fused, gates = [], []
        for band, gate in enumerate(self.view_gates):
            representation, weight = gate(attribute[:, band], structure[:, band])
            fused.append(representation)
            gates.append(weight)
        return {
            "bands": torch.stack(fused, dim=1),
            "view_gates": torch.stack(gates, dim=1),
        }


class SourceNormalityHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_bands: int,
        prototypes_per_band: int,
        classifier_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.num_prototypes = prototypes_per_band
        self.register_buffer(
            "prototypes",
            torch.randn(num_bands, prototypes_per_band, hidden_dim),
        )
        self.register_buffer("band_weights", torch.full((num_bands,), 1.0 / num_bands))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * num_bands, classifier_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_dim, 1),
        )

    def forward(self, bands: torch.Tensor) -> dict[str, torch.Tensor]:
        distances = (
            bands.unsqueeze(2) - self.prototypes.unsqueeze(0)
        ).square().mean(dim=-1)
        per_band = distances.min(dim=-1).values
        return {
            "logits": self.classifier(bands.flatten(start_dim=1)).squeeze(-1),
            "proto_score": (per_band * self.band_weights).sum(dim=-1),
        }


def farthest_point_centres(features: torch.Tensor, count: int) -> torch.Tensor:
    if features.size(0) <= count:
        return features.clone()
    first = (features - features.mean(dim=0, keepdim=True)).square().sum(dim=1).argmax()
    centres = [features[first]]
    distance = torch.full((features.size(0),), float("inf"), device=features.device)
    for _ in range(1, count):
        distance = torch.minimum(
            distance, (features - centres[-1]).square().sum(dim=1),
        )
        centres.append(features[distance.argmax()])
    return torch.stack(centres)


@torch.no_grad()
def update_normal_prototypes(
    head: SourceNormalityHead,
    bands: torch.Tensor,
    labels: torch.Tensor,
    ema: float,
    maximum_candidates: int = 2048,
) -> None:
    updated = head.prototypes.clone()
    for band in range(head.num_bands):
        normal = bands[labels <= 0.5, band].detach()
        if normal.size(0) < head.num_prototypes:
            continue
        if normal.size(0) > maximum_candidates:
            normal = normal[torch.randperm(normal.size(0))[:maximum_candidates]]
        centres = farthest_point_centres(normal, head.num_prototypes)
        updated[band] = ema * updated[band] + (1.0 - ema) * centres
    head.prototypes.copy_(updated)

def build_model(
    config: ModelConfig, source_count: int, device: torch.device,
) -> tuple[StructureReferencedEncoder, torch.nn.ModuleList]:
    config.validate()
    encoder = StructureReferencedEncoder(
        input_dim=config.feature_dim,
        structure_dim=1 + 2 * config.topology_order,
        hidden_dim=config.hidden_dim,
        order=config.spectral_order,
        num_bands=config.num_bands,
        dropout=config.dropout,
    ).to(device)
    heads = torch.nn.ModuleList([
        SourceNormalityHead(
            hidden_dim=config.hidden_dim,
            num_bands=config.num_bands,
            prototypes_per_band=config.prototypes_per_band,
            classifier_dim=config.classifier_dim,
            dropout=config.dropout,
        ).to(device)
        for _ in range(source_count)
    ])
    return encoder, heads

def weighted_bce(logits: torch.Tensor, labels: torch.Tensor, node_weights: torch.Tensor) -> torch.Tensor:
    labels = labels.float()
    positive = labels.sum()
    negative = labels.numel() - positive
    positive_weight = (negative / positive.clamp_min(1.0)).clamp_min(1.0)
    losses = F.binary_cross_entropy_with_logits(logits.view(-1), labels.view(-1),
                                                pos_weight=positive_weight.to(logits), reduction="none")
    weights = torch.nan_to_num(node_weights.to(losses), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if weights.numel() != losses.numel() or float(weights.sum().detach().cpu()) <= 0.0:
        return losses.mean()
    return (losses * weights).sum() / weights.sum().clamp_min(1e-12)

NATIVE_EXPERTS = (
    "neighbour_cosine",
    "contextual_consensus",
    "raw_energy",
    "feature_deviation",
)


@dataclass(frozen=True)
class Morphology:
    degree_gini: float
    raw_feature_density: float
    log_node_count: float

    def to_dict(self) -> dict[str, float]:
        return {
            "degree_gini": self.degree_gini,
            "raw_feature_density": self.raw_feature_density,
            "log_node_count": self.log_node_count,
        }


def robust_scale(values: torch.Tensor, quantile: float) -> torch.Tensor:
    values = torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0)
    lower = torch.quantile(values, quantile)
    upper = torch.quantile(values, 1.0 - quantile)
    return ((values - lower) / (upper - lower).clamp_min(1e-8)).clamp(0.0, 1.0)


def choose_native_expert(
    morphology: Morphology,
    policy: ArbitrationPolicy,
) -> str | None:

    policy.validate()
    if morphology.raw_feature_density >= policy.native_density_min:
        if morphology.degree_gini >= policy.high_gini_min:
            return "raw_energy"
        if morphology.raw_feature_density >= policy.near_dense_min:
            return "contextual_consensus"
        return "feature_deviation"
    if morphology.log_node_count <= policy.small_graph_log_n_max:
        return "neighbour_cosine"
    return None


def _native_evidence(
    adjacency: torch.Tensor,
    degree_adjacency: torch.Tensor,
    features: torch.Tensor,
    raw_features: torch.Tensor,
    policy: ArbitrationPolicy,
    *,
    routing_gini: float | None = None,
) -> tuple[dict[str, torch.Tensor], Morphology, torch.Tensor]:
    degree = graph_degree(degree_adjacency).to(features)
    scale = features.std(dim=0, unbiased=False).clamp_min(1e-3)
    feature_deviation = robust_scale(
        ((features - features.mean(dim=0)) / scale).square().mean(dim=1),
        policy.clip_quantile,
    )
    neighbour_features = propagate(adjacency, features)
    neighbour_cosine = robust_scale(
        1.0 - F.cosine_similarity(features, neighbour_features, dim=1, eps=1e-8),
        policy.clip_quantile,
    )
    feature_residual = robust_scale(
        (features - neighbour_features).square().mean(dim=1)
        / torch.log1p(degree).clamp_min(1.0),
        policy.clip_quantile,
    )
    contextual_consensus = (
        0.5 * empirical_rank01(feature_residual)
        + 0.5 * empirical_rank01(neighbour_cosine)
    )
    raw_energy = robust_scale(
        raw_features.square().mean(dim=1), policy.clip_quantile,
    )
    if routing_gini is not None and (not np.isfinite(routing_gini) or not 0.0 <= routing_gini <= 1.0):
        raise ValueError("routing_gini must be finite and in [0, 1]")
    morphology = Morphology(
        degree_gini=degree_gini(degree) if routing_gini is None else float(routing_gini),
        raw_feature_density=float((raw_features != 0).float().mean().detach().cpu()),
        log_node_count=float(np.log(max(int(degree.numel()), 1))),
    )
    panel = {
        "neighbour_cosine": neighbour_cosine,
        "contextual_consensus": contextual_consensus,
        "raw_energy": raw_energy,
        "feature_deviation": feature_deviation,
    }
    return panel, morphology, feature_residual


def score_unlabelled_target(
    head_outputs: list[Mapping[str, torch.Tensor]],
    adjacency: torch.Tensor,
    degree_adjacency: torch.Tensor,
    features: torch.Tensor,
    raw_features: torch.Tensor,
    source_weights: torch.Tensor,
    policy: ArbitrationPolicy | None = None,
    *,
    routing_gini: float | None = None,
) -> dict[str, torch.Tensor | str | dict[str, float] | None]:

    policy = policy or ArbitrationPolicy()
    policy.validate()
    if not head_outputs:
        raise ValueError("At least one source head is required.")
    if source_weights.ndim != 1 or source_weights.numel() != len(head_outputs):
        raise ValueError("source_weights must contain one value per source head.")
    source_weights = source_weights / source_weights.sum().clamp_min(1e-12)

    probabilities = torch.stack([torch.sigmoid(output["logits"]) for output in head_outputs])
    prototype_scores = torch.stack([output["proto_score"] for output in head_outputs])
    classification = robust_scale(
        (source_weights[:, None] * probabilities).sum(dim=0), policy.clip_quantile,
    )
    prototype = robust_scale(
        (source_weights[:, None] * normalize01(prototype_scores)).sum(dim=0),
        policy.clip_quantile,
    )
    feature_x = features.to(
        device=probabilities.device, dtype=probabilities.dtype,
    )
    raw_x = raw_features.to(
        device=probabilities.device, dtype=probabilities.dtype,
    )
    panel, morphology, feature_residual = _native_evidence(
        adjacency, degree_adjacency, feature_x, raw_x, policy,
        routing_gini=routing_gini,
    )
    native_pool = torch.stack([panel[name] for name in NATIVE_EXPERTS]).mean(dim=0)
    transfer = 0.5 * (classification + prototype)
    hybrid = 0.5 * transfer + 0.5 * native_pool
    action = choose_native_expert(morphology, policy)
    gate = 0.0 if action is None else 1.0
    selected_native = native_pool if action is None else panel[action]
    final = hybrid if action is None else (
        SOURCE_FLOOR * transfer + (1.0 - SOURCE_FLOOR) * selected_native
    )

    return {
        "final": torch.nan_to_num(final, nan=0.0, posinf=1.0, neginf=0.0),
        "classification": classification,
        "prototype": prototype,
        "transfer": transfer,
        "native_pool": native_pool,
        "feature_residual": feature_residual,
        **panel,
        "state": "hybrid" if action is None else "native",
        "selected_native_expert": action,
        "native_gate": torch.tensor(gate, device=final.device),
        "morphology": morphology.to_dict(),
        "evidence_correlations": torch.stack([
            score_correlation(classification, prototype),
            score_correlation(classification, selected_native),
            score_correlation(prototype, selected_native),
        ]),
    }

def apply_source_anchor(
    result: Mapping[str, object],
    source_floor: float = SOURCE_FLOOR,
) -> tuple[torch.Tensor, float]:
    """Return the registered SA-SNT score and its effective source weight."""
    if not 0.0 <= source_floor <= 1.0:
        raise ValueError("source_floor must lie in [0, 1].")
    action = result["selected_native_expert"]
    if action is None:
        return result["final"], 0.5  # type: ignore[return-value]
    transfer = result["transfer"]
    selected_target = result[action]  # type: ignore[index]
    if not isinstance(transfer, torch.Tensor) or not isinstance(selected_target, torch.Tensor):
        raise TypeError("SA-SNT score components must be torch tensors.")
    final = source_floor * transfer + (1.0 - source_floor) * selected_target
    return final, source_floor
