from __future__ import annotations
import csv
import itertools
import json
from pathlib import Path
from statistics import mean, stdev
import numpy as np
import torch
from model import (ArbitrationPolicy, ModelConfig, Morphology, apply_source_anchor,
                   build_model, choose_native_expert, score_unlabelled_target,
                   update_normal_prototypes, weighted_bce)
from utils import (DEFAULT_SOURCES, PAPER_TARGETS, SOURCE_FLOOR, SCORING_VARIANT,
                   auc_ap, f1_at_true_ratio, load_evaluation_labels, load_source,
                   load_original_routing_gini, load_unlabelled_target, prepare_batch, resolve_device, set_seed,
                   sha256, write_json)



# Source-only training

def fit_source_model(
    raw_data_dir: Path,
    output_checkpoint: Path,
    seed: int,
    source_names: tuple[str, ...] = DEFAULT_SOURCES,
    config: ModelConfig | None = None,
    device_name: str = "cuda",
) -> dict:
    config = config or ModelConfig()
    config.validate()
    set_seed(seed)
    device = resolve_device(device_name)
    sources = [
        load_source(raw_data_dir, name, config.feature_dim) for name in source_names
    ]
    batches = [prepare_batch(graph, device, config.topology_order) for graph in sources]
    labels = [graph.y.to(device) for graph in sources]
    encoder, heads = build_model(config, len(source_names), device)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(heads.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=config.minimum_learning_rate,
    )
    source_weight = 1.0 / len(source_names)
    final_loss = float("nan")
    for epoch in range(1, config.epochs + 1):
        encoder.train()
        heads.train()
        optimizer.zero_grad()
        cached_bands: list[torch.Tensor] = []
        loss = torch.zeros((), device=device)
        for batch, source_labels, head in zip(batches, labels, heads):
            bands = encoder(batch)["bands"]
            cached_bands.append(bands)
            logits = head(bands)["logits"]
            node_weight = torch.ones_like(source_labels, dtype=torch.float32)
            loss = loss + source_weight * weighted_bce(
                logits, source_labels, node_weight,
            )
        loss.backward()
        optimizer.step()
        scheduler.step()
        for head, bands, source_labels in zip(heads, cached_bands, labels):
            update_normal_prototypes(
                head, bands.detach(), source_labels,
                ema=config.prototype_ema,
            )
        final_loss = float(loss.detach().cpu())
        print(
            f"SOURCE_PROGRESS seed={seed} epoch={epoch}/{config.epochs} "
            f"loss={final_loss:.8f}",
            flush=True,
        )

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema": "sa_snt_standalone_source_checkpoint_v1",
        "seed": seed,
        "source_names": list(source_names),
        "model_config": config.to_dict(),
        "training_protocol": "source_labels_only_uniform_source_mean_final_epoch",
        "target_graph_seen": False,
        "target_labels_seen": False,
        "encoder": encoder.state_dict(),
        "heads": heads.state_dict(),
        "final_loss": final_loss,
    }, output_checkpoint)
    record = {
        "schema": "sa_snt_standalone_source_fit_record_v1",
        "seed": seed,
        "source_names": list(source_names),
        "model_config": config.to_dict(),
        "target_graph_seen": False,
        "target_labels_seen": False,
        "checkpoint": str(output_checkpoint.resolve()),
        "checkpoint_sha256": sha256(output_checkpoint),
        "final_loss": final_loss,
    }
    write_json(output_checkpoint.with_suffix(".json"), record)
    return record


# Label-free target inference

SAVED_SCORE_KEYS = (
    "final", "classification", "prototype", "transfer", "native_pool",
    "neighbour_cosine", "contextual_consensus", "raw_energy",
    "feature_deviation", "feature_residual",
)


def adapt_and_score(
    raw_data_dir: Path,
    checkpoint_path: Path,
    target_name: str,
    output_artifact: Path,
    device_name: str = "cuda",
) -> dict:
    """Fuse source transfer and target evidence without ever dropping the source."""
    if output_artifact.suffix.lower() != ".npz":
        raise ValueError("output_artifact must end in .npz")
    device = resolve_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("target_labels_seen") is not False:
        raise RuntimeError("Unsafe source checkpoint metadata.")
    config = ModelConfig(**checkpoint["model_config"])
    source_names = tuple(checkpoint["source_names"])
    encoder, heads = build_model(config, len(source_names), device)
    encoder.load_state_dict(checkpoint["encoder"])
    heads.load_state_dict(checkpoint["heads"])

    target = load_unlabelled_target(raw_data_dir, target_name, config.feature_dim)
    batch = prepare_batch(target, device, config.topology_order)
    routing_gini = load_original_routing_gini(raw_data_dir, target_name, device)
    encoder.eval()
    heads.eval()
    with torch.no_grad():
        bands = encoder(batch)["bands"]
        outputs = [head(bands) for head in heads]
        source_weights = torch.full(
            (len(heads),), 1.0 / len(heads), device=device,
        )
        result = score_unlabelled_target(
            outputs, batch.adj, batch.signature_adj, batch.x, batch.raw_x,
            source_weights, ArbitrationPolicy(), routing_gini=routing_gini,
        )
        action = result["selected_native_expert"]
        final, effective_source_weight = apply_source_anchor(result, SOURCE_FLOOR)

    arrays = {key: result[key].detach().cpu().numpy() for key in SAVED_SCORE_KEYS}
    arrays["final"] = final.detach().cpu().numpy()
    arrays["source_probabilities"] = torch.stack([
        torch.sigmoid(output["logits"]) for output in outputs
    ]).cpu().numpy()
    arrays["source_prototypes"] = torch.stack([
        output["proto_score"] for output in outputs
    ]).cpu().numpy()
    output_artifact.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_artifact, **arrays)
    record = {
        "schema": "sa_snt_label_free_target_artifact_v1",
        "method": "Source-Anchored Selective Normality Transfer",
        "scoring_variant": SCORING_VARIANT,
        "morphology_routing_enabled": True,
        "target": target_name,
        "seed": int(checkpoint["seed"]),
        "source_names": list(source_names),
        "source_checkpoint_sha256": sha256(checkpoint_path),
        "artifact": str(output_artifact.resolve()),
        "artifact_sha256": sha256(output_artifact),
        "target_graph_used": True,
        "target_labels_used": False,
        "target_identity_used_by_scorer": False,
        "source_contribution_guaranteed": True,
        "source_floor": SOURCE_FLOOR,
        "effective_source_weight": effective_source_weight,
        "state": result["state"],
        "selected_native_expert": action,
        "morphology": result["morphology"],
        "source_floor_provenance": "five-seed leave-one-source-domain-out validation",
        "routing_statistic_origin": "original_mat_network_before_symmetrization",
        "routing_gini_definition": "legacy_normalized_adjacency_row_sum_gini",
        "spectral_and_neighbour_operators": "undirected_edge_union",
    }
    write_json(output_artifact.with_suffix(".json"), record)
    return record


# Sealed-artifact evaluation

def evaluate_artifact(
    raw_data_dir: Path,
    artifact_path: Path,
    output_path: Path,
) -> dict:
    metadata_path = artifact_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("target_labels_used") is not False:
        raise RuntimeError("The score artifact is not certified label-free.")
    observed_hash = sha256(artifact_path)
    if observed_hash != metadata.get("artifact_sha256"):
        raise RuntimeError("Score artifact changed after label-free adaptation.")
    with np.load(artifact_path, allow_pickle=False) as archive:
        scores = {name: torch.from_numpy(archive[name]).float() for name in archive.files}
    labels = load_evaluation_labels(raw_data_dir, metadata["target"]).float()
    if scores["final"].numel() != labels.numel():
        raise ValueError("Score and label node counts differ.")

    fixed_hybrid = 0.5 * scores["transfer"] + 0.5 * scores["native_pool"]
    evaluated = {
        "final": scores["final"],
        "transfer": scores["transfer"],
        "fixed_hybrid": fixed_hybrid,
        "classification": scores["classification"],
        "prototype": scores["prototype"],
        "selected_native": (
            scores[metadata["selected_native_expert"]]
            if metadata["selected_native_expert"] is not None
            else scores["native_pool"]
        ),
    }
    metrics = {}
    for name, values in evaluated.items():
        auc, ap = auc_ap(values, labels)
        metrics[name] = {"auroc": auc, "auprc": ap}
    record = {
        "schema": "sa_snt_standalone_evaluation_v1",
        "target": metadata["target"],
        "seed": metadata["seed"],
        "artifact_sha256": observed_hash,
        "target_labels_used_for_training_or_adaptation": False,
        "target_labels_used_for_evaluation": True,
        "state": metadata["state"],
        "selected_native_expert": metadata["selected_native_expert"],
        "morphology": metadata["morphology"],
        "metrics": metrics,
        "auc_roc": metrics["final"]["auroc"],
        "auprc": metrics["final"]["auprc"],
        "f1_at_true_ratio": f1_at_true_ratio(scores["final"], labels),
        "delta_vs_transfer_auc": (
            metrics["final"]["auroc"] - metrics["transfer"]["auroc"]
        ),
        "delta_vs_transfer_auprc": (
            metrics["final"]["auprc"] - metrics["transfer"]["auprc"]
        ),
        "delta_vs_fixed_hybrid_auc": (
            metrics["final"]["auroc"] - metrics["fixed_hybrid"]["auroc"]
        ),
        "delta_vs_fixed_hybrid_auprc": (
            metrics["final"]["auprc"] - metrics["fixed_hybrid"]["auprc"]
        ),
    }
    write_json(output_path, record)
    return record


# Multi-seed reporting

def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(results_dir: Path, seeds: tuple[int, ...]) -> dict:
    rows = []
    auc_by_target = []
    ap_by_target = []
    for target in PAPER_TARGETS:
        records = [json.loads(
            (results_dir / "evaluations" / target / f"seed{seed}.json").read_text(
                encoding="utf-8"
            )
        ) for seed in seeds]
        if any(
            item.get("target_labels_used_for_training_or_adaptation") is not False
            for item in records
        ):
            raise RuntimeError(f"Unsafe result found for {target}.")
        auc_values = [100.0 * item["auc_roc"] for item in records]
        ap_values = [100.0 * item["auprc"] for item in records]
        auc_by_target.append(auc_values)
        ap_by_target.append(ap_values)
        rows.append({
            "target": target,
            "auroc": mean(auc_values),
            "auroc_std": stdev(auc_values) if len(seeds) > 1 else None,
            "auprc": mean(ap_values),
            "auprc_std": stdev(ap_values) if len(seeds) > 1 else None,
        })
    _write_csv(results_dir / "comparison_by_target.csv", rows)

    # Average targets within each seed before computing the across-seed SD.
    macro_auc = [mean(values) for values in zip(*auc_by_target)]
    macro_ap = [mean(values) for values in zip(*ap_by_target)]
    summary = {
        "macro_auroc": mean(macro_auc),
        "macro_auroc_std": stdev(macro_auc) if len(seeds) > 1 else None,
        "macro_auprc": mean(macro_ap),
        "macro_auprc_std": stdev(macro_ap) if len(seeds) > 1 else None,
    }
    write_json(results_dir / "summary.json", summary)
    return summary


# Historical SA-SNT morphology diagnostics

AUDIT_GRID = {
    "native_density_min": (0.10, 0.20, 0.30, 0.40),
    "near_dense_min": (0.70, 0.80, 0.90),
    "high_gini_min": (0.45, 0.55, 0.60, 0.70),
    "small_graph_log_n_max": (7.20, 7.35, 7.50, 7.65, 7.75),
}


def audit(results_dir: Path, seed: int = 0) -> dict:
    morphologies = {}
    for target in PAPER_TARGETS:
        path = results_dir / "artifacts" / target / f"seed{seed}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("target_labels_used") is not False:
            raise RuntimeError(f"Unsafe adaptation record: {path}")
        morphologies[target] = Morphology(**record["morphology"])

    default = ArbitrationPolicy()
    expected = {
        target: choose_native_expert(value, default)
        for target, value in morphologies.items()
    }
    combinations = 0
    changed = []
    for density, near_dense, gini, log_n in itertools.product(
        AUDIT_GRID["native_density_min"],
        AUDIT_GRID["near_dense_min"],
        AUDIT_GRID["high_gini_min"],
        AUDIT_GRID["small_graph_log_n_max"],
    ):
        policy = ArbitrationPolicy(
            native_density_min=density,
            near_dense_min=near_dense,
            high_gini_min=gini,
            small_graph_log_n_max=log_n,
        )
        combinations += 1
        observed = {
            target: choose_native_expert(value, policy)
            for target, value in morphologies.items()
        }
        if observed != expected:
            changed.append({"policy": policy.to_dict(), "routing": observed})

    sparse = {
        target: value for target, value in morphologies.items()
        if expected[target] in {None, "neighbour_cosine"}
    }
    density_native = {
        target: value for target, value in morphologies.items()
        if expected[target] in {"contextual_consensus", "raw_energy", "feature_deviation"}
    }
    neighbour = [value.log_node_count for target, value in sparse.items()
                 if expected[target] == "neighbour_cosine"]
    hybrid_sparse = [value.log_node_count for target, value in sparse.items()
                     if expected[target] is None]
    stable_intervals = {
        "native_density_min": {
            "lower_exclusive": max(value.raw_feature_density for value in sparse.values()),
            "upper_inclusive": min(value.raw_feature_density for value in density_native.values()),
        },
        "near_dense_min": {
            "lower_exclusive": max(
                value.raw_feature_density for target, value in density_native.items()
                if expected[target] == "feature_deviation"
            ),
            "upper_inclusive": min(
                value.raw_feature_density for target, value in density_native.items()
                if expected[target] == "contextual_consensus"
            ),
        },
        "high_gini_min": {
            "lower_exclusive": max(
                value.degree_gini for target, value in density_native.items()
                if expected[target] != "raw_energy"
            ),
            "upper_inclusive": min(
                value.degree_gini for target, value in density_native.items()
                if expected[target] == "raw_energy"
            ),
        },
        "small_graph_log_n_max": {
            "lower_inclusive": max(neighbour),
            "upper_exclusive": min(hybrid_sparse),
        },
    }
    report = {
        "schema": "sa_snt_standalone_label_free_morphology_margin_audit_v1",
        "seed": seed,
        "target_labels_loaded": False,
        "default_policy": default.to_dict(),
        "default_routing": expected,
        "stable_intervals_on_development_benchmarks": stable_intervals,
        "grid": AUDIT_GRID,
        "joint_policy_combinations_checked": combinations,
        "joint_policy_combinations_with_changed_routing": len(changed),
        "routing_invariant_over_grid": not changed,
        "claim_boundary": (
            "This is a label-free local robustness audit on development targets, "
            "not evidence that threshold provenance is confirmatory."
        ),
    }
    write_json(results_dir / "morphology_margin_audit.json", report)
    return report
