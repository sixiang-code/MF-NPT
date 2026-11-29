from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path

from model import ModelConfig
from train_test import adapt_and_score, aggregate, audit, evaluate_artifact, fit_source_model
from utils import (
    DEFAULT_SOURCES, METHOD_NAME, PAPER_TARGETS, SCORING_VARIANT, SOURCE_FLOOR,
    VERSION, compare_artifacts, sha256, write_json,
)

CORE_FILES = ("main.py", "model.py", "train_test.py", "utils.py")
PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("run", "train", "score", "evaluate", "aggregate", "compare", "audit"), default="run")
    parser.add_argument("--raw-data-dir", type=Path, default=Path("raw_data"))
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--sources", default=",".join(DEFAULT_SOURCES))
    parser.add_argument("--targets", default=",".join(PAPER_TARGETS))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-checkpoint", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--output-artifact", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--require-within-tolerance", action="store_true")
    defaults = ModelConfig()
    for field in fields(ModelConfig):
        default = getattr(defaults, field.name)
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args(argv)
    required = {
        "run": ("results_dir",), "train": ("output_checkpoint",),
        "score": ("checkpoint", "target", "output_artifact"),
        "evaluate": ("artifact", "output"), "aggregate": ("results_dir",),
        "compare": ("candidate", "reference"), "audit": ("results_dir",),
    }
    for name in required[args.stage]:
        if getattr(args, name) is None:
            parser.error(f"--stage {args.stage} requires --{name.replace('_', '-')}")
    try:
        args.source_names = tuple(x.strip().lower() for x in args.sources.split(",") if x.strip())
        args.target_names = tuple(x.strip().lower() for x in args.targets.split(",") if x.strip())
        args.seed_values = tuple(int(x) for x in args.seeds.split(",") if x.strip())
        for name, values in (("sources", args.source_names), ("targets", args.target_names), ("seeds", args.seed_values)):
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be non-empty and unique")
        args.model_config = ModelConfig(**{f.name: getattr(args, f.name) for f in fields(ModelConfig)})
        args.model_config.validate()
    except ValueError as error:
        parser.error(str(error))
    return args


def _run(arguments: list[str]) -> None:
    command = [sys.executable, str(PROJECT_ROOT / "main.py"), *arguments]
    print("RUN " + json.dumps(command, ensure_ascii=False), flush=True)
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def run_experiment(args: argparse.Namespace) -> dict:
    """Keep training, target scoring and label evaluation in separate processes."""
    results = args.results_dir.resolve()
    results.mkdir(parents=True, exist_ok=False)
    raw_data = args.raw_data_dir.resolve()
    manifest = {
        "schema": "sa_snt_run_manifest_v2", "method": METHOD_NAME,
        "scoring_variant": SCORING_VARIANT,
        "effective_source_weight_by_state": {"hybrid": .5, "native": SOURCE_FLOOR},
        "morphology_routing_enabled": True, "code_version": VERSION,
        "source_floor": SOURCE_FLOOR,
        "source_floor_provenance": "historical five-seed leave-one-source-domain-out validation",
        "sources": list(args.source_names), "targets": list(args.target_names),
        "seeds": list(args.seed_values), "epochs": args.epochs,
        "model_config": args.model_config.to_dict(),
        "stage_isolation": ["source_fit", "label_free_target_adaptation", "evaluation"],
        "target_labels_used_for_training_or_adaptation": False,
        "target_graph_used_for_adaptation": True, "checkpoint_selection": "final_epoch_only",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "core_sha256": {name: sha256(PROJECT_ROOT / name) for name in CORE_FILES},
        "completed": [],
    }
    manifest_path = results / "manifest.json"
    write_json(manifest_path, manifest)
    model_args = [item for name, value in args.model_config.to_dict().items()
                  for item in ("--" + name.replace("_", "-"), str(value))]
    for seed in args.seed_values:
        checkpoint = results / "source_checkpoints" / f"seed{seed}.pt"
        _run(["--stage", "train", "--raw-data-dir", str(raw_data),
              "--output-checkpoint", str(checkpoint), "--seed", str(seed),
              "--sources", ",".join(args.source_names), "--device", args.device, *model_args])
        for target in args.target_names:
            artifact = results / "artifacts" / target / f"seed{seed}.npz"
            evaluation = results / "evaluations" / target / f"seed{seed}.json"
            _run(["--stage", "score", "--raw-data-dir", str(raw_data),
                  "--checkpoint", str(checkpoint), "--target", target,
                  "--output-artifact", str(artifact), "--device", args.device])
            _run(["--stage", "evaluate", "--raw-data-dir", str(raw_data),
                  "--artifact", str(artifact), "--output", str(evaluation)])
            manifest["completed"].append({"target": target, "seed": seed})
            write_json(manifest_path, manifest)
    if args.target_names == PAPER_TARGETS:
        manifest["summary"] = aggregate(results, args.seed_values)
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.stage == "run":
        report = run_experiment(args)
    elif args.stage == "train":
        report = fit_source_model(args.raw_data_dir.resolve(), args.output_checkpoint.resolve(),
                                  args.seed, args.source_names, args.model_config, args.device)
    elif args.stage == "score":
        report = adapt_and_score(args.raw_data_dir.resolve(), args.checkpoint.resolve(),
                                 args.target.lower(), args.output_artifact.resolve(), args.device)
    elif args.stage == "evaluate":
        report = evaluate_artifact(args.raw_data_dir.resolve(), args.artifact.resolve(), args.output.resolve())
    elif args.stage == "aggregate":
        report = aggregate(args.results_dir.resolve(), args.seed_values)
    elif args.stage == "audit":
        report = audit(args.results_dir.resolve(), args.seed)
    else:
        report = compare_artifacts(args.candidate.resolve(), args.reference.resolve(), args.atol)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.require_exact and not report["exactly_equal"]:
            raise SystemExit(1)
        if args.require_within_tolerance and not report["within_absolute_tolerance"]:
            raise SystemExit(1)
        return
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
