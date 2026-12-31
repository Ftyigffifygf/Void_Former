"""Unified Command Line Interface for the Q-INTELLIGENCE Harness.

Single front door to the *entire* quantum AI harness::

    # Fast end-to-end verification pipeline
    python -m qai.harness run --pipeline smoke

    # Research pipeline (training + ablation + GRPO reasoning eval)
    python -m qai.harness run --pipeline research --steps 20

    # Everything, including the 6-model Q-INTELLIGENCE benchmark suite
    python -m qai.harness run --pipeline full --epochs 1

    # Introspection
    python -m qai.harness stages      # list stages & pipeline presets
    python -m qai.harness models     # list registered model families
    python -m qai.harness doctor     # environment diagnostics only

Legacy modes from the previous ``voidformer.harness`` CLI (``workflow``,
``benchmark``, ``sweep``, ``profile``, ``deepseek-eval``, ``all``) remain
dispatched for backward compatibility.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).parent.parent.parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

LEGACY_MODES = ["workflow", "benchmark", "sweep", "profile", "deepseek-eval", "all"]


def cmd_run(args: argparse.Namespace) -> int:
    from qai.core.reproducibility import set_seed
    from qai.harness import build_pipeline
    from qai.harness.tracker import ExperimentTracker

    set_seed(args.seed)

    params = {
        "pipeline": args.pipeline,
        "steps": args.steps,
        "epochs": args.epochs,
        "seed": args.seed,
        "model": args.model,
        "d_model": args.d_model,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "vocab_size": args.vocab_size,
        "num_samples": args.num_samples,
        "n_qubits_per_token": args.n_qubits,
    }
    if args.config:
        params.update(_load_config_overrides(args.config))

    pipeline = build_pipeline(args.pipeline, **params)
    tracker = ExperimentTracker(
        run_dir_root=args.run_dir,
        seed=args.seed,
        pipeline_name=args.pipeline,
        repo_root=str(repo_root),
    )
    tracker.capture_environment()

    print("=" * 65)
    print(f"  Q-INTELLIGENCE UNIFIED QUANTUM AI HARNESS — PIPELINE: {args.pipeline.upper()}")
    print(f"  Run ID: {tracker.run_id}")
    print("=" * 65)

    manifest = pipeline.run(tracker, seed=args.seed, params=params)

    print()
    print("=" * 65)
    print("  PIPELINE COMPLETE")
    print("=" * 65)
    for stage in manifest.stages:
        mark = {"success": "[PASS]", "failed": "[FAIL]", "skipped": "[SKIP]"}[stage.status.value]
        line = f"  {mark} {stage.name:<16} {stage.duration_sec:8.2f}s"
        if stage.error:
            line += f"  ({stage.error[:60]})"
        print(line)
    print(f"\n  Overall: {'SUCCESS' if manifest.succeeded else 'INCOMPLETE'}")
    print(f"  Manifest: {tracker.run_dir / 'manifest.json'}")
    print(f"  Report:   {tracker.run_dir / 'report.md'}")
    return 0 if manifest.succeeded else 1


def _load_config_overrides(config_path: str) -> dict:
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return {k: v for k, v in cfg.get("run", {}).items() if v is not None}


def cmd_stages(_: argparse.Namespace) -> int:
    from qai.harness.stages import PIPELINE_PRESETS, build_default_stages

    stages = build_default_stages()
    print("Available harness stages:")
    for info in sorted(stages.values(), key=lambda s: s.name):
        deps = ", ".join(info.requires) if info.requires else "—"
        print(f"  {info.name:<16} requires: {deps}")
    print("\nPipeline presets:")
    for name, preset in PIPELINE_PRESETS.items():
        print(f"  {name:<10} {preset['description']}")
    return 0


def cmd_models(_: argparse.Namespace) -> int:
    from qai.harness.registry import ModelRegistry

    print("Registered model families:")
    for info in ModelRegistry.list_models():
        tag = "QUANTUM" if info["quantum"] else "CLASSIC"
        print(f"  [{tag:<7}] {info['name']:<26} ({info['family']}) — {info['description']}")
    return 0


def cmd_doctor(_: argparse.Namespace) -> int:
    from qai.harness.stages import DoctorStage
    from qai.harness.pipeline import HarnessContext

    result = DoctorStage().execute(HarnessContext())
    print("Q-INTELLIGENCE harness environment:")
    for key, value in result.metrics.items():
        print(f"  {key}: {value}")
    return 0


def cmd_legacy(args: argparse.Namespace) -> int:
    """Dispatch legacy voidformer.harness CLI modes (backward compatible)."""
    from voidformer.harness.cli import main as legacy_main

    sys.argv = [sys.argv[0]] + [args.mode] + args.extra
    legacy_main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qai-harness",
        description="Q-INTELLIGENCE Unified Quantum AI Harness CLI",
    )
    subparsers = parser.add_subparsers(dest="command")

    run_p = subparsers.add_parser("run", help="Run a harness pipeline end-to-end")
    run_p.add_argument("--pipeline", type=str, default="smoke",
                       choices=["smoke", "bench", "research", "full"],
                       help="Pipeline preset to execute")
    run_p.add_argument("--steps", type=int, default=10, help="Training steps per stage")
    run_p.add_argument("--epochs", type=int, default=1, help="Epochs for benchmark stages")
    run_p.add_argument("--seed", type=int, default=42, help="Global random seed")
    run_p.add_argument("--model", type=str, default="voidformer_quantum",
                       help="Registry model for the train stage")
    run_p.add_argument("--d-model", type=int, default=64, help="Model hidden dimension")
    run_p.add_argument("--seq-len", type=int, default=32, help="Sequence length")
    run_p.add_argument("--batch-size", type=int, default=4, help="Batch size")
    run_p.add_argument("--vocab-size", type=int, default=128, help="Vocabulary size")
    run_p.add_argument("--num-samples", type=int, default=100, help="Synthetic dataset size")
    run_p.add_argument("--n-qubits", type=int, default=4, help="Qubits per token")
    run_p.add_argument("--run-dir", type=str, default="logs/harness_runs",
                       help="Root directory for run artifacts")
    run_p.add_argument("--config", type=str, default=None,
                       help="YAML config with run parameter overrides")

    subparsers.add_parser("stages", help="List available stages and pipeline presets")
    subparsers.add_parser("models", help="List registered model families")
    subparsers.add_parser("doctor", help="Run environment diagnostics only")

    legacy_p = subparsers.add_parser(
        "legacy", help="Legacy voidformer.harness CLI modes (backward compatible)"
    )
    legacy_p.add_argument("mode", choices=LEGACY_MODES, help="Legacy mode")
    legacy_p.add_argument("extra", nargs=argparse.REMAINDER, help="Legacy CLI arguments")

    return parser


def main() -> None:
    # Backward compatibility: `python -m qai.harness workflow` etc. still works.
    if len(sys.argv) > 1 and sys.argv[1] in LEGACY_MODES:
        args = argparse.Namespace(mode=sys.argv[1], extra=sys.argv[2:])
        sys.exit(cmd_legacy(args))

    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        sys.exit(cmd_run(args))
    elif args.command == "stages":
        sys.exit(cmd_stages(args))
    elif args.command == "models":
        sys.exit(cmd_models(args))
    elif args.command == "doctor":
        sys.exit(cmd_doctor(args))
    elif args.command == "legacy":
        sys.exit(cmd_legacy(args))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
