"""Stage Library for the Q-INTELLIGENCE Harness.

Each stage binds one repository capability behind a uniform ``execute``
interface with declared dependencies:

=========================  =============================================
Stage                      Capability
=========================  =============================================
``doctor``                 environment & quantum backend diagnostics
``quantum_init``           VoidFormer quantum processor initialization
``data``                   synthetic sequence data pipeline
``train``                  model training (any registry model)
``ab_benchmark``           parameter-matched classical vs quantum A/B
``ablation``               collapse protocol / entanglement grid sweep
``scaling``                latency & memory scaling profiler
``deepseek_eval``          GRPO quantum reasoning evaluation harness
``workflow``               n8n-style team workflow DAG execution
``qai_benchmark``          full Q-INTELLIGENCE 6-model benchmark suite
``report``                 manifest + markdown report generation
=========================  =============================================

VoidFormer-dependent stages import lazily and self-skip with a clear reason
when the ``voidformer`` package is unavailable, so the harness stays usable
in Q-INTELLIGENCE-only environments.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from qai.harness.pipeline import HarnessStage, StageResult, StageStatus


# ---------------------------------------------------------------------------
# Lightweight shared helpers
# ---------------------------------------------------------------------------


def _voidformer_available() -> bool:
    try:
        import voidformer  # noqa: F401
        return True
    except ImportError:
        return False


def _skip(stage: HarnessStage, reason: str) -> StageResult:
    return StageResult(name=stage.name, status=StageStatus.SKIPPED, metrics={"reason": reason})


# ---------------------------------------------------------------------------
# Environment diagnostics
# ---------------------------------------------------------------------------


class DoctorStage(HarnessStage):
    """System diagnostics: versions, backend instantiation, hardware status."""

    name = "doctor"

    def execute(self, ctx) -> StageResult:
        import sys

        import torch

        metrics: Dict[str, Any] = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }
        for mod_name in ("pennylane", "qiskit"):
            try:
                module = __import__(mod_name)
                metrics[mod_name] = module.__version__
            except ImportError:
                metrics[mod_name] = "not-installed"

        backends_ok = 0
        backend_detail: Dict[str, str] = {}
        if "pennylane" not in metrics or metrics["pennylane"] != "not-installed":
            from qai.core.device_manager import DeviceManager

            for backend in ("default.qubit", "lightning.qubit", "default.mixed"):
                try:
                    dev = DeviceManager.create_device(backend, n_qubits=2)
                    backend_detail[backend] = f"PASS ({dev.name})"
                    backends_ok += 1
                except Exception as exc:  # noqa: BLE001
                    backend_detail[backend] = f"FAIL ({exc})"

        metrics["simulator_backends_ok"] = backends_ok
        metrics["backend_detail"] = backend_detail

        try:
            from qai.hardware.hardware_validation import HardwareValidator

            hw = HardwareValidator.check_hardware_status()
            metrics["hardware_access"] = str(hw.get("hardware_access", "UNKNOWN"))
        except Exception as exc:  # noqa: BLE001
            metrics["hardware_access"] = f"CHECK_FAILED: {exc}"

        return self._make_result(StageStatus.SUCCESS, metrics=metrics)


# ---------------------------------------------------------------------------
# Quantum processor initialization
# ---------------------------------------------------------------------------


class QuantumInitStage(HarnessStage):
    """Initializes the VoidFormer VirtualQuantumProcessor and runs a probe batch."""

    name = "quantum_init"
    requires = ["doctor"]

    def execute(self, ctx) -> StageResult:
        if not _voidformer_available():
            return _skip(self, "voidformer package not installed")

        import torch

        from voidformer.quantum.quantum_processor import initialize_quantum_processor

        d_model = ctx.params.get("d_model", 64)
        n_qubits = ctx.params.get("n_qubits_per_token", 4)
        processor = initialize_quantum_processor(
            d_model=d_model,
            n_qubits_per_token=n_qubits,
            max_seq_len=ctx.params.get("seq_len", 32),
        )
        x = torch.randn(2, 8, d_model)
        out, diag = processor(x)
        metrics = {
            "output_shape": str(tuple(out.shape)),
            "n_qubits_per_token": processor.n_qubits,
        }
        for key in ("purity", "von_neumann_entropy"):
            if key in diag:
                metrics[key] = round(float(diag[key]), 6)
        return self._make_result(StageStatus.SUCCESS, metrics=metrics)


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------


class DataStage(HarnessStage):
    """Creates the synthetic sequence dataloader used by training stages."""

    name = "data"
    requires = ["doctor"]

    def execute(self, ctx) -> StageResult:
        params = ctx.params
        vocab_size = params.get("vocab_size", 128)
        seq_len = params.get("seq_len", 32)
        batch_size = params.get("batch_size", 4)
        num_samples = params.get("num_samples", 100)

        try:
            from voidformer.harness.data import create_dataloader

            dataloader = create_dataloader(
                vocab_size=vocab_size,
                seq_len=seq_len,
                batch_size=batch_size,
                num_samples=num_samples,
            )
        except ImportError:
            from qai.datasets import get_deterministic_sequence_dataset, create_train_val_loaders

            ds = get_deterministic_sequence_dataset(
                n_samples=num_samples, seq_len=seq_len, vocab_size=vocab_size,
                seed=ctx.seed,
            )
            dataloader, _ = create_train_val_loaders(ds, batch_size=batch_size)

        ctx.state["dataloader"] = dataloader
        ctx.state["vocab_size"] = vocab_size
        ctx.state["seq_len"] = seq_len
        return self._make_result(
            StageStatus.SUCCESS,
            metrics={
                "num_samples": num_samples,
                "seq_len": seq_len,
                "vocab_size": vocab_size,
                "batch_size": batch_size,
            },
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class TrainStage(HarnessStage):
    """Trains a registry model on the pipeline dataloader."""

    name = "train"
    requires = ["data"]

    def execute(self, ctx) -> StageResult:
        if not _voidformer_available():
            return _skip(self, "voidformer package not installed")

        from voidformer.harness.train_loop import train_model

        model_name = ctx.params.get("model", "voidformer_quantum")
        steps = ctx.params.get("steps", 10)
        lr = ctx.params.get("lr", 1e-3)
        dataloader = ctx.state.get("dataloader")
        if dataloader is None:  # defensive: DataStage should have run
            return StageResult(
                name=self.name,
                status=StageStatus.FAILED,
                error="no dataloader in context (DataStage missing?)",
            )

        from qai.harness.registry import ModelRegistry

        vocab_size = ctx.state.get("vocab_size", 128)
        seq_len = ctx.state.get("seq_len", 32)
        d_model = ctx.params.get("d_model", 64)

        model_kwargs: Dict[str, Any] = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "max_seq_len": seq_len,
            "seq_len": seq_len,
            "n_qubits": ctx.params.get("n_qubits_per_token", 4),
            "use_vqc_layer": ctx.params.get("use_vqc_layer", False),
        }
        try:
            model = ModelRegistry.create(model_name, **model_kwargs)
        except KeyError as exc:
            return StageResult(name=self.name, status=StageStatus.FAILED, error=str(exc))

        log_file = None
        if ctx.tracker is not None:
            log_file = str(ctx.tracker.run_dir / "train_log.jsonl")

        res = train_model(
            model, dataloader, steps=steps, lr=lr, log_file=log_file
        )
        metrics = {
            "model": model_name,
            "steps": steps,
            "initial_loss": round(res["initial_loss"], 6),
            "final_loss": round(res["final_loss"], 6),
            "elapsed_sec": round(res["elapsed_sec"], 4),
            "num_params": res["num_params"],
        }
        artifacts = {"train_log": log_file} if log_file else {}
        return self._make_result(
            StageStatus.SUCCESS, metrics=metrics, artifacts=artifacts
        )


# ---------------------------------------------------------------------------
# Benchmarks & sweeps
# ---------------------------------------------------------------------------


class ABBenchmarkStage(HarnessStage):
    """Parameter-matched A/B benchmark: classical vs quantum VoidFormer."""

    name = "ab_benchmark"
    requires = ["data"]

    def execute(self, ctx) -> StageResult:
        if not _voidformer_available():
            return _skip(self, "voidformer package not installed")

        from voidformer.harness.ab_benchmark import run_ab_benchmark

        steps = ctx.params.get("steps", 10)
        res = run_ab_benchmark(steps=steps)
        metrics = {
            "steps": steps,
            "classical_final_loss": round(res["classical"]["final_loss"], 6),
            "quantum_final_loss": round(res["quantum"]["final_loss"], 6),
            "classical_elapsed_sec": round(res["classical"]["elapsed_sec"], 4),
            "quantum_elapsed_sec": round(res["quantum"]["elapsed_sec"], 4),
        }
        return self._make_result(StageStatus.SUCCESS, metrics=metrics)


class AblationSweepStage(HarnessStage):
    """Grid sweep over collapse protocol and entanglement toggles."""

    name = "ablation"
    requires = ["data"]

    def execute(self, ctx) -> StageResult:
        if not _voidformer_available():
            return _skip(self, "voidformer package not installed")

        from voidformer.harness.ablation_sweep import run_ablation_sweep

        rows = run_ablation_sweep(steps=ctx.params.get("steps", 5))
        metrics = {
            "configs_evaluated": len(rows),
            "results": [
                {"name": r["name"], "final_loss": round(r["final_loss"], 6)} for r in rows
            ],
        }
        return self._make_result(StageStatus.SUCCESS, metrics=metrics)


class ScalingProfileStage(HarnessStage):
    """Latency profiling across qubit counts and sequence lengths."""

    name = "scaling"
    requires = ["doctor"]

    def execute(self, ctx) -> StageResult:
        if not _voidformer_available():
            return _skip(self, "voidformer package not installed")

        from voidformer.harness.scaling_profile import profile_scaling

        rows = profile_scaling()
        metrics = {
            "profiles": [
                {
                    "n_qubits": r["n_qubits"],
                    "seq_len": r["seq_len"],
                    "latency_sec": round(r["latency_sec"], 4),
                }
                for r in rows
            ]
        }
        return self._make_result(StageStatus.SUCCESS, metrics=metrics)


class DeepSeekEvalStage(HarnessStage):
    """DeepSeek-style GRPO quantum reasoning evaluation harness."""

    name = "deepseek_eval"
    requires = ["doctor"]

    def execute(self, ctx) -> StageResult:
        if not _voidformer_available():
            return _skip(self, "voidformer package not installed")

        import torch

        from voidformer.harness.deepseek_quantum_harness import DeepSeekQuantumHarness
        from voidformer.harness.model_factory import create_model

        d_model = ctx.params.get("d_model", 64)
        vocab_size = ctx.params.get("vocab_size", 100)
        model = create_model(model_type="quantum", vocab_size=vocab_size, d_model=d_model)
        harness = DeepSeekQuantumHarness(
            d_model=d_model, n_vqc_qubits=ctx.params.get("n_vqc_qubits", 4),
            group_size=ctx.params.get("group_size", 4),
        )
        ids = torch.randint(0, vocab_size, (2, 8))
        _, diag = harness.evaluate_reasoning_task(model, ids)
        metrics = {
            "group_size": diag["group_size"],
            "mean_group_reward": round(diag["mean_group_reward"], 6),
            "quantum_fidelity_score": round(diag["quantum_fidelity_score"], 6),
            "selected_best_trajectory_idx": diag["selected_best_trajectory_idx"],
            "available_backends": len(diag.get("available_backends", [])),
        }
        return self._make_result(StageStatus.SUCCESS, metrics=metrics)


class WorkflowStage(HarnessStage):
    """n8n-style agent team workflow DAG execution."""

    name = "workflow"
    requires = ["doctor"]

    def execute(self, ctx) -> StageResult:
        if not _voidformer_available():
            return _skip(self, "voidformer package not installed")

        from voidformer.harness.cli import run_custom_workflow

        results = run_custom_workflow()
        executed = sum(1 for data in results.values() if isinstance(data, dict))
        metrics = {
            "nodes_executed": executed,
            "total_nodes": len(results),
            "all_nodes_executed": executed == len(results),
        }
        return self._make_result(StageStatus.SUCCESS, metrics=metrics)


class QAIBenchmarkStage(HarnessStage):
    """Full Q-INTELLIGENCE six-model scientific benchmark suite."""

    name = "qai_benchmark"
    requires = ["doctor"]

    def execute(self, ctx) -> StageResult:
        from qai.evaluation.benchmark import BenchmarkSuite

        output_dir = (
            str(ctx.tracker.run_dir / "qai_benchmarks") if ctx.tracker else "logs/benchmarks"
        )
        res = BenchmarkSuite.run_all_benchmarks(
            epochs=ctx.params.get("epochs", 1), output_dir=output_dir
        )
        summary = res.get("summary", res) if isinstance(res, dict) else res
        metrics = {"benchmark_output_dir": output_dir}
        if isinstance(summary, dict):
            for key in ("results", "rows", "models"):
                if key in summary:
                    metrics["rows"] = summary[key]
                    break
        return self._make_result(
            StageStatus.SUCCESS, metrics=metrics, artifacts={"benchmark_dir": output_dir}
        )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


class ReportStage(HarnessStage):
    """Serializes the run manifest and the markdown run report."""

    name = "report"
    requires = []

    def __init__(self, depends_on: Optional[List[str]] = None, **kwargs):
        super().__init__(**kwargs)
        if depends_on is not None:
            self.requires = list(depends_on)

    def execute(self, ctx) -> StageResult:
        if ctx.tracker is None:
            return StageResult(
                name=self.name, status=StageStatus.FAILED, error="no tracker in context"
            )
        # Self-record first so the report stage appears in its own manifest.
        ctx.tracker.record_stage_metrics(
            self.name, {"report_generated": True}, status="success"
        )
        manifest_path = ctx.tracker.write_manifest()
        report_path = ctx.tracker.write_report()
        return self._make_result(
            StageStatus.SUCCESS,
            metrics={"stages_recorded": len(ctx.tracker.stage_metrics)},
            artifacts={"manifest": manifest_path, "report": report_path},
        )


# ---------------------------------------------------------------------------
# Stage library & pipeline presets
# ---------------------------------------------------------------------------


def build_default_stages(**overrides) -> Dict[str, HarnessStage]:
    """Construct the full stage library with parameter overrides."""
    return {
        stage.name: stage
        for stage in (
            DoctorStage(),
            QuantumInitStage(),
            DataStage(),
            TrainStage(),
            ABBenchmarkStage(),
            AblationSweepStage(),
            ScalingProfileStage(),
            DeepSeekEvalStage(),
            WorkflowStage(),
            QAIBenchmarkStage(),
            ReportStage(),
        )
    }


PIPELINE_PRESETS: Dict[str, Dict[str, Any]] = {
    "smoke": {
        "description": "Fast verification pipeline: doctor -> quantum_init -> data -> train -> report",
        "stages": ["doctor", "quantum_init", "data", "train", "report"],
    },
    "bench": {
        "description": "Benchmarking pipeline: A/B benchmark + scaling profile + report",
        "stages": ["doctor", "data", "ab_benchmark", "scaling", "report"],
    },
    "research": {
        "description": "Research pipeline: training + ablation sweep + GRPO reasoning eval + report",
        "stages": ["doctor", "quantum_init", "data", "train", "ablation", "deepseek_eval", "report"],
    },
    "full": {
        "description": "The entire harness: every stage including the 6-model Q-INTELLIGENCE suite",
        "stages": [
            "doctor",
            "quantum_init",
            "data",
            "train",
            "ab_benchmark",
            "ablation",
            "scaling",
            "deepseek_eval",
            "workflow",
            "qai_benchmark",
            "report",
        ],
    },
}


def build_preset_pipeline(name: str, **overrides):
    """Build a named preset pipeline with the report stage wired to run last."""
    if name not in PIPELINE_PRESETS:
        raise ValueError(f"Unknown pipeline preset: {name!r}")
    stages = build_default_stages(**overrides)
    preset_stages = [stages[stage_name] for stage_name in PIPELINE_PRESETS[name]["stages"]]
    report = stages["report"]
    report.requires = [s.name for s in preset_stages if s.name != "report"]
    return _attach_name(preset_stages, name)


def _attach_name(preset_stages, name):
    from qai.harness.pipeline import HarnessPipeline

    return HarnessPipeline(name=name, stages=preset_stages)
