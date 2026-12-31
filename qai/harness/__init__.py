"""Q-INTELLIGENCE Unified Quantum AI Harness.

The orchestration layer that binds the *entire* repository stack into one
high-end quantum AI harness: environment diagnostics, quantum processor
initialization, data preparation, model training (classical + quantum
VoidFormer + Q-INTELLIGENCE models), A/B benchmarking, ablation sweeps,
scaling profiles, DeepSeek-style GRPO quantum reasoning evaluation, team
workflow DAGs, and structured run reporting.

Entry points
------------
- CLI:            ``python -m qai.harness run --pipeline smoke``
- Library:        ``from qai.harness import HarnessPipeline, build_pipeline``
- Config file:    ``configs/harness.yaml`` (declarative stage parameters)
"""

from __future__ import annotations

from qai.harness.pipeline import (
    HarnessContext,
    HarnessPipeline,
    StageResult,
    StageStatus,
    RunManifest,
)
from qai.harness.registry import ModelRegistry
from qai.harness.stages import build_default_stages, build_preset_pipeline, PIPELINE_PRESETS
from qai.harness.tracker import ExperimentTracker

__version__ = "1.0.0"

__all__ = [
    "HarnessContext",
    "HarnessPipeline",
    "StageResult",
    "StageStatus",
    "RunManifest",
    "ModelRegistry",
    "ExperimentTracker",
    "build_default_stages",
    "build_preset_pipeline",
    "build_pipeline",
    "PIPELINE_PRESETS",
]


def build_pipeline(name: str = "smoke", **overrides) -> HarnessPipeline:
    """Construct a named harness pipeline out of the default stage library.

    Supported presets: ``smoke``, ``bench``, ``research``, ``full``.
    Keyword overrides are forwarded to stage constructors.
    """
    return build_preset_pipeline(name, **overrides)
