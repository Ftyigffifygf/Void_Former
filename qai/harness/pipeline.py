"""DAG-Ordered Pipeline Engine for the Q-INTELLIGENCE Harness.

A pipeline is a directed acyclic graph of *stages*. Each stage declares the
stages it ``requires``; the engine validates the graph (unknown
dependencies, cycles), topologically sorts it, and executes stages in
dependency order with configurable retries, failure policy, and artifact
passing through a shared :class:`HarnessContext`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from qai.harness.tracker import ExperimentTracker


class StageStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StageResult:
    """Outcome of one stage execution."""

    name: str
    status: StageStatus
    metrics: Dict[str, Any] = field(default_factory=dict)
    artifacts: Dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None
    duration_sec: float = 0.0


@dataclass
class HarnessContext:
    """Shared execution context passed to every stage."""

    run_id: str = ""
    seed: int = 42
    output_dir: str = "logs/harness_runs"
    params: Dict[str, Any] = field(default_factory=dict)
    state: Dict[str, Any] = field(default_factory=dict)
    tracker: Optional[ExperimentTracker] = None


class HarnessStage:
    """Base class for all harness stages.

    Subclasses implement :meth:`execute` and (optionally) declare a
    ``requires`` class attribute listing stage names they depend on.
    """

    name: str = "base"
    requires: List[str] = []
    retries: int = 0
    optional: bool = False  # optional stages do not fail the pipeline

    def __init__(self, name: Optional[str] = None, retries: int = 0, optional: bool = False):
        if name is not None:
            self.name = name
        if retries:
            self.retries = retries
        if optional:
            self.optional = optional
        self.requires = list(getattr(type(self), "requires", []))

    def execute(self, ctx: HarnessContext) -> StageResult:  # pragma: no cover - abstract
        raise NotImplementedError

    def _make_result(
        self,
        status: StageStatus,
        metrics: Optional[Dict[str, Any]] = None,
        artifacts: Optional[Dict[str, str]] = None,
        error: Optional[str] = None,
        duration_sec: float = 0.0,
    ) -> StageResult:
        return StageResult(
            name=self.name,
            status=status,
            metrics=metrics or {},
            artifacts=artifacts or {},
            error=error,
            duration_sec=duration_sec,
        )


@dataclass
class RunManifest:
    """Top-level record of one pipeline execution."""

    pipeline: str
    run_id: str
    stages: List[StageResult]
    succeeded: bool
    tracker: Optional[ExperimentTracker] = None

    @property
    def failed_stages(self) -> List[str]:
        return [s.name for s in self.stages if s.status == StageStatus.FAILED]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pipeline": self.pipeline,
            "run_id": self.run_id,
            "succeeded": self.succeeded,
            "failed_stages": self.failed_stages,
            "stages": [
                {
                    "name": s.name,
                    "status": s.status.value,
                    "duration_sec": round(s.duration_sec, 4),
                    "metrics": s.metrics,
                    "artifacts": s.artifacts,
                    "error": s.error,
                }
                for s in self.stages
            ],
        }


class HarnessPipeline:
    """Validated, topologically-ordered harness stage graph."""

    def __init__(self, name: str = "pipeline", stages: Optional[List[HarnessStage]] = None):
        self.name = name
        self.stages: Dict[str, HarnessStage] = {}
        for stage in stages or []:
            self.add(stage)

    # ------------------------------------------------------------------
    # Graph construction & validation
    # ------------------------------------------------------------------
    def add(self, stage: HarnessStage) -> "HarnessPipeline":
        if stage.name in self.stages:
            raise ValueError(f"Duplicate stage name: {stage.name!r}")
        self.stages[stage.name] = stage
        return self

    def topological_order(self) -> List[str]:
        """Kahn's algorithm; raises on cycles or unknown dependencies."""
        for stage in self.stages.values():
            for dep in stage.requires:
                if dep not in self.stages:
                    raise ValueError(
                        f"Stage {stage.name!r} requires unknown stage {dep!r}"
                    )

        indegree = {name: 0 for name in self.stages}
        dependents: Dict[str, List[str]] = {name: [] for name in self.stages}
        for stage in self.stages.values():
            for dep in stage.requires:
                indegree[stage.name] += 1
                dependents[dep].append(stage.name)

        ready = sorted(n for n, d in indegree.items() if d == 0)
        order: List[str] = []
        while ready:
            node = ready.pop(0)
            order.append(node)
            for dependent in dependents[node]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)

        if len(order) != len(self.stages):
            cyclic = sorted(n for n, d in indegree.items() if d > 0)
            raise ValueError(f"Cycle detected in harness pipeline involving: {cyclic}")
        return order

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def run(
        self,
        tracker: ExperimentTracker,
        seed: int = 42,
        params: Optional[Dict[str, Any]] = None,
    ) -> RunManifest:
        """Execute the pipeline in dependency order with retries."""
        order = self.topological_order()
        ctx = HarnessContext(
            run_id=tracker.run_id,
            seed=seed,
            params=params or {},
            tracker=tracker,
        )

        results: List[StageResult] = []
        status_by_stage: Dict[str, StageStatus] = {}
        pipeline_ok = True

        for stage_name in order:
            stage = self.stages[stage_name]

            # Skip stages whose dependencies did not succeed.
            failed_deps = [
                dep for dep in stage.requires
                if status_by_stage.get(dep) != StageStatus.SUCCESS
            ]
            if failed_deps:
                reason = f"dependencies not satisfied: {failed_deps}"
                result = StageResult(
                    name=stage_name, status=StageStatus.SKIPPED, error=reason
                )
                results.append(result)
                status_by_stage[stage_name] = StageStatus.SKIPPED
                if tracker:
                    tracker.record_stage_metrics(stage_name, {"reason": reason}, status="skipped")
                if not stage.optional:
                    pipeline_ok = False
                continue

            result = self._execute_with_retries(stage, ctx)
            results.append(result)
            status_by_stage[stage_name] = result.status
            if tracker:
                tracker.record_stage_metrics(
                    stage_name,
                    result.metrics,
                    status=result.status.value,
                    duration_sec=result.duration_sec,
                )
            if result.status == StageStatus.FAILED and not stage.optional:
                pipeline_ok = False
            # Self-reported SKIPPED (e.g. feature disabled in config) is neutral.

        # Finalize the run artifacts so they include every stage's record.
        if tracker is not None:
            tracker.write_manifest()
            tracker.write_report()

        return RunManifest(
            pipeline=self.name,
            run_id=tracker.run_id,
            stages=results,
            succeeded=pipeline_ok,
            tracker=tracker,
        )

    def _execute_with_retries(self, stage: HarnessStage, ctx: HarnessContext) -> StageResult:
        attempts = stage.retries + 1
        last_error: Optional[str] = None
        start = time.time()
        for attempt in range(attempts):
            try:
                result = stage.execute(ctx)
                result.duration_sec = time.time() - start
                if result.status == StageStatus.SUCCESS:
                    return result
                last_error = result.error
            except Exception as exc:  # noqa: BLE001 - stage isolation boundary
                last_error = f"{type(exc).__name__}: {exc}"
        duration = time.time() - start
        return StageResult(
            name=stage.name,
            status=StageStatus.FAILED,
            error=last_error,
            duration_sec=duration,
        )
