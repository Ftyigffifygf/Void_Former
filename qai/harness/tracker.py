"""Experiment Tracking & Run Manifests for the Q-INTELLIGENCE Harness.

Every harness pipeline execution produces a *run directory*:

```
logs/harness_runs/<run_id>/
    manifest.json     # machine-readable complete run record
    report.md         # human-readable summary report
    <stage>.json      # per-stage metric payloads (optional)
```

The tracker captures environment metadata (library versions, seed, host),
per-stage metrics, artifacts, and stage execution status, and serializes the
whole run into a self-contained manifest for scientific reproducibility.
"""

from __future__ import annotations

import json
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _git_commit(repo_root: Path) -> Optional[str]:
    """Best-effort git commit hash (None when not a git checkout)."""
    git_dir = repo_root / ".git"
    if not git_dir.exists():
        return None
    try:
        head_file = git_dir / "HEAD"
        head = head_file.read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref_path = git_dir / head.split(":", 1)[1].strip()
            return ref_path.read_text(encoding="utf-8").strip()
        return head
    except OSError:
        return None


class ExperimentTracker:
    """Captures run metadata, stage metrics, and artifacts into a run directory."""

    def __init__(
        self,
        run_dir_root: str = "logs/harness_runs",
        run_id: Optional[str] = None,
        seed: Optional[int] = None,
        pipeline_name: str = "unnamed",
        repo_root: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.run_id = run_id or f"run_{_utc_timestamp()}_{uuid.uuid4().hex[:6]}"
        self.run_dir = Path(run_dir_root) / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline_name = pipeline_name
        self.seed = seed
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.stage_metrics: Dict[str, Dict[str, Any]] = {}
        self.stage_status: Dict[str, str] = {}
        self.stage_durations: Dict[str, float] = {}
        self.artifacts: Dict[str, str] = {}
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.repo_root = Path(repo_root) if repo_root else None

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def record_metadata(self, key: str, value: Any) -> None:
        self.metadata[key] = value

    def record_stage_metrics(
        self,
        stage: str,
        metrics: Dict[str, Any],
        status: str = "success",
        duration_sec: Optional[float] = None,
    ) -> None:
        payload = {"name": stage, "stage": stage, "status": status, "metrics": metrics}
        if duration_sec is not None:
            payload["duration_sec"] = round(float(duration_sec), 4)
            self.stage_durations[stage] = float(duration_sec)
        self.stage_metrics[stage] = payload
        self.stage_status[stage] = status
        # Persist a per-stage snapshot for incremental inspection.
        with open(self.run_dir / f"{stage}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def register_artifact(self, name: str, path: str) -> None:
        self.artifacts[name] = str(path)

    # ------------------------------------------------------------------
    # Environment fingerprint
    # ------------------------------------------------------------------
    def capture_environment(self) -> Dict[str, Any]:
        """Capture library/host versions for reproducibility."""
        versions: Dict[str, Any] = {
            "python": platform.python_version(),
            "platform": platform.platform(),
        }
        for mod_name in ("torch", "pennylane", "qiskit", "numpy"):
            try:
                module = __import__(mod_name)
                versions[mod_name] = getattr(module, "__version__", "unknown")
            except ImportError:
                versions[mod_name] = "not-installed"
        if self.repo_root is not None:
            commit = _git_commit(self.repo_root)
            if commit:
                versions["git_commit"] = commit
        self.metadata["environment"] = versions
        return versions

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_manifest(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "pipeline": self.pipeline_name,
            "seed": self.seed,
            "created_at": self.created_at,
            "run_dir": str(self.run_dir),
            "metadata": self.metadata,
            "stages": list(self.stage_metrics.values()),
            "artifacts": self.artifacts,
            "stage_status": self.stage_status,
        }

    def write_manifest(self, path: Optional[str] = None) -> str:
        path = path or str(self.run_dir / "manifest.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_manifest(), f, indent=2)
        self.register_artifact("manifest", path)
        return path

    def write_report(self, path: Optional[str] = None) -> str:
        path = path or str(self.run_dir / "report.md")
        lines: List[str] = [
            f"# Q-INTELLIGENCE Harness Run Report",
            "",
            f"- **Run ID**: `{self.run_id}`",
            f"- **Pipeline**: `{self.pipeline_name}`",
            f"- **Created**: {self.created_at}",
        ]
        if self.seed is not None:
            lines.append(f"- **Seed**: {self.seed}")
        env = self.metadata.get("environment", {})
        if env:
            lines.append(f"- **Environment**: " + ", ".join(
                f"{k}={v}" for k, v in env.items() if k != "platform"
            ))
        lines += ["", "## Stage Results", "", "| Stage | Status | Duration (s) |", "|---|---|---|"]
        for stage, payload in self.stage_metrics.items():
            dur = payload.get("duration_sec", "")
            lines.append(f"| {stage} | {payload['status']} | {dur} |")

        lines += ["", "## Metrics", ""]
        for stage, payload in self.stage_metrics.items():
            metrics = payload.get("metrics", {})
            if not metrics:
                continue
            lines += [f"### {stage}", ""]
            if isinstance(metrics, dict):
                lines += ["| Metric | Value |", "|---|---|"]
                for k, v in metrics.items():
                    lines.append(f"| {k} | {v} |")
            else:
                lines += [f"```{json.dumps(metrics, indent=2, default=str)}```"]
            lines.append("")

        if self.artifacts:
            lines += ["## Artifacts", ""]
            for name, p in self.artifacts.items():
                lines += [f"- `{name}`: `{p}`"]

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        self.register_artifact("report", path)
        return path
