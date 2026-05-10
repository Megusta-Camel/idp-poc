"""DO-1.4: Experiment tracking — lightweight JSON-based logger (MLflow-compatible)."""

import csv
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("idp_poc.experiments")


@dataclass
class ExperimentRun:
    run_id: str
    timestamp: str
    model_type: str
    task: str  # classification | extraction
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    dataset_info: Dict[str, Any] = field(default_factory=dict)
    train_time_sec: float = 0.0
    status: str = "completed"  # running | completed | failed
    notes: str = ""


class ExperimentTracker:
    """Lightweight experiment tracking that logs to JSON + CSV.
    No external service dependency — works fully offline."""

    def __init__(self, tracking_dir: str | Path = "experiments"):
        self.tracking_dir = Path(tracking_dir)
        self.tracking_dir.mkdir(parents=True, exist_ok=True)
        self.runs_file = self.tracking_dir / "runs.json"
        self.csv_file = self.tracking_dir / "experiments.csv"
        self._runs: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.runs_file.exists():
            try:
                self._runs = json.loads(self.runs_file.read_text())
            except (json.JSONDecodeError, OSError):
                self._runs = []

    def _save(self) -> None:
        self.runs_file.write_text(json.dumps(self._runs, indent=2, default=str))

    def start_run(self, model_type: str, task: str,
                  hyperparameters: Dict[str, Any] | None = None,
                  dataset_info: Dict[str, Any] | None = None,
                  notes: str = "") -> str:
        """Start a new experiment run. Returns run_id."""
        run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self._runs):04d}"

        run = ExperimentRun(
            run_id=run_id,
            timestamp=datetime.now().isoformat(),
            model_type=model_type,
            task=task,
            hyperparameters=hyperparameters or {},
            dataset_info=dataset_info or {},
            notes=notes,
            status="running",
        )

        self._runs.append(asdict(run))
        self._save()
        logger.info("Started run %s (%s / %s)", run_id, task, model_type)
        return run_id

    def log_metrics(self, run_id: str, metrics: Dict[str, Any],
                    train_time_sec: float = 0.0) -> None:
        """Log metrics for a run."""
        for run in self._runs:
            if run["run_id"] == run_id:
                run["metrics"] = {k: round(v, 6) if isinstance(v, float) else v
                                  for k, v in metrics.items()}
                run["train_time_sec"] = round(train_time_sec, 2)
                run["status"] = "completed"
                break
        self._save()
        self._update_csv()
        logger.info("Logged metrics for %s: %s", run_id, metrics)

    def log_failure(self, run_id: str, error: str) -> None:
        """Mark a run as failed."""
        for run in self._runs:
            if run["run_id"] == run_id:
                run["status"] = "failed"
                run["notes"] = (run.get("notes", "") + f" ERROR: {error}").strip()
                break
        self._save()

    def get_runs(self, task: str | None = None,
                 model_type: str | None = None) -> List[Dict[str, Any]]:
        """Query runs with optional filters."""
        results = self._runs
        if task:
            results = [r for r in results if r["task"] == task]
        if model_type:
            results = [r for r in results if r["model_type"] == model_type]
        return sorted(results, key=lambda r: r["timestamp"], reverse=True)

    def get_best_run(self, task: str, metric: str = "accuracy",
                     model_type: str | None = None) -> Dict[str, Any] | None:
        """Return the run with the best value for a given metric."""
        runs = self.get_runs(task=task, model_type=model_type)
        completed = [r for r in runs if r["status"] == "completed"
                     and metric in r.get("metrics", {})]
        if not completed:
            return None
        return max(completed, key=lambda r: r["metrics"][metric])

    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """Side-by-side comparison of multiple runs."""
        runs = [r for r in self._runs if r["run_id"] in run_ids]
        comparison = {
            "run_ids": run_ids,
            "comparison": [],
        }
        metric_keys = set()
        for r in runs:
            metric_keys.update(r.get("metrics", {}).keys())

        for r in runs:
            comparison["comparison"].append({
                "run_id": r["run_id"],
                "model_type": r["model_type"],
                "hyperparameters": r["hyperparameters"],
                "metrics": r.get("metrics", {}),
                "train_time_sec": r.get("train_time_sec", 0),
                "status": r["status"],
            })
        return comparison

    def summary(self) -> Dict[str, Any]:
        """Summary of all tracked experiments."""
        tasks = set(r["task"] for r in self._runs)
        summary = {"total_runs": len(self._runs)}
        for task in tasks:
            task_runs = [r for r in self._runs if r["task"] == task]
            completed = [r for r in task_runs if r["status"] == "completed"]
            summary[task] = {
                "runs": len(task_runs),
                "completed": len(completed),
                "failed": len(task_runs) - len(completed),
            }
            if completed:
                accs = [r["metrics"].get("accuracy", 0) for r in completed
                        if "accuracy" in r.get("metrics", {})]
                if accs:
                    summary[task]["best_accuracy"] = max(accs)
                    summary[task]["mean_accuracy"] = round(sum(accs) / len(accs), 4)
        return summary

    def _update_csv(self) -> None:
        """Export runs to CSV for spreadsheet analysis."""
        if not self._runs:
            return

        # Flatten hypers and metrics into columns
        all_keys = set()
        for r in self._runs:
            all_keys.update(r.get("hyperparameters", {}).keys())
            all_keys.update(r.get("metrics", {}).keys())

        fieldnames = ["run_id", "timestamp", "model_type", "task", "status",
                      "train_time_sec"] + sorted(all_keys)

        with open(self.csv_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for r in self._runs:
                row = {
                    "run_id": r["run_id"],
                    "timestamp": r["timestamp"],
                    "model_type": r["model_type"],
                    "task": r["task"],
                    "status": r["status"],
                    "train_time_sec": r.get("train_time_sec", 0),
                }
                row.update(r.get("hyperparameters", {}))
                row.update(r.get("metrics", {}))
                writer.writerow(row)
