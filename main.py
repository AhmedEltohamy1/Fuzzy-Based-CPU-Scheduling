"""Command-line entry point for experiments and CSV reports."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np

from ann_model import train_ann, save_ann
from config import ANNConfig, MANUAL_GENES, OptimizationConfig
from fuzzy_scheduler import FuzzyController, metrics, sample_processes, schedule
from optimization import optimize_all, save_results


def main():
    parser = argparse.ArgumentParser(description="Fuzzy CPU Scheduling: Task 1 + Task 2 + Task 3")
    parser.add_argument("--gui", action="store_true", help="Open the desktop dashboard")
    parser.add_argument("--optimize", action="store_true", help="Run GA/PSO/ACO optimization")
    parser.add_argument("--train-ann", action="store_true", help="Train an ANN after optimization")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--evaluations", type=int, default=1200)
    parser.add_argument("--report", action="store_true", help="Write a one-workload comparison CSV")
    args = parser.parse_args()

    if args.gui or not (args.optimize or args.train_ann or args.report):
        from app import SchedulerApp
        SchedulerApp().mainloop(); return

    project = Path(__file__).resolve().parent; artifacts = project / "artifacts"
    controller = FuzzyController.manual()
    if args.optimize:
        cfg = OptimizationConfig(runs=max(1, args.runs), evaluations=max(30, args.evaluations))
        results = optimize_all(cfg, lambda a, i, n, f, t: print(f"{a} run {i}/{n}: fitness={f:.2f}, {t:.1f}s"))
        save_results(results, artifacts / "optimization.json")
        best = min(results["best"], key=lambda name: results["best"][name]["train_fitness"])
        controller = FuzzyController(np.array(results["best"][best]["genes"]))
        print(f"Saved optimization. Best algorithm: {best}")
    elif (artifacts / "optimization.json").exists():
        import json
        saved = json.loads((artifacts / "optimization.json").read_text(encoding="utf-8"))
        best = min(saved["best"], key=lambda name: saved["best"][name]["train_fitness"])
        controller = FuzzyController(np.array(saved["best"][best]["genes"]))

    if args.train_ann:
        ann = train_ann(controller, ANNConfig())
        save_ann(ann, artifacts / "ann_model.json")
        print("ANN metrics:", ann.metrics)
    if args.report:
        processes = sample_processes(seed=7)
        policies = {"FCFS": schedule(processes, "fcfs"), "SJF": schedule(processes, "sjf"),
                    "Fuzzy": schedule(processes, "fuzzy", controller)}
        rows = [{"policy": name, **metrics(log)} for name, log in policies.items()]
        if (artifacts / "ann_model.json").exists():
            from ann_model import load_ann
            ann = load_ann(artifacts / "ann_model.json")
            rows.append({"policy": "ANN", **metrics(schedule(processes, "fuzzy", priority_table=ann.priority_table()))})
        artifacts.mkdir(exist_ok=True)
        with (artifacts / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        for row in rows: print(row)
        print("Saved artifacts/comparison.csv")


if __name__ == "__main__":
    main()

