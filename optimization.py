"""GA, PSO, and ACO optimization of the fuzzy input membership parameters."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
import numpy as np

from config import FITNESS_LAMBDA, MANUAL_GENES, OptimizationConfig
from fuzzy_scheduler import FuzzyController, metrics, sample_processes, schedule


def make_workloads(seed: int, count: int, process_count: int = 10) -> list[list]:
    return [sample_processes(seed=seed + i, count=process_count) for i in range(count)]


def evaluate_genes(genes: np.ndarray, workloads: list[list], resolution: int = 201) -> dict[str, float]:
    ctl = FuzzyController(genes, output_resolution=resolution)
    table = ctl.priority_table()
    stats = [metrics(schedule(w, "fuzzy", priority_table=table)) for w in workloads]
    return {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}


class Objective:
    def __init__(self, workloads: list[list], budget: int, resolution: int):
        self.workloads, self.budget, self.resolution = workloads, budget, resolution
        self.n = 0; self.best = float("inf"); self.best_x = None; self.curve = []

    def __call__(self, x: np.ndarray) -> float:
        x = np.clip(x, 0, 100)
        stat = evaluate_genes(x, self.workloads, self.resolution)
        fit = stat["avg_waiting"] + FITNESS_LAMBDA * stat["max_waiting"]
        self.n += 1
        if fit < self.best:
            self.best, self.best_x = fit, x.copy()
        self.curve.append(self.best)
        return fit


def run_ga(obj: Objective, rng: np.random.Generator, population: int) -> np.ndarray:
    pop = rng.uniform(0, 100, (population, 14)); fit = np.array([obj(x) for x in pop])
    while obj.n < obj.budget:
        order = np.argsort(fit); pop, fit = pop[order], fit[order]
        nxt = [pop[i].copy() for i in range(min(4, population))]
        nf = list(fit[:len(nxt)])
        while len(nxt) < population and obj.n < obj.budget:
            i, j = rng.integers(0, population, size=2)
            p, q = pop[min(i, j)], pop[max(i, j)]
            lo, hi = np.minimum(p, q), np.maximum(p, q); span = hi - lo
            child = rng.uniform(lo - .3 * span, hi + .3 * span) if rng.random() < .9 else p.copy()
            mask = rng.random(14) < .15
            child = np.clip(child + mask * rng.normal(0, 5, 14), 0, 100)
            nxt.append(child); nf.append(obj(child))
        pop, fit = np.asarray(nxt), np.asarray(nf)
    return obj.best_x


def run_pso(obj: Objective, rng: np.random.Generator, population: int) -> np.ndarray:
    x = rng.uniform(0, 100, (population, 14)); vmax = 20.0
    v = rng.uniform(-vmax / 2, vmax / 2, x.shape)
    f = np.array([obj(a) for a in x]); pb, pf = x.copy(), f.copy()
    g = pb[np.argmin(pf)].copy(); gf = float(pf.min())
    steps = max(1, obj.budget // population)
    for it in range(1, steps):
        w = .9 - .5 * it / max(steps - 1, 1)
        v = np.clip(w * v + 1.8 * rng.random(x.shape) * (pb - x) + 1.8 * rng.random(x.shape) * (g - x), -vmax, vmax)
        x = np.clip(x + v, 0, 100)
        for i in range(population):
            if obj.n >= obj.budget: break
            score = obj(x[i])
            if score < pf[i]: pf[i], pb[i] = score, x[i].copy()
            if score < gf: gf, g = score, x[i].copy()
    return obj.best_x


def run_aco(obj: Objective, rng: np.random.Generator, population: int) -> np.ndarray:
    levels = np.linspace(0, 100, 51); tau = np.ones((14, len(levels)))
    best_path = None; best_fit = float("inf"); rho = .2
    for _ in range(max(1, obj.budget // population)):
        paths, scores = [], []
        for _ in range(population):
            if obj.n >= obj.budget: break
            prob = tau / tau.sum(axis=1, keepdims=True)
            path = np.array([rng.choice(len(levels), p=prob[d]) for d in range(14)])
            paths.append(path); scores.append(obj(levels[path]))
        if not paths: break
        ib = int(np.argmin(scores))
        if scores[ib] < best_fit: best_fit, best_path = scores[ib], paths[ib].copy()
        tau *= (1 - rho)
        for path in (paths[ib], best_path):
            for d, level in enumerate(path):
                for off, weight in ((0, 1.0), (1, .5), (2, .2)):
                    for neighbor in {level - off, level + off}:
                        if 0 <= neighbor < len(levels): tau[d, neighbor] += .5 * weight / max(best_fit, 1e-9)
        upper = 1 / (rho * max(best_fit, 1e-9)); tau = np.clip(tau, upper / 50, upper)
    return obj.best_x


ALGORITHMS = {"GA": run_ga, "PSO": run_pso, "ACO": run_aco}


def optimize_all(config: OptimizationConfig, progress=None) -> dict:
    train = make_workloads(config.seed, config.train_workloads)
    test = make_workloads(42, config.test_workloads)
    manual_train = evaluate_genes(MANUAL_GENES, train, config.output_resolution)
    manual_test = evaluate_genes(MANUAL_GENES, test, 1001)
    results = {}
    for ai, (name, algorithm) in enumerate(ALGORITHMS.items()):
        runs = []
        for r in range(config.runs):
            obj = Objective(train, config.evaluations, config.output_resolution)
            rng = np.random.default_rng(config.seed + ai * 1000 + r)
            start = time.perf_counter()
            genes = algorithm(obj, rng, config.population)
            duration = time.perf_counter() - start
            test_metrics = evaluate_genes(genes, test, 1001)
            runs.append({"genes": genes.tolist(), "train_fitness": obj.best,
                         "curve": obj.curve, "seconds": duration, "test": test_metrics})
            if progress: progress(name, r + 1, config.runs, obj.best, duration)
        results[name] = runs
    best = {name: min(runs, key=lambda r: r["train_fitness"]) for name, runs in results.items()}
    return {"config": asdict(config), "manual": {"train": manual_train, "test": manual_test},
            "algorithms": results, "best": best,
            "test_workloads": config.test_workloads}


def save_results(results: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2), encoding="utf-8")


def load_results(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

