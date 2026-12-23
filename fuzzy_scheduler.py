"""Mamdani fuzzy CPU priority controller and non-preemptive scheduler."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from config import BURST_MAX, MANUAL_GENES, OUTPUT_SETS, PRIORITY_MAX, RULE_OUT, WAIT_MAX


def trapmf(x: np.ndarray | float, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Trapezoidal membership function; degenerate sides support edge sets."""
    x = np.asarray(x, dtype=float)
    rise = np.where(x >= a, 1.0, 0.0) if b <= a else (x - a) / (b - a)
    fall = np.where(x <= d, 1.0, 0.0) if d <= c else (d - x) / (d - c)
    return np.clip(np.minimum(rise, fall), 0.0, 1.0)


def _sets_from_genes(genes: np.ndarray) -> tuple[tuple[float, ...], ...]:
    if len(genes) != 7:
        raise ValueError("Each input needs seven membership-function parameters")
    s = np.sort(np.clip(genes[:2], 0, 100))
    m = np.sort(np.clip(genes[2:5], 0, 100))
    l = np.sort(np.clip(genes[5:7], 0, 100))
    return ((0, 0, float(s[0]), float(s[1])),
            (float(m[0]), float(m[1]), float(m[1]), float(m[2])),
            (float(l[0]), float(l[1]), 100, 100))


@dataclass
class FuzzyController:
    """FLC whose 14 genes configure Burst and Waiting input sets."""
    genes: np.ndarray
    output_resolution: int = 1001

    def __post_init__(self) -> None:
        self.genes = np.asarray(self.genes, dtype=float).copy()
        if self.genes.shape != (14,):
            raise ValueError("Controller genes must be a 14-element vector")
        self.y = np.linspace(0, PRIORITY_MAX, self.output_resolution)
        self.out_mfs = np.array([trapmf(self.y, *p) for p in OUTPUT_SETS])

    @classmethod
    def manual(cls, output_resolution: int = 1001) -> "FuzzyController":
        return cls(MANUAL_GENES, output_resolution)

    def priority(self, burst: float | np.ndarray, wait: float | np.ndarray) -> np.ndarray:
        b, w = np.broadcast_arrays(np.asarray(burst, dtype=float), np.asarray(wait, dtype=float))
        shape = b.shape
        b = np.clip(b.ravel(), 0, 100); w = np.clip(w.ravel(), 0, 100)
        mb = np.array([trapmf(b, *p) for p in _sets_from_genes(self.genes[:7])])
        mw = np.array([trapmf(w, *p) for p in _sets_from_genes(self.genes[7:])])
        values = np.empty(b.size, dtype=float)
        # Chunking bounds memory for large vectorized data-generation calls.
        for start in range(0, b.size, 2048):
            sl = slice(start, start + 2048)
            consequents = np.zeros((3, mb[:, sl].shape[1]))
            for i in range(3):
                for j in range(3):
                    out_id = RULE_OUT[i, j]
                    firing = np.minimum(mb[i, sl], mw[j, sl])
                    consequents[out_id] = np.maximum(consequents[out_id], firing)
            aggregate = np.max(np.stack([
                np.minimum(consequents[k, :, None], self.out_mfs[k][None, :]) for k in range(3)
            ]), axis=0)
            mass = aggregate.sum(axis=1)
            values[sl] = np.where(mass > 0, (aggregate * self.y).sum(axis=1) / np.maximum(mass, 1e-12), 50.0)
        return values.reshape(shape)

    def priority_table(self, burst_max: int = BURST_MAX, wait_max: int = WAIT_MAX) -> np.ndarray:
        b, w = np.meshgrid(np.arange(burst_max + 1), np.arange(wait_max + 1), indexing="ij")
        return self.priority(b, w)


@dataclass(frozen=True)
class Process:
    pid: str
    arrival: int
    burst: int


def sample_processes(seed: int = 7, count: int = 10, arrival_max: int = 100,
                     burst_min: int = 2, burst_max: int = 40) -> list[Process]:
    rng = np.random.default_rng(seed)
    arrivals = np.sort(rng.integers(0, arrival_max, size=count))
    bursts = rng.integers(burst_min, burst_max, size=count)
    return [Process(f"P{i + 1}", int(a), int(b)) for i, (a, b) in enumerate(zip(arrivals, bursts))]


def schedule(processes: list[Process], policy: str = "fuzzy", controller: FuzzyController | None = None,
             priority_table: np.ndarray | None = None) -> list[dict[str, float | str | int]]:
    """Run FCFS, SJF, or fuzzy non-preemptive scheduling and return execution records."""
    if not processes:
        return []
    if policy not in {"fcfs", "sjf", "fuzzy"}:
        raise ValueError("policy must be fcfs, sjf, or fuzzy")
    if policy == "fuzzy" and priority_table is None and controller is None:
        controller = FuzzyController.manual()
    pending = list(processes); now = 0; log = []
    while pending:
        ready = [p for p in pending if p.arrival <= now]
        if not ready:
            now = min(p.arrival for p in pending)
            ready = [p for p in pending if p.arrival <= now]
        if policy == "fcfs":
            chosen = min(ready, key=lambda p: (p.arrival, p.pid))
        elif policy == "sjf":
            chosen = min(ready, key=lambda p: (p.burst, p.arrival, p.pid))
        else:
            def key(p: Process) -> tuple[float, int, str]:
                wait = min(now - p.arrival, WAIT_MAX)
                if priority_table is not None:
                    score = float(priority_table[min(p.burst, priority_table.shape[0] - 1), wait])
                else:
                    score = float(controller.priority(p.burst, wait))
                return score, -p.arrival, p.pid
            chosen = max(ready, key=key)
        start = now; now += chosen.burst
        log.append({"pid": chosen.pid, "arrival": chosen.arrival, "burst": chosen.burst,
                    "start": start, "finish": now, "waiting": start - chosen.arrival,
                    "turnaround": now - chosen.arrival})
        pending.remove(chosen)
    return log


def metrics(log: list[dict[str, float | str | int]]) -> dict[str, float]:
    if not log:
        return {"avg_waiting": 0.0, "avg_turnaround": 0.0, "max_waiting": 0.0}
    waits = np.array([r["waiting"] for r in log], dtype=float)
    turns = np.array([r["turnaround"] for r in log], dtype=float)
    return {"avg_waiting": float(waits.mean()), "avg_turnaround": float(turns.mean()),
            "max_waiting": float(waits.max())}

