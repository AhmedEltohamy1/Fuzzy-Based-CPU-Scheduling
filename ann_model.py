"""Train a compact ANN to imitate the selected fuzzy scheduling controller."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

from config import ANNConfig, BURST_MAX, WAIT_MAX
from fuzzy_scheduler import FuzzyController


@dataclass
class TrainedANN:
    model: object
    x_mean: np.ndarray
    x_std: np.ndarray
    target_scale: float
    metrics: dict[str, float]
    hidden_sizes: tuple[int, ...]

    def predict(self, burst, wait) -> np.ndarray:
        b, w = np.broadcast_arrays(np.asarray(burst, dtype=float), np.asarray(wait, dtype=float))
        x = np.column_stack([b.ravel(), w.ravel()])
        pred = self.model.predict((x - self.x_mean) / self.x_std) * self.target_scale
        return np.clip(pred, 0, 100).reshape(b.shape)

    def priority_table(self) -> np.ndarray:
        b, w = np.meshgrid(np.arange(BURST_MAX + 1), np.arange(WAIT_MAX + 1), indexing="ij")
        return self.predict(b, w)


def train_ann(controller: FuzzyController, config: ANNConfig = ANNConfig()) -> TrainedANN:
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPRegressor
    bursts, waits = np.meshgrid(np.arange(2, BURST_MAX + 1), np.arange(WAIT_MAX + 1), indexing="ij")
    x = np.column_stack([bursts.ravel(), waits.ravel()]).astype(float)
    target = controller.priority(x[:, 0], x[:, 1]).astype(float)
    x_train, x_temp, y_train, y_temp = train_test_split(x, target, test_size=.30, random_state=config.seed)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=.50, random_state=config.seed)
    mean = x_train.mean(axis=0); std = x_train.std(axis=0); std[std == 0] = 1
    scale = 50.0
    xtr = (x_train - mean) / std; xval = (x_val - mean) / std; xte = (x_test - mean) / std
    candidates = []
    for seed in range(config.restarts):
        model = MLPRegressor(hidden_layer_sizes=config.hidden_sizes, activation="tanh", solver="lbfgs",
                             max_iter=config.max_iter, random_state=config.seed + seed)
        model.fit(xtr, y_train / scale)
        val_pred = model.predict(xval) * scale
        candidates.append((mean_squared_error(y_val, val_pred), model))
    val_mse, best = min(candidates, key=lambda pair: pair[0])
    test_pred = np.clip(best.predict(xte) * scale, 0, 100)
    score = {"val_mse": float(val_mse), "test_mse": float(mean_squared_error(y_test, test_pred)),
             "test_rmse": float(mean_squared_error(y_test, test_pred) ** .5),
             "test_r2": float(r2_score(y_test, test_pred)),
             "max_abs_error": float(np.max(np.abs(y_test - test_pred))),
             "train_samples": int(len(y_train)), "validation_samples": int(len(y_val)),
             "test_samples": int(len(y_test))}
    lightweight = NumpyMLP([c.copy() for c in best.coefs_], [b.copy() for b in best.intercepts_])
    return TrainedANN(lightweight, mean, std, scale, score, config.hidden_sizes)


class NumpyMLP:
    """Small inference-only tanh/linear MLP; avoids importing sklearn at startup."""
    def __init__(self, coefs: list[np.ndarray], intercepts: list[np.ndarray]):
        self.coefs = coefs
        self.intercepts = intercepts

    def predict(self, x: np.ndarray) -> np.ndarray:
        hidden = np.tanh(x @ self.coefs[0] + self.intercepts[0])
        return (hidden @ self.coefs[1] + self.intercepts[1]).ravel()


def save_ann(ann: TrainedANN, path: str | Path) -> None:
    """Portable JSON representation for a one-hidden-layer tanh MLP."""
    if not isinstance(ann.model, NumpyMLP):
        raise ValueError("Saving currently supports a single hidden layer")
    payload = {"x_mean": ann.x_mean.tolist(), "x_std": ann.x_std.tolist(),
               "target_scale": ann.target_scale, "metrics": ann.metrics,
               "hidden_sizes": list(ann.hidden_sizes),
               "coefs": [c.tolist() for c in ann.model.coefs],
               "intercepts": [b.tolist() for b in ann.model.intercepts]}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_ann(path: str | Path) -> TrainedANN:
    """Load portable ANN parameters without requiring sklearn's pickle format."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    model = NumpyMLP([np.asarray(c, dtype=float) for c in data["coefs"]],
                     [np.asarray(b, dtype=float) for b in data["intercepts"]])
    return TrainedANN(model, np.asarray(data["x_mean"]), np.asarray(data["x_std"]),
                      float(data["target_scale"]), data["metrics"], tuple(data["hidden_sizes"]))

