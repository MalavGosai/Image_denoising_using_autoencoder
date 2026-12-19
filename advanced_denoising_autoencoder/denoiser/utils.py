"""Small helpers: seeding, run directories, JSON I/O, loading finished runs."""
from __future__ import annotations

import json
import time
from pathlib import Path


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow in one call."""
    from tensorflow import keras

    keras.utils.set_random_seed(seed)


def make_run_dir(base: str | Path, name: str) -> Path:
    run_dir = Path(base) / name
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir} (pick another --run-name)")
    (run_dir / "samples").mkdir(parents=True)
    return run_dir


def save_json(obj, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def load_json(path: str | Path):
    return json.loads(Path(path).read_text())


def find_weights(run_dir: str | Path) -> Path:
    """Return the best checkpoint of a run, falling back to the final model."""
    run_dir = Path(run_dir)
    for name in ("best.keras", "final.keras"):
        candidate = run_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No best.keras / final.keras found in {run_dir}")


def load_run(run_dir: str | Path):
    """Load ``(config, model)`` from a training run directory."""
    from tensorflow import keras

    run_dir = Path(run_dir)
    cfg = load_json(run_dir / "config.json")
    model = keras.models.load_model(find_weights(run_dir), compile=False)
    return cfg, model
