"""Writing results: every file gets a header saying exactly how it was made.

Each `results/<name>.json` looks like {"meta": {...}, ...the numbers...}. The
meta header records when, on what machine, with which library versions,
thread settings and config values, and how long it took. If a number in the
episode is ever questioned, the header says how to reproduce it.
"""

import json
import math
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# The environment variables that limit numpy's threads (set in run_all.py before numpy loads).
THREAD_VARIABLES = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]


def cpu_name() -> str:
    """The CPU's model name, e.g. '13th Gen Intel(R) Core(TM) i7-13700F'."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def metadata(settings: dict, seconds: float) -> dict:
    """The header for a results file. We record the hardware, not the computer's name."""
    libraries = {"numpy": np.__version__}
    if "torch" in sys.modules:
        libraries["torch"] = sys.modules["torch"].__version__
    return {
        "written": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "libraries": libraries,
        "machine": {"cpu": cpu_name(), "logical_cpus": os.cpu_count()},
        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "settings": settings,
        "seconds": round(seconds, 2),
    }


def plain(value):
    """Turn numpy numbers/arrays into plain Python so json can write them.

    Infinity and NaN aren't valid JSON, so they're written as null.
    """
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def save(folder: Path, name: str, numbers: dict, settings: dict, seconds: float) -> Path:
    """Write folder/<name>.json with a meta header followed by the numbers."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    content = {"meta": metadata(settings, seconds), **numbers}
    path.write_text(json.dumps(plain(content), indent=1, allow_nan=False) + "\n")
    return path


def load(folder: Path, name: str) -> dict:
    """Read folder/<name>.json back."""
    return json.loads((folder / f"{name}.json").read_text())
