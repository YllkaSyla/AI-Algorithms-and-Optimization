"""Load the UNMODIFIED official ESA evaluator for cross-checking.

`official_evaluator_small_graph.py` (downloaded from the Optimise platform,
SHA-256 5D64AC5D...6E6) is imported as is. It needs numpy, torch, loguru and
pygmo. loguru and pygmo are used only for logging, plotting and the leaderboard
hypervolume, never in `fitness`, so they are replaced by empty stand-ins.
numpy and torch are the real libraries.

At import time the official module builds `udp = graph_torso_udp(
"data/spoc3/torso/easy.gr")` and searches for that path in the parent
directories of its own file. The harness therefore copies the module and the
official easy.gr into a temporary directory with that layout.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE / "official_evaluator_small_graph.py"
DATA = HERE.parent / "data" / "instances"


def _stub_modules() -> None:
    if "loguru" not in sys.modules:
        loguru = types.ModuleType("loguru")

        class _Logger:
            def configure(self, **_):
                pass

            def info(self, *_a, **_k):
                pass

        loguru.logger = _Logger()  # type: ignore[attr-defined]
        sys.modules["loguru"] = loguru
    if "pygmo" not in sys.modules:
        sys.modules["pygmo"] = types.ModuleType("pygmo")


def load_official():
    """Return the official module (with its `graph_torso_udp` class)."""
    _stub_modules()
    tmp = Path(tempfile.mkdtemp(prefix="spoc3_official_"))
    (tmp / "data" / "spoc3" / "torso").mkdir(parents=True)
    shutil.copy(DATA / "easy.gr", tmp / "data" / "spoc3" / "torso" / "easy.gr")
    target = tmp / "official_evaluator_small_graph.py"
    shutil.copy(OFFICIAL, target)
    spec = importlib.util.spec_from_file_location("spoc3_official", target)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def official_udp(graph_path: str | Path):
    """Official UDP for any .gr file (absolute path)."""
    return load_official().graph_torso_udp(Path(graph_path).resolve())
