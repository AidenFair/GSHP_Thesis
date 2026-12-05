"""Compatibility import; the actual VTMamba architecture lives in Model/VTMamba."""
import sys
from pathlib import Path

_experiment_root = str(Path(__file__).resolve().parents[1])
if _experiment_root not in sys.path:
    sys.path.insert(0, _experiment_root)
from Model.VTMamba.model import *  # noqa: F401,F403
