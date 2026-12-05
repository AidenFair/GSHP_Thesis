"""Run the Chen et al. (2024) method adaptation on GSHP data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import cli

if __name__ == "__main__":
    cli(Path(__file__).resolve().parent)
