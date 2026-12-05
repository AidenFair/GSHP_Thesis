"""Let an already running GSHP queue finish, or resume its checkpoints if it exits."""
import json
from pathlib import Path
import subprocess
import sys
import psutil


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Output" / "figure1_he"


def active_workers():
    for worker in psutil.process_iter(["name", "cmdline"]):
        try:
            args = [Path(a).name.lower() for a in worker.info["cmdline"] or ()]
            if worker.info["name"].lower() in ("python.exe", "pythonw.exe") and (
                any(a in ("repeat_gshp.py", "train.py", "verify.py") for a in args)
                and Path(worker.cwd()).resolve() == ROOT
            ):
                yield worker
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue


def main():
    while True:
        workers = list(active_workers())
        if not workers:
            break
        print("Waiting for current queue or training process", [p.pid for p in workers], flush=True)
        psutil.wait_procs(workers)
    if (OUT / "ten_seed_summary.csv").is_file() and (OUT / "ten_seed_runs.csv").is_file():
        print("The current queue completed all seeds.", flush=True)
        return
    print("Resuming the frozen queue from its latest saved epoch.", flush=True)
    subprocess.run([sys.argv[1], "-s", "-u", "repeat_gshp.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
