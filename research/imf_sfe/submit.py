"""Submit prepared Gadi models, retaining the PBS identifiers for repeated invocations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("grid", type=Path)
parser.add_argument("--binary", type=Path, required=True)
parser.add_argument("--limit", type=int, help="Maximum new submissions in this command")
parser.add_argument("--storage", help="Explicit PBS storage resource including all projects hosting inputs")
args = parser.parse_args()
binary = args.binary.resolve(strict=True)
if not os.access(binary, os.X_OK) or (args.limit is not None and args.limit < 1):
    parser.error("Expected executable and positive submission limit")
root = args.grid.resolve().parent
models = json.loads(args.grid.read_text())["models"]
count = 0
for model in models:
    run = root / model["id"]
    with (run / ".submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (run / "predictions.json").exists() or (run / "pbs.id").exists():
            continue
        variables = dict(IMF_REPO=str(HERE.parents[1]), IMF_RUN=str(run), IMF_BINARY=str(binary), IMF_PYTHON=sys.executable)
        cmd = ["qsub", "-N", "imfsfe", "-v", ",".join(variables)]
        if args.storage:
            cmd += ["-l", "storage=" + args.storage]
        job = subprocess.check_output([*cmd, str(HERE / "run_gadi.pbs")], text=True,
                                      cwd=run, env={**os.environ, **variables}).strip()
        (run / "pbs.id").write_text(job + "\n")
        print(model["id"], job, flush=True)
    count += 1
    if count == args.limit:
        break
