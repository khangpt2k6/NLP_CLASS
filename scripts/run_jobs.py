"""Run the jobs of a job list one after another on this machine.

    python scripts/run_jobs.py experiments/r1.txt
    python scripts/run_jobs.py experiments/e1.txt --only qwen2.5-0.5b
    python scripts/run_jobs.py experiments/r2.txt --dry
    python scripts/run_jobs.py experiments/r1.txt --overwrite

Each line of a job list holds the arguments of one `python -m owlrepro.run` call. Every job runs in
its own process, so GPU memory is freed between jobs. owlrepro.run skips a job whose result file is
already complete, so the same command can be repeated after a crash. The repository ships our result
files, so pass --overwrite to recompute them.
"""
import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_jobs(path, only=""):
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines()]
    return [l for l in lines if l and not l.startswith("#") and only in l]


def main():
    ap = argparse.ArgumentParser(description="Run every job of a job list on this machine.")
    ap.add_argument("jobfile", help="for example experiments/r1.txt")
    ap.add_argument("--only", default="", help="keep only the lines that contain this text, e.g. a model name")
    ap.add_argument("--dry", action="store_true", help="print the commands and stop")
    ap.add_argument("--stop-on-error", action="store_true", help="stop at the first job that fails")
    ap.add_argument("--overwrite", action="store_true", help="rerun jobs whose result file already exists")
    args = ap.parse_args()

    jobs = read_jobs(args.jobfile, args.only)
    if not jobs:
        sys.exit(f"no jobs in {args.jobfile}" + (f" that contain '{args.only}'" if args.only else ""))
    failed = []
    if args.overwrite:
        jobs = [line + " --overwrite" for line in jobs]
    for i, line in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] python -m owlrepro.run {line}", flush=True)
        if args.dry:
            continue
        t0 = time.time()
        code = subprocess.run([sys.executable, "-m", "owlrepro.run"] + shlex.split(line), cwd=ROOT).returncode
        print(f"    exit code {code} after {(time.time() - t0) / 60:.1f} min", flush=True)
        if code != 0:
            failed.append(line)
            if args.stop_on_error:
                break
    if failed:
        print(f"{len(failed)} of {len(jobs)} jobs failed:")
        for line in failed:
            print("  " + line)
        sys.exit(1)
    if not args.dry:
        print(f"all {len(jobs)} jobs finished")


if __name__ == "__main__":
    main()
