"""
Master Script: Run All Scale Experiments
========================================
Runs Experiment 13 (Modular Addition Transformer) and
Experiment 14 (3-Digit Addition nanoGPT) sequentially,
saving all outputs to results/ and logs/.

Usage:
    python run_scale_experiments.py              # run both
    python run_scale_experiments.py --only 13    # modular addition only
    python run_scale_experiments.py --only 14    # nanoGPT addition only
"""

import subprocess
import sys
import os
import time
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(LOG_DIR, exist_ok=True)


def run_experiment(script_name, log_name, extra_args=None):
    """Run a Python script and tee output to a log file."""
    script_path = os.path.join(SCRIPT_DIR, script_name)
    if not os.path.exists(script_path):
        print(f"ERROR: {script_path} not found!")
        return False

    log_path = os.path.join(LOG_DIR, log_name)
    cmd = [sys.executable, script_path] + (extra_args or [])

    print(f"\n{'='*70}")
    print(f"  RUNNING: {script_name}")
    print(f"  LOG:     {log_path}")
    print(f"  CMD:     {' '.join(cmd)}")
    print(f"{'='*70}\n")

    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=SCRIPT_DIR,
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            logf.write(line)
        proc.wait()

    elapsed = time.time() - t0
    status = "SUCCESS" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
    summary = f"  {script_name}: {status} in {elapsed:.0f}s ({elapsed/60:.1f} min)"
    print(f"\n{summary}")

    with open(log_path, "a") as logf:
        logf.write(f"\n{'='*70}\n{summary}\n")

    return proc.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Run scale experiments")
    parser.add_argument("--only", type=int, choices=[13, 14], default=None,
                        help="Run only experiment 13 or 14")
    args = parser.parse_args()

    print("=" * 70)
    print("  MASTER SCRIPT: Scale Experiments")
    print("  Exp 13: Modular Addition on Small Transformer")
    print("  Exp 14: 3-Digit Addition on nanoGPT")
    print("=" * 70)

    results = {}
    t_start = time.time()

    if args.only is None or args.only == 13:
        results["13"] = run_experiment(
            "13_modadd_transformer.py",
            "13_modadd_transformer.log",
        )

    if args.only is None or args.only == 14:
        results["14"] = run_experiment(
            "14_addition_nanogpt.py",
            "14_addition_nanogpt.log",
        )

    # Final summary
    total = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  ALL EXPERIMENTS COMPLETE  ({total:.0f}s / {total/60:.1f} min)")
    print(f"{'='*70}")
    for exp, ok in results.items():
        print(f"  Exp {exp}: {'✅ PASS' if ok else '❌ FAIL'}")
    print(f"\n  Results in: {LOG_DIR}/")
    print(f"  JSON files: 13_modadd_transformer.json, 14_addition_nanogpt.json")


if __name__ == "__main__":
    main()
