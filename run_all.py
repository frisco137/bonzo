#!/usr/bin/env python3
"""
run_all.py — Master Experiment Runner
=======================================
Self-Modeling Transformers: Self-Referential Auxiliary Losses as Implicit Regularizers

Runs all experiments sequentially, captures ALL stdout/stderr output, and saves:
  - Per-experiment logs:  results/<name>.log
  - Per-experiment JSON:  results/<name>.json  (saved by each script internally)
  - Per-experiment plots: plots/<name>.png      (saved by each script internally)
  - Master log:           results/MASTER_RUN_LOG.txt  (full combined log with timing)

Usage:
    python3 run_all.py               # run all experiments
    python3 run_all.py --only 01 02  # run only experiments 01 and 02
    python3 run_all.py --skip 06     # skip experiment 06

Expected total runtime: ~8–12 hours on a single RTX 4090/4500 class GPU.
"""

import subprocess
import sys
import os
import time
import argparse
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Experiment Registry ─────────────────────────────────────────────────────
# (id, script_name, short_description, estimated_minutes)
EXPERIMENTS = [
    ("01", "01_grokking_sweep.py",        "Comprehensive Grokking Sweep (3 seeds × 7 variants × 50k epochs)",     180),
    ("02", "02_projection_ablations.py",   "Projection Ablations (6 proj types × 3 seeds × 50k epochs)",          150),
    ("03", "03_activation_norm_control.py", "Activation Norm Controls (6 variants × 3 seeds × 50k epochs)",       150),
    ("04", "04_rank_dynamics.py",          "Representation Rank Dynamics (baseline vs aux × 3 seeds × 50k)",       90),
    ("06", "06_gradient_analysis.py",      "Gradient Conflict Analysis (3 seeds × 50k epochs, fine-grained)",     120),
    ("07", "07_induction_heads.py",        "Induction Head Task — Causal Transformer (3 × 3 seeds × 2k steps)",    15),
    ("08", "08_microgpt.py",              "MicroGPT on Tiny Shakespeare (2 variants × 3 seeds × 8k steps)",        60),
]


def log_write(master_log, msg, also_print=True):
    """Write to master log and optionally print to console."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    master_log.write(line + "\n")
    master_log.flush()
    if also_print:
        print(line)


def run_experiment(exp_id, script_name, description, est_min, master_log):
    """Run a single experiment, capture output, save per-experiment log."""
    script_path = os.path.join(SCRIPT_DIR, script_name)
    log_path = os.path.join(RESULTS_DIR, f"{exp_id}_{script_name.replace('.py', '')}.log")

    log_write(master_log, "=" * 80)
    log_write(master_log, f"EXPERIMENT {exp_id}: {description}")
    log_write(master_log, f"Script: {script_path}")
    log_write(master_log, f"Estimated runtime: ~{est_min} min")
    log_write(master_log, "=" * 80)

    if not os.path.isfile(script_path):
        log_write(master_log, f"  ❌ SKIPPED — script not found: {script_path}")
        return {"id": exp_id, "status": "SKIPPED", "reason": "file not found", "time_s": 0}

    t0 = time.time()
    try:
        # Run with unbuffered output (-u flag) so logs stream in real-time
        result = subprocess.run(
            [sys.executable, "-u", script_path],
            capture_output=True,
            text=True,
            cwd=SCRIPT_DIR,
            timeout=est_min * 60 * 3,  # 3x estimated time as safety margin
        )
        elapsed = time.time() - t0

        # Save per-experiment log
        with open(log_path, "w") as f:
            f.write(f"{'='*80}\n")
            f.write(f"EXPERIMENT {exp_id}: {description}\n")
            f.write(f"Script: {script_name}\n")
            f.write(f"Exit code: {result.returncode}\n")
            f.write(f"Runtime: {elapsed:.1f}s ({elapsed/60:.1f} min)\n")
            f.write(f"{'='*80}\n\n")
            f.write("=== STDOUT ===\n")
            f.write(result.stdout)
            f.write("\n=== STDERR ===\n")
            f.write(result.stderr)

        # Also write to master log
        log_write(master_log, f"\n--- STDOUT (last 50 lines) ---")
        for line in result.stdout.strip().split("\n")[-50:]:
            log_write(master_log, f"  | {line}", also_print=False)
        if result.stderr.strip():
            log_write(master_log, f"\n--- STDERR (last 20 lines) ---")
            for line in result.stderr.strip().split("\n")[-20:]:
                log_write(master_log, f"  | {line}", also_print=False)

        status = "SUCCESS" if result.returncode == 0 else "FAILED"
        log_write(master_log, f"\n  ✅ {status} — exit code {result.returncode}, runtime {elapsed:.1f}s ({elapsed/60:.1f} min)")
        log_write(master_log, f"  Per-experiment log: {log_path}")

        return {"id": exp_id, "status": status, "exit_code": result.returncode,
                "time_s": elapsed, "log_path": log_path}

    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        log_write(master_log, f"  ⏰ TIMEOUT after {elapsed:.0f}s")
        return {"id": exp_id, "status": "TIMEOUT", "time_s": elapsed, "log_path": log_path}

    except Exception as e:
        elapsed = time.time() - t0
        log_write(master_log, f"  ❌ ERROR: {e}")
        return {"id": exp_id, "status": "ERROR", "error": str(e), "time_s": elapsed}


def main():
    parser = argparse.ArgumentParser(description="Run all self-modeling experiments")
    parser.add_argument("--only", nargs="+", default=None,
                        help="Run only these experiment IDs (e.g., --only 01 02)")
    parser.add_argument("--skip", nargs="+", default=None,
                        help="Skip these experiment IDs (e.g., --skip 06)")
    args = parser.parse_args()

    # Filter experiments
    exps = EXPERIMENTS
    if args.only:
        exps = [e for e in exps if e[0] in args.only]
    if args.skip:
        exps = [e for e in exps if e[0] not in args.skip]

    # Master log
    master_log_path = os.path.join(RESULTS_DIR, "MASTER_RUN_LOG.txt")
    total_t0 = time.time()

    with open(master_log_path, "w") as master_log:
        log_write(master_log, "╔══════════════════════════════════════════════════════════════════╗")
        log_write(master_log, "║  SELF-MODELING TRANSFORMERS — FULL EXPERIMENT SUITE              ║")
        log_write(master_log, "║  Master Runner Log                                              ║")
        log_write(master_log, "╚══════════════════════════════════════════════════════════════════╝")
        log_write(master_log, "")
        log_write(master_log, f"Start time: {datetime.now().isoformat()}")
        log_write(master_log, f"Python: {sys.executable} ({sys.version.split()[0]})")
        log_write(master_log, f"Working directory: {SCRIPT_DIR}")
        log_write(master_log, f"Experiments to run: {len(exps)}")
        log_write(master_log, f"Total estimated runtime: ~{sum(e[3] for e in exps)} min")
        log_write(master_log, "")

        # Check GPU
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                log_write(master_log, f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
            else:
                log_write(master_log, "GPU: None (CPU only — this will be VERY slow)")
        except ImportError:
            log_write(master_log, "GPU: PyTorch not installed")
        log_write(master_log, "")

        # ─── Run all experiments ──────────────────────────────────────────
        summaries = []
        for i, (exp_id, script, desc, est) in enumerate(exps):
            log_write(master_log, f"\n{'━'*80}")
            log_write(master_log, f"  [{i+1}/{len(exps)}] Starting experiment {exp_id}...")
            log_write(master_log, f"{'━'*80}")

            summary = run_experiment(exp_id, script, desc, est, master_log)
            summaries.append(summary)

        # ─── Final Summary ────────────────────────────────────────────────
        total_elapsed = time.time() - total_t0
        log_write(master_log, "\n\n")
        log_write(master_log, "╔══════════════════════════════════════════════════════════════════╗")
        log_write(master_log, "║                     FINAL SUMMARY                               ║")
        log_write(master_log, "╚══════════════════════════════════════════════════════════════════╝")
        log_write(master_log, "")
        log_write(master_log, f"{'ID':<5} {'Status':<10} {'Time':>10}   Description")
        log_write(master_log, f"{'─'*5} {'─'*10} {'─'*10}   {'─'*50}")
        for s, (exp_id, _, desc, _) in zip(summaries, exps):
            t_str = f"{s['time_s']/60:.1f} min" if s['time_s'] > 60 else f"{s['time_s']:.0f}s"
            status_icon = "✅" if s["status"] == "SUCCESS" else "❌" if s["status"] == "FAILED" else "⏰" if s["status"] == "TIMEOUT" else "⏭️"
            log_write(master_log, f"{s['id']:<5} {status_icon} {s['status']:<8} {t_str:>10}   {desc}")

        log_write(master_log, "")
        log_write(master_log, f"Total runtime: {total_elapsed/60:.1f} min ({total_elapsed/3600:.2f} hours)")
        log_write(master_log, f"End time: {datetime.now().isoformat()}")

        passed = sum(1 for s in summaries if s["status"] == "SUCCESS")
        failed = sum(1 for s in summaries if s["status"] != "SUCCESS")
        log_write(master_log, f"Results: {passed} passed, {failed} failed out of {len(summaries)} total")
        log_write(master_log, "")

        # List all output files
        log_write(master_log, "─── Output Files ───")
        log_write(master_log, f"  Master log:  {master_log_path}")
        for root, dirs, files in os.walk(RESULTS_DIR):
            for f in sorted(files):
                fpath = os.path.join(root, f)
                size_kb = os.path.getsize(fpath) / 1024
                log_write(master_log, f"  {f:<40} ({size_kb:.1f} KB)")
        plots_dir = os.path.join(SCRIPT_DIR, "plots")
        if os.path.exists(plots_dir):
            for f in sorted(os.listdir(plots_dir)):
                fpath = os.path.join(plots_dir, f)
                size_kb = os.path.getsize(fpath) / 1024
                log_write(master_log, f"  plots/{f:<36} ({size_kb:.1f} KB)")

    print(f"\n{'='*60}")
    print(f"  All experiments complete. Master log: {master_log_path}")
    print(f"  Total runtime: {total_elapsed/60:.1f} min")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
