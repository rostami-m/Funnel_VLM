"""Infrastructure-independent job runner.

Reads the experiment manifest from experiments.py and runs every job whose
result file does not yet exist. Jobs are written to a local `results/`
directory (configurable with --results-dir).

Usage examples
--------------
# Run a single experiment block on one GPU:
    python run_local.py --exp exp4

# Run the core paper experiments on a single GPU (sequential):
    python run_local.py --exp exp4
    python run_local.py --exp xfer
    python run_local.py --exp xfereco
    python run_local.py --exp exp1
    python run_local.py --exp clbase
    python run_local.py --exp coexist
    python run_local.py --exp lacl

# Parallel execution across N processes (one GPU each, block-sharded by model):
    for k in 0 1 2 3; do
        python run_local.py --exp exp4 --shard $k/4 --shard-block &
    done

# Dry-run: print jobs without executing:
    python run_local.py --exp exp4 --dry-run

# Resume: completed jobs (result file exists) are always skipped automatically.

Minimum hardware for the paper's headline experiments
-----------------------------------------------------
  exp4, xfer, xfereco, exp1b, xfer2x2  — any single GPU >=16GB VRAM (fp16)
  7B models (qwen2vl7b, llava15, llavanext) — requires --load-4bit (bitsandbytes)
    OR a GPU >=24GB to run in fp16

Device selection
----------------
Default: CUDA if available, then MPS (Apple Silicon), then CPU. Override with
--device cuda / --device mps / --device cpu.

Results layout
--------------
Each job writes one JSON file: <results-dir>/<job_id>.json
A failed job writes nothing (the .json is absent → it reruns on next launch).
A per-job log is written to <results-dir>/<job_id>.log.
"""

from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from experiments import jobs_for, Job

HERE       = Path(__file__).parent


def _results_dir(base: str) -> Path:
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_progress(results: Path, total: int, done: int, state: str, **kw):
    rec = {"ts": time.time(), "state": state, "total": total, "done": done, **kw}
    (results / "runner_progress.json").write_text(json.dumps(rec))


def _build_cmd(job: Job, args, results: Path) -> list[str]:
    """Build the subprocess command for one job, mapping result paths to the
    configured results directory instead of the hardwired 'results/' default."""
    cli = job.to_cli()
    # Replace the hardcoded 'results/<job_id>.json' path with our results dir.
    out_path = str(results / f"{job.job_id}.json")
    new_cli = []
    skip_next = False
    for tok in cli:
        if skip_next:
            new_cli.append(out_path)
            skip_next = False
            continue
        if tok == "--out":
            new_cli.append(tok)
            skip_next = True
        else:
            new_cli.append(tok)

    # Inject runtime overrides.
    cmd = [sys.executable, job.script, *new_cli]

    # Only inject --epochs / --n-train / --n-eval if the script supports them.
    # transfer_pilot.py and vlm_pilot.py accept all three; CL scripts accept epochs.
    universal = ("--epochs", str(args.epochs))
    if job.script not in ("cl_baselines.py", "cl_extended.py", "cl_laro2.py",
                          "cka_drift.py", "logit_lens.py", "act_patch.py"):
        cmd += ["--n-train", str(args.n_train), "--n-eval", str(args.n_eval)]
    cmd += list(universal)

    if args.batch_sleep is not None:
        cmd += ["--batch-sleep", str(args.batch_sleep)]
    if args.max_cpu_threads is not None:
        cmd += ["--max-cpu-threads", str(args.max_cpu_threads)]

    # Device override (passed via env var so every sub-script picks it up).
    return cmd


def run_job(job: Job, args, results: Path) -> bool:
    """Run one job. Returns True on success (result file present afterwards)."""
    out = results / f"{job.job_id}.json"
    if out.exists():
        return True   # already done — idempotent skip

    cmd = _build_cmd(job, args, results)
    log = results / f"{job.job_id}.log"

    env = os.environ.copy()
    if args.device and args.device != "auto":
        # Pass via env so scripts that call load_vlm() pick up the override even
        # if they use their own --device flag (they all default to "auto" which
        # checks CUDA availability — that's fine on any hardware).
        env["CUDA_VISIBLE_DEVICES"] = (
            "" if args.device == "cpu" else env.get("CUDA_VISIBLE_DEVICES", ""))
    env["TOKENIZERS_PARALLELISM"] = "false"
    if args.hf_home:
        env["HF_HOME"] = args.hf_home
    if args.hf_token:
        env["HF_TOKEN"] = args.hf_token
    # Forward --device flag explicitly if not "auto"
    if args.device and args.device != "auto" and "--device" not in cmd:
        cmd += ["--device", args.device]

    print(f">>> {job.job_id}", flush=True)
    if args.dry_run:
        print(f"    [dry-run] {' '.join(cmd)}", flush=True)
        return True

    with log.open("w") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)

    ok = (proc.returncode == 0 and out.exists())
    if not ok:
        print(f"!!! FAILED {job.job_id} rc={proc.returncode} — see {log}", flush=True)
    return ok


def _worker(args_tuple) -> tuple[str, bool]:
    """Worker for parallel execution. Unpacks args because ProcessPoolExecutor
    requires picklable callables (no closures over args)."""
    job_dict, args_ns, results_str = args_tuple
    results = Path(results_str)
    # Reconstruct Job from dict (Job is frozen dataclass).
    from experiments import Job as _Job
    job = _Job(**job_dict)
    ok = run_job(job, args_ns, results)
    return job.job_id, ok


def main():
    ap = argparse.ArgumentParser(
        description="Run paper experiments locally.")
    ap.add_argument("--exp", default="exp4",
                    help="Experiment block name (from experiments.py jobs_for()). "
                         "Use 'all' for every job, or a specific block like 'exp4', "
                         "'xfer', 'exp1', 'clbase', 'coexist', 'lacl', etc.")
    ap.add_argument("--epochs",      type=int,   default=5,
                    help="Training epochs per phase (default 5; use 12 for exp3hi)")
    ap.add_argument("--n-train",     type=int,   default=64)
    ap.add_argument("--n-eval",      type=int,   default=64)
    ap.add_argument("--batch-sleep", type=float, default=None,
                    help="Sleep (seconds) between training batches — throttles "
                         "GPU/CPU load on shared hardware")
    ap.add_argument("--max-cpu-threads", type=int, default=None,
                    help="Limit PyTorch CPU thread count (e.g. 4 on a laptop)")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "mps", "cpu"],
                    help="Compute device. 'auto' picks CUDA > MPS > CPU.")
    ap.add_argument("--results-dir", default="results",
                    help="Directory for result JSON and log files")
    ap.add_argument("--hf-home", default=None,
                    help="Override HuggingFace cache directory (HF_HOME). "
                         "Useful to point at a fast disk or a shared cache.")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                    help="HuggingFace token for gated model downloads "
                         "(or set HF_TOKEN env var)")
    ap.add_argument("--workers", type=int, default=1,
                    help="Number of parallel job workers (one subprocess each). "
                         "Set to the number of available GPUs for multi-GPU runs. "
                         "Workers share the results dir; completed jobs are skipped "
                         "by ALL workers (no double work).")
    ap.add_argument("--shard", default=None,
                    help="k/N — run only jobs where index %% N == k. Lets N "
                         "separate processes split one queue without overlap.")
    ap.add_argument("--shard-block", action="store_true",
                    help="Contiguous block split (shard k gets jobs [k*sz:(k+1)*sz]) "
                         "instead of modulo. Keeps same-model jobs together so each "
                         "shard downloads only one model checkpoint.")
    ap.add_argument("--max-fail-retries", type=int, default=1,
                    help="Per-job retry attempts before marking as failed and moving on")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print commands without executing them")
    ap.add_argument("--list", action="store_true",
                    help="List all jobs in the selected experiment and exit")
    args = ap.parse_args()

    results = _results_dir(args.results_dir)
    jobs = jobs_for(args.exp)

    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        assert 0 <= k < n, f"bad --shard {args.shard}: need 0 <= k < N"
        if args.shard_block:
            sz = (len(jobs) + n - 1) // n
            jobs = jobs[k * sz:(k + 1) * sz]
        else:
            jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print(f"=== shard {k}/{n} (block={args.shard_block}): {len(jobs)} jobs ===")

    if args.list:
        for j in jobs:
            done = (results / f"{j.job_id}.json").exists()
            status = "[done]" if done else "[ -- ]"
            print(f"  {status}  {j.job_id}")
        return

    done_count = sum(1 for j in jobs if (results / f"{j.job_id}.json").exists())
    pending = len(jobs) - done_count
    print(f"=== {args.exp}: {len(jobs)} jobs, {done_count} done, {pending} to run ===")
    print(f"    results dir : {results.resolve()}")
    print(f"    device      : {args.device}")
    print(f"    workers     : {args.workers}")
    if args.hf_home:
        print(f"    HF_HOME     : {args.hf_home}")

    _write_progress(results, len(jobs), done_count, "start")

    failed = []

    if args.workers <= 1:
        # Sequential execution — simple, debuggable.
        for job in jobs:
            attempts = 0
            ok = False
            while attempts <= args.max_fail_retries and not ok:
                ok = run_job(job, args, results)
                attempts += 1
            if not ok:
                failed.append(job.job_id)
            done_count = sum(1 for j in jobs if (results / f"{j.job_id}.json").exists())
            _write_progress(results, len(jobs), done_count, "running", last=job.job_id)
    else:
        # Parallel execution via subprocesses. Each worker gets one job at a time
        # from a shared pool; completed jobs are skipped so workers don't collide.
        import dataclasses
        work_items = [
            (dataclasses.asdict(j), args, str(results))
            for j in jobs
            if not (results / f"{j.job_id}.json").exists()
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker, item): item[0]["job_id"]
                       for item in work_items}
            for fut in as_completed(futures):
                job_id = futures[fut]
                try:
                    _, ok = fut.result()
                except Exception as exc:
                    print(f"!!! EXCEPTION {job_id}: {exc}", flush=True)
                    ok = False
                if not ok:
                    failed.append(job_id)
                done_count = sum(1 for j in jobs if (results / f"{j.job_id}.json").exists())
                _write_progress(results, len(jobs), done_count, "running", last=job_id)
                print(f"    progress: {done_count}/{len(jobs)}", flush=True)

    done_count = sum(1 for j in jobs if (results / f"{j.job_id}.json").exists())
    _write_progress(results, len(jobs), done_count, "done", failed=failed)
    print(f"\n=== complete: {done_count}/{len(jobs)} done, {len(failed)} failed ===")
    if failed:
        print("failed jobs:", failed)


if __name__ == "__main__":
    main()
