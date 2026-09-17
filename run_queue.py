"""Idempotent job runner for the H2 experiment program.

Reads the manifest in experiments.py, runs every job whose result file does not
yet exist. Because completion is defined by the presence of
results/<job_id>.json, this is fully resumable: kill it at any point and
rerun — finished jobs are skipped instantly.

A heartbeat file (queue_heartbeat.json) is rewritten before and after every job
so the local watchdog (watchdog.py) can tell "healthy vs stalled".

Usage:
    python3 run_queue.py --exp all       # or any experiment block name
    python3 run_queue.py --exp exp4 --results-dir my_results/
"""

from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

from experiments import jobs_for, Job

HERE      = Path(__file__).parent
HEARTBEAT = HERE / "queue_heartbeat.json"


def _now() -> float:
    return time.time()


def write_heartbeat(results: Path, **kw):
    kw["ts"] = _now()
    HEARTBEAT.write_text(json.dumps(kw))


def run_job(job: Job, args, results: Path) -> bool:
    """Run one job. Returns True on success (result file present afterwards)."""
    out = results / f"{job.job_id}.json"
    if out.exists():
        return True   # already done — resume skip

    script = getattr(job, "script", "vlm_pilot.py")
    # Replace the hardcoded 'results/' path in to_cli() with our results dir.
    cli = job.to_cli()
    new_cli: list[str] = []
    skip_next = False
    for tok in cli:
        if skip_next:
            new_cli.append(str(out))
            skip_next = False
            continue
        if tok == "--out":
            new_cli.append(tok)
            skip_next = True
        else:
            new_cli.append(tok)

    cmd = [sys.executable, script, *new_cli,
           "--epochs", str(args.epochs)]
    # Every script that sizes its own train/eval sets MUST be given the queue's
    # sizes explicitly. Leaving a script off this list makes it fall back to its
    # OWN argparse defaults, which differ per script (cl_laro2 48/36,
    # cka_drift/logit_lens 32) and silently produces results that are not
    # comparable to the rest of the paper (all of which is 64/64).
    #
    # This bit us on 2026-07-27: cl_laro2.py was omitted, so new baseline runs
    # were scored on 36 items/domain while the LARO cells they were compared
    # against used 64 -- manufacturing a spurious "naive (0.858) beats LARO
    # (0.809)" gap on qwen2vl7b. An allowlist is used instead of the previous
    # exclusion list so that adding a new script fails loudly (wrong n) rather
    # than silently inheriting a foreign default.
    #
    # act_patch.py is excluded ON PURPOSE: it sizes its eval set from --n-pairs,
    # and accepts-but-ignores --n-eval.
    SIZED_BY_QUEUE = ("vlm_pilot.py", "transfer_pilot.py", "cl_baselines.py",
                      "cl_extended.py", "cl_laro2.py", "cka_drift.py",
                      "logit_lens.py")
    if script in SIZED_BY_QUEUE:
        cmd += ["--n-train", str(args.n_train), "--n-eval", str(args.n_eval)]
    if args.batch_sleep is not None:
        cmd += ["--batch-sleep", str(args.batch_sleep)]

    log = results / f"{job.job_id}.log"
    write_heartbeat(results, state="running", job=job.job_id, cmd=" ".join(cmd))
    print(f"\n>>> {job.job_id}", flush=True)
    with log.open("w") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)

    ok = (proc.returncode == 0 and out.exists())
    if ok:
        write_heartbeat(results, state="job_done", job=job.job_id)
    else:
        write_heartbeat(results, state="job_failed", job=job.job_id,
                        rc=proc.returncode)
        print(f"!!! FAILED {job.job_id} rc={proc.returncode} — see {log.name}",
              flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all",
                    choices=["exp1", "exp3", "exp3hi", "exp3hipilot", "exp3hiS",
                             "exp3hilv", "exp3hiq25", "exp3hilntail", "x2x2b",
                             "coexLN", "coexQ25", "exp4mmfix", "rankpilot", "xfer",
                             "xfermodels", "xfereco", "xfergrad", "exp2gen",
                             "exp2gen2", "exp1b", "exp4", "realvqa", "modelpilot",
                             "exp4mm", "xfer2x2mm", "layerloc", "cka", "clbase",
                             "dspilot", "matrix", "logitlens", "actpatch", "xfer2x2",
                             "newfampilot", "newfamfunnel", "newfamexp4", "newfam2x2",
                             "newfamlayerloc", "newfamclbase", "clbaseloc", "coexist",
                             "sequence", "lacl", "clbreadth", "clbfix", "coex5",
                             "laclk32", "clfin", "clfinb", "laro", "larob", "laro2",
                             "laro2n", "laro2nb", "laro2r", "cleanfp", "clean4b",
                             "exp4vs", "tfbackfill", "scaleconn", "matchbudget", "tfprobe", "failfix", "realcap", "realcap2",
                             "all"])
    ap.add_argument("--epochs",  type=int, default=5)
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-eval",  type=int, default=64)
    ap.add_argument("--batch-sleep", type=float, default=None)
    ap.add_argument("--results-dir", default="results",
                    help="Directory for result JSON and log files")
    ap.add_argument("--max-fail-retries", type=int, default=1,
                    help="per-job in-process retries before moving on")
    ap.add_argument("--shard", default=None,
                    help="k/N — run only jobs where index %% N == k, so N "
                         "processes split one queue for ~N× throughput. Each "
                         "shard still skips any job whose result exists (resume "
                         "+ idempotent), so shards never collide and a re-run "
                         "with no --shard mops up stragglers.")
    ap.add_argument("--shard-block", action="store_true",
                    help="contiguous block split instead of modulo: shard k gets "
                         "jobs [k*sz:(k+1)*sz]. Keeps same-model jobs together so "
                         "each shard downloads ONE model.")
    args = ap.parse_args()

    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)

    jobs = jobs_for(args.exp)
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        assert 0 <= k < n, f"bad --shard {args.shard}: need 0<=k<N"
        if args.shard_block:
            sz = (len(jobs) + n - 1) // n
            jobs = jobs[k * sz:(k + 1) * sz]
        else:
            jobs = [j for i, j in enumerate(jobs) if i % n == k]
        print(f"=== shard {k}/{n} (block={args.shard_block}): "
              f"{len(jobs)} of this queue's jobs ===", flush=True)
    done = sum(1 for j in jobs if (results / f"{j.job_id}.json").exists())
    print(f"=== queue: {len(jobs)} jobs, {done} already done, "
          f"{len(jobs)-done} to run ===", flush=True)
    write_heartbeat(results, state="start", total=len(jobs), done=done)

    failed = []
    for i, job in enumerate(jobs):
        attempts = 0
        ok = False
        while attempts <= args.max_fail_retries and not ok:
            ok = run_job(job, args, results)
            attempts += 1
        if not ok:
            failed.append(job.job_id)
        done = sum(1 for j in jobs if (results / f"{j.job_id}.json").exists())
        print(f"    progress: {done}/{len(jobs)}", flush=True)

    write_heartbeat(results, state="all_done", total=len(jobs), done=done,
                    failed=failed)
    print(f"\n=== queue complete: {done}/{len(jobs)} done, "
          f"{len(failed)} failed ===", flush=True)
    if failed:
        print("failed:", failed, flush=True)

    # Write a completion sentinel so the local watchdog can stop relaunching.
    sentinel = results / "_QUEUE_DONE.json"
    sentinel.write_text(json.dumps(
        {"total": len(jobs), "done": done, "failed": failed, "ts": _now()}))


if __name__ == "__main__":
    main()
