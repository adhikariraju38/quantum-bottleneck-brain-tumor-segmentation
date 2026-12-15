"""Command line entry point; the training notebooks start the SECOND T4 with it:

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=<root>/code python -m qk.cli queue --plan E1_seeds --part 1/2 --deadline <unix>
    python -m qk.cli status --plan E1_seeds
"""
import argparse
import json
import os
import sys
import time


def _part(s):
    i, n = s.split("/")
    return int(i), int(n)


def main(argv=None):
    ap = argparse.ArgumentParser("qk.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue")
    q.add_argument("--plan", required=True)
    q.add_argument("--part", default="0/1", type=_part)
    q.add_argument("--deadline", type=float, default=None)
    q.add_argument("--hours", type=float, default=None)
    q.add_argument("--smoke", action="store_true")
    q.add_argument("--max-runs", type=int, default=None)
    s = sub.add_parser("status")
    s.add_argument("--plan", required=True)
    a = ap.parse_args(argv)

    from . import env
    env.init()
    print(f"[cli] {a.cmd} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(all)')}", flush=True)
    if a.cmd == "queue":
        from . import queue
        deadline = a.deadline or (time.time() + a.hours * 3600 if a.hours else None)
        queue.run_plan(a.plan, a.part, deadline=deadline, smoke=a.smoke, max_runs=a.max_runs)
    elif a.cmd == "status":
        from . import queue
        for r in queue.table(a.plan):
            print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
