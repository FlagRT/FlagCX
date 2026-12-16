"""Two-rank pre-training gate. Run under torchrun with an outer hard timeout.

Each rank journals its last unfinished operation *before* entering the backend.
A killed worker therefore cannot be mistaken for a successful empty run.
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import re
from time import perf_counter_ns

import torch
import torch.distributed as dist


def record(stream, event, **fields):
    stream.write(json.dumps({"event": event, **fields}) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def journal_failure(stream, exc, stage, metadata):
    # Backends sometimes emit absolute paths or hostnames. Store the error class
    # and numeric vendor code only; the private worker log retains the traceback.
    match = re.search(r"\berror\s+code\s*[=:]\s*(\d+)\b", str(exc), re.I)
    record(stream, "failed", stage=stage, error=type(exc).__name__,
           vendor_code=int(match[1]) if match else None, **metadata)


def run(output, backend):
    rank, local, size = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if size != 2 or local != rank or rank not in (0, 1):
        raise ValueError("Launch two local workers, one per device")
    output.mkdir(exist_ok=True, parents=True)
    with (output / f"rank-{rank}.jsonl").open("x") as log:
        device = torch.device("cpu" if backend == "gloo" else f"cuda:{local}")
        record(log, "start", backend=backend, device=str(device), rank=rank, torch=str(torch.__version__))
        if device.type != "cpu":
            if torch.cuda.device_count() != 2:
                raise ValueError("Expose only the two assigned accelerator devices")
            torch.cuda.set_device(local)
            record(log, "bound", chip=torch.cuda.get_device_name(local))
        record(log, "opening")
        try:
            dist.init_process_group(backend, timeout=timedelta(seconds=30))
        except Exception as exc:
            journal_failure(log, exc, "init", {})
            raise
        metadata = {}
        started = None
        stage = "prepare"
        try:
            seq = 0
            for n in (8, 2048):
                for repeat in range(5):
                    metadata, stage = dict(count=n, repeat=repeat), "prepare"
                    x = torch.full((n,), float(rank + repeat + 1), device=device)
                    peers = [torch.empty_like(x) for _ in range(2)]
                    for op in ("all_reduce", "all_gather"):
                        stage = "prepare"
                        metadata = dict(op=op, count=n, repeat=repeat, rank=rank,
                                        group="world", group_seq=seq, bytes=n * x.element_size())
                        seq += 1
                        if op == "all_reduce":
                            reduced = x.clone()
                        record(log, "enter", **metadata)
                        # Host call time only, not device execution time or bandwidth.
                        stage = "collective"
                        started = perf_counter_ns()
                        if op == "all_reduce":
                            dist.all_reduce(reduced)
                            elapsed = perf_counter_ns() - started
                            observed = [reduced]
                            expected = [2 * repeat + 3]
                        else:
                            dist.all_gather(peers, x)
                            elapsed = perf_counter_ns() - started
                            observed = peers
                            expected = [repeat + 1, repeat + 2]
                        started = None
                        metadata["host_duration_ns"] = elapsed
                        # Copy back: a successful enqueue is not a completed operation.
                        stage = "copy_or_check"
                        if not all(torch.equal(t.cpu(), torch.full((n,), float(v)))
                                   for t, v in zip(observed, expected)):
                            raise AssertionError(metadata)
                        record(log, "checked", error=None, **metadata)
        except Exception as exc:
            if started is not None:
                metadata["host_duration_ns"] = perf_counter_ns() - started
            journal_failure(log, exc, stage, metadata)
            raise
        finally:
            record(log, "closing")
            dist.destroy_process_group()
        record(log, "closed")


def verify(output, launcher_status=None):
    backends = []
    for rank in range(2):
        rows = [json.loads(s) for s in (output / f"rank-{rank}.jsonl").read_text().splitlines()]
        expected = [(e, op, n, i) for n in (8, 2048) for i in range(5)
                    for op in ("all_reduce", "all_gather") for e in ("enter", "checked")]
        if not rows or rows[0].get("event") != "start" or rows[0].get("rank") != rank:
            raise ValueError(f"rank {rank}: missing identity")
        backend = rows[0]["backend"]
        backends.append(backend)
        prefix = ["start", "opening"] if backend == "gloo" else ["start", "bound", "opening"]
        if (backend not in ("flagcx", "nccl", "gloo") or
                rows[0]["device"] != ("cpu" if backend == "gloo" else f"cuda:{rank}") or
                [r["event"] for r in rows] != prefix + [v[0] for v in expected] + ["closing", "closed"] or
                [(r["event"], r.get("op"), r.get("count"), r.get("repeat")) for r in rows
                 if r["event"] in ("enter", "checked")] != expected):
            raise ValueError(f"rank {rank}: incomplete or inconsistent run; last event={rows[-1]}")
    if backends[0] != backends[1]:
        raise ValueError("rank backends differ")
    if launcher_status is not None and launcher_status != 0:
        raise ValueError(f"numeric journals complete, but launcher exited {launcher_status}")
    return {"backend": backends[0], "ranks": 2, "checks_per_rank": 20,
            "launcher_exit_verified": launcher_status == 0,
            "scope": "host control only" if backends[0] == "gloo" else "collectives only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--launcher-status", type=int, help="actual torchrun exit status; use with --verify")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backend", choices=("flagcx", "nccl", "gloo"))
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.launcher_status is not None and not args.verify:
        parser.error("--launcher-status requires --verify")
    if args.verify:
        print(json.dumps(verify(args.output, args.launcher_status)))
    else:
        run(args.output, args.backend)
