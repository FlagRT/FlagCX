"""Check the DP gradient-reduce / alternating owner broadcast sequence.

torchrun --standalone --nproc-per-node=2 THIS.py --backend flagcx --out NEW_DIR
Run with a bounded outer timeout. Gloo is a host-only control. No model data.
"""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


def run(a):
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["LOCAL_RANK"]) != rank:
        raise ValueError("two local processes required")
    torch.set_num_threads(2)
    if a.backend == "flagcx":
        import torch_npu  # noqa: F401
        import flagcx

        if torch.npu.device_count() != 2:
            raise ValueError("isolate exactly two devices")
        torch.npu.set_device(rank)
        dev = torch.device("npu", rank)
        chip = torch.npu.get_device_name(rank)
        so = next(Path(flagcx.__file__).parent.glob("_C*.so"))
        extension = hashlib.sha256(so.read_bytes()).hexdigest()
    else:
        dev, chip, extension = torch.device("cpu"), "CPU", None
    dist.init_process_group(a.backend, timeout=timedelta(seconds=90))
    result = []
    try:
        # Real training splits tensors at 8 Mi elements. Cover an uneven tail
        # and the single-element tensors used for loss and timing.
        for index, size in enumerate((1, 4097, (8 << 20) + 17)):
            owner = index % 2
            digest = hashlib.sha256()
            for start in range(0, size, 8 << 20):
                n = min(8 << 20, size - start)
                base = (torch.arange(start, start + n, dtype=torch.int32) % 101).float()
                grad = (base + 2 * rank).to(dev)
                dist.all_reduce(grad)
                grad.mul_(0.5)
                torch.testing.assert_close(grad.cpu(), base + 1, rtol=0, atol=0)
                # Imitate an FP32 CPU-owner update, cast to the BF16 working
                # weight and publish it. The non-owner starts with a sentinel.
                updated = (
                    (grad.cpu() * 0.5 + owner).bfloat16().to(dev)
                    if rank == owner
                    else torch.full((n,), -7.0, dtype=torch.bfloat16, device=dev)
                )
                dist.broadcast(updated, src=owner)
                expected = ((base + 1) * 0.5 + owner).bfloat16()
                actual = updated.cpu()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                digest.update(actual.view(torch.uint8).numpy())
            result.append(
                dict(elements=size, owner=owner, weight_sha256=digest.hexdigest())
            )
        slow_rank = torch.tensor([rank + 1.0], device=dev)
        dist.all_reduce(slow_rank, op=dist.ReduceOp.MAX)
        assert slow_rank.item() == 2.0
    finally:
        dist.destroy_process_group()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / f"rank-{rank}.json").open("x") as f:
        json.dump(
            dict(
                rank=rank,
                backend=a.backend,
                chip=chip,
                extension_sha256=extension,
                sums_and_broadcasts=result,
                max_reduce=2,
                closed=True,
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("gloo", "flagcx"), required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
