# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "kron-fm @ git+https://github.com/antonkulaga/kron-fm@2a72a358dd525bdbe70eb3f9127b7e773f312d69",
#   "onnx==1.23.2",
#   "onnxruntime==1.31.1",
#   "huggingface_hub>=0.34",
#   "numpy>=2.0",
# ]
# ///
"""Can the KronLSTM face-age student train on this GPU, and how fast? One timed optimiser step, before any training.

Builds the student of ``kronvit_latency.py`` and trains it on random faces against random targets shaped as the
distillation's will be (an age, and the teacher's pooled feature of ``--teacher-dim`` through a projection that is
dropped for the phone), with AdamW and bf16 or fp32 autocast. It first checks that kron-fm's training path (its
Triton kernels) agrees with the CPU step-by-step scan the ONNX export uses, then times ``--steps`` steps after
``--warmup`` and reports images per second, peak memory and whether every gradient was finite. It refuses when the
paths disagree beyond ``PATH_TOL``, or a gradient is not finite (in fp16, when the loss scaler skipped more steps than
the warm-up, as it skips an overflowing step by design). On an RTX 2080 Ti (sm75) the fp32 backward kernel needs more
shared memory than the card has, even at 64-wide heads (job 6840459): train in bf16 there. Random data measure the machine, never the model.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

PATH_TOL = 2e-3       # the chunked Triton kernels in fp32 against the naive recurrence; kron_ppg's parity checks
HERE = Path(__file__).parent


def latency_module():
    spec = importlib.util.spec_from_file_location("kronvit_latency", HERE / "kronvit_latency.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kronvit_latency"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=704)
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--stem", default="conv", choices=("linear", "conv"))
    ap.add_argument("--scan", default="raster", choices=("raster", "axial"))
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--teacher-dim", type=int, default=1024, help="DINOv3 ViT-L's pooled feature")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: kron-fm's training kernels run on a GPU only")
    torch.cuda.init()
    kl = latency_module()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = kl.KronViT(args.layers, args.width, args.heads, args.ff, args.patch, args.stem, args.scan)

    # The training path against the export's path, one face, fp32, before the model moves.
    x1 = torch.rand(1, 3, kl.SIDE, kl.SIDE, generator=torch.Generator().manual_seed(1))
    model.eval()
    with torch.no_grad():
        cpu = kl.Graph(model, 0)(x1)
        gpu = model.to(dev)(x1.to(dev)).cpu()
    path_diff = float((cpu - gpu).abs().max())
    if not path_diff <= PATH_TOL:
        raise SystemExit(f"kron-fm's GPU path differs from the CPU scan by {path_diff:.2e} > {PATH_TOL}")

    proj = nn.Linear(args.width, args.teacher_dim).to(dev)
    model.train()
    opt = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=1e-4)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    scaler = torch.amp.GradScaler(enabled=args.dtype == "fp16")
    x = torch.rand(args.batch, 3, kl.SIDE, kl.SIDE, device=dev)
    age_t = torch.rand(args.batch, 1, device=dev) * 80
    feat_t = torch.randn(args.batch, args.teacher_dim, device=dev)
    finite, times, skipped = True, [], 0
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.warmup + args.steps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=dtype, enabled=args.dtype != "fp32"):
            f = model.features(x)
            loss = nn.functional.l1_loss(model.head(f).float(), age_t) + nn.functional.mse_loss(proj(f).float(), feat_t)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grads = [p.grad for p in list(model.parameters()) + list(proj.parameters()) if p.grad is not None]
        ok = all(bool(torch.isfinite(g).all()) for g in grads)
        if args.dtype == "fp16":
            skipped += not ok           # the loss scaler skips such a step and lowers its scale, by design
        else:
            finite &= ok
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        if step >= args.warmup:
            times.append(time.perf_counter() - t)
    if not finite:
        raise SystemExit("a gradient was not finite")
    if skipped > args.warmup:
        raise SystemExit(f"fp16: the loss scaler skipped {skipped} of {args.warmup + args.steps} steps, more than the "
                         f"{args.warmup} warm-up steps it may spend finding its scale")
    step_s = sorted(times)[len(times) // 2]
    report = {"what": "one optimiser step of the KronLSTM face-age student, random data",
              "gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
              "student": {"layers": args.layers, "width": args.width, "heads": args.heads, "ff": args.ff,
                          "patch": args.patch, "stem": args.stem, "scan": args.scan,
                          "params": sum(p.numel() for p in model.parameters())},
              "batch": args.batch, "dtype": args.dtype, "teacher_dim": args.teacher_dim,
              "gpu_vs_cpu_scan_max_abs_diff": path_diff, "grads_finite": finite, "fp16_skipped_steps": skipped,
              "median_step_s": round(step_s, 4), "images_per_s": round(args.batch / step_s, 1),
              "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
              "epoch_400k_faces_min": round(400_000 / (args.batch / step_s) / 60, 1)}
    (args.out / "step.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
