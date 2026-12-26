# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "kron-fm @ git+https://github.com/antonkulaga/kron-fm@2a72a358dd525bdbe70eb3f9127b7e773f312d69",
#   "onnx==1.23.2",
#   "onnxscript",
#   "onnxruntime==1.31.1",
#   "huggingface_hub>=0.34",
#   "numpy>=2.0",
# ]
# ///
"""How fast would a KronLSTM face-age model run, before any training? (the owner's question, 2026-12-12)

Builds the Vision-LSTM-style student kron-fm/astra proposed, with random weights: a stride-16 patch projection of a
224 x 224 face (14 x 14 = 196 patches), learned 2-D positions, ``--layers`` kron-fm ``KronLSTMBlock`` layers that
read the patches in raster order and its reverse in turn (the flip undone after each reversed layer), a final
RMSNorm, a mean pool and an age head. Each layer's KronLSTM goes through kron-fm's CPU paths, ``PlainKronMixer``
(step by step) or ``ChunkedKronMixer`` (``--chunk`` steps at a time), and is exported to ONNX.

For each export it reports the graph's size and nodes, its largest difference from the same PyTorch model (the
export is refused above ``TOL``), cold load and warm latency (median of ``--runs``) in ONNX Runtime on
``--threads`` threads, beside the published ConvNeXt-tiny face-age model timed the same way on the same machine.
Random weights give the speed only, never an age. CPU numbers on a cluster node rank the graphs; they do not
predict a phone's milliseconds.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from onnx_export import OPSET, export as export_onnx  # noqa: E402

TOL = 1e-4
SIDE, PATCH = 224, 16
CONVNEXT_REPO, CONVNEXT_FILE = "GlucoseDao/face-age-dinov3", "faceage_dinov3.onnx"


class KronViT(nn.Module):
    """Patches -> positions -> KronLSTM layers in turning scan orders -> norm -> mean pool -> age.

    ``scan`` "raster": every layer reads all the patches as one line, raster order and its reverse in turn (196 or 49
    steps). "axial" (kron-fm/astra's suggestion): every layer reads each row, or each column, of the patch grid as a
    line of its own from zero memory, the lines side by side in the batch, turning left to right, top to bottom, right
    to left, bottom to top (14 or 7 steps).
    """

    def __init__(self, layers: int, width: int, heads: int, ff: int, patch: int = PATCH, stem: str = "linear",
                 scan: str = "raster") -> None:
        super().__init__()
        if scan not in ("raster", "axial", "axial-rev"):
            raise ValueError(f"scan must be raster, axial or axial-rev, got {scan!r}")
        self.scan, self.side = scan, SIDE // patch
        from kron_core.blocks import KronLSTMBlock
        if patch not in (8, 16, 32):
            raise ValueError(f"patch must be 8, 16 or 32, got {patch}")
        n = (SIDE // patch) ** 2
        if stem == "linear":            # ViT's patch projection
            self.embed = nn.Conv2d(3, width, patch, stride=patch)
        elif stem == "conv":            # a small CNN front end: 3 x 3 convolutions, each halving the side
            chans, layers_ = [3, 32, 64, 128, 256, 256][:patch.bit_length()], []
            chans[-1] = width
            for a, b in zip(chans, chans[1:]):
                layers_ += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GELU()]
            self.embed = nn.Sequential(*layers_[:-1])
        else:
            raise ValueError(f"stem must be linear or conv, got {stem!r}")
        self.pos = nn.Parameter(torch.randn(1, n, width) * 0.02)
        self.blocks = nn.ModuleList(KronLSTMBlock(width, heads, ff, 0.0, i) for i in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.head = nn.Linear(width, 1)

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        """The pooled feature through kron-fm's own (Triton, CUDA-only) layers: the training path."""
        h = self.embed(pixels).flatten(2).transpose(1, 2) + self.pos
        for i, blk in enumerate(self.blocks):
            h = self.unlines(blk(self.lines(h, i), None), i, h.size(0))
        return self.norm(h).mean(1)

    def lines(self, h: torch.Tensor, i: int) -> torch.Tensor:
        """``h`` (N, n, D) in raster order -> the lines layer ``i`` reads, (N', L, D), each in its reading order."""
        if self.scan == "raster":
            return h.flip(1) if i % 2 else h
        g, d, k = self.side, h.size(-1), self.direction(i)
        grid = h.reshape(-1, g, g, d)
        if k in (1, 3):
            grid = grid.transpose(1, 2)                 # columns become rows
        x = grid.reshape(-1, g, d)
        return x.flip(1) if k in (2, 3) else x

    def direction(self, i: int) -> int:
        """Layer ``i``'s axial direction: 0 left to right, 1 top to bottom, 2 right to left, 3 bottom to top; "axial"
        turns through them in that order, "axial-rev" in the reverse one (3, 2, 1, 0), so its last layer reads left
        to right."""
        return 3 - i % 4 if self.scan == "axial-rev" else i % 4

    def unlines(self, x: torch.Tensor, i: int, batch: int) -> torch.Tensor:
        """The inverse of :meth:`lines`: back to (N, n, D) in raster order."""
        if self.scan == "raster":
            return x.flip(1) if i % 2 else x
        g, d, k = self.side, x.size(-1), self.direction(i)
        if k in (2, 3):
            x = x.flip(1)
        grid = x.reshape(batch, g, g, d)
        if k in (1, 3):
            grid = grid.transpose(1, 2)
        return grid.reshape(batch, g * g, d)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(pixels))


def mixers(model: KronViT, chunk: int) -> nn.ModuleList:
    from kron_core.onnx import ChunkedKronMixer, PlainKronMixer
    if chunk:
        return nn.ModuleList(ChunkedKronMixer(b.mixer, chunk) for b in model.blocks)
    return nn.ModuleList(PlainKronMixer(b.mixer) for b in model.blocks)


class Graph(nn.Module):
    """``pixels`` [N, 3, 224, 224] in 0..1 -> ``age_years`` [N, 1], every layer from zero memory."""

    def __init__(self, model: KronViT, chunk: int) -> None:
        super().__init__()
        self.model, self.chunk = model, chunk
        self.mix = mixers(model, chunk)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        from kron_core.onnx import rms
        m = self.model
        h = m.embed(pixels).flatten(2).transpose(1, 2) + m.pos          # (N, 196, D), raster order
        batch = h.size(0)
        for i, (blk, mixer) in enumerate(zip(m.blocks, self.mix, strict=True)):
            layer = blk.mixer
            x = m.lines(rms(blk.mixer_norm, h), i)
            rec = x.new_zeros(x.size(0), layer.num_heads, layer.k_head_dim, layer.v_head_dim)
            conv = x.new_zeros(x.size(0), 2 * layer.key_dim + layer.value_dim, int(layer.qkv_conv1d.kernel_size[0]))
            mixed = mixer(x, rec, conv)[0] if self.chunk else mixer(x, None, rec, conv)[0]
            h = h + m.unlines(mixed, i, batch)
            h = h + blk.mlp(rms(blk.mlp_norm, h))
        return m.head(rms(m.norm, h).mean(1))


def ort_session(path: Path, threads: int):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    t = time.perf_counter()
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return sess, time.perf_counter() - t


def timing(path: Path, x: np.ndarray, threads: int, runs: int) -> dict:
    import onnx
    sess, load = ort_session(path, threads)
    feed = {sess.get_inputs()[0].name: x}
    t = time.perf_counter()
    first = sess.run(None, feed)[0]
    cold = time.perf_counter() - t
    warm = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, feed)
        warm.append(time.perf_counter() - t)
    graph = onnx.load(str(path), load_external_data=False)
    return {"file": path.name, "mb": round(path.stat().st_size / 2**20, 2), "nodes": len(graph.graph.node),
            "load_s": round(load, 3), "first_run_ms": round(cold * 1e3, 1),
            "warm_median_ms": round(statistics.median(warm) * 1e3, 1),
            "warm_min_ms": round(min(warm) * 1e3, 1), "warm_max_ms": round(max(warm) * 1e3, 1),
            "output": first}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=704)
    ap.add_argument("--patch", type=int, default=PATCH, help="stride of the patches: 16 gives 196, 32 gives 49")
    ap.add_argument("--stem", default="linear", choices=("linear", "conv"))
    ap.add_argument("--scan", default="raster", choices=("raster", "axial", "axial-rev"))
    ap.add_argument("--chunks", default="0,4", help="0 = PlainKronMixer, N = ChunkedKronMixer(N)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=11)
    ap.add_argument("--opset", type=int, default=OPSET,
                    help="the exporter writes 18 without down-converting; asking for less can fail")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = KronViT(args.layers, args.width, args.heads, args.ff, args.patch, args.stem,
                    args.scan).eval()
    stack = sum(p.numel() for p in model.blocks.parameters())
    total = sum(p.numel() for p in model.parameters())
    x = torch.rand(1, 3, SIDE, SIDE, generator=torch.Generator().manual_seed(args.seed + 1))
    with torch.no_grad():
        reference = Graph(model, 0)(x).numpy()     # the step-by-step recurrence, the layer's own naive reading
    rows = []
    for chunk in (int(c) for c in args.chunks.split(",")):
        path = args.out / f"kronvit_{'plain' if not chunk else f'chunk{chunk}'}.onnx"
        graph = Graph(model, chunk).eval()
        t = time.perf_counter()
        export_onnx(graph, x, path, input_names=["pixels"], output_names=["age_years"], opset=args.opset)
        export_and_check_s = time.perf_counter() - t
        row = timing(path, x.numpy(), args.threads, args.runs)
        diff = float(np.abs(row.pop("output") - reference).max())
        if diff > TOL:
            raise SystemExit(f"{path.name}: ONNX differs from the PyTorch scan by {diff:.2e} > {TOL}")
        rows.append({"model": f"KronViT {'plain' if not chunk else f'chunked({chunk})'}",
                     "export_and_check_s": round(export_and_check_s, 1),
                     "max_abs_diff_vs_torch": diff, **row})
    from huggingface_hub import hf_hub_download, list_repo_files
    if CONVNEXT_FILE not in list_repo_files(CONVNEXT_REPO):
        raise SystemExit(f"{CONVNEXT_REPO} has no {CONVNEXT_FILE}: {list_repo_files(CONVNEXT_REPO)}")
    ref = timing(Path(hf_hub_download(CONVNEXT_REPO, CONVNEXT_FILE)), x.numpy(), args.threads, args.runs)
    ref.pop("output")
    rows.append({"model": "ConvNeXt-tiny (published face-age-dinov3)", **ref})
    report = {"what": "warm and cold ONNX Runtime CPU latency, random weights, one 224x224 face; "
                      "export_and_check_s covers writing the file and checking it against the module, "
                      "which is not comparable with the export_s of runs before 26 December",
              "student": {"layers": args.layers, "width": args.width, "heads": args.heads, "ff": args.ff,
                          "patches": (SIDE // args.patch) ** 2, "patch": args.patch, "stem": args.stem, "scan": args.scan,
                          "stack_params": stack, "total_params": total},
              "threads": args.threads, "runs": args.runs, "opset": args.opset, "rows": rows}
    (args.out / "latency.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
