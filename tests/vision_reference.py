"""NemoChonk vision reference (NumPy only). No GPU access unless --library is set.

Run from the repository root with a local consolidated checkpoint:
    python3 -B tests/vision_reference.py --model "$MODEL"
    nvcc --default-stream=per-thread -std=c++17 -O3 -arch=sm_121a -shared \
        -Xcompiler -fPIC cuda/test_vision.cu -lcublas -o "$TMPDIR/vision.so"
    python3 -B tests/vision_reference.py --model "$MODEL" --library "$TMPDIR/vision.so"
"""

import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path

for var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[var] = "4"

import numpy as np

MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
    / "snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
)
D, FF, HEADS, LAYERS, OUT = 2048, 6144, 16, 30, 3072


def layout():
    """Names and shapes in the byte-offset ABI order, independent of file order."""
    yield "vision_encoder.patch_conv", (D, 3, 14, 14)
    yield "vision_encoder.ln_pre", (D,)
    for i in range(LAYERS):
        prefix = f"vision_encoder.transformer.layers.{i}."
        yield prefix + "attention_norm", (D,)
        for projection in ("wq", "wk", "wv", "wo"):
            yield prefix + "attention." + projection, (D, D)
        yield prefix + "ffn_norm", (D,)
        yield prefix + "feed_forward.w1", (FF, D)
        yield prefix + "feed_forward.w2", (D, FF)
        yield prefix + "feed_forward.w3", (FF, D)
    yield "pre_mm_projector_norm", (D,)
    yield "patch_merger.merging_layer", (D, 4 * D)
    yield "vision_language_adapter.w_in", (OUT, D)
    yield "vision_language_adapter.w_out", (OUT, OUT)


class Weights:
    """Read one tensor at a time; don't map the language model or retain the tower."""

    def __init__(self, model):
        params = json.loads((model / "params.json").read_text())
        config = params["vision_encoder"]
        expected = {
            "num_hidden_layers": LAYERS,
            "hidden_size": D,
            "intermediate_size": FF,
            "num_attention_heads": HEADS,
            "num_channels": 3,
            "patch_size": 14,
            "rope_theta": 10000,
            "spatial_merge_size": 2,
            "mm_projector_id": "patch_merge",
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        }
        if params["dim"] != OUT or any(config[k] != v for k, v in expected.items()):
            raise ValueError("unexpected vision configuration")
        self.tensors = {}
        shapes = dict(layout())
        for shard in sorted(model.glob("consolidated-*.safetensors")):
            with shard.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                if not 2 <= size <= 100_000_000:
                    raise ValueError("invalid safetensors header")
                header = json.loads(f.read(size))
            for name, shape in shapes.items():
                t = header.get(name + ".weight")
                if t is None:
                    continue
                start, end = t["data_offsets"]
                if (
                    name in self.tensors
                    or t["dtype"] != "BF16"
                    or tuple(t["shape"]) != shape
                    or start < 0
                    or end - start != 2 * math.prod(shape)
                ):
                    raise ValueError(f"invalid tensor {name}")
                self.tensors[name] = (shard, 8 + size + start, shape)
        if self.tensors.keys() != shapes.keys():
            raise ValueError(f"missing tensors: {shapes.keys() - self.tensors.keys()}")

    def raw(self, name):
        path, offset, shape = self.tensors[name]
        return np.fromfile(
            path, dtype="<u2", offset=offset, count=math.prod(shape)
        ).reshape(shape)

    def __call__(self, name):
        return expand(self.raw(name))


def expand(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def bf(x):
    """Round FP32 to nearest BF16, breaking ties to even, then use FP32 arithmetic."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def pixels(width=84, height=56):
    c, y, x = np.indices((3, height, width))
    rgb = (x * (c + 1) + y * (3 - c) + 71 * c + 97 * ((x // 23 + y // 19) % 2)) % 256
    return (rgb.astype(np.float32) - 127.5) / 64


def rms(x, weight):
    scale = 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    return bf(bf(x * scale) * weight)


def rotary(rows, cols):
    # Consolidated Pixtral uses adjacent complex pairs. Even frequencies
    # belong to y, odd frequencies to x, concatenated in that order.
    dim = D // HEADS
    freq = 1 / (10000 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    y, x = np.indices((rows, cols), dtype=np.float32)
    phase = np.hstack((np.outer(y, freq[::2]), np.outer(x, freq[1::2])))
    return np.exp(1j * phase)


def attention(x, rotations, weight, prefix):
    def project(key):
        a = bf(x @ weight(prefix + "attention." + key).T)
        heads = a.reshape(len(x), HEADS, -1).transpose(1, 0, 2)
        if key == "wv":
            return heads
        z = heads.view(np.complex64) * rotations
        return bf(z.view(np.float32))

    q, k, v = map(project, ("wq", "wk", "wv"))
    scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(q.shape[-1])
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    mixed = bf(bf(p / p.sum(axis=-1, keepdims=True)) @ v)
    return bf(
        mixed.transpose(1, 0, 2).reshape(len(x), D) @ weight(prefix + "attention.wo").T
    )


def encode(image, weight, layers=LAYERS):
    _, height, width = image.shape
    rows, cols = height // 14, width // 14
    patches = image.reshape(3, rows, 14, cols, 14).transpose(1, 3, 0, 2, 4)
    conv = weight("vision_encoder.patch_conv").reshape(D, -1)
    x = bf(bf(patches.reshape(rows * cols, -1)) @ conv.T)
    x = rms(x, weight("vision_encoder.ln_pre"))
    rotations = rotary(rows, cols)
    for i in range(layers):
        prefix = f"vision_encoder.transformer.layers.{i}."
        norm = rms(x, weight(prefix + "attention_norm"))
        x = bf(x + attention(norm, rotations, weight, prefix))
        norm = rms(x, weight(prefix + "ffn_norm"))
        gate = bf(norm @ weight(prefix + "feed_forward.w1").T)
        up = bf(norm @ weight(prefix + "feed_forward.w3").T)
        with np.errstate(over="ignore"):
            hidden = bf(bf(gate / (1 + np.exp(-gate))) * up)
        x = bf(x + bf(hidden @ weight(prefix + "feed_forward.w2").T))
        if i == 0:
            first = x
    return first, x.reshape(rows, cols, D)


def reference(image, weight):
    first, x = encode(image, weight)
    # Unfold in channel, dy, dx order, keeping the merged grid in row order.
    x = rms(x, weight("pre_mm_projector_norm"))
    windows = np.lib.stride_tricks.sliding_window_view(x, (2, 2), axis=(0, 1))[::2, ::2]
    x = bf(windows.reshape(-1, D * 4) @ weight("patch_merger.merging_layer").T)
    x = bf(x @ weight("vision_language_adapter.w_in").T)
    x = bf(0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))))
    return first, bf(x @ weight("vision_language_adapter.w_out").T)


def compare(name, expected, actual, min_cos, max_rel):
    norm = np.linalg.norm(expected, axis=1)
    other = np.linalg.norm(actual, axis=1)
    if not np.all(np.isfinite(other) & (other > 0)):
        raise AssertionError(f"{name}: nonfinite or zero row")
    cos = np.sum(expected * actual, axis=1) / (norm * other)
    rel = np.linalg.norm(expected - actual, axis=1) / norm
    print(f"{name}: min cosine={cos.min():.7f}, max relative L2={rel.max():.7f}")
    if not np.all((cos >= min_cos) & (rel <= max_rel)):
        raise AssertionError(
            f"{name}: worst rows cosine={cos.argmin()}, relative L2={rel.argmax()}"
        )


def check_gpu(path, weight, cases, fused):
    lib = ct.CDLL(str(path.resolve()))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.nc_vision_open.argtypes = [ct.POINTER(ptr), size, ptr, ct.c_bool]
    lib.nc_vision_copy.argtypes = [ptr, size, ptr, size]
    lib.nc_vision_close.argtypes = [ptr]
    lib.nc_vision_close.restype = None
    for fn in (lib.nc_vision_encode, lib.nc_test_vision_first):
        fn.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ptr]
    for fn in (
        lib.nc_vision_open,
        lib.nc_vision_copy,
        lib.nc_vision_encode,
        lib.nc_test_vision_first,
    ):
        fn.restype = ct.c_char_p

    def check(error):
        if error is not None:
            raise RuntimeError(error.decode())

    # Scatter in shard order, with ABI offsets indexed by projection order.
    offsets = {}
    total = 0
    for key in sorted(weight.tensors, key=weight.tensors.get):
        offsets[key] = total
        total += 2 * math.prod(weight.tensors[key][2])
    table = np.array([offsets[k] for k, _ in layout()], np.uint64)
    ctx = ptr()
    try:
        if (
            lib.nc_vision_open(ct.byref(ctx), total - 1, table.ctypes.data, fused) is None
            or ctx.value
        ):
            raise AssertionError("accepted truncated weight storage")
        check(lib.nc_vision_open(ct.byref(ctx), total, table.ctypes.data, fused))
        table.fill(0)  # open must have copied the offsets
        if lib.nc_vision_copy(ctx, total, table.ctypes.data, 1) is None:
            raise AssertionError("accepted out-of-range copy")
        for key, offset in offsets.items():
            raw = weight.raw(key)
            check(lib.nc_vision_copy(ctx, offset, raw.ctypes.data, raw.nbytes))
        invalid = np.zeros((3, 28, 1568), np.float32)
        discard = np.empty((56, OUT), np.uint16)
        for width, height in ((42, 28), (28, 0), (1568, 28)):
            if (
                lib.nc_vision_encode(
                    ctx, invalid.ctypes.data, width, height, discard.ctypes.data
                )
                is None
            ):
                raise AssertionError("accepted invalid image dimensions")
        for name, image, expected in cases:
            _, h, w = image.shape
            if name == "projection":
                fn, cos, rel = lib.nc_vision_encode, 0.99, 0.14
            else:
                fn, cos, rel = lib.nc_test_vision_first, 0.9995, 0.032
            result = np.full(expected.shape, 0x7FC0, np.uint16)
            check(fn(ctx, image.ctypes.data, w, h, result.ctypes.data))
            compare(name, expected, expand(result), cos, rel)
    finally:
        lib.nc_vision_close(ctx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, type=Path)
    parser.add_argument(
        "--library", type=Path, help="run CUDA checks with the standalone test library"
    )
    args = parser.parse_args()
    weights = Weights(args.model)
    image = pixels()
    first, projected = reference(image, weights)
    # Also exercise a complete tile of 128 queries and a 12-query tail.
    tiled = pixels(196, 140)
    tiled_first, _ = encode(tiled, weights, layers=1)
    cases = (
        ("block 0", image, first),
        ("tiled block 0", tiled, tiled_first),
        ("projection", image, projected),
    )
    for name, source, values in cases:
        _, h, w = source.shape
        shape = (
            (h // 28 * (w // 28), OUT)
            if name == "projection"
            else (h // 14 * (w // 14), D)
        )
        norms = np.linalg.norm(values, axis=1)
        if values.shape != shape or not np.all(np.isfinite(norms) & (norms > 0)):
            raise AssertionError(f"invalid reference {name}")
        print(
            f"CPU {name}: {values.shape}, row L2={norms.min():.6g}..{norms.max():.6g}"
        )
    if args.library:
        # NANO_GB10_VISION selects the fused attention.
        for fused in (False, True):
            print(f"CUDA, fused attention {'on' if fused else 'off'}")
            check_gpu(args.library, weights, cases, fused)
