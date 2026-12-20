"""Offline CPU image encoder for Mistral 5 Nano Preview.

Use a Python with CPU torch, safetensors, NumPy, Pillow and mistral-common[image].
Run extract once on the maker's local consolidated checkpoint. Encode prints
JSON with ids, rows and cols. The raw output has one little-endian float32
vector of length 3072 for each 10 in ids, in order. The language model supplies
the embeddings for row breaks (12) and the image end (13).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import save_file

PATCH = 14
MERGE = 2
MAX_EDGE = 1540
HIDDEN = 2048
MLP = 6144
HEADS = 16
LAYERS = 30
TEXT = 3072
EPS = 1e-5
THETA = 10000.0
IMG, BREAK, END = 10, 12, 13
# Same allowlist as serve/server_parts/base.py. This script runs under -I.
FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")


def _shapes():
    shapes = {
        "vision_encoder.patch_conv.weight": (HIDDEN, 3, PATCH, PATCH),
        "vision_encoder.ln_pre.weight": (HIDDEN,),
        "pre_mm_projector_norm.weight": (HIDDEN,),
        "patch_merger.merging_layer.weight": (HIDDEN, HIDDEN * MERGE**2),
        "vision_language_adapter.w_in.weight": (TEXT, HIDDEN),
        "vision_language_adapter.w_out.weight": (TEXT, TEXT),
    }
    for i in range(LAYERS):
        prefix = f"vision_encoder.transformer.layers.{i}."
        for name in ("wq", "wk", "wv", "wo"):
            shapes[prefix + f"attention.{name}.weight"] = (HIDDEN, HIDDEN)
        for name in ("attention_norm", "ffn_norm"):
            shapes[prefix + name + ".weight"] = (HIDDEN,)
        for name in ("w1", "w2", "w3"):
            shapes[prefix + f"feed_forward.{name}.weight"] = (
                (HIDDEN, MLP) if name == "w2" else (MLP, HIDDEN)
            )
    return shapes


def _load(path: Path):
    # Only map the vision tensors, even when the file is a consolidated shard.
    weights = {}
    with safe_open(path, framework="pt", device="cpu") as src:
        for name, shape in _shapes().items():
            tensor = src.get_tensor(name)
            if tensor.shape != shape or tensor.dtype != torch.bfloat16:
                raise ValueError(f"{name} must be a BF16 tensor of shape {shape}")
            weights[name] = tensor
    return weights


def extract(source: Path, output: Path):
    """Copy the vision tower and adapter without loading any language weights."""
    if output.exists():
        raise FileExistsError(output)
    params = json.loads((source / "params.json").read_text(encoding="utf-8"))
    cfg = params["vision_encoder"]
    expected = {
        "image_token_id": IMG, "image_break_token_id": BREAK, "image_end_token_id": END,
        "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "hidden_size": HIDDEN,
        "intermediate_size": MLP, "patch_size": PATCH, "spatial_merge_size": MERGE,
        "rope_theta": THETA, "max_image_size": MAX_EDGE, "mm_projector_id": "patch_merge",
        "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
        "projector_gelu_tanh_approximate": True,
    }
    if params["dim"] != TEXT or params["norm_eps"] != EPS or any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("expected Mistral 5 Nano Preview vision settings")
    index = source / "consolidated.safetensors.index.json"
    files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    shards = {files[name] for name in _shapes()}
    if len(shards) != 1 or Path(next(iter(shards))).parent != Path("."):
        raise ValueError("expected one local Nano vision shard")
    weights = _load(source / shards.pop())
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        save_file(weights, staged)
        os.link(staged, output)  # Atomic, refuses to replace an existing file.
    return len(weights)


def _preprocess(image, max_edge):
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs

    if not PATCH * MERGE <= max_edge <= MAX_EDGE:
        raise ValueError(f"max-edge must be between {PATCH * MERGE} and {MAX_EDGE}")
    encoder = ImageEncoder(ImageConfig(PATCH, max_edge, MERGE), SpecialImageIDs(IMG, BREAK, END))
    return encoder(ImageChunk(image=image))


def _rotations(h, w):
    # Native Mistral weights use adjacent real/imaginary pairs. Height takes
    # the even frequencies, width the odd ones, in separate half-heads.
    dim = HIDDEN // HEADS
    freq = THETA ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    angles = torch.cat((torch.outer(y.flatten(), freq[::2]), torch.outer(x.flatten(), freq[1::2])), dim=1)
    return torch.polar(torch.ones_like(angles), angles)


def _rotate(tensor, rotations):
    pairs = torch.view_as_complex(tensor.unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * rotations).flatten(-2)


def _project(pixels, weights):
    # Expand only the active matrix to float32. Keeping all 30 blocks expanded
    # would double the memory needed for the weights on CPU.
    def weight(name):
        return weights[name + ".weight"].float()

    def norm(x, name):
        return F.rms_norm(x, (HIDDEN,), weight(name), EPS)

    x = F.conv2d(pixels, weight("vision_encoder.patch_conv"), stride=PATCH)
    _, h, w = x.shape
    x = norm(x.flatten(1).T.contiguous(), "vision_encoder.ln_pre")
    rotations = _rotations(h, w)
    for i in range(LAYERS):
        prefix = f"vision_encoder.transformer.layers.{i}."
        a = norm(x, prefix + "attention_norm")

        def heads(name):
            values = F.linear(a, weight(prefix + "attention." + name))
            return values.view(1, h * w, HEADS, -1).transpose(1, 2)

        q = _rotate(heads("wq"), rotations)
        k = _rotate(heads("wk"), rotations)
        attn = F.scaled_dot_product_attention(q, k, heads("wv"))
        x = x + F.linear(attn.transpose(1, 2).reshape(h * w, HIDDEN), weight(prefix + "attention.wo"))
        a = norm(x, prefix + "ffn_norm")
        gate = F.silu(F.linear(a, weight(prefix + "feed_forward.w1")))
        up = F.linear(a, weight(prefix + "feed_forward.w3"))
        x = x + F.linear(gate * up, weight(prefix + "feed_forward.w2"))

    # Mistral's patch merger flattens channel, patch row, patch column.
    x = norm(x, "pre_mm_projector_norm").T.reshape(1, HIDDEN, h, w)
    x = F.unfold(x, kernel_size=MERGE, stride=MERGE)[0].T
    x = F.linear(x, weight("patch_merger.merging_layer"))
    x = F.gelu(F.linear(x, weight("vision_language_adapter.w_in")), approximate="tanh")
    return F.linear(x, weight("vision_language_adapter.w_out"))


class NanoVision:
    def __init__(self, path, max_edge=MAX_EDGE):
        self.weights = _load(Path(path))
        self.max_edge = max_edge

    @torch.inference_mode()
    def encode(self, image: Image.Image):
        prepared = _preprocess(image, self.max_edge)
        vectors = _project(torch.from_numpy(prepared.image), self.weights)
        if vectors.shape != (prepared.tokens.count(IMG), TEXT) or not torch.isfinite(vectors).all():
            raise ValueError("invalid Nano vision embeddings")
        return prepared.tokens, vectors.contiguous().numpy().astype("<f4", copy=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("extract", help="copy the BF16 vision tensors from a local checkpoint")
    pack.add_argument("--source", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("check", help="check the CPU environment and the vision tensor headers")
    check.add_argument("--weights", type=Path, required=True)
    enc = commands.add_parser("encode", help="project one local image on CPU")
    enc.add_argument("--weights", type=Path, required=True)
    enc.add_argument("--input", type=Path, required=True)
    enc.add_argument("--output", type=Path, required=True)
    enc.add_argument("--max-edge", type=int, default=MAX_EDGE)
    enc.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv)
    if args.command == "extract":
        print(json.dumps({"tensors": extract(args.source, args.output)}))
        return

    import cv2
    if args.command == "check":
        from mistral_common.tokens.tokenizers.image import ImageEncoder  # noqa: F401
        import platform
        from importlib.metadata import version
        versions = [platform.python_version(), str(torch.__version__), np.__version__, cv2.__version__,
                    version("mistral-common"), version("Pillow"), version("safetensors")]
        print(json.dumps({"tensors": len(_load(args.weights)), "versions": versions}))
        return
    if args.threads <= 0:
        parser.error("--threads must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    with Image.open(args.input, formats=FORMATS) as image:
        if Image.MAX_IMAGE_PIXELS and image.width * image.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("the image exceeds Pillow's pixel limit")
        ids, vectors = NanoVision(args.weights, args.max_edge).encode(ImageOps.exif_transpose(image))
    with args.output.open("xb") as target:
        vectors.tofile(target)
    print(json.dumps({"ids": ids, "cols": ids.index(END if BREAK not in ids else BREAK), "rows": ids.count(BREAK) + 1}))


if __name__ == "__main__":
    main()
