#!/usr/bin/env python3
"""Export D-FINE to an ONNX graph whose weights stay in the official checkpoint file.

A ``.pth`` file is an uncompressed zip, so every weight is a plain byte range in it, and ONNX
can read weights from byte ranges of another file. The graph alone is small enough to commit;
the weights are downloaded from the authors' release and checked by SHA-256. Nobody has to
trust a converted copy of the model.

Only needed to rebuild ``src/street_scene/data/*.onnx.gz``. Needs torch, onnx and a clone of
https://github.com/Peterande/D-FINE (Apache-2.0):

    python scripts/export_dfine_graph.py --source D-FINE --size l \\
        --checkpoint models/dfine_l_obj365_e25.pth --out dfine_l_obj365_e25.onnx.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, numpy_helper

MIN_EXTERNAL_BYTES = 256


def load_model(source: Path, size: str, checkpoint: Path) -> torch.nn.Module:
    sys.path.insert(0, str(source))
    from src.core import YAMLConfig
    from src.zoo.dfine import hybrid_encoder

    # Merged convolutions and folded constants would be weights that are not in the checkpoint.
    for block in (hybrid_encoder.ConvNormLayer_fuse, hybrid_encoder.VGGBlock):
        if hasattr(block, "convert_to_deploy"):
            del block.convert_to_deploy
    name = f"dfine_hgnetv2_{size}_obj365.yml"
    cfg = YAMLConfig(str(source / "configs/dfine/objects365" / name))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg.model.load_state_dict(state["model"])

    class ScoresAndBoxes(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = cfg.model.deploy()

        def forward(self, images):
            out = self.model(images)
            return out["pred_logits"].sigmoid(), out["pred_boxes"]

    return ScoresAndBoxes().eval()


def weight_offsets(checkpoint: Path) -> dict[tuple[int, bytes], int]:
    """(length, digest) of every tensor stored in the checkpoint -> its position in the file."""
    raw = checkpoint.read_bytes()
    offsets: dict[tuple[int, bytes], int] = {}
    with zipfile.ZipFile(checkpoint) as archive:
        for info in archive.infolist():
            if "/data/" not in info.filename:
                continue
            if info.compress_type != zipfile.ZIP_STORED:
                raise SystemExit(f"{info.filename} is compressed, cannot point into it")
            header = info.header_offset
            name_len, extra_len = struct.unpack("<HH", raw[header + 26 : header + 30])
            start = header + 30 + name_len + extra_len
            data = raw[start : start + info.file_size]
            offsets.setdefault((info.file_size, hashlib.sha256(data).digest()), start)
    return offsets


def point_into(graph: onnx.ModelProto, checkpoint: Path) -> int:
    """Replace weights by references; returns the bytes that had to stay in the graph."""
    offsets = weight_offsets(checkpoint)
    inline = 0
    for tensor in graph.graph.initializer:
        data = numpy_helper.to_array(tensor).tobytes()
        start = offsets.get((len(data), hashlib.sha256(data).digest()))
        if start is None or len(data) < MIN_EXTERNAL_BYTES:
            inline += len(data)
            continue
        tensor.ClearField("raw_data")
        tensor.ClearField("float_data")
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (("location", checkpoint.name), ("offset", start), ("length", len(data))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, str(value)
    for node in graph.graph.node:
        node.ClearField("doc_string")
    return inline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True, help="clone of the D-FINE repository")
    parser.add_argument("--size", choices=["s", "l"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(args.source, args.size, args.checkpoint)
    images = torch.rand(1, 3, 640, 640)
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        expected = model(images)
        path = Path(tmp) / "model.onnx"
        torch.onnx.export(
            model, images, str(path), input_names=["images"], output_names=["scores", "boxes"],
            opset_version=17, do_constant_folding=False, dynamo=False,
        )  # fmt: skip
        graph = onnx.load(str(path))
        inline = point_into(graph, args.checkpoint)
        data = graph.SerializeToString()
        linked = Path(tmp) / "linked.onnx"
        linked.write_bytes(data)
        shutil.copy(args.checkpoint, Path(tmp) / args.checkpoint.name)
        result = ort.InferenceSession(str(linked)).run(None, {"images": images.numpy()})
    worst = max(float(np.abs(a.numpy() - b).max()) for a, b in zip(expected, result, strict=True))
    args.out.write_bytes(gzip.compress(data, 9, mtime=0))
    print(f"{args.out}: {inline} bytes inline, largest difference to PyTorch {worst:.6f}")


if __name__ == "__main__":
    main()
