"""Load the pinned official Chinese-CLIP CPU model and export its FP32 towers."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import MethodType

from tokenizer_parity import checked_reference


VALIDATION_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VALIDATION_DIR.parents[1]
LOCK = json.loads((VALIDATION_DIR / "model-lock.json").read_text(encoding="utf-8"))
TEXT_SHAPE = (1, LOCK["context_length"])
IMAGE_SHAPE = (1, 3, LOCK["input_resolution"], LOCK["input_resolution"])
FEATURE_SHAPE = (1, LOCK["embedding_size"])
ONNX_HASHES = "onnx-sha256.json"


def _external_model_dir(model_dir):
    directory = Path(model_dir).resolve()
    if directory.is_relative_to(REPO_ROOT):
        raise RuntimeError("Model directory must be outside the repository")
    return directory


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_cpu_fp32(torch, model):
    if model.training or model.dtype != torch.float32:
        raise RuntimeError(f"Expected eval model with FP32 dtype, got training={model.training}, dtype={model.dtype}")
    for name, value in model.named_parameters():
        if value.device.type != "cpu" or value.dtype != torch.float32:
            raise RuntimeError(f"Expected FP32 CPU parameter {name}, got {value.device}/{value.dtype}")
    for name, value in model.named_buffers():
        if value.device.type != "cpu" or (value.is_floating_point() and value.dtype != torch.float32):
            raise RuntimeError(f"Unexpected buffer {name}: {value.device}/{value.dtype}")


def load_reference(source, git, commit, vocab_hash, model_dir):
    """Validate the checkout and local checkpoint; return torch, tokenizer, model and transform."""
    if (commit, vocab_hash) != (LOCK["source_commit"], LOCK["vocab_sha256"]):
        raise RuntimeError("Expected the source commit and vocabulary SHA-256 from model-lock.json")
    weights = LOCK["weights"]
    path = _external_model_dir(model_dir) / weights["filename"]
    if not path.is_file():
        raise RuntimeError(f"Missing local checkpoint: {path}")
    size = path.stat().st_size
    if size != weights["size_bytes"]:
        raise RuntimeError(f"Checkpoint {path}: got {size} bytes, expected {weights['size_bytes']}")
    digest = _sha256(path)
    if digest != weights["sha256"]:
        raise RuntimeError(f"Checkpoint {path}: SHA-256 {digest}, expected {weights['sha256']}")

    import PIL
    import numpy as np

    if (sys.version_info[:3], PIL.__version__, np.__version__) != ((3, 11, 9), "11.0.0", "1.26.4"):
        raise RuntimeError("Expected Python 3.11.9, Pillow 11.0.0 and NumPy 1.26.4")
    torch, tokenize = checked_reference(Path(source), git, commit, vocab_hash)
    from cn_clip.clip import load_from_name

    torch.set_num_threads(1)
    model, transform = load_from_name(str(path), device="cpu",
                                      vision_model_name=LOCK["vision_model_name"],
                                      text_model_name=LOCK["text_model_name"],
                                      input_resolution=LOCK["input_resolution"])
    model.float().eval()
    _check_cpu_fp32(torch, model)
    return torch, tokenize, model, transform


def _check_tensor(label, value, dtype, shape):
    if value.device.type != "cpu" or value.dtype != dtype or tuple(value.shape) != shape:
        raise RuntimeError(f"{label}: got {value.device}/{value.dtype}{tuple(value.shape)}, "
                           f"expected cpu/{dtype}{shape}")


def _sample_inputs(tokenize, transform):
    from PIL import Image

    with Image.open(REPO_ROOT / "tests/data/astronaut.png") as sample:
        image = transform(sample).unsqueeze(0)
    return tokenize("一名宇航员", context_length=LOCK["context_length"]), image


def _baseline(torch, model, text, image):
    _check_tensor("text", text, torch.int64, TEXT_SHAPE)
    _check_tensor("image", image, torch.float32, IMAGE_SHAPE)
    results = {}
    with torch.inference_mode():
        for name, args in (("text", (None, text)), ("image", (image, None))):
            features = model(*args)
            _check_tensor(f"{name} features", features, torch.float32, FEATURE_SHAPE)
            norm = features.norm().item()
            if not torch.isfinite(features).all().item() or not math.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"{name} features must be finite with nonzero finite L2 norm")
            results[name] = {"shape": list(features.shape), "dtype": str(features.dtype), "l2_norm": norm}
    return results


def _check_onnx(onnx, path, input_name, input_type, input_shape, output_name, opset):
    onnx.checker.check_model(str(path))
    model = onnx.load(str(path), load_external_data=False)
    if [entry.version for entry in model.opset_import if entry.domain == ""] != [opset]:
        raise RuntimeError(f"{path.name}: expected default ONNX opset {opset}")
    for values, name, elem_type, shape in (
        (model.graph.input, input_name, input_type, input_shape),
        (model.graph.output, output_name, onnx.TensorProto.FLOAT, FEATURE_SHAPE),
    ):
        if len(values) != 1:
            raise RuntimeError(f"{path.name}: expected one I/O named {name}, got {len(values)}")
        value = values[0]
        tensor_type = value.type.tensor_type
        dimensions = tuple(dim.dim_value if dim.HasField("dim_value") else None
                           for dim in tensor_type.shape.dim)
        actual = (value.name, tensor_type.elem_type, dimensions)
        if actual != (name, elem_type, shape):
            raise RuntimeError(f"{path.name}: got ONNX I/O {actual}, expected {(name, elem_type, shape)}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise RuntimeError(f"{path.name}: ONNX weights must be stored in the model file")


def _explicit_attention(self, x):
    # Return only the features; need_weights=True selects the explicit BMM/softmax path.
    mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
    return self.attn(x, x, x, need_weights=True, attn_mask=mask)[0]


def _copy_with_explicit_attention(torch, visual, block_paths):
    copy = deepcopy(visual)
    if not block_paths:
        raise RuntimeError("No visual attention blocks to adapt for ONNX opset 13")
    for path in block_paths:
        block = copy.get_submodule(path)
        if block.use_flash_attention or not isinstance(block.attn, torch.nn.MultiheadAttention) or block.attn.batch_first:
            raise RuntimeError(f"Unexpected official visual attention configuration: {path}")
        block.attention = MethodType(_explicit_attention, block)

    for kind in ("named_parameters", "named_buffers"):
        original = dict(getattr(visual, kind)())
        adapted = dict(getattr(copy, kind)())
        if original.keys() != adapted.keys():
            raise RuntimeError(f"Visual fallback changed {kind} keys")
        for name, value in original.items():
            candidate = adapted[name]
            if (value.device != candidate.device or value.dtype != candidate.dtype or
                    value.shape != candidate.shape or not torch.equal(value, candidate)):
                raise RuntimeError(f"Visual fallback changed {kind}: {name}")
    return copy


def _check_visual_fallback(torch, official, fallback, staging):
    from PIL import Image
    from cn_clip.clip import image_transform
    from image_parity import cases

    samples = cases(staging, REPO_ROOT / "tests/data/astronaut.png")
    if len(samples) != 18:
        raise RuntimeError(f"Expected 18 visual fallback fixtures, got {len(samples)}")
    transform = image_transform(LOCK["input_resolution"])
    abs_tol, rel_tol, min_cosine = 1e-4, 1e-5, 0.99999
    worst_raw, worst_normalized, lowest_cosine = (-1.0, ""), (-1.0, ""), (math.inf, "")
    with torch.inference_mode():
        for label, path in samples:
            # Match image_parity file mode: use the original file, without EXIF transpose or re-encoding.
            with Image.open(path) as source:
                image = transform(source).unsqueeze(0)
            _check_tensor(f"{label} input", image, torch.float32, IMAGE_SHAPE)
            raw = (official(image), fallback(image))
            normalized = []
            for variant, value in zip(("official", "fallback"), raw):
                _check_tensor(f"{label} {variant}", value, torch.float32, FEATURE_SHAPE)
                norm = value.norm()
                if not torch.isfinite(value).all().item() or not math.isfinite(norm.item()) or norm.item() <= 0:
                    raise RuntimeError(f"{label} {variant}: expected finite features with nonzero finite L2 norm")
                normalized.append((value / norm).double())

            expected, actual = (value.double()[0] for value in raw)
            delta = (actual - expected).abs()
            limit = abs_tol + rel_tol * expected.abs()
            excess = delta - limit
            index = excess.argmax().item()
            if excess[index].item() > 0:
                raise RuntimeError(f"Visual fallback / {label} / raw[{index}]: got {actual[index].item():.9g}, "
                                   f"expected {expected[index].item():.9g}; abs error {delta[index].item():.9g} "
                                   f"exceeds {limit[index].item():.9g}")

            expected_norm, actual_norm = normalized
            normal_delta = (actual_norm - expected_norm).abs()[0]
            index = normal_delta.argmax().item()
            max_normalized = normal_delta[index].item()
            cosine = torch.nn.functional.cosine_similarity(actual_norm, expected_norm).item()
            if max_normalized > abs_tol or cosine < min_cosine:
                raise RuntimeError(f"Visual fallback / {label} / normalized[{index}]: "
                                   f"max abs error {max_normalized:.9g}, cosine {cosine:.9g}; "
                                   f"limits {abs_tol:g}, {min_cosine:g}")
            worst_raw = max(worst_raw, (delta.max().item(), label))
            worst_normalized = max(worst_normalized, (max_normalized, label))
            lowest_cosine = min(lowest_cosine, (cosine, label))
    print(f"Visual fallback: {len(samples)} images; max raw abs error {worst_raw[0]:.9g} [{worst_raw[1]}], "
          f"max normalized abs error {worst_normalized[0]:.9g} [{worst_normalized[1]}], "
          f"min cosine {lowest_cosine[0]:.9g} [{lowest_cosine[1]}]", file=sys.stderr, flush=True)


def _export_tower(torch, tower, args, path, name, output_name, opset):
    with torch.no_grad():
        torch.onnx.export(tower, args, str(path), input_names=[name], output_names=[output_name],
                          export_params=True, opset_version=opset, dynamo=False, external_data=False,
                          do_constant_folding=(name == "text"))


def export_models(torch, model, text, image, model_dir):
    """Export both towers, then write and return a filename-to-SHA-256 mapping."""
    import onnx

    opset = LOCK["onnx"]["opset"]
    if onnx.__version__ != LOCK["onnx"]["version"]:
        raise RuntimeError(f"Expected ONNX {LOCK['onnx']['version']}, got {onnx.__version__}")
    directory = _external_model_dir(model_dir)
    _check_cpu_fp32(torch, model)
    _check_tensor("text", text, torch.int64, TEXT_SHAPE)
    _check_tensor("image", image, torch.float32, IMAGE_SHAPE)
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with TemporaryDirectory(prefix="onnx-export-", dir=directory) as temporary:
        staging = Path(temporary)
        for name, args, input_type, input_shape in (
            ("text", (None, text), onnx.TensorProto.INT64, TEXT_SHAPE),
            ("image", (image, None), onnx.TensorProto.FLOAT, IMAGE_SHAPE),
        ):
            path = staging / f"{name}.fp32.onnx"
            output_name = f"unnorm_{name}_features"
            needs_fallback = False
            try:
                _export_tower(torch, model, args, path, name, output_name, opset)
            except torch.onnx.errors.UnsupportedOperatorError as error:
                if name != "image" or "'aten::scaled_dot_product_attention'" not in str(error):
                    raise
                needs_fallback = True
            if needs_fallback:
                visual = model.visual
                block_paths = [f"transformer.resblocks.{index}"
                               for index in range(len(visual.transformer.resblocks))]
                fallback = _copy_with_explicit_attention(torch, visual, block_paths)
                _check_visual_fallback(torch, model.encode_image, fallback, staging)
                _export_tower(torch, torch.nn.Sequential(fallback).eval(), (image,), path, name, output_name, opset)
                del fallback
            _check_onnx(onnx, path, name, input_type, input_shape, output_name, opset)
            hashes[path.name] = _sha256(path)

        manifest = staging / ONNX_HASHES
        manifest.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for filename in hashes:
            (staging / filename).replace(directory / filename)
        manifest.replace(directory / ONNX_HASHES)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "export"))
    parser.add_argument("source", type=Path)
    parser.add_argument("git")
    parser.add_argument("commit")
    parser.add_argument("vocab_hash")
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()

    torch, tokenize, model, transform = load_reference(args.source, args.git, args.commit,
                                                       args.vocab_hash, args.model_dir)
    text, image = _sample_inputs(tokenize, transform)
    if args.mode == "baseline":
        result = {
            "vision": LOCK["vision_model_name"], "text": LOCK["text_model_name"],
            "context_length": LOCK["context_length"], "input_resolution": LOCK["input_resolution"],
            "weights_sha256": LOCK["weights"]["sha256"], "device": "cpu", "dtype": str(model.dtype),
            "torch": torch.__version__, "training": model.training,
            "features": _baseline(torch, model, text, image),
        }
    else:
        result = export_models(torch, model, text, image, args.model_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
