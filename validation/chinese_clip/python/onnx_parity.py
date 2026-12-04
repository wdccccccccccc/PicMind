"""Gate the FP32 ONNX towers and optional C++ probe against official Chinese-CLIP."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from image_parity import ABS_TOL as IMAGE_INPUT_TOL, cases
from model_reference import FEATURE_SHAPE, IMAGE_SHAPE, LOCK, ONNX_HASHES, TEXT_SHAPE, load_reference


ABS_TOL = 1e-4
REL_TOL = 1e-5
MIN_COSINE = 0.99999
TEXTS = (
    ("astronaut_zh", "一位穿着宇航服的宇航员"),
    ("astronaut_mixed", "照片中的 astronaut 穿着宇航服。"),
    ("checker_zh", "一张黑白棋盘格图案"),
    ("unrelated_zh", "一只猫在雪地里追蝴蝶"),
    ("short_zh", "猫"),
    ("empty", ""),
    ("one_pad", "猫" * 49),
    ("exact_length", "猫" * 50),
    ("truncated", "猫" * 50 + "狗"),
)
TOWERS = {
    "text": (TEXT_SHAPE, np.dtype("<i8"), "tensor(int64)"),
    "image": (IMAGE_SHAPE, np.dtype("<f4"), "tensor(float)"),
}


def checked_array(label, value, shape, dtype):
    if value.shape != shape or value.dtype != dtype:
        raise RuntimeError(f"{label}: got {value.shape} {value.dtype}; expected {shape} {dtype}")
    if not np.isfinite(value).all():
        first = tuple(np.argwhere(~np.isfinite(value))[0])
        raise RuntimeError(f"{label}: non-finite value at {first}: {value[first]}")
    return value


def checked_features(label, value):
    checked_array(label, value, FEATURE_SHAPE, np.dtype("<f4"))
    if np.linalg.norm(value.astype(np.float64)) == 0:
        raise RuntimeError(f"{label}: zero feature norm")
    return value


def checked_models(model_dir, onnx):
    names = {f"{tower}.fp32.onnx" for tower in TOWERS}
    sidecar = model_dir / ONNX_HASHES
    digests = json.loads(sidecar.read_text(encoding="utf-8"))
    if (not isinstance(digests, dict) or set(digests) != names
            or any(not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d) for d in digests.values())):
        raise RuntimeError(f"{sidecar}: expected a SHA-256 mapping for {sorted(names)}")
    paths = {tower: model_dir / f"{tower}.fp32.onnx" for tower in TOWERS}
    for path in paths.values():
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digests[path.name]:
            raise RuntimeError(f"{path}: SHA-256 {actual}, expected {digests[path.name]}")
        graph = onnx.load(str(path), load_external_data=False)
        opset = LOCK["onnx"]["opset"]
        if [op.version for op in graph.opset_import if op.domain == ""] != [opset]:
            raise RuntimeError(f"{path}: expected ONNX opset {opset}")

        def reject_external_data(message):
            if isinstance(message, onnx.TensorProto):
                if message.external_data or message.data_location == onnx.TensorProto.EXTERNAL:
                    raise RuntimeError(f"{path}: external tensor {message.name!r} is not covered by SHA-256")
                return
            for field, value in message.ListFields():
                if field.type != field.TYPE_MESSAGE:
                    continue
                if field.is_repeated:
                    for item in value:
                        reject_external_data(item)
                else:
                    reject_external_data(value)

        reject_external_data(graph)
        del graph
        onnx.checker.check_model(str(path))
    return paths


def reference_cases(torch, tokenize, model, transform, directory, fixture):
    ids = tokenize([text for _, text in TEXTS], context_length=TEXT_SHAPE[1]).cpu().numpy()
    checked_array("official tokenizer", ids, (len(TEXTS), TEXT_SHAPE[1]), TOWERS["text"][1])
    tokens = dict(zip((label for label, _ in TEXTS), ids))
    for label, count in (("empty", 50), ("short_zh", 49), ("one_pad", 1),
                         ("exact_length", 0), ("truncated", 0)):
        row = tokens[label]
        if np.count_nonzero(row == 0) != count or (count and np.any(row[-count:] != 0)):
            raise RuntimeError(f"official tokenizer / {label}: expected exactly {count} trailing PAD IDs")
    if not np.array_equal(tokens["truncated"], tokens["exact_length"]):
        raise RuntimeError("official tokenizer: truncation changed the complete 52-ID context")

    images = cases(directory, fixture)
    if len(images) != 18:
        raise RuntimeError(f"expected 18 image fixtures, got {len(images)}")
    samples = {
        "text": {label: (tokens[label][None, :], text) for label, text in TEXTS},
        "image": {},
    }
    for label, path in images:
        with Image.open(path) as image:
            tensor = transform(image).unsqueeze(0).cpu().numpy()
        samples["image"][label] = (checked_array(f"official preprocessing / {label}", tensor,
                                                  IMAGE_SHAPE, TOWERS["image"][1]), path)

    reference = {}
    with torch.inference_mode():
        for tower, encode in (("text", model.encode_text), ("image", model.encode_image)):
            reference[tower] = {}
            for label, (value, _) in samples[tower].items():
                context = f"official PyTorch / {tower} / {label}"
                raw = encode(torch.from_numpy(value))
                raw_array = checked_features(f"{context} / raw", raw.cpu().numpy())
                normalized = (raw / raw.norm(dim=-1, keepdim=True)).cpu().numpy()
                reference[tower][label] = (raw_array, checked_features(f"{context} / normalized", normalized))
    return samples, reference


def ort_outputs(ort, paths, samples):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    outputs = {}
    for tower, (shape, _, ort_type) in TOWERS.items():
        session = ort.InferenceSession(str(paths[tower]), sess_options=options, providers=["CPUExecutionProvider"])
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError(f"Python ORT / {tower}: expected only CPUExecutionProvider")
        inputs, results = session.get_inputs(), session.get_outputs()
        if (len(inputs) != 1 or len(results) != 1 or inputs[0].name != tower
                or results[0].name != f"unnorm_{tower}_features" or inputs[0].shape != list(shape)
                or inputs[0].type != ort_type or results[0].shape != list(FEATURE_SHAPE)
                or results[0].type != "tensor(float)"):
            raise RuntimeError(f"Python ORT / {tower}: unexpected I/O metadata: {inputs}, {results}")
        outputs[tower] = {}
        for label, (value, _) in samples[tower].items():
            context = f"Python ORT / {tower} / {label}"
            try:
                raw, = session.run([results[0].name], {inputs[0].name: value})
            except Exception as error:
                raise RuntimeError(f"{context}: inference failed: {error}") from error
            checked_features(f"{context} / raw", raw)
            normalized = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
            outputs[tower][label] = (raw, normalized)
        del session
    return outputs


def compare(stage, reference, outputs, native_matrix=None, *, normalized_only=False):
    for tower, expected in reference.items():
        max_raw, max_normalized, min_cosine = 0.0, 0.0, 1.0
        for label, (ref_raw, ref_norm) in expected.items():
            context = f"{stage} / {tower} / {label}"
            raw, norm = outputs[tower][label]
            if not normalized_only:
                actual = checked_features(f"{context} / raw", raw).astype(np.float64)
                expected_raw = ref_raw.astype(np.float64)
                raw_delta = np.abs(actual - expected_raw)[0]
                raw_limit = ABS_TOL + REL_TOL * np.abs(expected_raw)[0]
                if np.any(raw_delta > raw_limit):
                    index = int(np.argmax(raw_delta - raw_limit))
                    raise RuntimeError(f"{context} / raw[{index}]: got {raw[0, index]:.9g}, "
                                       f"expected {ref_raw[0, index]:.9g}; abs error {raw_delta[index]:.9g} "
                                       f"exceeds {raw_limit[index]:.9g}")
                max_raw = max(max_raw, float(raw_delta.max()))
            normal = checked_features(f"{context} / normalized", norm).astype(np.float64)
            expected_normal = ref_norm.astype(np.float64)
            norm_delta = np.abs(normal - expected_normal)[0]
            index = int(np.argmax(norm_delta))
            cosine = float((normal @ expected_normal.T).item() /
                           (np.linalg.norm(normal) * np.linalg.norm(expected_normal)))
            if norm_delta[index] > ABS_TOL or cosine < MIN_COSINE:
                raise RuntimeError(f"{context} / normalized[{index}]: max abs error {norm_delta[index]:.9g}, "
                                   f"cosine {cosine:.9g}; limits {ABS_TOL:g}, {MIN_COSINE:g}")
            max_normalized = max(max_normalized, float(norm_delta[index]))
            min_cosine = min(min_cosine, cosine)
        raw_summary = "" if normalized_only else f"max raw abs error {max_raw:.9g}, "
        print(f"{stage} / {tower}: {len(expected)} samples; {raw_summary}"
              f"max normalized abs error {max_normalized:.9g}, min cosine {min_cosine:.12g}", flush=True)

    def matrix(values):
        image, text = (np.concatenate([values[tower][label][1] for label in reference[tower]]).astype(np.float64)
                       for tower in ("image", "text"))
        return image @ text.T

    actual_matrix = native_matrix if native_matrix is not None else matrix(outputs)
    delta = np.abs(actual_matrix - matrix(reference))
    i, j = np.unravel_index(np.argmax(delta), delta.shape)
    image_label, text_label = tuple(reference["image"])[i], tuple(reference["text"])[j]
    if delta[i, j] > ABS_TOL:
        raise RuntimeError(f"{stage} / similarity matrix [{image_label}, {text_label}]: "
                           f"abs error {delta[i, j]:.9g} exceeds {ABS_TOL:g}")
    print(f"{stage} / similarity matrix: {delta.shape[0]} images × {delta.shape[1]} texts; "
          f"max abs error {delta[i, j]:.9g} [{image_label}, {text_label}]", flush=True)


def run_probe(probe, model_dir, vocab, mode, source, result, *extra):
    run = subprocess.run([probe, model_dir, vocab, mode, source, result, *extra], capture_output=True)
    if run.returncode:
        details = (run.stdout + run.stderr).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"C++ probe / {mode} / {source.name}: exit {run.returncode}: {details}")


def write_manifest(path, rows):
    if any(any(ch in field for ch in "\t\r\n") for row in rows for field in row):
        raise RuntimeError("C++ batch manifest fields cannot contain tabs or newlines")
    path.write_bytes("".join("\t".join(row) + "\n" for row in rows).encode("utf-8"))


def cpp_outputs(probe, model_dir, vocab, directory, samples, probe_mode):
    requests, file_requests = [], []
    outputs = {stage: {tower: {} for tower in TOWERS} for stage in ("matched", "end-to-end")}
    for tower, (shape, dtype, _) in TOWERS.items():
        matched_mode, file_mode = ("text-ids", "text-utf8") if tower == "text" else ("image-tensor", "image-file")
        count = int(np.prod(shape))
        for label, (expected, original) in samples[tower].items():
            matched_source = directory / f"{tower}-{label}.bin"
            matched_source.write_bytes(expected.astype(dtype, copy=False).tobytes())
            if tower == "text":
                file_source = directory / f"{tower}-{label}.utf8"
                file_source.write_bytes(original.encode("utf-8"))
            else:
                file_source = original
            file_requests.append((tower, label, file_mode, file_source))
            for stage, mode, source in (("matched", matched_mode, matched_source),
                                        ("end-to-end", file_mode, file_source)):
                result = directory / f"{mode}-{label}.result"
                requests.append((stage, tower, label, mode, source, result, expected, shape, dtype, count))

    matrix_result = None
    if probe_mode == "batch":
        manifest = directory / "requests.tsv"
        placeholder = directory / "unused"
        matrix_result = directory / "similarity.result"
        rows = [tuple(map(str, (mode, source, result))) for _, _, _, mode, source, result, *_ in requests]
        rows.append(("similarity", str(placeholder), str(matrix_result)))
        write_manifest(manifest, rows)
        run_probe(probe, model_dir, vocab, "batch", manifest, placeholder)
    else:
        for _, _, _, mode, source, result, *_ in requests:
            run_probe(probe, model_dir, vocab, mode, source, result)

    for stage, tower, label, mode, _, result, expected, shape, dtype, count in requests:
        context = f"C++ / {mode} / {label}"
        if not result.is_file():
            raise RuntimeError(f"{context}: missing binary result {result.name}")
        data = result.read_bytes()
        split = count * dtype.itemsize
        expected_size = split + 2 * FEATURE_SHAPE[1] * np.dtype("<f4").itemsize
        if len(data) != expected_size:
            raise RuntimeError(f"{context}: binary result has {len(data)} bytes, expected {expected_size}")
        actual = np.frombuffer(data, dtype=dtype, count=count).reshape(shape)
        checked_array(f"{context} / input", actual, shape, dtype)
        if stage == "end-to-end" and tower == "image":
            input_delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
            different = input_delta > IMAGE_INPUT_TOL
        else:
            different = actual != expected
        if np.any(different):
            first = tuple(np.argwhere(different)[0])
            raise RuntimeError(f"{context} / input{first}: got {actual[first]}, expected {expected[first]}")
        raw, normalized = np.frombuffer(data, dtype="<f4", offset=split).reshape(2, *FEATURE_SHAPE)
        outputs[stage][tower][label] = (raw, normalized)

    native_matrix = None
    if matrix_result is not None:
        context = "C++ / end-to-end / similarity matrix"
        if not matrix_result.is_file():
            raise RuntimeError(f"{context}: missing binary result {matrix_result.name}")
        dtype = np.dtype("<f4")
        matrix_shape = (len(samples["image"]), len(samples["text"]))
        size = matrix_shape[0] * matrix_shape[1] * dtype.itemsize
        data = matrix_result.read_bytes()
        if len(data) != size:
            raise RuntimeError(f"{context}: binary result has {len(data)} bytes, expected {size}")
        native_matrix = checked_array(context, np.frombuffer(data, dtype=dtype).reshape(matrix_shape),
                                      matrix_shape, dtype)
    return outputs, native_matrix, file_requests


def zero_models(onnx, directory):
    helper = onnx.helper
    directory.mkdir()
    for tower, (shape, _, _) in TOWERS.items():
        input_type = onnx.TensorProto.INT64 if tower == "text" else onnx.TensorProto.FLOAT
        output = f"unnorm_{tower}_features"
        zeros = helper.make_tensor("zeros", onnx.TensorProto.FLOAT, FEATURE_SHAPE, [0.0] * FEATURE_SHAPE[1])
        graph = helper.make_graph([helper.make_node("Constant", [], [output], value=zeros)], tower,
                                  [helper.make_tensor_value_info(tower, input_type, shape)],
                                  [helper.make_tensor_value_info(output, onnx.TensorProto.FLOAT, FEATURE_SHAPE)])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", LOCK["onnx"]["opset"])])
        onnx.checker.check_model(model)
        onnx.save(model, str(directory / f"{tower}.fp32.onnx"))


def semantic_outputs(probe, model_dir, vocab, directory, requests, onnx):
    manifest = directory / "semantic-requests.tsv"
    result = directory / "semantic.result"
    invalid_models = directory / "zero-models"
    zero_models(onnx, invalid_models)
    write_manifest(manifest, [(mode, str(source)) for _, _, mode, source in requests])
    run_probe(probe, model_dir, vocab, "batch", manifest, result, invalid_models)

    dtype = np.dtype("<f4")
    data = result.read_bytes()
    size = len(requests) * FEATURE_SHAPE[1] * dtype.itemsize
    if len(data) != size:
        raise RuntimeError(f"C++ semantic probe: binary result has {len(data)} bytes, expected {size}")
    vectors = np.frombuffer(data, dtype=dtype).reshape(len(requests), *FEATURE_SHAPE)
    outputs = {tower: {} for tower in TOWERS}
    for (tower, label, _, _), vector in zip(requests, vectors):
        outputs[tower][label] = (None, vector)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("git")
    parser.add_argument("commit")
    parser.add_argument("vocab_hash")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("image_fixture", type=Path)
    parser.add_argument("cpp_probe", type=Path, nargs="?")
    parser.add_argument("semantic_probe", type=Path, nargs="?")
    parser.add_argument("--probe-mode", choices=("batch", "single"), default="batch",
                        help="use batch (default) for the native matrix, or one process per sample for debugging")
    args = parser.parse_args()

    import onnx
    import onnxruntime as ort

    onnx_version = LOCK["onnx"]["version"]
    ort_version = LOCK["onnxruntime"]["version"]
    if (onnx.__version__, ort.__version__) != (onnx_version, ort_version):
        raise RuntimeError(f"Expected ONNX {onnx_version} and ONNX Runtime {ort_version}")

    source, model_dir = args.source.resolve(), args.model_dir.resolve()
    fixture = args.image_fixture.resolve(strict=True)
    torch, tokenize, model, transform = load_reference(source, args.git, args.commit, args.vocab_hash, model_dir)
    with TemporaryDirectory(prefix="picmind-onnx-parity-") as temporary:
        directory = Path(temporary).resolve()
        samples, reference = reference_cases(torch, tokenize, model, transform, directory, fixture)
        del model
        print(f"Official PyTorch: checked {len(samples['image'])} image and {len(samples['text'])} text embeddings.",
              flush=True)
        paths = checked_models(model_dir, onnx)
        compare("Python ORT", reference, ort_outputs(ort, paths, samples))
        if args.cpp_probe is not None:
            vocab = source / "cn_clip/clip/vocab.txt"
            cpp, native_matrix, file_requests = cpp_outputs(args.cpp_probe.resolve(strict=True), model_dir,
                                                           vocab, directory, samples, args.probe_mode)
            compare("C++ ORT matched", reference, cpp["matched"])
            compare("C++ ORT end-to-end", reference, cpp["end-to-end"], native_matrix)
            if args.semantic_probe is not None:
                semantic = semantic_outputs(args.semantic_probe.resolve(strict=True), model_dir, vocab,
                                            directory, file_requests, onnx)
                compare("C++ semantic vs C++ ORT end-to-end", cpp["end-to-end"], semantic, normalized_only=True)
                compare("C++ semantic vs official PyTorch", reference, semantic, normalized_only=True)


if __name__ == "__main__":
    main()
