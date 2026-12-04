#!/usr/bin/env python3
"""Prepare visual search cases from a local corpus of original photos."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PureWindowsPath
import tempfile


GENERATED = "generated"
STAGING_PREFIX = ".visual-cases-"
QUERY_COUNT = 30
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
JPEG_QUALITY = 70
HUE_STEPS = 17  # About 24 degrees in Pillow's 8-bit HSV hue channel.


def is_generated(name):
    name = name.casefold()
    return name == GENERATED or name.startswith(STAGING_PREFIX)


def photo_paths(root):
    paths = []
    for directory, dirs, files in os.walk(root):
        parent = Path(directory)
        # Skip symlinks and directory junctions, including aliases into generated/.
        dirs[:] = [name for name in dirs if not is_generated(name)
                   and not (parent / name).is_symlink()
                   and (parent / name).resolve() == parent / name]
        for name in files:
            path = parent / name
            if (path.suffix.lower() in PHOTO_SUFFIXES and not path.is_symlink()
                    and path.is_file() and path.resolve() == path):
                relative = path.relative_to(root).as_posix()
                if any(char in relative for char in "\t\r\n"):
                    raise ValueError(f"Photo path contains a TSV delimiter: {relative!r}")
                paths.append(relative)
    return sorted(paths)


def excluded_photos(root, lists):
    paths, digests = set(), set()
    for listing in lists:
        for number, line in enumerate(listing.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            relative = Path(line.replace("\\", "/"))
            source = (root / relative).resolve()
            if (relative.is_absolute() or PureWindowsPath(line).drive or ".." in relative.parts
                    or not source.is_relative_to(root) or not source.is_file()):
                raise ValueError(f"{listing}:{number}: expected an existing root-relative file: {line!r}")
            paths.add(source)
            digests.add(hashlib.sha256(source.read_bytes()).hexdigest())
    return paths, digests


def make_derivatives(stage, case_number, suffix, original_bytes, image, source_format, Image):
    directory = stage / f"{case_number:02d}"
    directory.mkdir()
    copy = directory / f"copy{suffix}"
    copy.write_bytes(original_bytes)
    yield "exact_copy", copy, {"byte_identical": True}

    size = (max(1, image.width // 2), max(1, image.height // 2))
    resized = directory / "half_size.png"
    image.resize(size, Image.Resampling.LANCZOS).save(resized)
    yield "resize_50pct", resized, {"size": list(size), "resampling": "Lanczos"}

    jpeg = directory / "recompressed.jpg"
    image.save(jpeg, quality=JPEG_QUALITY)
    yield "jpeg_recompressed", jpeg, {"quality": JPEG_QUALITY}

    target_format = "BMP" if source_format == "PNG" else "PNG"
    converted = directory / f"converted.{target_format.lower()}"
    image.save(converted, format=target_format)
    yield "format_conversion", converted, {"from": source_format, "to": target_format}

    shifted = directory / "hue_shifted.png"
    hue, saturation, value = image.convert("HSV").split()
    hue = hue.point([(level + HUE_STEPS) % 256 for level in range(256)])
    Image.merge("HSV", (hue, saturation, value)).convert("RGB").save(shifted)
    yield "hue_shift", shifted, {"hue_steps": HUE_STEPS, "hue_period": 256}


def prepare(root, seed, exclusion_lists):
    import PIL
    from PIL import Image, ImageOps

    output = root / GENERATED
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Move it out of the image root before rerunning.")
    excluded_paths, seen_digests = excluded_photos(root, exclusion_lists)
    candidates = [relative for relative in photo_paths(root) if root / relative not in excluded_paths]
    candidates.sort(key=lambda relative: (
        hashlib.sha256(f"{seed}\0{relative}".encode("utf-8")).digest(), relative
    ))

    cases = []
    rows = []
    # Publish only a complete run. Staging directories are always excluded from scans.
    with tempfile.TemporaryDirectory(prefix=STAGING_PREFIX, dir=root) as staging:
        stage = Path(staging) / GENERATED
        stage.mkdir()
        for relative in candidates:
            source = root / relative
            original_bytes = source.read_bytes()
            digest = hashlib.sha256(original_bytes).hexdigest()
            if digest in seen_digests:
                continue
            seen_digests.add(digest)
            try:
                with Image.open(BytesIO(original_bytes)) as original:
                    source_format = original.format
                    image = ImageOps.exif_transpose(original).convert("RGB")
            except (OSError, Image.DecompressionBombError) as exc:
                raise ValueError(f"Cannot decode eligible photo {relative!r}: {exc}") from exc

            targets = []
            for scenario, target, parameters in make_derivatives(
                stage, len(cases) + 1, source.suffix.lower(), original_bytes, image, source_format, Image
            ):
                target_relative = f"{GENERATED}/{target.relative_to(stage).as_posix()}"
                rows.append((relative, target_relative, scenario))
                targets.append({
                    "target": target_relative, "scenario": scenario, "parameters": parameters,
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                })
            cases.append({"query": relative, "source_sha256": digest, "derivatives": targets})
            if len(cases) == QUERY_COUNT:
                break

        if len(cases) < QUERY_COUNT:
            raise ValueError(f"Need {QUERY_COUNT} distinct eligible originals, found {len(cases)}")
        with (stage / "qrels.tsv").open("w", encoding="utf-8", newline="") as stream:
            stream.write("query\ttarget\tscenario\n")
            stream.writelines("\t".join(row) + "\n" for row in rows)
        provenance = {
            "label_type": "derived_from_original",
            "human_judgments": False,
            "path_base": "--images",
            "sampling": "ascending SHA-256(seed + NUL + relative POSIX path), then relative path",
            "seed": seed,
            "pillow_version": PIL.__version__,
            "cases": cases,
        }
        (stage / "provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return output / "qrels.tsv"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Outputs go in generated/. Qrels are provenance labels (human judgments: none).",
    )
    parser.add_argument("--images", required=True, type=Path, help="Root of the local original photos")
    parser.add_argument("--seed", default="picmind-visual-v1", help="Stable sampling seed")
    parser.add_argument(
        "--exclude-list", action="append", type=Path, default=[],
        help="UTF-8 file of paths relative to --images to exclude, including exact byte copies. "
             "One path per line, # comments allowed. Repeatable.",
    )
    args = parser.parse_args()
    root = args.images.resolve()
    if not root.is_dir():
        parser.error(f"--images is not a directory: {root}")
    try:
        qrels = prepare(root, args.seed, args.exclude_list)
    except ModuleNotFoundError as exc:
        if exc.name != "PIL":
            raise
        parser.exit(1, "error: run this script with a Python interpreter that has Pillow installed.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"Wrote {QUERY_COUNT} queries and {QUERY_COUNT * 5} provenance labels to {qrels}")


if __name__ == "__main__":
    main()
