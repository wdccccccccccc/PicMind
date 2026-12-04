"""Compare native decode, RGB resize output and FP32 CHW against Chinese-CLIP."""
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import PIL
from PIL import Image, ImageCms

from tokenizer_parity import checked_reference

SIZE = 224
SHAPE = (3, SIZE, SIZE)
MODES = ("RGB", "L", "RGBA", "LA", "P", "1")
ABS_TOL = 1e-6


def pattern(mode, size):
    width, height = size
    channels = len(mode)
    data = bytes((57*x + 29*y + 13*x*y + 79*c + 37*(x % 3 == y % 3)) % 256
                 for y in range(height) for x in range(width) for c in range(channels))
    return Image.frombytes(mode, size, data)


def cases(directory, astronaut):
    entries = [("astronaut", astronaut)]

    def save(name, image, extension="png", **kwargs):
        path = directory / f"{name}.{extension}"
        image.save(path, **kwargs)
        entries.append((name, path))

    save("small_rgb", pattern("RGB", (7, 13)))
    save("single_pixel", pattern("RGB", (1, 1)))
    save("one_axis", pattern("RGB", (224, 37)))
    save("wide_rgb", pattern("RGB", (761, 45)))
    impulse = Image.new("L", (449, 437))
    impulse.putpixel((0, 0), 255)
    impulse.putpixel((448, 436), 227)
    impulse.putpixel((1, 218), 199)
    save("edge_impulse", impulse)
    checker = Image.frombytes("L", (511, 347), bytes(255*((x+y) % 2) for y in range(347) for x in range(511)))
    save("checker", checker)
    save("grayscale", pattern("L", (273, 31)))
    save("gray_alpha", pattern("LA", (13, 295)))
    rgba = pattern("RGBA", (245, 173))
    rgba.putpixel((0, 0), (255, 83, 241, 0))
    save("rgba", rgba)
    identity = pattern("RGBA", (SIZE, SIZE))
    identity.putpixel((0, 0), (255, 83, 241, 0))
    save("rgba_identity", identity)
    palette = Image.frombytes("P", (27, 19), bytes(i % 127 for i in range(27*19)))
    palette.putpalette([(i * 53 + i // 3) % 256 for i in range(3*256)])
    save("palette_transparency", palette, transparency=bytes(range(128)))
    mono_palette = Image.frombytes("P", (19, 32), bytes((x+2*y) % 3 == 0 for y in range(32) for x in range(19)))
    mono_palette.putpalette([91, 17, 201, 19, 231, 53])
    save("palette_one_bit", mono_palette, bits=1)
    save("one_bit", checker.convert("1"))
    jpeg = pattern("RGB", (149, 87))
    save("jpeg", jpeg, "jpg", quality=87, subsampling=2)
    exif = Image.Exif()
    exif[274] = 6
    save("jpeg_exif_6", jpeg, "jpg", quality=93, subsampling=0, exif=exif)
    save("jpeg_gray", pattern("L", (87, 149)), "jpg", quality=89)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    save("icc_png", pattern("RGB", (159, 298)), icc_profile=icc)
    return entries


def native_bytes(image):
    palette = bytes(image.getpalette()) if image.mode == "P" else b""
    pixels = bytes(255 if px else 0 for px in image.getdata()) if image.mode == "1" else image.tobytes()
    return struct.pack("<5I", *image.size, MODES.index(image.mode), len(pixels), len(palette)) + pixels + palette


def decoded_difference(expected, actual):
    want = struct.unpack_from("<5I", expected)
    got = struct.unpack_from("<5I", actual)
    if want != got:
        return f"decode header (width height mode pixel bytes palette bytes) got {got}, expected {want}"
    pixel_end = 20 + want[3]
    for stage, region in (("decoded pixels", slice(20, pixel_end)), ("decoded palette", slice(pixel_end, None))):
        lhs, rhs = expected[region], actual[region]
        if lhs != rhs:
            diff = np.flatnonzero(np.frombuffer(lhs, np.uint8) != np.frombuffer(rhs, np.uint8))
            if diff.size:
                first = int(diff[0])
                if stage == "decoded pixels":
                    channels = (3, 1, 4, 2, 1, 1)[want[2]]
                    pixel, channel = divmod(first, channels)
                    y, x = divmod(pixel, want[0])
                    location = f"(x={x}, y={y}, c={channel})"
                else:
                    index, channel = divmod(first, 3)
                    location = f"(palette index={index}, c={channel})"
                return (f"{stage}: {diff.size} differing bytes, first {location} "
                        f"(C++={rhs[first]}, Python={lhs[first]})")
    return "decoded payload length differs"


def check_case(label, original, directory, mode, probe, transform, torch):
    with Image.open(original) as image:
        expected_native = native_bytes(image)
        expected_rgb = np.asarray(transform.transforms[1](transform.transforms[0](image)))
        tensor = transform(image)
        if tuple(tensor.shape) != SHAPE or tensor.dtype != torch.float32:
            raise RuntimeError(f"unexpected reference tensor {tensor.dtype}, {tuple(tensor.shape)}")
        expected_chw = tensor.numpy()

    source = original
    if mode == "raw":
        source = directory / f"{label}.raw"
        source.write_bytes(expected_native)
    prefix = directory / label
    run = subprocess.run([probe, mode, source, prefix], capture_output=True)
    if run.returncode:
        return [f"{label}: C++ {mode} probe exit {run.returncode}: {run.stderr.decode(errors='replace').strip()}"], 0.0

    actual_native = prefix.with_suffix(".decoded").read_bytes()
    actual_rgb = np.fromfile(prefix.with_suffix(".rgb"), dtype=np.uint8).reshape(SIZE, SIZE, 3)
    actual_chw = np.fromfile(prefix.with_suffix(".chw"), dtype="<f4").reshape(SHAPE)
    issues = []
    decode_issue = decoded_difference(expected_native, actual_native) if expected_native != actual_native else None
    if decode_issue:
        print(f"{label}: {decode_issue}", flush=True)
        if mode == "raw":
            issues.append(f"{label}: raw fixture did not round-trip: {decode_issue}")
    rgb_delta = np.abs(actual_rgb.astype(np.int16) - expected_rgb.astype(np.int16))
    if np.any(rgb_delta):
        y, x, c = np.argwhere(rgb_delta)[0]
        issues.append(f"{label}: RGB {'after differing decode' if decode_issue else 'after matching decode'}: "
                      f"{np.count_nonzero(rgb_delta)} bytes differ, max delta {rgb_delta.max()}, first (x={x}, y={y}, c={c}) "
                      f"C++={actual_rgb[y,x,c]}, Python={expected_rgb[y,x,c]}")
    if not np.isfinite(actual_chw).all() or not np.isfinite(expected_chw).all():
        return issues + [f"{label}: non-finite FP32 tensor"], float("inf")
    delta = np.abs(actual_chw - expected_chw)
    maximum = float(delta.max())
    if maximum > ABS_TOL:
        c, y, x = np.argwhere(delta > ABS_TOL)[0]
        issues.append(f"{label}: CHW {np.count_nonzero(delta > ABS_TOL)} values exceed {ABS_TOL:g}; "
                      f"max abs error {maximum:g}; first (c={c}, y={y}, x={x}) "
                      f"C++={actual_chw[c,y,x]}, Python={expected_chw[c,y,x]}")
    return issues, maximum


def main():
    source, git, commit, vocab_hash, probe, astronaut, mode = sys.argv[1:]
    if PIL.__version__ != "11.0.0" or sys.version_info[:3] != (3, 11, 9):
        raise RuntimeError("Expected Python 3.11.9 / Pillow 11.0.0")
    torch, _ = checked_reference(Path(source), git, commit, vocab_hash)
    from cn_clip.clip import image_transform

    torch.set_num_threads(1)
    transform = image_transform(SIZE)
    all_issues = []
    worst = 0.0
    with TemporaryDirectory(prefix="picmind-image-parity-") as temporary:
        directory = Path(temporary)
        fixtures = cases(directory, Path(astronaut))
        for label, original in fixtures:
            issues, maximum = check_case(label, original, directory, mode, probe, transform, torch)
            all_issues.extend(issues)
            worst = max(worst, maximum)
    if all_issues:
        raise SystemExit("\n".join(all_issues))
    print(f"{mode}: {len(fixtures)} images with exact RGB; max CHW absolute error {worst:g}.")


if __name__ == "__main__":
    main()
