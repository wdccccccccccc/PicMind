"""Compare every int64 position with the pinned official cn_clip.clip.tokenize."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys


def checked_reference(source, git, commit, vocab_hash):
    source = source.resolve()
    git_at_source = [git, "-C", str(source)]
    if subprocess.check_output([*git_at_source, "rev-parse", "HEAD"], text=True).strip() != commit:
        raise RuntimeError(f"Expected Chinese-CLIP commit {commit}")
    changes = subprocess.check_output([*git_at_source, "status", "--porcelain", "--untracked-files=all",
                                       "--", "cn_clip"], text=True)
    if changes:
        raise RuntimeError(f"Chinese-CLIP source must be unchanged:\n{changes}")
    vocab = source / "cn_clip/clip/vocab.txt"
    if hashlib.sha256(vocab.read_bytes()).hexdigest() != vocab_hash:
        raise RuntimeError("Reference vocabulary SHA-256 mismatch")

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    import torch
    import torchvision
    from cn_clip.clip import tokenize

    if (torch.__version__, torchvision.__version__) != ("2.5.1+cpu", "0.20.1+cpu"):
        raise RuntimeError("Install the frozen CPU reference dependencies from requirements.txt")
    if not Path(sys.modules[tokenize.__module__].__file__).resolve().is_relative_to(source):
        raise RuntimeError("Tokenizer was not imported from the pinned checkout")
    return torch, tokenize


def main():
    source, git, commit, vocab_hash, probe, queries = sys.argv[1:]
    if hashlib.sha256(Path("vocab.txt").read_bytes()).hexdigest() != vocab_hash:
        raise RuntimeError("C++ probe vocabulary SHA-256 mismatch")
    torch, tokenize = checked_reference(Path(source), git, commit, vocab_hash)
    cases = []
    for label, text, *repeat in json.loads(Path(queries).read_text(encoding="utf-8")):
        cases.append((label, text * (repeat[0] if repeat else 1)))

    rng = random.Random(31109)
    chunks = ("猫", "上海", "cat", "犬", "𠀀", "Σ", "İ", "ß", "a", "é", "\u0345", "🏳️‍🌈", "가", "。", "'",
              "_", "!", "１", "\u000b", "\u200b", "\u2028", "\u0301", "\u0315", "\u0f73", " ", "\n")
    for index in range(128):
        text = "".join(rng.choices(chunks, k=rng.randrange(1, 85)))
        cases.append((f"mixed_seeded_{index}", text))

    texts = [text for _, text in cases]
    expected_tensor = tokenize(texts)
    if expected_tensor.dtype != torch.int64 or tuple(expected_tensor.shape) != (len(cases), 52):
        raise RuntimeError(f"Unexpected reference dtype/shape: {expected_tensor.dtype}, {expected_tensor.shape}")
    expected = expected_tensor.tolist()
    if tokenize(texts[0]).tolist() != [expected[0]] or tuple(tokenize([]).shape) != (0, 52):
        raise RuntimeError("Unexpected reference single or empty-batch behavior")

    encoded = "".join(text.encode("utf-8").hex() + "\n" for text in texts)
    output = subprocess.run([probe], input=encoded, encoding="ascii", stdout=subprocess.PIPE, check=True)
    actual = [[int(token) for token in row.split()] for row in output.stdout.splitlines()]
    if len(actual) != len(expected):
        raise RuntimeError(f"C++ emitted {len(actual)} rows, expected {len(expected)}")

    for (label, text), got, want in zip(cases, actual, expected):
        if len(got) != len(want):
            raise RuntimeError(f"{label}: C++ emitted {len(got)} IDs, expected {len(want)}")
        for column, (cpp_id, python_id) in enumerate(zip(got, want)):
            if cpp_id != python_id:
                raise RuntimeError(f"{label} {ascii(text)} at position {column}: C++ {cpp_id}, Python {python_id}")
    print(f"Matched {len(cases)} x 52 int64 IDs against official Chinese-CLIP ({commit}).")


if __name__ == "__main__":
    main()
