"""Download the optional prompt-injection classifier (about 750 MB, Apache 2.0) into models/.

The version is pinned and the model file is checked against its published checksum.
"""
import hashlib
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from txn_pipeline.config import DEFAULT_INJECTION_MODEL  # noqa: E402

BASE = ("https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2/resolve/"
        "90c9989b1a342275dd0d1a95aad283c04e075671/onnx/")
FILES = {"tokenizer.json": None,
         "model.onnx": "f0ea7f239f765aedbde7c9e163a7cb38a79c5b8853d3f76db5152172047b228c"}


def main() -> None:
    folder = Path(DEFAULT_INJECTION_MODEL)
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        if (folder / name).exists():
            print(f"{name}: already there")
            continue
        print(f"{name}: downloading...", flush=True)
        partial, digest = folder / f"{name}.part", hashlib.sha256()
        with requests.get(BASE + name, stream=True, timeout=60) as response, partial.open("wb") as out:
            response.raise_for_status()
            for chunk in response.iter_content(1 << 20):
                out.write(chunk)
                digest.update(chunk)
        if expected and digest.hexdigest() != expected:
            partial.unlink()
            sys.exit(f"{name}: checksum does not match, so the file was deleted. Please try again.")
        partial.rename(folder / name)  # only a complete file gets the real name
    print(f"Ready in {folder}")


if __name__ == "__main__":
    main()
