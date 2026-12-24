"""One-time provisioning. THIS IS THE ONLY SCRIPT THAT USES THE NETWORK.

Run it once on a connected machine (it can be a different machine: copy the
resulting folder by USB). It downloads the quantized models, verifies each file
against a pinned SHA-256, and writes models/manifest.json so the offline system
can re-verify them at any time with `python -m edgedoc doctor`.

    python scripts/provision.py --list
    python scripts/provision.py                       # default embedder + default SLM
    python scripts/provision.py --llm qwen3-4b --quant Q4_K_M Q8_0
    python scripts/provision.py --wheelhouse          # also download the Python wheels

Standard library only; it never imports the edgedoc package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/{repo}/resolve/main/{file}"
WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"

# license: "open" means an OSI-approved license. The others are source-available
# with usage terms; they are offered for comparison, not as the default.
LLMS = {
    "phi4-mini": {
        "repo": "bartowski/microsoft_Phi-4-mini-instruct-GGUF", "file": "microsoft_Phi-4-mini-instruct-{q}.gguf",
        "license": "MIT (open)", "params": "3.8B",
        "sha256": {"Q4_K_M": "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
                   "Q5_K_M": "840ad85cff01e41701e2b2a3826016916f8e51242c8f25d62e59fa7eb93acbc5",
                   "Q8_0": "a12f242c4ee379b9da91673e5d78b30bfacfe4fd86a0b2259d2ecad5d93cb6c7"}},
    "qwen3-4b": {
        "repo": "Qwen/Qwen3-4B-GGUF", "file": "Qwen3-4B-{q}.gguf",
        "license": "Apache-2.0 (open); set llm.no_think = true", "params": "4B",
        "sha256": {"Q4_K_M": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
                   "Q5_K_M": "aca596860e8cb40af6539e3f2ea40df305f42515deac56d49c08d39a02e6533f",
                   "Q8_0": "8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300"}},
    "qwen2.5-1.5b": {
        "repo": "bartowski/Qwen2.5-1.5B-Instruct-GGUF", "file": "Qwen2.5-1.5B-Instruct-{q}.gguf",
        "license": "Apache-2.0 (open)", "params": "1.5B",
        "sha256": {"Q4_K_M": "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370",
                   "Q5_K_M": "cf240adc57e126e86102335f6565fb23e523b28d287c75bdb0759f064e8bb572",
                   "Q8_0": "7185d306cf45956c8c017cd0d3b05ecc6bc18b3ea8eb5c240dce40e87563db7f"}},
    "gemma3-4b": {
        "repo": "bartowski/google_gemma-3-4b-it-GGUF", "file": "google_gemma-3-4b-it-{q}.gguf",
        "license": "Gemma Terms of Use (not OSI)", "params": "4B",
        "sha256": {"Q4_K_M": "4996030242583a40aa151ff93f49ed787ac8c25e4120c3ae4588b2e2a7d1ae94",
                   "Q5_K_M": "7b2da98f1f31f3467ca8812122809ff6da3fa3f33bd181b350b9a21996db6cef",
                   "Q8_0": "0bce184b82f70ef6f1fb12c8d4984844baaa0bad0f4aae7150e443f803c4f509"}},
    "llama3.1-8b": {
        "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "file": "Meta-Llama-3.1-8B-Instruct-{q}.gguf",
        "license": "Llama 3.1 Community License (not OSI)", "params": "8B",
        "sha256": {"Q4_K_M": "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c",
                   "Q5_K_M": "14e10feba0c82a55da198dcd69d137206ad22d116a809926d27fa5f2398c69c7",
                   "Q8_0": "9da71c45c90a821809821244d4971e5e5dfad7eb091f0b8ff0546392393b6283"}},
}
# Every embedding file below was checked with llama.cpp for correct tokenization and for
# separating relevant from unrelated Spanish passages. The public GGUF conversions of
# multilingual-e5-small were tested and rejected: one declares the wrong tokenizer (every
# word becomes an unknown token) and another does not load.
EMBEDDERS = {
    "granite-107m": {
        "repo": "bartowski/granite-embedding-107m-multilingual-GGUF",
        "file": "granite-embedding-107m-multilingual-Q8_0.gguf",
        "license": "Apache-2.0 (open); multilingual, 384 dimensions",
        "sha256": "15691dfe830257f569a1e3521977351d16eac18e48e414908dc98ed9b8455e07"},
    "bge-small-en": {
        "repo": "CompendiumLabs/bge-small-en-v1.5-gguf", "file": "bge-small-en-v1.5-q8_0.gguf",
        "license": "MIT (open); English only, 384 dimensions",
        "sha256": "ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514"},
    "bge-m3": {
        "repo": "gpustack/bge-m3-GGUF", "file": "bge-m3-Q4_K_M.gguf",
        "license": "MIT (open); multilingual, 1024 dimensions, heavier",
        "sha256": "6d39681b26c61279ac1f82db35a04a05009e94c415b51c858ff571489a82fc06"},
}


def default_home() -> Path:
    return Path(os.environ.get("EDGEDOC_HOME") or Path.home() / "EdgeDocReview").expanduser()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    """Download with resume support and a simple progress line."""
    partial = target.with_suffix(target.suffix + ".part")
    done = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "edgedoc-provision"})
    if done:
        request.add_header("Range", f"bytes={done}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        if done and response.status != 206:
            done = 0  # server ignored the range: start again
        total = done + int(response.headers.get("Content-Length") or 0)
        with partial.open("ab" if done else "wb") as out:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if total:
                    print(f"\r    {done / 1e6:8.0f} / {total / 1e6:.0f} MB ({100 * done / total:5.1f}%)",
                          end="", flush=True)
    print()
    partial.replace(target)


def fetch(repo: str, file: str, sha256: str, license_text: str, models_dir: Path, manifest: dict) -> bool:
    target = models_dir / file
    print(f"- {file}  [{license_text}]")
    if target.exists() and sha256_of(target) == sha256:
        print("    already present, checksum verified")
    else:
        download(HF.format(repo=repo, file=file), target)
        actual = sha256_of(target)
        if actual != sha256:
            target.rename(target.with_suffix(target.suffix + ".corrupt"))
            print(f"    CHECKSUM MISMATCH: expected {sha256}, got {actual}. File set aside as .corrupt")
            return False
        print("    downloaded, checksum verified")
    manifest[file] = {"sha256": sha256, "bytes": target.stat().st_size, "source": f"huggingface.co/{repo}",
                      "license": license_text}
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify models (one-time, online).")
    parser.add_argument("--home", type=Path, default=default_home(), help="data folder (default: ~/EdgeDocReview)")
    parser.add_argument("--llm", nargs="*", default=["phi4-mini"], choices=sorted(LLMS), help="SLM presets")
    parser.add_argument("--quant", nargs="*", default=["Q4_K_M"], choices=["Q4_K_M", "Q5_K_M", "Q8_0"])
    parser.add_argument("--embed", nargs="*", default=["granite-107m"], choices=sorted(EMBEDDERS))
    parser.add_argument("--wheelhouse", action="store_true", help="also download Python wheels for offline install")
    parser.add_argument("--list", action="store_true", help="show the catalog and exit")
    args = parser.parse_args()

    if args.list:
        print("Language models (each in Q4_K_M, Q5_K_M and Q8_0):")
        for name, item in LLMS.items():
            print(f"  {name:<14} {item['params']:<5} {item['license']}")
        print("Embedding models:")
        for name, item in EMBEDDERS.items():
            print(f"  {name:<14} {item['license']}")
        return 0

    models_dir = args.home / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = models_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    ok = True
    for name in args.embed:
        item = EMBEDDERS[name]
        ok &= fetch(item["repo"], item["file"], item["sha256"], item["license"], models_dir, manifest)
    for name in args.llm:
        item = LLMS[name]
        for quant in args.quant:
            ok &= fetch(item["repo"], item["file"].format(q=quant), item["sha256"][quant], item["license"],
                        models_dir, manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest written: {manifest_path}")

    if args.wheelhouse:
        wheelhouse = args.home / "wheelhouse"
        requirements = Path(__file__).resolve().parent.parent / "requirements.txt"
        print(f"Downloading wheels into {wheelhouse}")
        code = subprocess.call([sys.executable, "-m", "pip", "download", "-r", str(requirements), "-d",
                                str(wheelhouse), "--only-binary=:all:", "--extra-index-url", WHEEL_INDEX])
        ok &= code == 0
    print("Provisioning complete. The system can now run with the network disabled." if ok
          else "Provisioning finished WITH ERRORS.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
