"""Build a public research snapshot without bundling installed dependencies."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile

DEPENDENCIES = {
    "alpha_replays", "AlphaDefect-Public", "game_v01111", "game-v0.111.0", "qwen3-0.6b",
    "NanoJev", "driver", "dotnet", "wheelhouse", "model", "game", "experiment-user",
    "cache", "tmp", "obj", "bin", "__pycache__", "sealed_20261202",
}
TEXT = {".py", ".sh", ".md", ".json", ".jsonl", ".csv", ".tsv", ".log", ".txt", ".yaml", ".yml", ".toml",
        ".patch", ".sha256", ".cs", ".csproj", ".sln"}
CODE = {".py", ".sh", ".md", ".patch", ".cs", ".csproj", ".sln"}
DATA_BINARY = {".pt", ".safetensors", ".npz", ".npy", ".png", ".jpg", ".webp"}
PRIVATE_ROOT = re.compile(rb"/home/u\d{10,}/nanojev_smoke\.[A-Za-z0-9_-]+")
PRIVATE_WIN = re.compile(rb"(?:/?[A-Za-z]:[/\\]+Users[/\\]+[^/\\\s\"\x27]+[/\\]+Downloads[/\\]+JOB[/\\]+)")
ACCOUNT = re.compile(rb"(?<![A-Za-z0-9])u\d{10,}(?![A-Za-z0-9])")
PRIVATE_IP = re.compile(rb"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])")
SECRET = re.compile(
    rb"(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9_]{25,}|github_pat_[A-Za-z0-9_]{40,}|"
    rb"hf_[A-Za-z0-9]{24,}|sk-(?:proj-)?[A-Za-z0-9_-]{30,}|AKIA[A-Z0-9]{16}|Bupt[0-9]{4,}\.)"
)
TEACHERS = {"teacher_v130978.pt", "student_e_v165018.pt"}
MAIN_WEIGHTS = {
    "runs/main-hard/best.safetensors", "runs/main-soft/best.safetensors",
    "defect_clear_20261128/runs/S1/best.pt", "defect_distill_scale_20261129/runs/stage3/best.pt",
}


def clean(data, name):
    if SECRET.search(data):
        raise ValueError(f"Possible credential in {name}")
    public = PRIVATE_ROOT.sub(b"$EXPERIMENT_ROOT", data)
    public = PRIVATE_WIN.sub(b"", public)
    public = ACCOUNT.sub(b"experiment-user", public)
    return PRIVATE_IP.sub(b"<experiment-host>", public)


def pack_text(path, rel):
    original = path.read_bytes()
    compressed = path.suffix == ".gz"
    data = gzip.decompress(original) if compressed else original
    public = clean(data, rel)
    if data == public:
        return original, False
    return (gzip.compress(public, mtime=0) if compressed else public), True


def safe_archive(path, group):
    """Inspect small historical archives, then publish sanitized members individually."""
    with tarfile.open(path, "r:*") as source:
        for member in source:
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.is_absolute() or ".." in name.parts
                    or any(p in DEPENDENCIES or p.startswith(".") for p in name.parts)
                    or member.size > 150 * 2**20):
                continue
            suffix = name.suffix
            if suffix == ".gz":
                suffix = name.with_suffix("").suffix
            if suffix not in TEXT and suffix not in {".json", ".jsonl"}:
                continue
            raw = source.extractfile(member).read()
            data = gzip.decompress(raw) if name.suffix == ".gz" else raw
            sanitized = clean(data, f"{path.name}:{member.name}")
            if sanitized != data:
                raw = gzip.compress(sanitized, mtime=0) if name.suffix == ".gz" else sanitized
            yield group + "/" + name.as_posix(), raw, data != sanitized


def category(rel, mode):
    if mode == "local":
        return "local-records"
    first = rel.split("/", 1)[0]
    if first.startswith("defect_qwen4b_reason_ppo"):
        return "4b-reason-ppo"
    if first.startswith("defect_qwen4b_action_opd"):
        return "4b-action-opd"
    if first.startswith("defect_qwen4b") or first == "a10_benchmark_50":
        return "4b-sft-and-evaluation"
    return "06b-distillation-and-rl"


class Archive:
    def __init__(self, dest, prefix, entries):
        self.dest, self.prefix, self.entries = dest, prefix, entries
        self.file, self.name, self.number, self.size = None, None, 0, 0

    def add(self, rel, data, changed=False):
        size = len(data) if isinstance(data, bytes) else data.stat().st_size
        if self.file is None or self.size + size > 800 * 2**20:
            if self.file is not None:
                self.file.close()
            self.number += 1
            self.name = f"{self.prefix}-{self.number:02d}.tar.gz"
            self.file = tarfile.open(self.dest / self.name, "w:gz", compresslevel=3)
            self.size = 0
        name = "experiments/" + rel
        if isinstance(data, bytes):
            info = tarfile.TarInfo(name)
            info.size, info.mode = size, 0o755 if rel.endswith(".sh") else 0o644
            self.file.addfile(info, io.BytesIO(data))
        else:
            info = tarfile.TarInfo(name)
            info.size, info.mode = size, 0o644
            with data.open("rb") as handle:
                self.file.addfile(info, handle)
        self.entries.append({"path": name, "asset": self.name, "bytes": size, "redacted": changed})
        self.size += size

    def close(self):
        if self.file is not None:
            self.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--mode", choices=["server", "local"], required=True)
    parser.add_argument("--large-weights", action="store_true",
                        help="Include the listed large reference checkpoints as individual files or split files")
    args = parser.parse_args()
    src, dest = args.source.resolve(), args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    entries, omitted, archives = [], [], {}

    def archive(name):
        if name not in archives:
            archives[name] = Archive(dest, name, entries)
        return archives[name]

    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if d not in DEPENDENCIES and not d.startswith(".")
                         and not (Path(root) / d).is_symlink() and (Path(root) / d).resolve() != dest)
        for filename in sorted(files):
            path = Path(root) / filename
            if (path.is_symlink() or filename.startswith(".") or filename.endswith((".pid", ".lock", ".partial", ".tmp"))
                    or filename in TEACHERS or filename in {"inputs.tar", "game_v01111_inputs.tar.gz",
                                                            "offline_inputs.tar.gz", "engine_isolation_fix.tar.gz",
                                                            "engine_v111_source.tar.gz"}):
                continue
            rel = path.relative_to(src).as_posix()
            if rel.startswith("alphadefect_ppo_sources/") and not rel.endswith((".md", ".py", ".json")):
                continue
            if path.name.endswith(".tar.gz"):
                if args.mode == "local":
                    stem = rel[:-7] + "_unpacked"
                    for child, raw, changed in safe_archive(path, stem):
                        archive("local-historical-exports").add(child, raw, changed)
                continue
            if path.suffix in TEXT or (path.suffix == ".gz" and path.with_suffix("").suffix in TEXT):
                data, redacted = pack_text(path, rel)
                is_source = path.suffix in CODE or filename in {"seed_manifest.json", "MAINLINE.json", "summary.json",
                                                               "manifest.json", "a10_test50.json"}
                name = f"{args.mode}-source" if is_source and len(data) < 6 * 2**20 else category(rel, args.mode)
                archive(name).add(rel, data, redacted)
            elif path.suffix in DATA_BINARY:
                size = path.stat().st_size
                group = category(rel, args.mode)
                if path.suffix in {".pt", ".safetensors"}:
                    if size > 220 * 2**20:
                        if rel in MAIN_WEIGHTS and args.large_weights:
                            hashes = []
                            with path.open("rb") as f:
                                for i, block in enumerate(iter(lambda: f.read(384 * 2**20), b""), 1):
                                    name = "weight-" + rel.replace("/", "--") + f".part{i:02d}"
                                    (dest / name).write_bytes(block)
                                    hashes.append({"name": name, "sha256": hashlib.sha256(block).hexdigest(),
                                                   "bytes": len(block)})
                            entries.append({"path": "experiments/" + rel, "parts": hashes, "bytes": size})
                        else:
                            omitted.append({"path": rel, "bytes": size, "reason": "large full-model snapshot"})
                        continue
                    if path.suffix == ".pt" and zipfile.is_zipfile(path):
                        with zipfile.ZipFile(path) as z:
                            for member in z.namelist():
                                if member.endswith((".pkl", ".json")) and clean(z.read(member), rel) != z.read(member):
                                    raise ValueError(f"Private path in binary checkpoint {rel}")
                    group += "-weights"
                archive(group).add(rel, path)
    for bundle in archives.values():
        bundle.close()
    assets = []
    for f in sorted(dest.iterdir()):
        with f.open("rb") as h:
            digest = hashlib.file_digest(h, "sha256").hexdigest()
        assets.append({"name": f.name, "bytes": f.stat().st_size, "sha256": digest})
    (dest / f"{args.mode}-inventory.json").write_text(json.dumps(
        {"assets": assets, "files": entries, "omitted": omitted}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(f"{len(entries)} files, {len(assets)} assets, {sum(a['bytes'] for a in assets):,} bytes", flush=True)


if __name__ == "__main__":
    main()
