"""Download and verify the release archives, then restore experiment-relative paths."""

import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, asset, cache):
    path = cache / asset["name"]
    expected = asset["sha256"]
    if path.is_file() and digest(path) == expected:
        return path
    temporary = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(f"{url}/{urllib.parse.quote(asset['name'])}",
                                     headers={"User-Agent": "Spire-2 research archive"})
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
        shutil.copyfileobj(response, out, length=2**20)
    if temporary.stat().st_size != asset["bytes"] or digest(temporary) != expected:
        raise ValueError(f"Checksum mismatch: {asset['name']}")
    temporary.replace(path)
    return path


def extract(archive, root, allowed):
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            path = (root / member.name).resolve()
            if not member.isfile() or member.name not in allowed or not path.is_relative_to(root / "experiments"):
                raise ValueError(f"Unexpected archive member: {member.name}")
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as out:
                temporary = Path(out.name)
                try:
                    with tar.extractfile(member) as source:
                        shutil.copyfileobj(source, out)
                    out.close()
                    if not path.exists():
                        temporary.replace(path)
                finally:
                    out.close()
                    temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=ROOT / "bundles" / "download")
    parser.add_argument("--asset", action="append", default=[], help="Asset name or glob. Repeat to select multiple assets.")
    parser.add_argument("--data-only", action="store_true", help="Skip model weights and optimizer snapshots.")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "docs/archives.json").read_text(encoding="utf-8"))
    assets = {a["name"]: a for a in manifest["assets"]}
    selected = {name for name in assets if not args.asset or any(fnmatch.fnmatchcase(name, p) for p in args.asset)}
    if args.data_only:
        selected = {name for name in selected if "weights" not in name and not name.startswith("weight-")}
    if not selected:
        parser.error("No release assets match the requested options")
    cache, root = args.cache.resolve(), args.dest.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    by_asset = {}
    for entry in manifest["files"]:
        if "asset" in entry:
            by_asset.setdefault(entry["asset"], set()).add(entry["path"])
    for name in assets:
        if name in selected:
            local = download(manifest["download_base"], assets[name], cache)
            if name.endswith(".tar.gz"):
                extract(local, root, by_asset.get(name, set()))
            print("Verified", name, flush=True)
    for entry in manifest["files"]:
        parts = entry.get("parts", [])
        if not parts or not all(part["name"] in selected for part in parts):
            continue
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root / "experiments"):
            raise ValueError(f"Unexpected checkpoint path: {entry['path']}")
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        with temporary.open("wb") as out:
            for part in parts:
                with (cache / part["name"]).open("rb") as source:
                    shutil.copyfileobj(source, out, length=2**20)
        if temporary.stat().st_size != entry["bytes"]:
            raise ValueError(f"Joined checkpoint size differs: {entry['path']}")
        temporary.replace(path)


if __name__ == "__main__":
    main()
