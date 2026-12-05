"""Verify pack contents and remove OS account metadata from tar headers."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import time


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_and_clean(asset, inventory, directory):
    path = directory / asset["name"]
    expected = {f["path"]: f["bytes"] for f in inventory["files"] if f.get("asset") == path.name}
    if sha256(path) != asset["sha256"]:
        raise ValueError(f"Checksum differs before verification: {asset['name']}")
    with tarfile.open(path, "r:gz") as source:
        members = source.getmembers()
        if {m.name: m.size for m in members} != expected or len(members) != len(expected):
            raise ValueError(f"Archive membership differs: {asset['name']}")
        for m in members:
            posix = PurePosixPath(m.name)
            if posix.parts[0] != "experiments" or ".." in posix.parts or not m.isfile():
                raise ValueError(f"Invalid member: {m.name}")
        clean = not any(m.uname or m.gname or m.uid or m.gid for m in members)
    if not clean:
        temporary = path.with_suffix(".part")
        with tarfile.open(path, "r|gz") as source, tarfile.open(temporary, "w:gz", compresslevel=2) as dest:
            for m in source:
                meta = tarfile.TarInfo(m.name)
                meta.size, meta.mode = m.size, m.mode & 0o755
                dest.addfile(meta, source.extractfile(m))
        temporary.replace(path)
        asset.update(bytes=path.stat().st_size, sha256=sha256(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--wait-for-downloads", action="store_true")
    args = parser.parse_args()
    directory = args.inventory.parent
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    for asset in inventory["assets"]:
        if args.wait_for_downloads:
            path = directory / asset["name"]
            deadline = time.monotonic() + 900
            while not path.is_file() or path.stat().st_size != asset["bytes"]:
                if time.monotonic() >= deadline:
                    raise FileNotFoundError(path)
                time.sleep(3)
        verify_and_clean(asset, inventory, directory)
        print("Verified", asset["name"], flush=True)
        temp = args.inventory.with_suffix(".part")
        temp.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.inventory)


if __name__ == "__main__":
    main()
