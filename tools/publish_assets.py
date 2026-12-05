"""Publish verified release assets using the local GitHub credential helper."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

REPOSITORY = "pkadui/Spire-2-"
TAG = "experiment-archive-20261205"
API = f"https://api.github.com/repos/{REPOSITORY}"


def credentials():
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"}
    result = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                            text=True, capture_output=True, check=True, env=env)
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    return fields["password"]


def request(token, method, url, payload=None, *, content_type="application/json", size=None):
    host = urllib.parse.urlparse(url).hostname
    if host not in {"api.github.com", "uploads.github.com"}:
        raise ValueError(f"Unexpected GitHub upload host: {host}")
    headers = {"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
               "Content-Type": content_type, "User-Agent": "Spire-2 research archive"}
    if size is not None:
        headers["Content-Length"] = str(size)
    if isinstance(payload, dict):
        payload = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, method=method, data=payload, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def assets_on_github(token, release_id):
    files, page = {}, 1
    while True:
        items = request(token, "GET", f"{API}/releases/{release_id}/assets?per_page=100&page={page}")
        if not items:
            return files
        files.update({a["name"]: a for a in items})
        page += 1


def consistent(remote, expected):
    return (remote and remote["state"] == "uploaded" and remote["size"] == expected["bytes"]
            and remote.get("digest") == "sha256:" + expected["sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--commit", required=True)
    p.add_argument("--publish", action="store_true")
    p.add_argument("--groups", nargs="*", type=Path, default=[])
    args = p.parse_args()
    description = (
        "故障机器人策略研究的冻结快照。包括离线蒸馏、Reasoning SFT、OPD、Reason 战斗 PPO、"
        "跨角色评测、原始 Reason、中文回放及训练权重。\n\n"
        "下载索引、SHA-256 和恢复说明请见仓库 README。"
    )
    m = json.loads(args.manifest.read_text(encoding="utf-8"))
    token = credentials()
    releases = request(token, "GET", f"{API}/releases?per_page=100")
    release = next((r for r in releases if r["tag_name"] == TAG), None)
    if release is None:
        release = request(token, "POST", f"{API}/releases",
                          {"tag_name": TAG, "target_commitish": args.commit, "name": "实验归档 2026-12-05",
                           "body": description, "draft": True})
    rid = release["id"]
    uploaded = assets_on_github(token, rid)
    for asset in m["assets"]:
        name = asset["name"]
        if consistent(uploaded.get(name), asset):
            print("Already verified", name, flush=True)
            continue
        path = next((directory / name for directory in args.groups if (directory / name).is_file()), None)
        if not path:
            print("Pending local transfer", name, flush=True)
            continue
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != asset["sha256"]:
                raise ValueError(f"Checksum mismatch: {name}")
        if uploaded.get(name):
            raise ValueError(f"A different asset already exists: {name}")
        url = release["upload_url"].split("{", 1)[0] + "?" + urllib.parse.urlencode({"name": name})
        for attempt in range(3):
            try:
                with path.open("rb") as source:
                    result = request(token, "POST", url, source, content_type="application/octet-stream", size=asset["bytes"])
                break
            except (OSError, urllib.error.HTTPError) as error:
                if isinstance(error, urllib.error.HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                    raise
                result = assets_on_github(token, rid).get(name)
                if consistent(result, asset):
                    break
                if result or attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        if not consistent(result, asset):
            raise ValueError(f"GitHub asset check failed: {name}")
        print("Uploaded and verified", name, asset["bytes"], flush=True)
    if args.publish:
        verify = assets_on_github(token, rid)
        if not all(consistent(verify.get(a["name"]), a) for a in m["assets"]):
            raise SystemExit("Release remains a draft because assets are missing or differ")
        release = request(token, "PATCH", f"{API}/releases/{rid}",
                          {"draft": False, "target_commitish": args.commit})
        print(release["html_url"], flush=True)


if __name__ == "__main__":
    main()
