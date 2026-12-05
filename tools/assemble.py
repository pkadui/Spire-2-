"""Assemble the browsable repository and the release catalogue from verified bundles."""

import hashlib
import json
from pathlib import Path
import re
import tarfile

from restore import extract

ROOT = Path(__file__).resolve().parent.parent
TAG = "experiment-archive-20261205"
RELEASE = f"https://github.com/pkadui/Spire-2-/releases/tag/{TAG}"
DOWNLOAD = f"https://github.com/pkadui/Spire-2-/releases/download/{TAG}"


def read_manifest(mode):
    path = ROOT / "bundles" / mode / f"{mode}-inventory.json"
    return json.loads(path.read_text(encoding="utf-8"))


def extract_sources(mode, manifest):
    for asset in manifest["assets"]:
        name = asset["name"]
        if not name.startswith(f"{mode}-source-"):
            continue
        path = ROOT / "bundles" / mode / name
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != asset["sha256"]:
                raise ValueError(f"Changed source bundle: {name}")
        allowed = {f["path"] for f in manifest["files"] if f.get("asset") == name}
        extract(path, ROOT, allowed)


def add_ppo_history(manifest):
    name = "experiments/defect_qwen4b_reason_ppo_20261202/output/training.json"
    if (ROOT / name).exists():
        return
    member = next(f for f in manifest["files"] if f["path"] == name)
    asset = next(a for a in manifest["assets"] if a["name"] == member["asset"])
    path = ROOT / "bundles/server" / asset["name"]
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != asset["sha256"]:
            raise ValueError(f"Changed training bundle: {asset['name']}")
    with tarfile.open(path, "r:gz") as archive:
        history = archive.extractfile(name).read()
    if len(json.loads(history)) != 8:
        raise ValueError("Expected eight verified PPO rounds")
    (ROOT / name).write_bytes(history)


def split_replay(path):
    output = path.parent / path.name.removesuffix(".md")
    if output.is_dir():
        return
    content = path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^## 第 (\d+) 层\n", content)
    if len(blocks) < 3:
        raise ValueError(f"No floor sections in {path}")
    output.mkdir()
    summary = blocks[0]
    summary = re.sub(r"\(#第-(\d+)-层\)", lambda m: f"({output.name}/floor-{int(m[1]):02d}.md)", summary)
    summary = re.sub(r"\[逐步原始记录\]\(\./[^)]+\)", f"[下载完整回放与原始 JSONL]({RELEASE})", summary)
    path.write_text(summary, encoding="utf-8")
    for i in range(1, len(blocks), 2):
        floor = int(blocks[i])
        name = output / f"floor-{floor:02d}.md"
        previous = int(blocks[i - 2]) if i > 1 else None
        following = int(blocks[i + 2]) if i + 2 < len(blocks) else None
        links = [f"[回放总览](../{path.name})"]
        if previous is not None:
            links.insert(0, f"[第 {previous} 层](floor-{previous:02d}.md)")
        if following is not None:
            links.append(f"[第 {following} 层](floor-{following:02d}.md)")
        name.write_text(f"# 第 {floor} 层\n\n" + " · ".join(links) + "\n\n" + blocks[i + 1].lstrip(),
                        encoding="utf-8")


def main():
    modes = ["server", "local"]
    manifests = [read_manifest(mode) for mode in modes]
    for mode, manifest in zip(modes, manifests, strict=True):
        extract_sources(mode, manifest)
    add_ppo_history(manifests[0])
    manifest = {
        "download_base": DOWNLOAD,
        "assets": [a for m in manifests for a in m["assets"]],
        "files": [entry for m in manifests for entry in m["files"]],
        "large_snapshots_outside_release": [entry for m in manifests for entry in m["omitted"]],
    }
    (ROOT / "docs/archives.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    replay_dir = ROOT / "experiments/defect_qwen4b_reason_ppo_20261202/winning_replays_20261203"
    for seed in ("D7J65ZBA", "6BB69CEW"):
        split_replay(replay_dir / f"{seed}_中文回放.md")
    assets = manifest["assets"]
    text = [
        "# 归档索引", "",
        f"[完整 Release]({RELEASE})共 **{len(assets)} 个资产、{sum(a['bytes'] for a in assets) / 2**30:.2f} GiB**。"
        "资产内路径以 `experiments/` 开头。源自本机和服务器两个快照，部分路径在两个来源同时存在。"
        "恢复先读服务器包，再补本机独有内容。Git 已有的可浏览文件优先保留。", "",
        "| 资产 | 体积（MiB） | SHA-256 |", "| --- | ---: | --- |",
    ]
    for a in assets:
        text.append(f"| [{a['name']}]({DOWNLOAD}/{a['name']}) | {a['bytes'] / 2**20:.2f} | `{a['sha256']}` |")
    text.extend([
        "", "每个文件的所在包和大小见 [archives.json](archives.json)。其中 `redacted: true` 表示文本中的本机或服务器路径已匿名化。"
        "不含第三方游戏程序集、已安装的运行环境、基础权重与原样复制的上游数据。"
        "早期全量历史模型快照单列在 `large_snapshots_outside_release`。相关配置、指标和训练数据随各阶段包保留。", "",
        "## 按用途恢复", "",
        "- 全部实验数据和回放可以运行 `python tools/restore.py --data-only`。",
        "- 动作40K训练与评测可用 `python tools/restore.py --asset '4b-action-opd*'`。",
        "- Reason 战斗 PPO 训练、两局原始 Reason 和适配器可用 "
        "`python tools/restore.py --asset '4b-reason-ppo*' --asset 'local-records-01.tar.gz'`。",
        "- 额外的本机早期导出包解开为带 `_unpacked` 的历史子目录。"
        "`tools/restore.py` 校验包后解压，每个包也可以单独下载或用 tar 解压。", "",
        "## 复跑对照", "",
        "原始 JSONL 和引擎逐步状态位于 `experiments/defect_qwen4b_reason_ppo_20261202/winning_replays_20261203/`。"
        "服务器生成的记录位于其 `output/`，本机回收副本位于同目录的上一级。"
        "Git 内的中文回放按楼层分页面，Release 里的本机源码包保留完整单文件版。", "",
    ])
    (ROOT / "docs/ARCHIVE.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()
