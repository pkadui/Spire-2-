# 归档索引

[完整 Release](https://github.com/pkadui/Spire-2-/releases/tag/experiment-archive-20261205)共 **14 个资产、2.78 GiB**。资产内路径以 `experiments/` 开头。源自本机和服务器两个快照，部分路径在两个来源同时存在。恢复先读服务器包，再补本机独有内容。Git 已有的可浏览文件优先保留。

| 资产 | 体积（MiB） | SHA-256 |
| --- | ---: | --- |
| [06b-distillation-and-rl-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/06b-distillation-and-rl-01.tar.gz) | 308.51 | `ea722138155c68909b8d49d1d9f762f480df68248ca72e99bdf220167a21db26` |
| [06b-distillation-and-rl-weights-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/06b-distillation-and-rl-weights-01.tar.gz) | 54.21 | `22a48783380ef77eccee898eb3ecc8c507fb4ae01a9b6913663e8975e215600d` |
| [4b-action-opd-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/4b-action-opd-01.tar.gz) | 28.88 | `70213cd1881f2f541594c8573f80797ea4184c0c5ef0325a19b32e4327eebd9c` |
| [4b-action-opd-weights-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/4b-action-opd-weights-01.tar.gz) | 573.35 | `bc6298162deb6a2a78a894bce277197d0ebc89407793aa5d5a88305237ce8477` |
| [4b-reason-ppo-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/4b-reason-ppo-01.tar.gz) | 21.62 | `9dc8b00a61bc117ef5be6c9eee1d58606684d96ca45d5485b2b12971df6a8b55` |
| [4b-reason-ppo-weights-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/4b-reason-ppo-weights-01.tar.gz) | 643.25 | `da34b1af91320329308b407acffdac1903efb50f21db17dc5b242fb3b45bb125` |
| [4b-sft-and-evaluation-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/4b-sft-and-evaluation-01.tar.gz) | 92.53 | `384d616490b4af3ac7225c6fcb03e506619ec69ade790722f399f1ba12f6dcaa` |
| [4b-sft-and-evaluation-weights-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/4b-sft-and-evaluation-weights-01.tar.gz) | 697.63 | `b2fd6beda8d3b9f3812289c4198522a0c10ad6101591bee2f7937aeda83017d8` |
| [4b-sft-and-evaluation-weights-02.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/4b-sft-and-evaluation-weights-02.tar.gz) | 309.28 | `01cddde1181c2549fbfb24f61ef544ab668df27632b96206c354c8a18c601563` |
| [server-source-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/server-source-01.tar.gz) | 0.45 | `30631c50349ca29ebcee7c5d6db93423b1251e7d58b8f75dfbd55bec3421e690` |
| [local-historical-exports-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/local-historical-exports-01.tar.gz) | 9.79 | `bac8bd7d9508e938729ed194bbaf0fb93cbaec2581cb63cf27a5178848ed5346` |
| [local-records-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/local-records-01.tar.gz) | 44.85 | `3952bedd7f9a3ecd2cf43cbc92fcdc561cdc254c6cfb1f1e3a62ea8f4927964a` |
| [local-records-weights-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/local-records-weights-01.tar.gz) | 58.55 | `5acf3bdc049bfe2dcfe03b5f80ea9aaa80d49e6a2886fc4eb920494eea349797` |
| [local-source-01.tar.gz](https://github.com/pkadui/Spire-2-/releases/download/experiment-archive-20261205/local-source-01.tar.gz) | 0.97 | `05b9ce2141bf20cb8cb5cde4e28a9612a74295e25cc779f93969254ea3bac811` |

每个文件的所在包和大小见 [archives.json](archives.json)。其中 `redacted: true` 表示文本中的本机或服务器路径已匿名化。不含第三方游戏程序集、已安装的运行环境、基础权重与原样复制的上游数据。早期全量历史模型快照单列在 `large_snapshots_outside_release`。相关配置、指标和训练数据随各阶段包保留。

## 按用途恢复

- 全部实验数据和回放可以运行 `python tools/restore.py --data-only`。
- 动作40K训练与评测可用 `python tools/restore.py --asset '4b-action-opd*'`。
- Reason 战斗 PPO 训练、两局原始 Reason 和适配器可用 `python tools/restore.py --asset '4b-reason-ppo*' --asset 'local-records-01.tar.gz'`。
- 额外的本机早期导出包解开为带 `_unpacked` 的历史子目录。`tools/restore.py` 校验包后解压，每个包也可以单独下载或用 tar 解压。

## 复跑对照

原始 JSONL 和引擎逐步状态位于 `experiments/defect_qwen4b_reason_ppo_20261202/winning_replays_20261203/`。服务器生成的记录位于其 `output/`，本机回收副本位于同目录的上一级。Git 内的中文回放按楼层分页面，Release 里的本机源码包保留完整单文件版。
