# 环境与复现

## 上游固定版本

| 依赖 | 版本和用途 |
| --- | --- |
| [AlphaDefect 回放](https://github.com/hmty-CHEN/alphadefect-evaluation-runs/tree/d6d366518b84a98b39602847cceadc0933c6c6f6) | `d6d366518b84a98b39602847cceadc0933c6c6f6`，`v130051` 原始回放与格式 |
| [AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public/tree/f77831b6ea77b8ece32daf1912154ae081da875c) | `f77831b6ea77b8ece32daf1912154ae081da875c`，headless 引擎，使用其 `game-v0.111.0` 源码 |
| [AlphaDefect 权重](https://github.com/hmty-CHEN/AlphaDefect-Public/releases/tag/weights-v1) | v130978 教师池快照与 `student_e_v165018.pt`。下载位置和权重指纹见[早期结果](../experiments/RESULTS.md)及[动作40K权重清单](../experiments/defect_qwen4b_action_opd40k_20261201/archive_metadata/MAINLINE.json) |
| [NanoJev](https://github.com/TianyuCodings/NanoJev/tree/45b629283ddeb3b3784806f352bbf5e97f71dd40) | `45b629283ddeb3b3784806f352bbf5e97f71dd40`，原始 Choice 训练器，MIT |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | `c1899de289a04d12100db370d81485cdf75e47ca`，0.6B 基础模型 |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | `1cfa9a7208912126459214e8b04321603b3df60c`，4B 基础模型 |
| [AlphaDefect 论文](https://arxiv.org/abs/2611.31076) | 教师双头、课程和奖励设置。公开材料提供日志和评估回放，完整 PPO 逐步训练轨迹的公开下载未找到 |

游戏 v0.111.1 程序集和本地化资源取自各自合法安装。上游源码、基础模型、教师权重从各自发行方获取并遵循原条款。仓库保留原实验生成的快照和上游指纹。

## 离线评估与训练

先在仓库根目录恢复数据。建议在独立副本进行新训练。

    python tools/restore.py --data-only
    cd experiments
    python3.11 -m venv .venv

在 Linux 中使用 `.venv/bin/python`。历史依赖版本见 `verified_results/logs/requirements_resolved.txt` 和动作40K的 `archive_metadata/python_packages.txt`，按本机驱动选对应 CUDA 轮子。0.6B 基础权重放在 `experiments/qwen3-0.6b/`。4B 模型与 tokenizer 放在 `experiments/defect_qwen4b_lora_20261130/model/` 并写入固定 revision 的 `revision.txt`。20K 阶段的 `model/` 指向同一份 4B 文件。权重校验参见 `archive_metadata/base_weight_checksums.txt`。

将 NanoJev 克隆到 `experiments/NanoJev` 固定到上表 revision，再在该副本应用 `../nanojev_experiment_changes.patch`。重建原始数据时把 AlphaDefect 回放放在 `experiments/alpha_replays`。

    .venv/bin/python -B prepare_defect.py --repo alpha_replays --out data --seed 17
    .venv/bin/python -B NanoJev/scripts/train_pipeline_decisions.py --input data/smoke/hard --validate-only
    .venv/bin/python -B NanoJev/scripts/train_pipeline_decisions.py --input data/smoke/soft --validate-only
    bash run_offline.sh smoke

复用已归档的 `data/` 时可跳过重建。历史训练脚本可能为防止覆盖而要求输出目录不存在，在复现实验副本中另设输出。已导出的 NLL、动作一致率、KL 与 bootstrap 分布可在 CPU 上读取，无需重新训练。

## 在线引擎与 A10 评测

1. 从固定版 AlphaDefect-Public 取 `game-v0.111.0` 放到 `experiments/game-v0.111.0`。项目沿用该目录名，编译和运行时使用实际的 v0.111.1 游戏副本，`release_info.json` 标识真实游戏版本。引擎需用 .NET 9 编译，`Sts2GameDir` 指向该副本。将 dotnet 安装在 `experiments/dotnet`，或调整入口里 `env.DOTNET` 的路径。
2. 将 v0.111.1 游戏文件放在 `experiments/game_v01111`，按阶段启用 `STS2_GAME_DIR`。4B 的 `defect_qwen4b_lora_20261130_20k/game` 指向这个副本。玩法文本渲染需要对应语言的本地化资源。项目自用副本将 `VirtualFs.UserDir` 改为 `Path.Combine(GameAssemblies.Dir, "experiment-user")`，把游戏状态隔离在实验目录。
3. 下载相应 Release 权重包并核对权重指纹。动作40K适配器为 `defect_qwen4b_action_opd40k_20261201/training/full/adapter_40000.pt`，Reason 战斗 PPO 为 `defect_qwen4b_reason_ppo_20261202/output/adapter_08.pt`。标签词表、候选顺序、seed、游戏版本和解码设置都影响结果。
4. 入口见 `a10_benchmark_50/run_benchmark.py`、`defect_qwen4b_action_opd40k_20261201/evaluate_modes.py` 和 `defect_qwen4b_reason_ppo_20261202/train.py`。后者的 `--eval-only` 校验已完成的训练 checkpoint，并补跑缺失评测。全量归档已含完成的逐 seed 记录。评估新配置时，在隔离副本里使用新的输出路径。

历史脚本里少数启动路径由原服务器目录和运行器决定。恢复依赖后从对应阶段 README、配置和日志定位入口。归档复验核对了文件与既有结果，在线复现实验还依赖上面的游戏版本和运行环境。

## 读取实战记录

动作40K对照在 `experiments/defect_qwen4b_action_opd40k_20261201/a10_test50/`，老评测的对局按解码模式和 seed 归档。Reason 战斗 PPO 的固定 50 局评测在 `experiments/defect_qwen4b_reason_ppo_20261202/output/eval/`。其中 `action40k_reason` 的战斗生成理由，运营直接选动作，与 PPO 共用运营。

两局复跑 JSONL 每行一个实际引擎动作，`step` 为零基索引。`combat_reason` 有模型生成的 Reason，`macro_direct` 由固定运营权重选动作，`forced` 表示只有一个合法动作。英文原文可能含有停止标记、重复和错误数值。中文回放单独展示实际引擎结果。终局的 `win` 字段决定通关与否，结束过场后游戏终局 HP 字段可能归零。
