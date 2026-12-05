# AlphaDefect 整局蒸馏与 PPO 核对

2026-11-28。公开代码核对基于 `f77831b6ea77b8ece32daf1912154ae081da875c`。在线环境沿用游戏 v0.111.1，本次完成数据核验和 Boss 起始状态恢复检查。

## 战斗内外如何拆分

AlphaDefect 共享观测编码器，战斗和战斗外各有一套动作打分头及价值头。按游戏是否处于战斗中路由，战斗中的选牌弹窗仍属战斗。整局模式 `MODE_RUN=1` 和单场练习模式 `MODE_COMBAT=0` 是另一项输入，整局里的战斗动作也使用 `MODE_RUN=1`。回放的 `g[8]` 表示战斗状态，`d=1` 也走战斗头。 [论文 §2.1–2.3](https://arxiv.org/html/2611.31076v1) · [回放字段](https://github.com/hmty-CHEN/alphadefect-evaluation-runs/blob/main/docs/replay-format.md)

PPO 的战斗优势沿逐步决策计算。战斗外优势只沿战斗外决策序列计算，把两次战斗外决策之间的奖励累加到前一次决策上。两组优势分别标准化。Defect v165018 未启用按每场战斗结束截断 GAE 的选项，整局长轨迹仍可在地图节点分段自举。 [论文附录 B 表 9](https://arxiv.org/html/2611.31076v1#A2) · [公开训练器](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/f77831b6ea77b8ece32daf1912154ae081da875c/game-v0.111.0/python/sts2rl/train.py#L251)

## 数据与可用范围

论文报告六个角色合计约 142 亿条训练决策和 25 天训练。Defect v165018 是用于后续蒸馏的 PPO checkpoint，发布的 `student_e_v165018.pt` 元数据记录累计 `6,698,310,938` 步，含方法开发。该配置用 8 个采样进程各带 42 个引擎，75% 引擎跑整局，每次更新用 131,072 条决策，整局累计至少 64 步后等到下一次地图决策再切段。公开清单和发布资产中未找到完整的逐动作 PPO 训练轨迹。 [论文 §2.3、表 3、附录 B](https://arxiv.org/html/2611.31076v1) · [官方数据清单](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/main/data/README.md)

论文官方评估的 `student e` 在 v165018 的基础上用 16 个后期 checkpoint 的平均动作概率做软标签蒸馏，使用约 26.2 万个训练期记录的局面，并约束学生价值贴近蒸馏起点。也未在公开清单中找到这批原始局面。当前可以直接用发布的 `student e` 推理并采集新的教师分布。 [论文附录 B.3](https://arxiv.org/html/2611.31076v1#A2.SS3) · [权重发布](https://github.com/hmty-CHEN/AlphaDefect-Public/releases/tag/weights-v1)

| 数据 | 本次核验 | 可用于 |
| --- | --- | --- |
| `learner_log_machineB.csv.gz` | 164,774 行、91 列，末行 v158025、累计 6,187,425,859 步。回滚导致版本号重复，分析时按时间排序。 | 核对训练曲线、各阶段表现与 PPO 指标。 |
| `boss3_exam.json` | 175 个真实三幕双 Boss 起始状态，含玩家快照和后续遭遇。在 v0.111.1 上 175/175 能恢复出可执行的战斗决策。 | Boss 专项评估或练习起点。分开使用训练和评估状态。 |
| `v130051` 公开贪心评估回放 | 游戏 v0.111.0、A10、1,000 整局。至少两个合法动作的决策有战斗内 655,511 条、战斗外 106,952 条。其中教师记录概率和至少 95% 的分别有 612,113 和 94,905 条。 | 整局硬标签或近似软标签蒸馏。 |
| `teacher_audit/full_run_traces/` | `student_e_v165018` 在 v0.111.1、16 个独立 `FT` seed 的 12,250 步。多候选决策中战斗内 9,399 条、战斗外 1,806 条，记录完整候选概率。 | 检查双头训练，扩采同版本教师数据。 |
| Spire Codex 社区对局 | 已从 v0.111.0 导出接口取样并确认版本、地图历史和玩家状态字段。论文附录 A.1 的人类数据实验使用 25,711 局静默猎手对局重建练习起点。 | 可进一步尝试恢复对应角色的牌组、资源与楼层，供学生从中继续采样。 |

[官方训练日志与 Boss 试卷](https://github.com/hmty-CHEN/AlphaDefect-Public/tree/main/data) · [公开评估回放](https://github.com/hmty-CHEN/alphadefect-evaluation-runs/tree/main/evaluations/v130051) · [本次 Boss 恢复记录](snapshot_check.json) · [Spire Codex 数据导出](https://spire-codex.com/developers#bulk-run-export) · [论文附录 A.1](https://arxiv.org/html/2611.31076v1#A1)

## Defect 奖励的实际结算

- 普通单场练习的终局分为胜 `+1` 或负 `−1`，再加 `(结算 HP − 开场 HP) / 开场最大 HP`。Boss 专项获胜额外 `+0.5`，落败按开场敌人被削掉的生命比例乘 `0.5` 给部分分。计算该比例时排除额外召唤物，计入多形态敌人的后续生命。
- 三幕双 Boss 连打按两场合计结算。两场都赢给 `+1.5`。落败给 `−1 + 0.5 × (已击败的 Boss 数 + 败局中削掉的敌人生命比例) / 2`。第一场结束后保留剩余资源进入第二场。
- 整局里程碑原始系数为每层 `+0.02`，前两幕 Boss 各 `+0.5`，第三幕首个 Boss `+1.5`，通关固定 `+4`。丢弃药水后直到离开场景都未得到替换，每瓶扣 `0.1`。使用药水的扣分和整局血量、稀有卡、升级、遗物与牌组大小的塑形系数在该配置中为零。
- Defect 从更新 164606 起用 300 次更新把里程碑系数线性降到零。缩减的部分在通关时一次补回，因此通关局获得的里程碑总分不受衰减影响。

[官方训练奖励历史](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/main/docs/05_training_rewards_curriculum.md) · [奖励结算实现](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/f77831b6ea77b8ece32daf1912154ae081da875c/game-v0.111.0/python/sts2rl/actor.py#L1274)

## 应用于 NanoJev

1. 先在共用 Qwen3-0.6B 上训练战斗、战斗外两个 Choice Head。用同一批整局轨迹和整局 seed 划分做硬、软标签对照，补齐地图、卡牌奖励、商店、事件、休息等观测。按局内外分别报告动作一致率和 KL，并单列低频决策。公开回放可扩大覆盖，同版本的 v165018 全概率轨迹可用于主实验。若比较 v130978 教师，在相同 v0.111.1 环境和训练 seed 上另采一份，按教师权重标记。
2. 在 v0.111.1、A10 的固定新 seed 上由学生包办所有动作，记录通关率、楼层、各幕 Boss 通过率、卡死率以及各场战斗血量损失。与同环境的 v165018 贪心策略配对。当前 0/24 的学生结果来自教师负责战斗外的设置，保留为原实验记录。 [已有在线结果](../RESULTS.md)
3. 从整局蒸馏 checkpoint 开始，新增两个价值头，用学生实时采集整局和单场练习轨迹，逐步保存行为动作概率、价值、各项奖励、终止或截断标记。战斗与战斗外分别算 GAE 和标准化优势。初始参考 γ=1、λ=0.95、clip=0.2、每批 2 个 epoch。先测 Qwen 的采样吞吐和显存，再定每次更新的步数与并发。
4. 整局起步保留楼层和 Boss 分，练习优先覆盖当前最常死的阶段。在稳定到达后期后再引入双 Boss 练习。能产生可测的通关后，用相同初始权重、训练预算与独立评测 seed 比较里程碑保留和逐步退火两种方案。回归评估以通关率为主，进度和掉血用于定位变化。

本轮未启动新训练。Boss 检查的验收点是恢复到首个可执行战斗动作，双 Boss 连打结算留待 PPO 联调时验证。
