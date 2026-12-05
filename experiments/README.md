# 故障机器人战斗策略蒸馏

离线监督使用 AlphaDefect v130051 的故障机器人、进阶 10 回放。源游戏版本为 v0.111.0。Windows 实验目录和服务器的 `$EXPERIMENT_ROOT` 保存代码、数据、权重、运行日志和结果。

## 来源

| 来源 | 固定版本 |
| --- | --- |
| AlphaDefect 回放 | `hmty-CHEN/alphadefect-evaluation-runs`，`d6d366518b84a98b39602847cceadc0933c6c6f6`，`evaluations/v130051` |
| NanoJev | `TianyuCodings/NanoJev`，`45b629283ddeb3b3784806f352bbf5e97f71dd40` |
| Qwen3-0.6B | `Qwen/Qwen3-0.6B`，`c1899de289a04d12100db370d81485cdf75e47ca`，权重 SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
| Headless 引擎 | `hmty-CHEN/AlphaDefect-Public`，`f77831b6ea77b8ece32daf1912154ae081da875c` 下的 `game-v0.111.0` |
| 可运行在线参考 | `teacher-pool-v1/teacher_v130978.pt`，SHA-256 `4983a9cc089a8c21893d4ceb9449587e316a2fad21d7167f36b62ca564f74703` |

## 数据和验收

```bash
python -B prepare_defect.py --repo alpha_replays --out data --seed 17
python -B NanoJev/scripts/train_pipeline_decisions.py --input data/smoke/hard --validate-only
python -B NanoJev/scripts/train_pipeline_decisions.py --input data/smoke/soft --validate-only
```

先按整局 seed 分出 800 局训练、100 局验证、100 局测试，按胜负分层。全部 1,000 局中有 633,745 条多候选战斗决策，其中 42,800 条记录概率和低于 0.95。高覆盖样本中，冒烟集抽 800/100/100，正式集抽 10,000/1,000/1,000，冒烟集是正式集的固定子样本。4,998 条低覆盖测试决策放在 `data/low_test.jsonl`。

两组保留原始候选索引和顺序。A 对执行动作使用 one-hot，B 对记录概率补零后归一化。`data/manifest.json` 记录 seed 划分和样本数，`data/conversion_examples.json` 保存已抽查的普通出牌、目标出牌、药水和结束回合。

## 训练和评估

`run_offline.sh` 运行 NanoJev 训练器，使用 Choice 题型和集合注意力头。实验目录内的训练器在上游代码上加了每轮无放回训练、统一验证集动作一致率选 checkpoint，以及训练显存和计时日志。验证动作一致率并列时选硬标签验证交叉熵较低的 checkpoint。

```bash
bash run_offline.sh smoke
bash run_offline.sh benchmark
FORMAL_MICROBATCH=4 FORMAL_TOKEN_BUDGET=16384 bash run_offline.sh paired
```

使用目录内的 `.venv` 和已校验的本地 Qwen 权重。冒烟默认 microbatch 1。各组都使用 BF16 前向、梯度检查点、有效 batch 8、backbone 学习率 `2e-5`、head 学习率 `2e-4` 及训练 seed 17。先做 12 步只训练 head，再分别做 100 或 1,250 步全模型更新，覆盖一轮训练样本。冒烟的 32 条过拟合检查做 48 步全模型更新。

每个 run 的 `summary.json` 记录峰值 GPU 分配显存和训练吞吐。`offline_metrics.py` 重新构造模型并加载保存的 checkpoint 复算验证指标，按照完整 seed 配对重采样，并用同一份软分布计算 A/B 的 KL。测试集低覆盖分组只看实际执行动作的一致率。

## 已复核的冒烟结果

| 验收项目 | 实测结果 |
| --- | --- |
| 32 条硬标签过拟合 | 一致率 21.875% → 100%，交叉熵 1.73648 → 0.00004661 |
| 800 条硬标签训练 | 12 步 head、100 步全模型。RTX 4090 D 上训练与评估用时 223.0 秒，优化阶段吞吐 4.72 条/秒，峰值分配显存 12.39 GB |
| 独立测试 | 硬标签模型 Top-1 48/100，首项参考 26/100，均匀随机期望 21.24/100 |
| 重载 | 用 100 条固定验证样本复算，动作一致率 48/100。验证 CE 1.24342，复算值在 `1e-5` 容差内 |
| 训练决策长度 | 平均 6.22 个候选，候选路径长度中位数 320 token、P95 421 token。单条决策最多 12,225 个填充后 token |
| 正式训练吞吐预试 | 同一批完整更新的中位用时从 1.762 秒降到 1.433 秒。microbatch 4 峰值 12.59 GB，因此正式两组都用 microbatch 4、有效 batch 8、填充 token 上限 16,384 |

Windows 下的已核对日志和指标在 `verified_results/`，服务器模型 checkpoint 保存在对应 `runs/` 子目录。冒烟测试用于验证链路，泛化对照使用正式的 1,000 条高覆盖测试样本和另存的低覆盖测试分组。

## 在线联调

本机安装的是 v0.111.1，经确认用该版本做在线对照。服务器用本机游戏程序集和本地化文件的实验副本。公开引擎的 `VirtualFs.UserDir` 已指向实验副本内的 `experiment-user`。

`eval_defect_online.py` 调用上游回放序列化，把实时观测转换为训练时的状态和候选格式，再把动作原始下标传给环境 `step()`。在线三组共用 v130978 作为战斗外固定策略，A/B 只接管 `d=1` 战斗动作。正式在线评估并发运行 4 个环境，采用相同 24 个 `NJ` seed 和路线观测。三组均按上游规则合计同一目标上的完全等价候选的概率，再贪心执行。每局保留首次与参考策略发生实质动作分歧的状态、候选和输出。`runs/engine_smoke_01111.json` 是使用固定动作规则的环境验证，共跑完 24 局新 seed。

AlphaDefect 的整局评估现显式传入 `MODE_RUN=1`，战斗课程传入 `MODE_COMBAT=0`。旧版评估遗漏了整局标记，旧在线 JSON 仅保留作历史记录。新的在线配对结果会记录 `reference_mode`，便于核查运行条件。

已用独立的 `teacher_audit/game` 游戏副本完成整局模式复测。`teacher_audit/full_run_traces/` 保存 `student_e_v165018` 在独立 `FT` seed 上试采的压缩回放。目录内的 `vocab.json` 与引擎输出的词表顺序一致，`trace_inventory.json` 汇总完整局数、步数和各类多候选决策。

```bash
bash run_online.sh
```

## 战斗 PPO 小试

离线对照和在线 A/B 全部输出后，`run_ppo.sh` 从在线通关率较高的学生 checkpoint 开始。通关率相同时，依次比较战斗胜率和平均净掉血。初试冻结 backbone，更新 Choice Head 和新的标量 Value Head。用独立战斗课程采样 32 场战斗，胜利终局奖励为 1，其他终局为 0，单独记录净掉血。保存完整 rollout、GAE、PPO 更新统计、策略和价值头。

训练后用 24 个新 `NP` seed 配对复测 PPO 与蒸馏起点。两者使用同一个 v0.111.1 引擎、v130978 战斗外策略及贪心规则。
