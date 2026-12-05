# Slay the Spire 2 · Qwen 策略学习实验

我们研究预训练语言模型能否用更少的专家数据学会复杂游戏决策，以及学到的能力能否泛化到新卡牌、局面和角色。以故障机器人 A10 为主，先用 Qwen3-0.6B 测试预训练和动作蒸馏，再用 Qwen3-4B 的原生 LM Head 做 Reasoning SFT、在线策略蒸馏（OPD）与 Reason 战斗 PPO。

仓库保存实验代码、数据划分、原始轨迹、评测、失败案例与中文回放。大文件通过 [GitHub Release](https://github.com/pkadui/Spire-2-/releases/tag/experiment-archive-20261205) 分包。逐文件路径、大小、SHA-256 和恢复方式见[归档索引](docs/ARCHIVE.md)。

## 快速阅读

| 想了解的问题 | 对应材料 |
| --- | --- |
| 小模型怎样学动作，硬标签与软标签有什么区别 | [最初的实验设计](experiments/README.md)、[10K 配对结果](experiments/RESULTS.md) |
| 预训练有多大帮助，能否迁移到未见机制 | [迁移实验及反事实测试](experiments/qwen_transfer_20261128/RESULTS.md)、[首个独立通关](experiments/defect_clear_20261128/RESULTS.md) |
| 四轮 SFT 各做了什么 | [实验命名与权重](experiments/QWEN4B_RUNS.md)、[四阶段数据样例](experiments/sft_samples_4stage_20261201/四阶段SFT训练样本对照.md) |
| 为什么 Loss 降得快，决策改善却有限 | [语义分段 Loss](experiments/defect_qwen4b_loss_parts_20261201/README.md)、[相同权重的推理模式对照](experiments/defect_qwen4b_action_opd40k_20261201/mode_analysis/两种推理模式对照.md) |
| 主线权重、50 个固定种子和评测指标在哪 | [动作40K清单](experiments/defect_qwen4b_action_opd40k_20261201/archive_metadata/MAINLINE.json)、[A10-Test50-v1](experiments/a10_benchmark_50/seed_manifest.json)、[Reason 战斗 PPO 评测](experiments/defect_qwen4b_reason_ppo_20261202/output/summary.json) |
| 模型在实战中实际写了什么 Reason | [D7J65ZBA 通关回放](experiments/defect_qwen4b_reason_ppo_20261202/winning_replays_20261203/D7J65ZBA_中文回放.md)、[6BB69CEW 战败回放](experiments/defect_qwen4b_reason_ppo_20261202/winning_replays_20261203/6BB69CEW_中文回放.md) |

## 1. Qwen3-0.6B 与 Choice Head

最初从 AlphaDefect v130051 的 A10 回放抽取战斗决策。按整局 seed 隔离训练、验证、测试，再筛选至少两个合法动作的局面。保留原始候选顺序、目标槽位和实际动作。软标签使用记录概率质量至少 95% 的样本，对未记录候选补零并归一化。硬、软两组共享样本与初始化。

1,000 条冒烟实验通过数据转换、32 条过拟合、完整训练和权重重载。正式 10K 实验中，硬标签高覆盖测试 Top-1 为 **54.8%**，软标签为 **52.4%**。教师分布 KL 从 **0.68762** 降到 **0.60280**。两个指标分别衡量实际动作一致性和分布相似度。

初版 NanoJev 实验独立编码候选路径，再用集合注意力比较。后续整局模型把候选接在同一份局面之后，一次运行 Qwen 主干，取每个候选末尾 EOS 的隐藏表示，交给战斗或运营的 MLP 头。实现见 [transfer_policy.py](experiments/qwen_transfer_20261128/transfer_policy.py) 与 [fit_clear.py](experiments/defect_clear_20261128/fit_clear.py)。预训练在 800 条训练档的等价动作一致率为 **50.13%**，同架构随机初始化为 **41.25%**。到 10K 时是 **61.63% 对 58.25%**。同批 24 个整局种子上，10K 预训练平均比随机初始化多走 **6.54 层**。留出卡牌、致死血量和球位联动测试没有测得稳定优势。继续蒸馏 38,000 条后，S1 在 96 个新 seed 上平均 **18.88 层**，首次独立通关 **1/96**。

教师在线评估须使用整局模式 `MODE_RUN=1`。初次遗漏这一标记时，v130978 在同批 24 局只赢 2 局，修正后赢 20 局。公开权重 `student_e_v165018` 同批也赢 20 局。详细版本、评估条件和公开 PPO 数据范围见[教师审计](experiments/alphadefect_ppo_sources/AUDIT.md)。

## 2. Qwen3-4B、Reasoning SFT 与动作40K

4B 路线保留原生因果语言模型和 LM Head，用 LoRA 继续训练。游戏状态以固定模板组织，战斗侧包括手牌、能量、格挡、充能球和敌人意图，运营侧包括牌组、遗物、金币、路线和事件。模板最后列出带标签的合法候选。SFT 只对 completion 计算 Loss。

| 阶段 | 样本数 | 这一轮的变化 |
| --- | ---: | --- |
| 规则2K | 2,000 | 用可核对的样本学习基础规则、理由和动作输出 |
| 构筑20K | 20,000 | 补围绕当前牌组的选牌、跳牌、商店和长期取舍 |
| 效果49K | 48,885 | 补候选效果、事件代价和引擎分支结果，监督动作及理由 |
| 战术14K | 14,336 | 从效果49K分支，学习局势、候选比较、联动收益和最终动作 |
| 动作40K | 40,000 | 从效果49K继续，用学生实战轨迹和教师重标的动作分布做 OPD |

战术14K的 NLL 分解分别统计状态复述、状态推导、候选收益、最终动作和格式。以同一参考 completion 的训练集 token 逐个求和，**约 99.9% 的 NLL 降幅来自理由与格式**。动作位置的 NLL 也下降，但在未加权总和里的占比很小。实战中仍出现理由与执行动作不一致，以及把事后信息写成事前可知。去除零冰霜字段、理由顺序、生成长度、原生 Thinking 格式和给定答案后补理由等实验分别保留。

动作40K用教师分布监督合法动作及等价类，保留 Reason 辅助监督。验证集精确一致 **650/999**，等价一致 **679/999**。战斗精确一致 **296/500**，运营 **354/499**。在相同的 50 个 A10 种子上统一直接选动作，与效果49K相比，平均楼层 **18.18 → 32.14**，最高 **48 → 49**，通关 **0 → 1**，逐局是 38 局更深、7 局打平、5 局更浅。[效果49K逐局结果](experiments/a10_benchmark_50/results_direct_20261201/effects49k/summary.json) · [动作40K逐局结果](experiments/defect_qwen4b_action_opd40k_20261201/a10_test50/direct/action_opd40k/summary.json)

## 3. Reason 战斗 PPO

从动作40K初始化。战斗内先生成 Reason，再对合法标签打分。训练采样探索，评测贪心。战斗外由冻结的动作40K直接决策，包含战后选牌、跳牌、路线、商店、删牌和营火。战斗中卡牌效果触发的二次选牌归战斗。

8 轮共采集 **128 局、25,127 次战斗决策**，执行 **396 次优化器更新**。单场战斗胜负给 +1 / −1。Reason token 和动作分别计算 PPO clipped surrogate，价值头用 GAE 回报训练，近似 KL 控制更新幅度。实现见 [train.py](experiments/defect_qwen4b_reason_ppo_20261202/train.py)、[policy.py](experiments/defect_qwen4b_reason_ppo_20261202/policy.py) 和[逐轮记录](experiments/defect_qwen4b_reason_ppo_20261202/output/training.json)。

| A10-Test50-v1 策略 | 战斗外解码 | 平均楼层 | 最高楼层 | 通关 |
| --- | --- | ---: | ---: | ---: |
| 动作40K，全局直接选动作 | 直接选 | **32.14** | 49 | 1/50 |
| 动作40K，全局 Reason 256 | 生成 Reason 后选 | 20.68 | 46 | 0/50 |
| 动作40K，战斗使用 Reason | 冻结动作40K直接选 | 22.14 | 49 | 0/50 |
| **Reason 战斗 PPO** | 冻结动作40K直接选 | 23.00 | 49 | **2/50** |

固定运营的配对对照里，PPO 平均多走 **0.86 层**，12 局更深、27 局打平、11 局更浅。胜场平均净战损 **11.97 对 12.12 HP**。两组实际遭遇和参战数不同。与全局直接选动作的动作40K相比，PPO 平均层数低 **9.14**，通关多 1 局。训练轨迹中的 1 次通关另计。

两次正式胜局种子为 `D7J65ZBA` 和 `6BB69CEW`。从开局独立复跑后，前者通关、后者第 49 层落败，各记录 **543** 和 **680** 条 Reason。并行数由正式评测最多 16 改为 2，动作轨迹分别从零基步骤 47 和 76 起与原胜局不同。中文回放保留模型实际生成的英文、中文译文和引擎结果。

通关局第 49 层的步骤 743 展示了理由与结果的差异。模型打出「冷静头脑+1」，Reason 报告敌人生命 **4 → 4**，引擎实际结算为战斗胜利。动作选对、理由可信和赢下整局是三个分别可核对的结果。[第 49 层逐步回放](experiments/defect_qwen4b_reason_ppo_20261202/winning_replays_20261203/D7J65ZBA_中文回放/floor-49.md)

## 4. 跨角色和运营

铁甲战士 A0 的同 10 种子直接选动作测试，动作40K平均 **25.4 层**、最高 **48 层**，效果49K为 **15.0 / 33**，战术14K为 **15.3 / 33**，三组均 **0/10 通关**。A0/A10 的单种子模式对照保留作诊断。稳定跨角色通关尚待验证。

独立运营训练的设计见[实验安排](experiments/defect_qwen4b_macro_20261202/实验安排.md)。方案固定战斗策略，用学生轨迹和教师标注补选牌、跳过、删牌、商店、事件与路线，再用同种子实战测量长期收益。整局联合 PPO 与运营专属强化学习需要各自的实战验证。

## 数据结构与下载

| 资料 | 主要字段 |
| --- | --- |
| 教师回放与重标 | 原始状态、候选 `c`、执行动作 `a`、`pr` 或重标分布、阶段、seed、词表 |
| SFT | 样本 ID、prompt、completion、动作、参考理由、候选效果和种子划分 |
| OPD | 线上学生局面、执行动作、教师合法动作概率和等价类 |
| PPO 训练 | 状态、候选、采样动作和 Reason token、旧策略 log-prob、value、reward、terminal、advantage |
| A10 正式评测 | seed、终局标记、楼层、通关、动作索引、逐场战损、回放校验 |
| 两局 Reason 复跑 | `model_input`、`reason_generated_text`、`reason_generated_ids`、候选、动作和执行结果 |

原始教师回放来自游戏 **v0.111.0**。项目整局实战使用 **v0.111.1**。A10-Test50-v1 是正式测试保留集。历史 NJ、NP、QO、QES、SFE 等评测按各自版本、seed 和策略设置解释。

    git clone https://github.com/pkadui/Spire-2-.git
    cd Spire-2-
    python tools/restore.py --data-only

恢复程序验证 Release 的 SHA-256 后，按原实验相对路径还原。添加 `--asset "4b-reason-ppo*"` 可只恢复这一阶段。离线训练需要 Python 3.11、PyTorch、Transformers 和对应的 Qwen revision。在线还需要合法获取的 v0.111.1 游戏、固定版 headless 引擎、.NET 和本地化目录。历史启动脚本保留参数，环境准备见[复现说明](docs/REPRODUCE.md)。数据、发布权重和归档范围见[归档索引](docs/ARCHIVE.md)。
