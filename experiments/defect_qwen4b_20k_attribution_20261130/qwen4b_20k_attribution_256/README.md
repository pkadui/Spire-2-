# Qwen3-4B 20K SFT · 256 条验证推理对照

这是故障机器人 A10、游戏 v0.111.1 上原有的 256 条未见种子验证决策。顺序沿用当时的验证生成日志，战斗和运营各 128 条。模型回复直接来自当时已保存的生成结果。

## JSONL

`validation_256.jsonl` 每行一条决策。文本字段使用 UTF-8。

| 字段 | 含义 |
| --- | --- |
| `sample_id` | 原始游戏种子与该局中的步骤编号 |
| `phase`、`decision_type` | 战斗或运营，以及更细的决策类型 |
| `prompt` | 按当时的 tokenizer 聊天模板重建的完整提示，包含系统消息及 assistant 生成前缀 |
| `user_prompt`、`prompt_messages` | 落盘的原始用户提示，以及应用聊天模板前的两条消息 |
| `legal_candidates` | 依照原提示顺序排列的完整合法动作，含标签、原始引擎下标、关联规则、可用数值及原始候选结构 |
| `teacher_action`、`teacher_action_probs` | 教师执行动作，以及按原提示标签映射的完整教师概率分布 |
| `reference_reason`、`reference_completion` | 标准理由原文和完整监督回复 |
| `generated_reason`、`generated_action`、`generated_text` | 模型理由原文、解析后的动作和完整原始输出 |
| `action_match`、`action_match_equivalent` | 严格标签一致，以及沿用原验证脚本的等价标签一致 |

`effects.rules` 的 `prompt_rule` 表示这条规则原样出现在该样本提示中。标为 `static_reference` 和 `event_localization_raw` 的规则补充了溯源信息，应与原始输入分开使用。只关联可追溯的规则，缺失时列表为空。动作内嵌的价格和路线信息仍保留在原动作文本中。手牌中有多张同名同升级等级的牌时，`matching_hand_entries` 保留全部匹配条目。共享的原始提示规则见 `shared_prompt_rules`。原提示和静态说明里的占位符保持原样。

候选重新对齐时，复跑了原验证数据构建器并记录其随机排列。全部 1,000 条原验证样本均与落盘版本逐字段核验。256 条导出样本的动作标签、概率、原始模型输出和提示 token 数均与源记录核对。

## 模板、训练目标和生成配置

- `training_format.json` 包含系统提示、完整 tokenizer 聊天模板、Completion 模板、EOS、labels 掩码及损失归一化。
- `code/train_sft.py` 中的 `chat()`、`encode()`、`train()` 和 `generate()` 是当时实际使用的实现。`code/play_base.py` 保留 `SYSTEM`、`render_prompt()` 和 `choose_action()`。
- `code/build_sft_20k.py` 保留候选排列和 Completion 构造。`code/train_reasoning.py` 保留 `batch_tensors()`、`loss_for()` 和 `validation()`。Prompt 和 Padding 的 labels 是 `-100`，Completion 和追加的 EOS 参与因果语言模型的交叉熵。
- `validation_generation.json` 记录验证调用的参数。模型默认配置另存为 `model_generation_config_original.json`。验证使用实际调用中的贪心解码设定。
- `archived_generations.json` 是未改写的生成日志。`archived_run_summary.json` 是原运行汇总。`export_manifest.json` 记录校验和、源代码路径和对照统计。
