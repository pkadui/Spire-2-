# Qwen 故障机器人首次独立通关

2026-11-28，首轮达到验收。在游戏 v0.111.1、进阶 10 下，从已有预训练 Qwen3-0.6B checkpoint 继续蒸馏 38,000 条教师决策，学生在 96 个新 seed 上独立通关 1 局，平均楼层 18.88，战斗胜率 88.97%。

胜局 seed 为 `QES10086`，抵达第 49 层。874 步里有 705 次战斗内和 113 次战斗外多候选决策，余下 56 步各只有一个合法动作。学生执行全部决策，评估未加载教师。动作序列在新引擎进程完整重放，终局返回胜利。

复查最后四个画面时，学生击败 AEONGLASS 后以 63 HP 离开战斗并完成过场。点击最终 `PROCEED` 后，引擎终局帧返回 `victory=true` 和原始 `hp=0`。通关按引擎胜利标记核验，血量观察取过场结束前的帧。

首轮训练耗时 16 分钟 29 秒，独立评估耗时 5 分钟 19 秒。队列验证胜局后停止，起始 checkpoint 和续训后的 `runs/S1/best.pt` 保存在服务器。96 局中一次成功验证了通关可行性，稳定通关率仍需更多独立样本。

[胜局动作序列](collected/proof/online/wins-S1/QES10086.json) · [重放验证](collected/proof/verified_clear.json) · [96 局评估](collected/proof/online/S1.json) · [校验后的结果包](collected/clear_proof.tar.gz)
