# 第 2 层

[第 1 层](floor-01.md) · [回放总览](../6BB69CEW_中文回放.md) · [第 3 层](floor-03.md)

### 步骤 002 · 战斗 · 第 1 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 C

**引擎结果**　生命 60 → 60，格挡 0 → 5，能量 3 → 2。

**Reason 中文**　打出「防御」：存活敌人总生命 58 → 58，玩家格挡 +5，能量 -1，手牌数 -1，抽牌堆 6 → 6。此时结束回合预计损失 0 点生命，动作前为 6 点。立即结束回合不再消耗能量，预计损失 6 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend: active enemies' total HP 58 to 58, player block +5, energy -1, hand size -1, draw pile 6 to 6. Estimated HP loss if ending now: 0 versus 6 before the action. Ending immediately spends no further energy and projects 6 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 0，能量 3/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、进阶之灾（当前不可打出）、打击（费用 1，伤害 6）、防御（费用 1，格挡 5）、电击（费用 1）
- 敌人 1 · 毛绒伏地虫，生命 58/58，格挡 0，意图 攻击、6 × 1，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 6 张，弃牌堆 0 张，消耗区 0 张
- 立即结束回合预测　预计损失 6 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「防御」
- `B`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `C`　**→ 打出「防御」**
- `D`　打出「电击」
- `E`　结束回合

</details>

### 步骤 003 · 战斗 · 第 1 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 A

**引擎结果**　生命 60 → 60，格挡 5 → 10，能量 2 → 1。

**Reason 中文**　打出「防御」：存活敌人总生命 58 → 58，玩家格挡 +5，能量 -1，手牌数 -1，抽牌堆 6 → 6。此时结束回合预计损失 0 点生命，动作前为 1 点。立即结束回合不再消耗能量，预计损失 1 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend: active enemies' total HP 58 to 58, player block +5, energy -1, hand size -1, draw pile 6 to 6. Estimated HP loss if ending now: 0 versus 1 before the action. Ending immediately spends no further energy and projects 1 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 5，能量 2/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、进阶之灾（当前不可打出）、打击（费用 1，伤害 6）、电击（费用 1）
- 敌人 1 · 毛绒伏地虫，生命 58/58，格挡 0，意图 攻击、6 × 1，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 6 张，弃牌堆 1 张，消耗区 0 张
- 立即结束回合预测　预计损失 1 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　**→ 打出「防御」**
- `B`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `C`　打出「电击」
- `D`　结束回合

</details>

### 步骤 004 · 战斗 · 第 1 回合

**实际动作**　打出「电击」 · Reason 战斗 PPO 选 B

**引擎结果**　生命 60 → 60，能量 1 → 0。

**Reason 中文**　打出「电击」：存活敌人总生命 58 → 58，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 6 → 6。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Zap: active enemies' total HP 58 to 58, player block +0, energy -1, hand size -1, draw pile 6 to 6. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 10，能量 1/3
- 玩家能力　无
- 手牌　进阶之灾（当前不可打出）、打击（费用 1，伤害 6）、电击（费用 1）
- 敌人 1 · 毛绒伏地虫，生命 58/58，格挡 0，意图 攻击、6 × 1，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 6 张，弃牌堆 2 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `B`　**→ 打出「电击」**
- `C`　结束回合

</details>

### 步骤 005 · 战斗 · 第 1 回合

**实际动作**　结束回合 · 唯一合法动作

**引擎结果**　生命 60 → 60，进入第 2 回合，毛绒伏地虫 58 → 52 生命。

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 10，能量 0/3
- 玩家能力　无
- 手牌　进阶之灾（当前不可打出）、打击（费用 1，当前不可打出，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 58/58，格挡 0，意图 攻击、6 × 1，能力 无
- 充能球 2/3（最早生成的在前）　闪电（被动 3，激发 8）、闪电（被动 3，激发 8）
- 抽牌堆 6 张，弃牌堆 3 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `0`　**→ 结束回合**

</details>

### 步骤 006 · 战斗 · 第 2 回合

**实际动作**　打出「双重释放」 · Reason 战斗 PPO 选 C

**引擎结果**　生命 60 → 60，能量 5 → 4，毛绒伏地虫 52 → 36 生命。

**Reason 中文**　打出「双重释放」：存活敌人总生命 52 → 46，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 1 → 1。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Dualcast: active enemies' total HP 52 to 46, player block +0, energy -1, hand size -1, draw pile 1 to 1. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 0，能量 5/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、打击（费用 1，伤害 6）、双重释放（费用 1）、防御（费用 1，格挡 5）、打击（费用 1，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 52/58，格挡 0，意图 强化，能力 无
- 充能球 2/3（最早生成的在前）　闪电（被动 3，激发 8）、闪电（被动 3，激发 8）
- 抽牌堆 1 张，弃牌堆 4 张，消耗区 1 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「防御」
- `B`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `C`　**→ 打出「双重释放」**
- `D`　打出「防御」
- `E`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `F`　结束回合

</details>

### 步骤 007 · 战斗 · 第 2 回合

**实际动作**　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」） · Reason 战斗 PPO 选 B

**引擎结果**　生命 60 → 60，能量 4 → 3，毛绒伏地虫 36 → 30 生命。

**Reason 中文**　打出「打击」，目标为毛绒伏地虫（槽位 1）：存活敌人总生命 36 → 30，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 1 → 1。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Strike target: Fuzzy Wurm Crawler slot 1: active enemies' total HP 36 to 30, player block +0, energy -1, hand size -1, draw pile 1 to 1. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 0，能量 4/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、打击（费用 1，伤害 6）、防御（费用 1，格挡 5）、打击（费用 1，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 36/58，格挡 0，意图 强化，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 1 张，弃牌堆 5 张，消耗区 1 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「防御」
- `B`　**→ 打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）**
- `C`　打出「防御」
- `D`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `E`　结束回合

</details>

### 步骤 008 · 战斗 · 第 2 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 A

**引擎结果**　生命 60 → 60，格挡 0 → 5，能量 3 → 2。

**Reason 中文**　打出「防御」：存活敌人总生命 30 → 30，玩家格挡 +5，能量 -1，手牌数 -1，抽牌堆 1 → 1。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend: active enemies' total HP 30 to 30, player block +5, energy -1, hand size -1, draw pile 1 to 1. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 0，能量 3/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、防御（费用 1，格挡 5）、打击（费用 1，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 30/58，格挡 0，意图 强化，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 1 张，弃牌堆 6 张，消耗区 1 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　**→ 打出「防御」**
- `B`　打出「防御」
- `C`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `D`　结束回合

</details>

### 步骤 009 · 战斗 · 第 2 回合

**实际动作**　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」） · Reason 战斗 PPO 选 B

**引擎结果**　生命 60 → 60，能量 2 → 1，毛绒伏地虫 30 → 24 生命。

**Reason 中文**　打出「打击」，目标为毛绒伏地虫（槽位 1）：存活敌人总生命 30 → 24，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 1 → 1。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Strike target: Fuzzy Wurm Crawler slot 1: active enemies' total HP 30 to 24, player block +0, energy -1, hand size -1, draw pile 1 to 1. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 5，能量 2/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、打击（费用 1，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 30/58，格挡 0，意图 强化，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 1 张，弃牌堆 7 张，消耗区 1 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「防御」
- `B`　**→ 打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）**
- `C`　结束回合

</details>

### 步骤 010 · 战斗 · 第 2 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 A

**引擎结果**　生命 60 → 60，格挡 5 → 10，能量 1 → 0。

**Reason 中文**　打出「防御」：存活敌人总生命 24 → 24，玩家格挡 +5，能量 -1，手牌数 -1，抽牌堆 1 → 1。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend: active enemies' total HP 24 to 24, player block +5, energy -1, hand size -1, draw pile 1 to 1. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 5，能量 1/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）
- 敌人 1 · 毛绒伏地虫，生命 24/58，格挡 0，意图 强化，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 1 张，弃牌堆 8 张，消耗区 1 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　**→ 打出「防御」**
- `B`　结束回合

</details>

### 步骤 011 · 战斗 · 第 2 回合

**实际动作**　结束回合 · 唯一合法动作

**引擎结果**　生命 60 → 60，进入第 3 回合，毛绒伏地虫 24 → 21 生命。

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 10，能量 0/3
- 玩家能力　无
- 手牌　无
- 敌人 1 · 毛绒伏地虫，生命 24/58，格挡 0，意图 强化，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 1 张，弃牌堆 9 张，消耗区 1 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `0`　**→ 结束回合**

</details>

### 步骤 012 · 战斗 · 第 3 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 D

**引擎结果**　生命 60 → 60，格挡 0 → 5，能量 3 → 2。

**Reason 中文**　打出「防御」：存活敌人总生命 21 → 21，玩家格挡 +5，能量 -1，手牌数 -1，抽牌堆 5 → 5。此时结束回合预计损失 0 点生命，动作前为 13 点。立即结束回合不再消耗能量，预计损失 13 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend: active enemies' total HP 21 to 21, player block +5, energy -1, hand size -1, draw pile 5 to 5. Estimated HP loss if ending now: 0 versus 13 before the action. Ending immediately spends no further energy and projects 13 HP loss.<|im_end|>
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 0，能量 3/3
- 玩家能力　无
- 手牌　打击（费用 1，伤害 6）、电击（费用 1）、防御（费用 1，格挡 5）、防御（费用 1，格挡 5）、打击（费用 1，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 21/58，格挡 0，意图 攻击、13 × 1，能力 力量 7
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 5 张，弃牌堆 0 张，消耗区 1 张
- 立即结束回合预测　预计损失 13 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `B`　打出「电击」
- `C`　打出「防御」
- `D`　**→ 打出「防御」**
- `E`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `F`　结束回合

</details>

### 步骤 013 · 战斗 · 第 3 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 C

**引擎结果**　生命 60 → 60，格挡 5 → 10，能量 2 → 1。

**Reason 中文**　打出「防御」：存活敌人总生命 21 → 21，玩家格挡 +5，能量 -1，手牌数 -1，抽牌堆 5 → 5。此时结束回合预计损失 0 点生命，动作前为 8 点。立即结束回合不再消耗能量，预计损失 8 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend: active enemies' total HP 21 to 21, player block +5, energy -1, hand size -1, draw pile 5 to 5. Estimated HP loss if ending now: 0 versus 8 before the action. Ending immediately spends no further energy and projects 8 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 5，能量 2/3
- 玩家能力　无
- 手牌　打击（费用 1，伤害 6）、电击（费用 1）、防御（费用 1，格挡 5）、打击（费用 1，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 21/58，格挡 0，意图 攻击、13 × 1，能力 力量 7
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 5 张，弃牌堆 1 张，消耗区 1 张
- 立即结束回合预测　预计损失 8 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `B`　打出「电击」
- `C`　**→ 打出「防御」**
- `D`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `E`　结束回合

</details>

### 步骤 014 · 战斗 · 第 3 回合

**实际动作**　打出「电击」 · Reason 战斗 PPO 选 B

**引擎结果**　生命 60 → 60，能量 1 → 0。

**Reason 中文**　打出「电击」：存活敌人总生命 21 → 15，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 5 → 5。此时结束回合预计损失 3 点生命，动作前为 3 点。立即结束回合不再消耗能量，预计损失 3 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Zap: active enemies' total HP 21 to 15, player block +0, energy -1, hand size -1, draw pile 5 to 5. Estimated HP loss if ending now: 3 versus 3 before the action. Ending immediately spends no further energy and projects 3 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 10，能量 1/3
- 玩家能力　无
- 手牌　打击（费用 1，伤害 6）、电击（费用 1）、打击（费用 1，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 21/58，格挡 0，意图 攻击、13 × 1，能力 力量 7
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 5 张，弃牌堆 2 张，消耗区 1 张
- 立即结束回合预测　预计损失 3 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `B`　**→ 打出「电击」**
- `C`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `D`　结束回合

</details>

### 步骤 015 · 战斗 · 第 3 回合

**实际动作**　结束回合 · 唯一合法动作

**引擎结果**　生命 60 → 57，进入第 4 回合，毛绒伏地虫 21 → 15 生命。

<details>
<summary>局面与所有合法动作</summary>

- 生命 60/75，金币 99，格挡 10，能量 0/3
- 玩家能力　无
- 手牌　打击（费用 1，当前不可打出，伤害 6）、打击（费用 1，当前不可打出，伤害 6）
- 敌人 1 · 毛绒伏地虫，生命 21/58，格挡 0，意图 攻击、13 × 1，能力 力量 7
- 充能球 2/3（最早生成的在前）　闪电（被动 3，激发 8）、闪电（被动 3，激发 8）
- 抽牌堆 5 张，弃牌堆 3 张，消耗区 1 张
- 立即结束回合预测　预计损失 3 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `0`　**→ 结束回合**

</details>

### 步骤 016 · 战斗 · 第 4 回合

**实际动作**　打出「双重释放」 · Reason 战斗 PPO 选 E

**引擎结果**　生命 57 → 57，战斗胜利，金币 99 → 109。

**Reason 中文**　打出「双重释放 」，目标为毛绒伏地虫（槽位 1）：存活敌人总生命 15 → 10，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 0 → 0。此时结束回合预计损失 13 点生命，动作前为 13 点。立即结束回合不再消耗能量，预计损失 13 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Dualcast  target: Fuzzy Wurm Crawler slot 1: active enemies' total HP 15 to 10, player block +0, energy -1, hand size -1, draw pile 0 to 0. Estimated HP loss if ending now: 13 versus 13 before the action. Ending immediately spends no further energy and projects 13 HP loss.<|im_end|>
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 57/75，金币 99，格挡 0，能量 3/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、打击（费用 1，伤害 6）、打击（费用 1，伤害 6）、防御（费用 1，格挡 5）、双重释放（费用 1）
- 敌人 1 · 毛绒伏地虫，生命 15/58，格挡 0，意图 攻击、13 × 1，能力 力量 7
- 充能球 2/3（最早生成的在前）　闪电（被动 3，激发 8）、闪电（被动 3，激发 8）
- 抽牌堆 0 张，弃牌堆 5 张，消耗区 1 张
- 立即结束回合预测　预计损失 13 生命
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　打出「防御」
- `B`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `C`　打出「打击」（目标「毛绒伏地虫（敌人槽位 1）」）
- `D`　打出「防御」
- `E`　**→ 打出「双重释放」**
- `F`　结束回合

</details>

### 步骤 017 · 奖励

**实际动作**　领取奖励「虚弱药水」 · 动作40K直接选 A

**引擎结果**　生命 57 → 57。

<details>
<summary>局面与所有合法动作</summary>

- 生命 57/75，金币 109
- 牌组　打击 ×4、防御 ×4、电击 ×1、双重释放 ×1、进阶之灾 ×1
- 遗物　破损核心、小型扭蛋、烛台
- 药水　无

**候选**

- `A`　**→ 领取奖励「虚弱药水」**
- `B`　领取奖励「卡牌奖励」
- `C`　离开或跳过

</details>

### 步骤 018 · 奖励

**实际动作**　领取奖励「卡牌奖励」 · 动作40K直接选 A

**引擎结果**　生命 57 → 57。

<details>
<summary>局面与所有合法动作</summary>

- 生命 57/75，金币 109
- 牌组　打击 ×4、防御 ×4、电击 ×1、双重释放 ×1、进阶之灾 ×1
- 遗物　破损核心、小型扭蛋、烛台
- 药水　虚弱药水（槽位 0）

**候选**

- `A`　**→ 领取奖励「卡牌奖励」**
- `B`　离开或跳过

</details>

### 步骤 019 · 卡牌奖励

**实际动作**　领取卡牌奖励「暴涨」 · 动作40K直接选 B

**引擎结果**　生命 57 → 57，加入「暴涨」×1。

<details>
<summary>局面与所有合法动作</summary>

- 生命 57/75，金币 109
- 牌组　打击 ×4、防御 ×4、电击 ×1、双重释放 ×1、进阶之灾 ×1
- 遗物　破损核心、小型扭蛋、烛台
- 药水　虚弱药水（槽位 0）

**候选**

- `A`　领取卡牌奖励「弹幕齐射」
- `B`　**→ 领取卡牌奖励「暴涨」**
- `C`　领取卡牌奖励「混沌」
- `D`　处理卡牌奖励「跳过」

</details>

### 步骤 020 · 奖励

**实际动作**　离开或跳过 · 唯一合法动作

**引擎结果**　生命 57 → 57。

<details>
<summary>局面与所有合法动作</summary>

- 生命 57/75，金币 109
- 牌组　打击 ×4、防御 ×4、电击 ×1、双重释放 ×1、进阶之灾 ×1、暴涨 ×1
- 遗物　破损核心、小型扭蛋、烛台
- 药水　虚弱药水（槽位 0）

**候选**

- `0`　**→ 离开或跳过**

</details>

### 步骤 021 · 路线

**实际动作**　前往未知房间（地图第 2 行、第 3 列）（首领 14 步，休息处 7 步，商店 7 步，至少 0 场精英、3 场战斗） · 动作40K直接选 A

**引擎结果**　生命 57 → 57，进入第 3 层。

<details>
<summary>局面与所有合法动作</summary>

- 生命 57/75，金币 109
- 牌组　打击 ×4、防御 ×4、电击 ×1、双重释放 ×1、进阶之灾 ×1、暴涨 ×1
- 遗物　破损核心、小型扭蛋、烛台
- 药水　虚弱药水（槽位 0）

**候选**

- `A`　**→ 前往未知房间（地图第 2 行、第 3 列）（首领 14 步，休息处 7 步，商店 7 步，至少 0 场精英、3 场战斗）**
- `B`　前往普通战斗（地图第 2 行、第 5 列）（首领 14 步，休息处 7 步，商店 7 步，至少 0 场精英、5 场战斗）

</details>

