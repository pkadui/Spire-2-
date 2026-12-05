# 第 3 层

[第 2 层](floor-02.md) · [回放总览](../D7J65ZBA_中文回放.md) · [第 4 层](floor-04.md)

### 步骤 023 · 战斗 · 第 1 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 D

**引擎结果**　生命 50 → 50，格挡 0 → 5，能量 3 → 2。

**Reason 中文**　在攻击对面翻开的卡片1 3上播放防御1 3：播放防御：存活敌人总生命 47到47，玩家格挡+5，能量-1，手牌数-1，抽牌堆9到9。如果现在结束，估计生命损失：0对行动前的9。立即结束回合不再消耗能量并预测9生命损失。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend on attack opposite face-up card 1 3: 1 3: play Defend: active enemies' total HP 47 to 47, player block +5, energy -1, hand size -1, draw pile 9 to 9. Estimated HP loss if ending now: 0 versus 9 before the action. Ending immediately spends no further energy and projects 9 HP loss.<|im_end|>
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 0，能量 3/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、防御（费用 1，格挡 5）、双重释放（费用 1）、防御（费用 1，格挡 5）、防御（费用 1，格挡 5）
- 敌人 1 · 海洋混混，生命 47/47，格挡 0，意图 攻击、13 × 1，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 9 张，弃牌堆 0 张，消耗区 0 张
- 立即结束回合预测　预计损失 9 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　打出「防御」
- `B`　打出「防御」
- `C`　打出「双重释放」
- `D`　**→ 打出「防御」**
- `E`　打出「防御」
- `F`　结束回合

</details>

### 步骤 024 · 战斗 · 第 1 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 A

**引擎结果**　生命 50 → 50，格挡 5 → 10，能量 2 → 1。

**Reason 中文**　打出「防御」，格挡 5。绿色箭头指示玩家最接近的攻击框。下次攻击前，玩家剩余格挡 +5 - 4 = 1，玩家总格挡 +5 - 4 = 1，玩家的格挡 +5 - 4 = 1。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend  block 5, player's nearest attack box is indicated by the green arrow, player's remaining block + 5 - 4 = 1 before the next attack, player's overall block + 5 - 4 = 1 before the next attack, player's block + 5 - 4 = 1 before the next attack.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 5，能量 2/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、防御（费用 1，格挡 5）、双重释放（费用 1）、防御（费用 1，格挡 5）
- 敌人 1 · 海洋混混，生命 47/47，格挡 0，意图 攻击、13 × 1，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 9 张，弃牌堆 1 张，消耗区 0 张
- 立即结束回合预测　预计损失 4 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　**→ 打出「防御」**
- `B`　打出「防御」
- `C`　打出「双重释放」
- `D`　打出「防御」
- `E`　结束回合

</details>

### 步骤 025 · 战斗 · 第 1 回合

**实际动作**　打出「双重释放」 · Reason 战斗 PPO 选 B

**引擎结果**　生命 50 → 50，能量 1 → 0，海洋混混 47 → 31 生命。

**Reason 中文**　打出「双重释放」：存活敌人总生命 47 → 47，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 9 → 9。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Dualcast: active enemies' total HP 47 to 47, player block +0, energy -1, hand size -1, draw pile 9 to 9. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 10，能量 1/3
- 玩家能力　无
- 手牌　防御（费用 1，格挡 5）、双重释放（费用 1）、防御（费用 1，格挡 5）
- 敌人 1 · 海洋混混，生命 47/47，格挡 0，意图 攻击、13 × 1，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 9 张，弃牌堆 2 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　打出「防御」
- `B`　**→ 打出「双重释放」**
- `C`　打出「防御」
- `D`　结束回合

</details>

### 步骤 026 · 战斗 · 第 1 回合

**实际动作**　结束回合 · 唯一合法动作

**引擎结果**　生命 50 → 50，进入第 2 回合。

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 10，能量 0/3
- 玩家能力　无
- 手牌　防御（费用 1，当前不可打出，格挡 5）、防御（费用 1，当前不可打出，格挡 5）
- 敌人 1 · 海洋混混，生命 31/47，格挡 0，意图 攻击、13 × 1，能力 无
- 充能球 0/3（最早生成的在前）　无
- 抽牌堆 9 张，弃牌堆 3 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `0`　**→ 结束回合**

</details>

### 步骤 027 · 战斗 · 第 2 回合

**实际动作**　打出「充电」 · Reason 战斗 PPO 选 A

**引擎结果**　生命 50 → 50，格挡 0 → 7，能量 3 → 2。

**Reason 中文**　打出「充电」：存活敌人总生命 31 → 31，玩家格挡 +7，能量 -1，手牌数 -1，抽牌堆 4 → 4。此时结束回合预计损失 0 点生命，动作前为 4 点。立即结束回合不再消耗能量，预计损失 4 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Charge Battery: active enemies' total HP 31 to 31, player block +7, energy -1, hand size -1, draw pile 4 to 4. Estimated HP loss if ending now: 0 versus 4 before the action. Ending immediately spends no further energy and projects 4 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 0，能量 3/3
- 玩家能力　无
- 手牌　充电（费用 1，格挡 7）、打击（费用 1，伤害 6）、防御（费用 1，格挡 5）、电击（费用 1）、打击（费用 1，伤害 6）
- 敌人 1 · 海洋混混，生命 31/47，格挡 0，意图 攻击、2 × 4，能力 无
- 充能球 0/3（最早生成的在前）　无
- 抽牌堆 4 张，弃牌堆 5 张，消耗区 0 张
- 立即结束回合预测　预计损失 4 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　**→ 打出「充电」**
- `B`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `C`　打出「防御」
- `D`　打出「电击」
- `E`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `F`　结束回合

</details>

### 步骤 028 · 战斗 · 第 2 回合

**实际动作**　打出「防御」 · Reason 战斗 PPO 选 B

**引擎结果**　生命 50 → 50，格挡 7 → 12，能量 2 → 1。

**Reason 中文**　打出「防御」：存活敌人总生命 31 → 31，玩家格挡 +5，能量 -1，手牌数 -1，抽牌堆 4 → 4。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Defend: active enemies' total HP 31 to 31, player block +5, energy -1, hand size -1, draw pile 4 to 4. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 7，能量 2/3
- 玩家能力　下回合能量 1
- 手牌　打击（费用 1，伤害 6）、防御（费用 1，格挡 5）、电击（费用 1）、打击（费用 1，伤害 6）
- 敌人 1 · 海洋混混，生命 31/47，格挡 0，意图 攻击、2 × 4，能力 无
- 充能球 0/3（最早生成的在前）　无
- 抽牌堆 4 张，弃牌堆 6 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `B`　**→ 打出「防御」**
- `C`　打出「电击」
- `D`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `E`　结束回合

</details>

### 步骤 029 · 战斗 · 第 2 回合

**实际动作**　打出「电击」 · Reason 战斗 PPO 选 B

**引擎结果**　生命 50 → 50，能量 1 → 0。

**Reason 中文**　打出「电击」：存活敌人总生命 31 → 25，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 4 → 4。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Zap: active enemies' total HP 31 to 25, player block +0, energy -1, hand size -1, draw pile 4 to 4. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 12，能量 1/3
- 玩家能力　下回合能量 1
- 手牌　打击（费用 1，伤害 6）、电击（费用 1）、打击（费用 1，伤害 6）
- 敌人 1 · 海洋混混，生命 31/47，格挡 0，意图 攻击、2 × 4，能力 无
- 充能球 0/3（最早生成的在前）　无
- 抽牌堆 4 张，弃牌堆 7 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `B`　**→ 打出「电击」**
- `C`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `D`　结束回合

</details>

### 步骤 030 · 战斗 · 第 2 回合

**实际动作**　结束回合 · 唯一合法动作

**引擎结果**　生命 50 → 50，进入第 3 回合，海洋混混 31 → 28 生命。

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 12，能量 0/3
- 玩家能力　下回合能量 1
- 手牌　打击（费用 1，当前不可打出，伤害 6）、打击（费用 1，当前不可打出，伤害 6）
- 敌人 1 · 海洋混混，生命 31/47，格挡 0，意图 攻击、2 × 4，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 4 张，弃牌堆 8 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `0`　**→ 结束回合**

</details>

### 步骤 031 · 战斗 · 第 3 回合

**实际动作**　打出「双重释放」 · Reason 战斗 PPO 选 D

**引擎结果**　生命 50 → 50，能量 4 → 3，海洋混混 28 → 12 生命。

**Reason 中文**　玩双重释放目标：海洋混混槽位1，玩家在阵线之间攻击，玩家主动能量消耗1，玩家格挡显示0，玩家攻击显示6 + 0 = 6 + 0 = 6，玩家选择结束回合，玩打击目标：海洋混混槽位1，玩双重释放目标：海洋混混槽位1，玩打击目标：海洋混混槽位1

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Dualcast target: Seapunk slot 1, player attacks between the lines, player active energy cost 1, player block shows 0, player attack shows 6 + 0 = 6 + 0 = 6, player choices are end turn, play Strike target: Seapunk slot 1, play Dualcast target: Seapunk slot 1, play Strike target: Seapunk slot 1
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 0，能量 4/3
- 玩家能力　无
- 手牌　打击（费用 1，伤害 6）、进阶之灾（当前不可打出）、打击（费用 1，伤害 6）、打击（费用 1，伤害 6）、双重释放（费用 1）
- 敌人 1 · 海洋混混，生命 28/47，格挡 0，意图 强化、防御，能力 无
- 充能球 1/3（最早生成的在前）　闪电（被动 3，激发 8）
- 抽牌堆 9 张，弃牌堆 0 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `B`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `C`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `D`　**→ 打出「双重释放」**
- `E`　结束回合

</details>

### 步骤 032 · 战斗 · 第 3 回合

**实际动作**　打出「打击」（目标「海洋混混（敌人槽位 1）」） · Reason 战斗 PPO 选 C

**引擎结果**　生命 50 → 50，能量 3 → 2，海洋混混 12 → 6 生命。

**Reason 中文**　打出「打击」，目标为海洋混混（槽位 1）：存活敌人总生命 12 → 6，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 9 → 9。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Strike target: Seapunk slot 1: active enemies' total HP 12 to 6, player block +0, energy -1, hand size -1, draw pile 9 to 9. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 0，能量 3/3
- 玩家能力　无
- 手牌　打击（费用 1，伤害 6）、进阶之灾（当前不可打出）、打击（费用 1，伤害 6）、打击（费用 1，伤害 6）
- 敌人 1 · 海洋混混，生命 12/47，格挡 0，意图 强化、防御，能力 无
- 充能球 0/3（最早生成的在前）　无
- 抽牌堆 9 张，弃牌堆 1 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `B`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `C`　**→ 打出「打击」（目标「海洋混混（敌人槽位 1）」）**
- `D`　结束回合

</details>

### 步骤 033 · 战斗 · 第 3 回合

**实际动作**　打出「打击」（目标「海洋混混（敌人槽位 1）」） · Reason 战斗 PPO 选 A

**引擎结果**　生命 50 → 50，战斗胜利，金币 109 → 123。

**Reason 中文**　打出「打击」，目标为海洋混混（槽位 1）：存活敌人总生命 6 → 6，玩家格挡 +0，能量 -1，手牌数 -1，抽牌堆 9 → 9。此时结束回合预计损失 0 点生命，动作前为 0 点。立即结束回合不再消耗能量，预计损失 0 点生命。

<details>
<summary>Reason 英文原文</summary>

~~~~text
 play Strike target: Seapunk slot 1: active enemies' total HP 6 to 6, player block +0, energy -1, hand size -1, draw pile 9 to 9. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
Action:
~~~~

</details>

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 109，格挡 0，能量 2/3
- 玩家能力　无
- 手牌　打击（费用 1，伤害 6）、进阶之灾（当前不可打出）、打击（费用 1，伤害 6）
- 敌人 1 · 海洋混混，生命 6/47，格挡 0，意图 强化、防御，能力 无
- 充能球 0/3（最早生成的在前）　无
- 抽牌堆 9 张，弃牌堆 2 张，消耗区 0 张
- 立即结束回合预测　预计损失 0 生命
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　**→ 打出「打击」（目标「海洋混混（敌人槽位 1）」）**
- `B`　打出「打击」（目标「海洋混混（敌人槽位 1）」）
- `C`　结束回合

</details>

### 步骤 034 · 奖励

**实际动作**　领取奖励「铁心药水」 · 动作40K直接选 A

**引擎结果**　生命 50 → 50。

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 123
- 牌组　打击 ×5、防御 ×5、电击 ×1、双重释放 ×1、进阶之灾 ×1、充电 ×1
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　无

**候选**

- `A`　**→ 领取奖励「铁心药水」**
- `B`　领取奖励「卡牌奖励」
- `C`　离开或跳过

</details>

### 步骤 035 · 奖励

**实际动作**　领取奖励「卡牌奖励」 · 动作40K直接选 A

**引擎结果**　生命 50 → 50。

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 123
- 牌组　打击 ×5、防御 ×5、电击 ×1、双重释放 ×1、进阶之灾 ×1、充电 ×1
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　铁心药水（槽位 0）

**候选**

- `A`　**→ 领取奖励「卡牌奖励」**
- `B`　离开或跳过

</details>

### 步骤 036 · 卡牌奖励

**实际动作**　领取卡牌奖励「引雷针」 · 动作40K直接选 B

**引擎结果**　生命 50 → 50，加入「引雷针」×1。

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 123
- 牌组　打击 ×5、防御 ×5、电击 ×1、双重释放 ×1、进阶之灾 ×1、充电 ×1
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　铁心药水（槽位 0）

**候选**

- `A`　领取卡牌奖励「内核加速」
- `B`　**→ 领取卡牌奖励「引雷针」**
- `C`　领取卡牌奖励「聚变」
- `D`　处理卡牌奖励「跳过」

</details>

### 步骤 037 · 奖励

**实际动作**　离开或跳过 · 唯一合法动作

**引擎结果**　生命 50 → 50。

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 123
- 牌组　打击 ×5、防御 ×5、电击 ×1、双重释放 ×1、进阶之灾 ×1、充电 ×1、引雷针 ×1
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　铁心药水（槽位 0）

**候选**

- `0`　**→ 离开或跳过**

</details>

### 步骤 038 · 路线

**实际动作**　前往未知房间（地图第 3 行、第 4 列）（首领 13 步，休息处 5 步，商店 2 步，至少 1 场精英、1 场战斗） · 动作40K直接选 A

**引擎结果**　生命 50 → 50，进入第 4 层。

<details>
<summary>局面与所有合法动作</summary>

- 生命 50/82，金币 123
- 牌组　打击 ×5、防御 ×5、电击 ×1、双重释放 ×1、进阶之灾 ×1、充电 ×1、引雷针 ×1
- 遗物　破损核心、巨大扭蛋、草莓、波纹水盆
- 药水　铁心药水（槽位 0）

**候选**

- `A`　**→ 前往未知房间（地图第 3 行、第 4 列）（首领 13 步，休息处 5 步，商店 2 步，至少 1 场精英、1 场战斗）**
- `B`　前往普通战斗（地图第 3 行、第 6 列）（首领 13 步，休息处 5 步，商店 12 步，至少 1 场精英、3 场战斗）

</details>

