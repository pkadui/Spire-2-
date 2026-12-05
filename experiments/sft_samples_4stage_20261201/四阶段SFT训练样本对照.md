# 四阶段 SFT · 40 条原始训练样本

每个阶段各 5 条战斗、5 条运营。前 9 个案例在四阶段中使用同一个种子和决策步，便于直接比较写法。第 10 个案例补充各阶段的事件决策，其中效果49K和战术14K使用同一事件。

监督文本和训练输入保留英文原文。候选字母按各阶段当时的排序展示。对照时请同时看字母后对应的动作。

| 阶段 | 实际训练规模 | 目标格式 | 数据 |
| --- | ---: | --- | --- |
| 规则2K | 2,000 | Reason → Action | [rules2k_10.jsonl](rules2k_10.jsonl) |
| 构筑20K | 20,000 | Reason → Action | [deck20k_10.jsonl](deck20k_10.jsonl) |
| 效果49K | 48,885 | Action → Reason | [effects49k_10.jsonl](effects49k_10.jsonl) |
| 战术14K | 14,336 | Situation → Compare → Payoff → Action | [tactical14k_10.jsonl](tactical14k_10.jsonl) |

JSONL 的 `source_row` 保留原数据。`training_user_prompt` 是实际用户输入，`training_model_context` 含系统提示和聊天模板。`supervision_display` 方便阅读完整监督顺序，`target_text_after_context` 是输入后续接的文本，EOS 另用字段标注。

效果49K 的 `Action:` 前缀已放进模型输入，训练时对候选动作标签单独计损失，理由接在教师动作之后。战术14K 的模型输入包含训练时加入的敌人规则。

## 01 · 攻击目标 · SGT00273:117

### 规则2K · SGT00273:117

**教师动作**　`C` play Zap

````text
Reason: Zap costs 1 of 1 energy; its displayed effect is Channel 1 Lightning.
Action: C
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 7, turn 6
HP 21/75; block 5; energy 1/3
Powers: none
Hand: Strike (cost 1, damage 6); Zap (cost 1); Infection (cost unplayable, damage 3)
Enemy 1 Wriggler: HP 1/20, block 0, intent buff, debuff; powers Strength 2
Orbs 2/3 (oldest first): Glass (passive 1, evoke 2); Glass (passive 3, evoke 6)
Potions: slot 1 Fairy in a Bottle
Relics: Cracked Core; Large Capsule; Permafrost; Juzu Bracelet
Draw 4; discard 16; exhaust 1
End turn forecast: Frost block 0.0, HP loss 0.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Zap: Channel 1 Lightning.
Infection [Unplayable]: At the end of your turn, if this is in your Hand, take 3 damage.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.

Legal moves:
A: play Strike target: Wriggler slot 1
B: end turn
C: play Zap
````

</details>

### 构筑20K · SGT00273:117

**教师动作**　`B` play Zap

````text
Reason: Zap costs 1 of 1 energy; its displayed effect is Channel 1 Lightning.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 7, turn 6
HP 21/75; block 5; energy 1/3
Powers: none
Hand: Strike (cost 1, damage 6); Zap (cost 1); Infection (cost unplayable, damage 3)
Enemy 1 Wriggler: HP 1/20, block 0, intent buff, debuff; powers Strength 2
Orbs 2/3 (oldest first): Glass (passive 1, evoke 2); Glass (passive 3, evoke 6)
Potions: slot 1 Fairy in a Bottle
Relics: Cracked Core; Large Capsule; Permafrost; Juzu Bracelet
Draw 4; discard 16; exhaust 1
End turn forecast: Frost block 0.0, HP loss 0.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Zap: Channel 1 Lightning.
Infection [Unplayable]: At the end of your turn, if this is in your Hand, take 3 damage.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.

Legal moves:
A: end turn
B: play Zap
C: play Strike target: Wriggler slot 1
````

</details>

### 效果49K · SGT00273:117

**教师动作**　`C` play Zap

````text
Action: C
Reason: play Zap: active enemies' total HP 1 to 1, player block +0, energy -1, hand size -1, draw pile 4 to 4. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 7, turn 6
HP 21/75; block 5; energy 1/3
Powers: none
Hand: Strike (cost 1, damage 6); Zap (cost 1); Infection (cost unplayable, damage 3)
Enemy 1 Wriggler: HP 1/20, block 0, intent buff, debuff; powers Strength 2
Orbs 2/3 (oldest first): Glass (passive 1, evoke 2); Glass (passive 3, evoke 6)
Potions: slot 1 Fairy in a Bottle
Relics: Cracked Core; Large Capsule; Permafrost; Juzu Bracelet
Draw 4; discard 16; exhaust 1
End turn forecast: Frost block 0.0, HP loss 0.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.
New orb defaults before modifiers: Lightning base passive 3, evoke 8. Current Focus 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Zap: Channel 1 Lightning.
Infection [Unplayable]: At the end of your turn, if this is in your Hand, take 3 damage.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.

Legal moves:
A: play Strike target: Wriggler slot 1
B: end turn
C: play Zap
````

</details>

### 战术14K · SGT00273:117

**教师动作**　`C` play Zap

````text
Situation: 21 HP, 5 block, 1 energy. Enemy attack intent totals 0; ending now projects 0 HP loss. Orb slots 2/3.
Compare: A (play Strike target: Wriggler slot 1) versus C (play Zap).
Payoff: A: cost 1 of 1 energy; target slot 1 has 1 HP + 0 block; listed 6 damage vs 1 raw lethal threshold; engine branch finishes the fight | C: cost 1 of 1 energy; immediate block 5, energy 0, projected end-turn HP loss 0; engine branch finishes the fight.
Action: C
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 7, turn 6
HP 21/75; block 5; energy 1/3
Powers: none
Hand: Strike (cost 1, damage 6); Zap (cost 1); Infection (cost unplayable, damage 3)
Enemy 1 Wriggler: HP 1/20, block 0, intent buff, debuff; powers Strength 2
Orbs 2/3 (oldest first): Glass (passive 1, evoke 2); Glass (passive 3, evoke 6)
Potions: slot 1 Fairy in a Bottle
Relics: Cracked Core; Large Capsule; Permafrost; Juzu Bracelet
Draw 4; discard 16; exhaust 1
End turn forecast: Frost block 0.0, HP loss 0.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.
New orb defaults before modifiers: Lightning base passive 3, evoke 8. Current Focus 0.

Relevant rules and card effects:
Strength: Strength adds additional damage to Attacks.
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Zap: Channel 1 Lightning.
Infection [Unplayable]: At the end of your turn, if this is in your Hand, take 3 damage.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.

Legal moves:
A: play Strike target: Wriggler slot 1
B: end turn
C: play Zap
````

</details>

## 02 · 格挡取舍 · SGT00273:141

### 规则2K · SGT00273:141

**教师动作**　`E` play Defend

````text
Reason: Defend shows 5 Block and costs 1 of 2 energy; ending the turn now forecasts 8 HP loss.
Action: E
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 14, turn 1
HP 45/75; block 11; energy 2/3
Powers: none
Hand: Strike (cost 1, damage 6); Defend (cost 1, block 5); Defend (cost 1, block 5)
Enemy 1 Byrdonis: HP 90/90, block 0, intent attack, 19x1; powers Territorial 1
Orbs 2/3 (oldest first): Lightning (passive 3, evoke 8); Glass (passive 4, evoke 8)
Potions: slot 0 Colorless Potion; slot 1 Fairy in a Bottle
Relics: Cracked Core; Large Capsule; Permafrost; Juzu Bracelet; Blood Vial; Horn Cleat
Draw 15; discard 3; exhaust 0
End turn forecast: Frost block 0.0, HP loss 8.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.
Lightning: Orb: Deals damage to random enemies.
Colorless Potion: Choose 1 of 3 random Colorless cards to add into your Hand. It's free to play this turn.

Legal moves:
A: end turn
B: play Defend
C: play Strike target: Byrdonis slot 1
D: use potion Colorless Potion target: The Defect slot 0
E: play Defend
````

</details>

### 构筑20K · SGT00273:141

**教师动作**　`A` play Defend

````text
Reason: Defend shows 5 Block and costs 1 of 2 energy; ending the turn now forecasts 8 HP loss, so taking the block can preserve health against that incoming damage.
Action: A
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 14, turn 1
HP 45/75; block 11; energy 2/3
Powers: none
Hand: Strike (cost 1, damage 6); Defend (cost 1, block 5); Defend (cost 1, block 5)
Enemy 1 Byrdonis: HP 90/90, block 0, intent attack, 19x1; powers Territorial 1
Orbs 2/3 (oldest first): Lightning (passive 3, evoke 8); Glass (passive 4, evoke 8)
Potions: slot 0 Colorless Potion; slot 1 Fairy in a Bottle
Relics: Cracked Core; Large Capsule; Permafrost; Juzu Bracelet; Blood Vial; Horn Cleat
Draw 15; discard 3; exhaust 0
End turn forecast: Frost block 0.0, HP loss 8.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.
Lightning: Orb: Deals damage to random enemies.
Colorless Potion: Choose 1 of 3 random Colorless cards to add into your Hand. It's free to play this turn.

Legal moves:
A: play Defend
B: play Strike target: Byrdonis slot 1
C: use potion Colorless Potion target: The Defect slot 0
D: end turn
E: play Defend
````

</details>

### 效果49K · SGT00273:141

**教师动作**　`A` play Defend

````text
Action: A
Reason: play Defend: active enemies' total HP 90 to 90, player block +5, energy -1, hand size -1, draw pile 15 to 15. Estimated HP loss if ending now: 3 versus 8 before the action. Ending immediately spends no further energy and projects 8 HP loss.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 14, turn 1
HP 45/75; block 11; energy 2/3
Powers: none
Hand: Strike (cost 1, damage 6); Defend (cost 1, block 5); Defend (cost 1, block 5)
Enemy 1 Byrdonis: HP 90/90, block 0, intent attack, 19x1; powers Territorial 1
Orbs 2/3 (oldest first): Lightning (passive 3, evoke 8); Glass (passive 4, evoke 8)
Potions: slot 0 Colorless Potion; slot 1 Fairy in a Bottle
Relics: Cracked Core; Large Capsule; Permafrost; Juzu Bracelet; Blood Vial; Horn Cleat
Draw 15; discard 3; exhaust 0
End turn forecast: Frost block 0.0, HP loss 8.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.
Lightning: Orb: Deals damage to random enemies.
Colorless Potion: Choose 1 of 3 random Colorless cards to add into your Hand. It's free to play this turn.

Legal moves:
A: play Defend
B: play Defend
C: use potion Colorless Potion target: The Defect slot 0
D: play Strike target: Byrdonis slot 1
E: end turn
````

</details>

### 战术14K · SGT00273:141

**教师动作**　`C` play Defend

````text
Situation: 45 HP, 11 block, 2 energy. Enemy attack intent totals 19; ending now projects 8 HP loss. Orb slots 2/3.
Compare: B (play Strike target: Byrdonis slot 1) versus C (play Defend).
Payoff: B: cost 1 of 2 energy; target slot 1 has 90 HP + 0 block; listed 6 damage vs 90 raw lethal threshold; immediate block 11, energy 1, projected end-turn HP loss 8; same-turn follow-up play Defend; observed end-of-turn HP 42 from 45 | C: cost 1 of 2 energy; immediate block 16, energy 1, projected end-turn HP loss 3; same-turn follow-up play Defend; observed end-of-turn HP 45 from 45.
Action: C
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 14, turn 1
HP 45/75; block 11; energy 2/3
Powers: none
Hand: Strike (cost 1, damage 6); Defend (cost 1, block 5); Defend (cost 1, block 5)
Enemy 1 Byrdonis: HP 90/90, block 0, intent attack, 19x1; powers Territorial 1
Orbs 2/3 (oldest first): Lightning (passive 3, evoke 8); Glass (passive 4, evoke 8)
Potions: slot 0 Colorless Potion; slot 1 Fairy in a Bottle
Relics: Cracked Core; Large Capsule; Permafrost; Juzu Bracelet; Blood Vial; Horn Cleat
Draw 15; discard 3; exhaust 0
End turn forecast: Frost block 0.0, HP loss 8.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.
Lightning: Orb: Deals damage to random enemies.
Colorless Potion: Choose 1 of 3 random Colorless cards to add into your Hand. It's free to play this turn.

Legal moves:
A: use potion Colorless Potion target: The Defect slot 0
B: play Strike target: Byrdonis slot 1
C: play Defend
D: play Defend
E: end turn
````

</details>

## 03 · 抽牌与充能球 · SGT00454:364

### 规则2K · SGT00454:364

**教师动作**　`E` play Coolheaded

````text
Reason: Coolheaded costs 1 of 3 energy; its displayed effect is Channel 1 Frost. Draw 1 card.
Action: E
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 2, floor 31, turn 6
HP 52/75; block 0; energy 3/3
Powers: Strength 6, Machine Learning 1, Loop 2, Spinner 1
Hand: Coolheaded (cost 1); Dazed (cost unplayable); Lightning Rod (cost 1, block 4); Go for the Eyes (cost 0, damage 3); Defend (cost 1, block 5)
Enemy 1 Entomancer: HP 91/165, block 0, intent buff; powers Personal Hive 2, Strength 1
Orbs 3/3 (oldest first): Lightning (passive 3, evoke 8); Lightning (passive 3, evoke 8); Glass (passive 4, evoke 8)
Potions: slot 0 Vulnerable Potion; slot 1 Fysh Oil
Relics: Cracked Core; Pomander; White Star; Candelabra; Vambrace; Orichalcum; Toasty Mittens; Meal Ticket; Pendulum (2); Red Mask
Draw 2; discard 4; exhaust 11
End turn forecast: Frost block 0.0, HP loss 0.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Coolheaded: Channel 1 Frost. Draw 1 card.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Go for the Eyes: Deal 3 damage. If the enemy intends to attack, apply 1 Weak.
Defend: Gain 5 Block.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.
Lightning: Orb: Deals damage to random enemies.
Fysh Oil: Gain <StrengthPower> Strength and <DexterityPower> Dexterity.
Vulnerable Potion: Apply <VulnerablePower> Vulnerable.
Loop: At the start of your turn, trigger the passive ability of your next Orb.
Machine Learning: At the start of your turn, draw 1 additional card.
Spinner: At the start of your turn, Channel 1 Glass.
Strength: Strength adds additional damage to Attacks.

Legal moves:
A: use potion Fysh Oil target: The Defect slot 0
B: play Defend
C: use potion Vulnerable Potion target: Entomancer slot 1
D: play Go for the Eyes target: Entomancer slot 1
E: play Coolheaded
F: end turn
G: play Lightning Rod
````

</details>

### 构筑20K · SGT00454:364

**教师动作**　`E` play Coolheaded

````text
Reason: Coolheaded costs 1 of 3 energy; its displayed effect is Channel 1 Frost. Draw 1 card.
Action: E
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 2, floor 31, turn 6
HP 52/75; block 0; energy 3/3
Powers: Strength 6, Machine Learning 1, Loop 2, Spinner 1
Hand: Coolheaded (cost 1); Dazed (cost unplayable); Lightning Rod (cost 1, block 4); Go for the Eyes (cost 0, damage 3); Defend (cost 1, block 5)
Enemy 1 Entomancer: HP 91/165, block 0, intent buff; powers Personal Hive 2, Strength 1
Orbs 3/3 (oldest first): Lightning (passive 3, evoke 8); Lightning (passive 3, evoke 8); Glass (passive 4, evoke 8)
Potions: slot 0 Vulnerable Potion; slot 1 Fysh Oil
Relics: Cracked Core; Pomander; White Star; Candelabra; Vambrace; Orichalcum; Toasty Mittens; Meal Ticket; Pendulum (2); Red Mask
Draw 2; discard 4; exhaust 11
End turn forecast: Frost block 0.0, HP loss 0.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Coolheaded: Channel 1 Frost. Draw 1 card.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Go for the Eyes: Deal 3 damage. If the enemy intends to attack, apply 1 Weak.
Defend: Gain 5 Block.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.
Lightning: Orb: Deals damage to random enemies.
Fysh Oil: Gain <StrengthPower> Strength and <DexterityPower> Dexterity.
Vulnerable Potion: Apply <VulnerablePower> Vulnerable.
Loop: At the start of your turn, trigger the passive ability of your next Orb.
Machine Learning: At the start of your turn, draw 1 additional card.
Spinner: At the start of your turn, Channel 1 Glass.
Strength: Strength adds additional damage to Attacks.

Legal moves:
A: end turn
B: use potion Vulnerable Potion target: Entomancer slot 1
C: use potion Fysh Oil target: The Defect slot 0
D: play Lightning Rod
E: play Coolheaded
F: play Defend
G: play Go for the Eyes target: Entomancer slot 1
````

</details>

### 效果49K · SGT00454:364

**教师动作**　`A` play Coolheaded

````text
Action: A
Reason: play Coolheaded: active enemies' total HP 91 to 83, player block +0, energy -1, hand size +0, draw pile 2 to 1. Estimated HP loss if ending now: 0 versus 0 before the action. Ending immediately spends no further energy and projects 0 HP loss.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 2, floor 31, turn 6
HP 52/75; block 0; energy 3/3
Powers: Strength 6, Machine Learning 1, Loop 2, Spinner 1
Hand: Coolheaded (cost 1); Dazed (cost unplayable); Lightning Rod (cost 1, block 4); Go for the Eyes (cost 0, damage 3); Defend (cost 1, block 5)
Enemy 1 Entomancer: HP 91/165, block 0, intent buff; powers Personal Hive 2, Strength 1
Orbs 3/3 (oldest first): Lightning (passive 3, evoke 8); Lightning (passive 3, evoke 8); Glass (passive 4, evoke 8)
Potions: slot 0 Vulnerable Potion; slot 1 Fysh Oil
Relics: Cracked Core; Pomander; White Star; Candelabra; Vambrace; Orichalcum; Toasty Mittens; Meal Ticket; Pendulum (2); Red Mask
Draw 2; discard 4; exhaust 11
End turn forecast: Frost block 0.0, HP loss 0.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.
The next channel evokes oldest Lightning for 8 random enemy damage, then removes its passive.
New orb defaults before modifiers: Lightning base passive 3, evoke 8, Frost base passive 2, evoke 5. Current Focus 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Coolheaded: Channel 1 Frost. Draw 1 card.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Go for the Eyes: Deal 3 damage. If the enemy intends to attack, apply 1 Weak.
Defend: Gain 5 Block.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.
Lightning: Orb: Deals damage to random enemies.
Fysh Oil: Gain <StrengthPower> Strength and <DexterityPower> Dexterity.
Vulnerable Potion: Apply <VulnerablePower> Vulnerable.
Loop: At the start of your turn, trigger the passive ability of your next Orb.
Machine Learning: At the start of your turn, draw 1 additional card.
Spinner: At the start of your turn, Channel 1 Glass.
Strength: Strength adds additional damage to Attacks.

Legal moves:
A: play Coolheaded
B: play Go for the Eyes target: Entomancer slot 1
C: use potion Fysh Oil target: The Defect slot 0
D: play Lightning Rod
E: play Defend
F: use potion Vulnerable Potion target: Entomancer slot 1
G: end turn
````

</details>

### 战术14K · SGT00454:364

**教师动作**　`D` play Coolheaded

````text
Situation: 52 HP, 0 block, 3 energy. Enemy attack intent totals 0; ending now projects 0 HP loss. Orb slots 3/3.
Compare: D (play Coolheaded) versus E (play Go for the Eyes target: Entomancer slot 1).
Payoff: D: cost 1 of 3 energy; immediate block 0, energy 2, projected end-turn HP loss 0; full slots trigger oldest Lightning with evoke value 8 on channel; listed draw 1 leaves 2 energy for playable hits; specific follow-up depends on newly revealed cards or other variable effects | E: cost 0 of 3 energy; target slot 1 has 91 HP + 0 block; listed 3 damage vs 91 raw lethal threshold; immediate block 0, energy 3, projected end-turn HP loss 0; specific follow-up depends on newly revealed cards or other variable effects.
Action: D
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 2, floor 31, turn 6
HP 52/75; block 0; energy 3/3
Powers: Strength 6, Machine Learning 1, Loop 2, Spinner 1
Hand: Coolheaded (cost 1); Dazed (cost unplayable); Lightning Rod (cost 1, block 4); Go for the Eyes (cost 0, damage 3); Defend (cost 1, block 5)
Enemy 1 Entomancer: HP 91/165, block 0, intent buff; powers Personal Hive 2, Strength 1
Orbs 3/3 (oldest first): Lightning (passive 3, evoke 8); Lightning (passive 3, evoke 8); Glass (passive 4, evoke 8)
Potions: slot 0 Vulnerable Potion; slot 1 Fysh Oil
Relics: Cracked Core; Pomander; White Star; Candelabra; Vambrace; Orichalcum; Toasty Mittens; Meal Ticket; Pendulum (2); Red Mask
Draw 2; discard 4; exhaust 11
End turn forecast: Frost block 0.0, HP loss 0.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.
The next channel evokes oldest Lightning for 8 random enemy damage, then removes its passive.
New orb defaults before modifiers: Lightning base passive 3, evoke 8, Frost base passive 2, evoke 5. Current Focus 0.
Unordered draw pile: 2 cards, 1 with listed direct Block, 0 identified curses/unplayable statuses. No hidden order is shown.

Relevant rules and card effects:
Personal Hive: Whenever this enemy is hit by an Attack, add 2 Dazed into your Draw Pile.
Strength: Strength adds additional damage to Attacks.
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Coolheaded: Channel 1 Frost. Draw 1 card.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Go for the Eyes: Deal 3 damage. If the enemy intends to attack, apply 1 Weak.
Defend: Gain 5 Block.
Glass: Orb: Deals damage to ALL enemies. Decreases damage every turn.
Lightning: Orb: Deals damage to random enemies.
Fysh Oil: Gain <StrengthPower> Strength and <DexterityPower> Dexterity.
Vulnerable Potion: Apply <VulnerablePower> Vulnerable.
Loop: At the start of your turn, trigger the passive ability of your next Orb.
Machine Learning: At the start of your turn, draw 1 additional card.
Spinner: At the start of your turn, Channel 1 Glass.
Strength: Strength adds additional damage to Attacks.

Legal moves:
A: play Defend
B: play Lightning Rod
C: use potion Vulnerable Potion target: Entomancer slot 1
D: play Coolheaded
E: play Go for the Eyes target: Entomancer slot 1
F: end turn
G: use potion Fysh Oil target: The Defect slot 0
````

</details>

## 04 · 药水 · SGT00288:737

### 规则2K · SGT00288:737

**教师动作**　`J` use potion Power Potion target: The Defect slot 0

````text
Reason: Use Power Potion on The Defect slot 0; its listed effect is Choose 1 of 3 random Power cards to add into your Hand. It's free to play this turn.
Action: J
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 3, floor 49, turn 1
HP 81/81; block 0; energy 3/3
Powers: none
Hand: Hailstorm (cost 0); Go for the Eyes+1 (cost 0, damage 4); Helix Drill+1 (cost 0, damage 5); Defend (cost 1, block 5); Coolheaded (cost 1); Go for the Eyes+1 (cost 0, damage 4); Strike+1 (cost 1, damage 9); Defend (cost 1, block 5)
Enemy 1 Test Subject #C{Count}: HP 108/111, block 0, intent attack, 22x1; powers Adaptable 1, Enrage 3, Vulnerable 1
Orbs 1/3 (oldest first): Lightning (passive 3, evoke 8)
Potions: slot 1 Power Potion
Relics: Cracked Core; Neow's Torment; Tea of Discourtesy; Lucky Fysh; Lantern; Bread; Bag of Marbles; Seal of Gold; Daughter of the Wind; Gold-Plated Cables; Amethyst Aubergine; Mercury Hourglass; Whetstone; Pendulum (1); Jeweled Mask; Prayer Wheel; Forgotten Soul; Pear; Bag of Preparation; Miniature Tent; Cloak Clasp
Draw 27; discard 0; exhaust 0
End turn forecast: Frost block 0.0, HP loss 14.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Hailstorm: At the end of your turn, if you have Frost, deal 6 damage to ALL enemies.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
Helix Drill +1: Deal 5 damage for each 1 energy spent on other cards this turn.<InCombat>
Defend: Gain 5 Block.
Coolheaded: Channel 1 Frost. Draw 1 card.
Strike +1: Deal 9 damage.
Lightning: Orb: Deals damage to random enemies.
Power Potion: Choose 1 of 3 random Power cards to add into your Hand. It's free to play this turn.

Legal moves:
A: play Go for the Eyes +1 target: Test Subject #C{Count} slot 1
B: play Defend
C: play Strike +1 target: Test Subject #C{Count} slot 1
D: play Hailstorm
E: play Coolheaded
F: play Defend
G: play Helix Drill +1 target: Test Subject #C{Count} slot 1
H: end turn
I: play Go for the Eyes +1 target: Test Subject #C{Count} slot 1
J: use potion Power Potion target: The Defect slot 0
````

</details>

### 构筑20K · SGT00288:737

**教师动作**　`I` use potion Power Potion target: The Defect slot 0

````text
Reason: Use Power Potion on The Defect slot 0; its listed effect is Choose 1 of 3 random Power cards to add into your Hand. It's free to play this turn.
Action: I
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 3, floor 49, turn 1
HP 81/81; block 0; energy 3/3
Powers: none
Hand: Hailstorm (cost 0); Go for the Eyes+1 (cost 0, damage 4); Helix Drill+1 (cost 0, damage 5); Defend (cost 1, block 5); Coolheaded (cost 1); Go for the Eyes+1 (cost 0, damage 4); Strike+1 (cost 1, damage 9); Defend (cost 1, block 5)
Enemy 1 Test Subject #C{Count}: HP 108/111, block 0, intent attack, 22x1; powers Adaptable 1, Enrage 3, Vulnerable 1
Orbs 1/3 (oldest first): Lightning (passive 3, evoke 8)
Potions: slot 1 Power Potion
Relics: Cracked Core; Neow's Torment; Tea of Discourtesy; Lucky Fysh; Lantern; Bread; Bag of Marbles; Seal of Gold; Daughter of the Wind; Gold-Plated Cables; Amethyst Aubergine; Mercury Hourglass; Whetstone; Pendulum (1); Jeweled Mask; Prayer Wheel; Forgotten Soul; Pear; Bag of Preparation; Miniature Tent; Cloak Clasp
Draw 27; discard 0; exhaust 0
End turn forecast: Frost block 0.0, HP loss 14.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Hailstorm: At the end of your turn, if you have Frost, deal 6 damage to ALL enemies.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
Helix Drill +1: Deal 5 damage for each 1 energy spent on other cards this turn.<InCombat>
Defend: Gain 5 Block.
Coolheaded: Channel 1 Frost. Draw 1 card.
Strike +1: Deal 9 damage.
Lightning: Orb: Deals damage to random enemies.
Power Potion: Choose 1 of 3 random Power cards to add into your Hand. It's free to play this turn.

Legal moves:
A: play Hailstorm
B: play Strike +1 target: Test Subject #C{Count} slot 1
C: play Defend
D: end turn
E: play Helix Drill +1 target: Test Subject #C{Count} slot 1
F: play Go for the Eyes +1 target: Test Subject #C{Count} slot 1
G: play Coolheaded
H: play Go for the Eyes +1 target: Test Subject #C{Count} slot 1
I: use potion Power Potion target: The Defect slot 0
J: play Defend
````

</details>

### 效果49K · SGT00288:737

**教师动作**　`D` use potion Power Potion target: The Defect slot 0

````text
Action: D
Reason: use potion Power Potion target: The Defect slot 0: active enemies' total HP 108 to 108, player block +0, energy +0, hand size +0, draw pile 27 to 27. Estimated HP loss if ending now: 14 versus 14 before the action. Ending immediately spends no further energy and projects 14 HP loss.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 3, floor 49, turn 1
HP 81/81; block 0; energy 3/3
Powers: none
Hand: Hailstorm (cost 0); Go for the Eyes+1 (cost 0, damage 4); Helix Drill+1 (cost 0, damage 5); Defend (cost 1, block 5); Coolheaded (cost 1); Go for the Eyes+1 (cost 0, damage 4); Strike+1 (cost 1, damage 9); Defend (cost 1, block 5)
Enemy 1 Test Subject #C{Count}: HP 108/111, block 0, intent attack, 22x1; powers Adaptable 1, Enrage 3, Vulnerable 1
Orbs 1/3 (oldest first): Lightning (passive 3, evoke 8)
Potions: slot 1 Power Potion
Relics: Cracked Core; Neow's Torment; Tea of Discourtesy; Lucky Fysh; Lantern; Bread; Bag of Marbles; Seal of Gold; Daughter of the Wind; Gold-Plated Cables; Amethyst Aubergine; Mercury Hourglass; Whetstone; Pendulum (1); Jeweled Mask; Prayer Wheel; Forgotten Soul; Pear; Bag of Preparation; Miniature Tent; Cloak Clasp
Draw 27; discard 0; exhaust 0
End turn forecast: Frost block 0.0, HP loss 14.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.
New orb defaults before modifiers: Frost base passive 2, evoke 5. Current Focus 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Hailstorm: At the end of your turn, if you have Frost, deal 6 damage to ALL enemies.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
Helix Drill +1: Deal 5 damage for each 1 energy spent on other cards this turn.<InCombat>
Defend: Gain 5 Block.
Coolheaded: Channel 1 Frost. Draw 1 card.
Strike +1: Deal 9 damage.
Lightning: Orb: Deals damage to random enemies.
Power Potion: Choose 1 of 3 random Power cards to add into your Hand. It's free to play this turn.

Legal moves:
A: play Helix Drill +1 target: Test Subject #C{Count} slot 1
B: play Go for the Eyes +1 target: Test Subject #C{Count} slot 1
C: play Strike +1 target: Test Subject #C{Count} slot 1
D: use potion Power Potion target: The Defect slot 0
E: play Hailstorm
F: play Defend
G: end turn
H: play Coolheaded
I: play Go for the Eyes +1 target: Test Subject #C{Count} slot 1
J: play Defend
````

</details>

### 战术14K · SGT00288:737

**教师动作**　`G` use potion Power Potion target: The Defect slot 0

````text
Situation: 81 HP, 0 block, 3 energy. Enemy attack intent totals 22; ending now projects 14 HP loss. Orb slots 1/3.
Compare: C (play Defend) versus G (use potion Power Potion target: The Defect slot 0).
Payoff: C: cost 1 of 3 energy; immediate block 5, energy 2, projected end-turn HP loss 13; enemy attack intent rises from 22 to 25; specific follow-up depends on newly revealed cards or other variable effects | G: immediate block 0, energy 3, projected end-turn HP loss 14; specific follow-up depends on newly revealed cards or other variable effects.
Action: G
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 3, floor 49, turn 1
HP 81/81; block 0; energy 3/3
Powers: none
Hand: Hailstorm (cost 0); Go for the Eyes+1 (cost 0, damage 4); Helix Drill+1 (cost 0, damage 5); Defend (cost 1, block 5); Coolheaded (cost 1); Go for the Eyes+1 (cost 0, damage 4); Strike+1 (cost 1, damage 9); Defend (cost 1, block 5)
Enemy 1 Test Subject #C{Count}: HP 108/111, block 0, intent attack, 22x1; powers Adaptable 1, Enrage 3, Vulnerable 1
Orbs 1/3 (oldest first): Lightning (passive 3, evoke 8)
Potions: slot 1 Power Potion
Relics: Cracked Core; Neow's Torment; Tea of Discourtesy; Lucky Fysh; Lantern; Bread; Bag of Marbles; Seal of Gold; Daughter of the Wind; Gold-Plated Cables; Amethyst Aubergine; Mercury Hourglass; Whetstone; Pendulum (1); Jeweled Mask; Prayer Wheel; Forgotten Soul; Pear; Bag of Preparation; Miniature Tent; Cloak Clasp
Draw 27; discard 0; exhaust 0
End turn forecast: Frost block 0.0, HP loss 14.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.
New orb defaults before modifiers: Frost base passive 2, evoke 5. Current Focus 0.

Relevant rules and card effects:
Adaptable: When this creature would be defeated, it instead revives even stronger.
Enrage: Whenever you play a Skill, gains 3 Strength.
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Hailstorm: At the end of your turn, if you have Frost, deal 6 damage to ALL enemies.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
Helix Drill +1: Deal 5 damage for each 1 energy spent on other cards this turn.<InCombat>
Defend: Gain 5 Block.
Coolheaded: Channel 1 Frost. Draw 1 card.
Strike +1: Deal 9 damage.
Lightning: Orb: Deals damage to random enemies.
Power Potion: Choose 1 of 3 random Power cards to add into your Hand. It's free to play this turn.

Legal moves:
A: play Go for the Eyes +1 target: Test Subject #C{Count} slot 1
B: end turn
C: play Defend
D: play Coolheaded
E: play Strike +1 target: Test Subject #C{Count} slot 1
F: play Defend
G: use potion Power Potion target: The Defect slot 0
H: play Go for the Eyes +1 target: Test Subject #C{Count} slot 1
I: play Hailstorm
J: play Helix Drill +1 target: Test Subject #C{Count} slot 1
````

</details>

## 05 · 结束回合 · SGT00392:114

### 规则2K · SGT00392:114

**教师动作**　`B` end turn

````text
Reason: End the turn with 0 energy remaining and 0 forecast HP loss at the current board state.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 9, turn 2
HP 47/86; block 18; energy 0/3
Powers: Smokestack 5, Lightning Rod 2
Hand: Ascender's Bane (cost unplayable); Strike (cost 1, unplayable, damage 6)
Enemy 1 Nibbit: HP 45/47, block 0, intent buff; powers none
Enemy 2 Nibbit: HP 31/46, block 0, intent attack, 16x1; powers Strength 3
Orbs 3/3 (oldest first): Frost (passive 2, evoke 5); Frost (passive 2, evoke 5); Lightning (passive 3, evoke 8)
Potions: slot 0 Potion of Binding; slot 1 Vulnerable Potion
Relics: Cracked Core; Nutritious Oyster; Horn Cleat
Draw 7; discard 7; exhaust 0
End turn forecast: Frost block 4.0, HP loss 0.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Frost: Orb: Gains Block.
Lightning: Orb: Deals damage to random enemies.
Potion of Binding: Apply <WeakPower> Weak and <VulnerablePower> Vulnerable to ALL enemies.
Vulnerable Potion: Apply <VulnerablePower> Vulnerable.
Lightning Rod: At the start of the next 2 turns, Channel 1 Lightning.
Smokestack: Whenever you create a Status, deal damage to ALL enemies.

Legal moves:
A: use potion Vulnerable Potion target: Nibbit slot 1
B: end turn
C: use potion Potion of Binding
D: use potion Vulnerable Potion target: Nibbit slot 2
````

</details>

### 构筑20K · SGT00392:114

**教师动作**　`B` end turn

````text
Reason: End the turn with 0 energy remaining and 0 forecast HP loss at the current board state, with no legal card play left.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 9, turn 2
HP 47/86; block 18; energy 0/3
Powers: Smokestack 5, Lightning Rod 2
Hand: Ascender's Bane (cost unplayable); Strike (cost 1, unplayable, damage 6)
Enemy 1 Nibbit: HP 45/47, block 0, intent buff; powers none
Enemy 2 Nibbit: HP 31/46, block 0, intent attack, 16x1; powers Strength 3
Orbs 3/3 (oldest first): Frost (passive 2, evoke 5); Frost (passive 2, evoke 5); Lightning (passive 3, evoke 8)
Potions: slot 0 Potion of Binding; slot 1 Vulnerable Potion
Relics: Cracked Core; Nutritious Oyster; Horn Cleat
Draw 7; discard 7; exhaust 0
End turn forecast: Frost block 4.0, HP loss 0.0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Frost: Orb: Gains Block.
Lightning: Orb: Deals damage to random enemies.
Potion of Binding: Apply <WeakPower> Weak and <VulnerablePower> Vulnerable to ALL enemies.
Vulnerable Potion: Apply <VulnerablePower> Vulnerable.
Lightning Rod: At the start of the next 2 turns, Channel 1 Lightning.
Smokestack: Whenever you create a Status, deal damage to ALL enemies.

Legal moves:
A: use potion Vulnerable Potion target: Nibbit slot 1
B: end turn
C: use potion Potion of Binding
D: use potion Vulnerable Potion target: Nibbit slot 2
````

</details>

### 效果49K · SGT00392:114

**教师动作**　`B` end turn

````text
Action: B
Reason: end turn: advances past this turn or battle, with +0 HP lost on this observed branch. use potion Vulnerable Potion target: Nibbit slot 2: active enemies' total HP 76 to 76, player block +0, energy +0, hand size +0, draw pile 7 to 7. Estimated HP loss if ending now: 0 versus 0 before the action.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 9, turn 2
HP 47/86; block 18; energy 0/3
Powers: Smokestack 5, Lightning Rod 2
Hand: Ascender's Bane (cost unplayable); Strike (cost 1, unplayable, damage 6)
Enemy 1 Nibbit: HP 45/47, block 0, intent buff; powers none
Enemy 2 Nibbit: HP 31/46, block 0, intent attack, 16x1; powers Strength 3
Orbs 3/3 (oldest first): Frost (passive 2, evoke 5); Frost (passive 2, evoke 5); Lightning (passive 3, evoke 8)
Potions: slot 0 Potion of Binding; slot 1 Vulnerable Potion
Relics: Cracked Core; Nutritious Oyster; Horn Cleat
Draw 7; discard 7; exhaust 0
End turn forecast: Frost block 4.0, HP loss 0.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.
The next channel evokes oldest Frost for 5 block, then removes its passive.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Frost: Orb: Gains Block.
Lightning: Orb: Deals damage to random enemies.
Potion of Binding: Apply <WeakPower> Weak and <VulnerablePower> Vulnerable to ALL enemies.
Vulnerable Potion: Apply <VulnerablePower> Vulnerable.
Lightning Rod: At the start of the next 2 turns, Channel 1 Lightning.
Smokestack: Whenever you create a Status, deal damage to ALL enemies.

Legal moves:
A: use potion Potion of Binding
B: end turn
C: use potion Vulnerable Potion target: Nibbit slot 2
D: use potion Vulnerable Potion target: Nibbit slot 1
````

</details>

### 战术14K · SGT00392:114

**教师动作**　`A` end turn

````text
Situation: 47 HP, 18 block, 0 energy. Enemy attack intent totals 16; ending now projects 0 HP loss. Orb slots 3/3.
Compare: A (end turn) versus D (use potion Vulnerable Potion target: Nibbit slot 2).
Payoff: A: observed end-of-turn HP 47 from 47 | D: immediate block 18, energy 0, projected end-turn HP loss 0; specific follow-up depends on newly revealed cards or other variable effects.
Action: A
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
combat
Defect | act 1, floor 9, turn 2
HP 47/86; block 18; energy 0/3
Powers: Smokestack 5, Lightning Rod 2
Hand: Ascender's Bane (cost unplayable); Strike (cost 1, unplayable, damage 6)
Enemy 1 Nibbit: HP 45/47, block 0, intent buff; powers none
Enemy 2 Nibbit: HP 31/46, block 0, intent attack, 16x1; powers Strength 3
Orbs 3/3 (oldest first): Frost (passive 2, evoke 5); Frost (passive 2, evoke 5); Lightning (passive 3, evoke 8)
Potions: slot 0 Potion of Binding; slot 1 Vulnerable Potion
Relics: Cracked Core; Nutritious Oyster; Horn Cleat
Draw 7; discard 7; exhaust 0
End turn forecast: Frost block 4.0, HP loss 0.0.
Attack, block, energy, draw. Channel fills an empty slot without evoking. When full, channel evokes the oldest orb before adding the new one.
Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. Frost passive: end-of-turn block. Frost evoke: block now.
The next channel evokes oldest Frost for 5 block, then removes its passive.

Relevant rules and card effects:
Strength: Strength adds additional damage to Attacks.
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Frost: Orb: Gains Block.
Lightning: Orb: Deals damage to random enemies.
Potion of Binding: Apply <WeakPower> Weak and <VulnerablePower> Vulnerable to ALL enemies.
Vulnerable Potion: Apply <VulnerablePower> Vulnerable.
Lightning Rod: At the start of the next 2 turns, Channel 1 Lightning.
Smokestack: Whenever you create a Status, deal damage to ALL enemies.

Legal moves:
A: end turn
B: use potion Potion of Binding
C: use potion Vulnerable Potion target: Nibbit slot 1
D: use potion Vulnerable Potion target: Nibbit slot 2
````

</details>

## 06 · 奖励选牌 · SGT00017:350

### 规则2K · SGT00017:350

**教师动作**　`A` take card reward Storm +1

````text
Reason: Add Storm +1 to the deck, which currently has 1 copies; its listed effect is Whenever you play a Power, Channel 2 Lightning.
Action: A
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
card reward
Defect act 2, floor 24, HP 33/66, gold 81.
Deck: Ascender's Bane x1, Capacitor x1, Cold Snap x1, Coolheaded x1, Coolheaded +1 x1, Defend +1 x4, Dualcast +1 x1, Fight Through +1 x1, Flak Cannon x1, Go for the Eyes +1 x1, Hailstorm +1 x1, Lightning Rod +1 x1, Storm +1 x1, Strike x1, Strike +1 x1, Supercritical +1 x1, Zap +1 x1. Relics: Cracked Core, Neow's Talisman, Bronze Scales, Power Cell, Lantern, Pen Nib, Sand Castle, Kifuda, Mr. Struggles, War Paint. Potions: Attack Potion, Radiant Tincture.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Storm +1: Whenever you play a Power, Channel 2 Lightning.
Sweeping Beam: Deal 6 damage to ALL enemies. Draw 1 card.
Strike: Deal 6 damage.
Strike +1: Deal 9 damage.
Defend +1: Gain 8 Block.
Zap +1: Channel 1 Lightning.
Dualcast +1: Evoke your rightmost Orb twice.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
Lightning Rod +1: Gain 7 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Hailstorm +1: At the end of your turn, if you have Frost, deal 8 damage to ALL enemies.
Coolheaded: Channel 1 Frost. Draw 1 card.
Coolheaded +1: Channel 1 Frost. Draw 2 cards.
Supercritical +1 [Exhaust]: Gain 6 energy.
Flak Cannon: Exhaust ALL your Status cards. Deal 8 damage to a random enemy for each card Exhausted.<InCombat>
Fight Through +1: Gain 17 Block. Add 2 Wounds into your Discard Pile.
Cold Snap: Deal 6 damage. Channel 1 Frost.
Capacitor: Gain 2 Orb Slots.

Legal moves:
A: take card reward Storm +1
B: take card reward Sweeping Beam
C: take card reward Lightning Rod
D: card reward alternative Skip
````

</details>

### 构筑20K · SGT00017:350

**教师动作**　`D` take card reward Storm +1

````text
Reason: Take Storm +1 because it adds Lightning, a role supplied by 2 cards in the current deck. Sweeping Beam instead offers draw.
Action: D
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
card reward
Defect act 2, floor 24, HP 33/66, gold 81.
Deck: Ascender's Bane x1, Capacitor x1, Cold Snap x1, Coolheaded x1, Coolheaded +1 x1, Defend +1 x4, Dualcast +1 x1, Fight Through +1 x1, Flak Cannon x1, Go for the Eyes +1 x1, Hailstorm +1 x1, Lightning Rod +1 x1, Storm +1 x1, Strike x1, Strike +1 x1, Supercritical +1 x1, Zap +1 x1. Relics: Cracked Core, Neow's Talisman, Bronze Scales, Power Cell, Lantern, Pen Nib, Sand Castle, Kifuda, Mr. Struggles, War Paint. Potions: Attack Potion, Radiant Tincture.
Visible deck role counts (cards may serve several roles): direct damage 5, direct block 5, draw 2, energy 1, Frost 3, Lightning 2, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Storm +1: Whenever you play a Power, Channel 2 Lightning.
Sweeping Beam: Deal 6 damage to ALL enemies. Draw 1 card.
Strike: Deal 6 damage.
Strike +1: Deal 9 damage.
Defend +1: Gain 8 Block.
Zap +1: Channel 1 Lightning.
Dualcast +1: Evoke your rightmost Orb twice.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
Lightning Rod +1: Gain 7 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Hailstorm +1: At the end of your turn, if you have Frost, deal 8 damage to ALL enemies.
Coolheaded: Channel 1 Frost. Draw 1 card.
Coolheaded +1: Channel 1 Frost. Draw 2 cards.
Supercritical +1 [Exhaust]: Gain 6 energy.
Flak Cannon: Exhaust ALL your Status cards. Deal 8 damage to a random enemy for each card Exhausted.<InCombat>
Fight Through +1: Gain 17 Block. Add 2 Wounds into your Discard Pile.
Cold Snap: Deal 6 damage. Channel 1 Frost.
Capacitor: Gain 2 Orb Slots.

Legal moves:
A: take card reward Sweeping Beam
B: take card reward Lightning Rod
C: card reward alternative Skip
D: take card reward Storm +1
````

</details>

### 效果49K · SGT00017:350

**教师动作**　`D` take card reward Storm +1

````text
Action: D
Reason: take card reward Storm +1 provides Whenever you play a Power, Channel 2 Lightning. The deck has 5 listed attack sources. The alternative is card reward alternative Skip.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
card reward
Defect act 2, floor 24, HP 33/66, gold 81.
Deck: Ascender's Bane x1, Capacitor x1, Cold Snap x1, Coolheaded x1, Coolheaded +1 x1, Defend +1 x4, Dualcast +1 x1, Fight Through +1 x1, Flak Cannon x1, Go for the Eyes +1 x1, Hailstorm +1 x1, Lightning Rod +1 x1, Storm +1 x1, Strike x1, Strike +1 x1, Supercritical +1 x1, Zap +1 x1. Relics: Cracked Core, Neow's Talisman, Bronze Scales, Power Cell, Lantern, Pen Nib, Sand Castle, Kifuda, Mr. Struggles, War Paint. Potions: Attack Potion, Radiant Tincture.
Visible deck role counts (cards may serve several roles): direct damage 5, direct block 5, draw 2, energy 1, Frost 3, Lightning 2, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Storm +1: Whenever you play a Power, Channel 2 Lightning.
Sweeping Beam: Deal 6 damage to ALL enemies. Draw 1 card.
Strike: Deal 6 damage.
Strike +1: Deal 9 damage.
Defend +1: Gain 8 Block.
Zap +1: Channel 1 Lightning.
Dualcast +1: Evoke your rightmost Orb twice.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
Lightning Rod +1: Gain 7 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Hailstorm +1: At the end of your turn, if you have Frost, deal 8 damage to ALL enemies.
Coolheaded: Channel 1 Frost. Draw 1 card.
Coolheaded +1: Channel 1 Frost. Draw 2 cards.
Supercritical +1 [Exhaust]: Gain 6 energy.
Flak Cannon: Exhaust ALL your Status cards. Deal 8 damage to a random enemy for each card Exhausted.<InCombat>
Fight Through +1: Gain 17 Block. Add 2 Wounds into your Discard Pile.
Cold Snap: Deal 6 damage. Channel 1 Frost.
Capacitor: Gain 2 Orb Slots.

Legal moves:
A: take card reward Sweeping Beam
B: take card reward Lightning Rod
C: card reward alternative Skip
D: take card reward Storm +1
````

</details>

### 战术14K · SGT00017:350

**教师动作**　`D` take card reward Storm +1

````text
Situation: 33/66 HP and 81 gold. Visible deck sources: 5 direct damage, 5 direct block, 2 draw, 1 energy.
Compare: take card reward Storm +1 versus take card reward Sweeping Beam.
Payoff: take card reward Storm +1: Whenever you play a Power, Channel 2 Lightning. This can support offense alongside 5 direct damage sources. take card reward Sweeping Beam: Deal 6 damage to ALL enemies. Draw 1 card. Extra draws can reach other cards; the deck lists 1 energy sources to support follow-ups.
Action: D
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
card reward
Defect act 2, floor 24, HP 33/66, gold 81.
Deck: Ascender's Bane x1, Capacitor x1, Cold Snap x1, Coolheaded x1, Coolheaded +1 x1, Defend +1 x4, Dualcast +1 x1, Fight Through +1 x1, Flak Cannon x1, Go for the Eyes +1 x1, Hailstorm +1 x1, Lightning Rod +1 x1, Storm +1 x1, Strike x1, Strike +1 x1, Supercritical +1 x1, Zap +1 x1. Relics: Cracked Core, Neow's Talisman, Bronze Scales, Power Cell, Lantern, Pen Nib, Sand Castle, Kifuda, Mr. Struggles, War Paint. Potions: Attack Potion, Radiant Tincture.
Visible deck role counts (cards may serve several roles): direct damage 5, direct block 5, draw 2, energy 1, Frost 3, Lightning 2, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Storm +1: Whenever you play a Power, Channel 2 Lightning.
Sweeping Beam: Deal 6 damage to ALL enemies. Draw 1 card.
Strike: Deal 6 damage.
Strike +1: Deal 9 damage.
Defend +1: Gain 8 Block.
Zap +1: Channel 1 Lightning.
Dualcast +1: Evoke your rightmost Orb twice.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
Lightning Rod +1: Gain 7 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Hailstorm +1: At the end of your turn, if you have Frost, deal 8 damage to ALL enemies.
Coolheaded: Channel 1 Frost. Draw 1 card.
Coolheaded +1: Channel 1 Frost. Draw 2 cards.
Supercritical +1 [Exhaust]: Gain 6 energy.
Flak Cannon: Exhaust ALL your Status cards. Deal 8 damage to a random enemy for each card Exhausted.<InCombat>
Fight Through +1: Gain 17 Block. Add 2 Wounds into your Discard Pile.
Cold Snap: Deal 6 damage. Channel 1 Frost.
Capacitor: Gain 2 Orb Slots.

Legal moves:
A: take card reward Sweeping Beam
B: take card reward Lightning Rod
C: card reward alternative Skip
D: take card reward Storm +1
````

</details>

## 07 · 商店 · SGT00028:655

### 规则2K · SGT00028:655

**教师动作**　`B` buy Skim price 38

````text
Reason: The 38-gold price for Skim fits the available 83 gold, a difference of 45.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
shop
Defect act 3, floor 42, HP 83/83, gold 83.
Deck: Ascender's Bane x1, Barrage x1, Boost Away x1, Boot Sequence x2, Bulk Up +1 x1, Charge Battery x2, Clumsy x1, Cold Snap x1, Coolheaded x3, Defend x3, Dualcast x1, Echo Form x2, Flak Cannon x1, Go for the Eyes x1, Go for the Eyes +1 x2, Leap x2, Leap +1 x1, Lightning Rod x2, Loop x1, Master of Strategy x1, Null +1 x1, Shatter x1, White Noise x1, Zap x1. Relics: Cracked Core, Small Capsule, Old Coin, Potion Belt, Red Mask, Anchor, Intimidating Helmet, Pendulum, Venerable Tea Set, Toasty Mittens, Pollinous Core, Meal Ticket, Membership Card, Pear, Mercury Hourglass, Jeweled Mask, Parrying Shield, Gambling Chip. Potions: Skill Potion, Weak Potion, Power Potion, Potion of Binding.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Hyperbeam: Deal 24 damage to ALL enemies. Lose 3 Focus this turn.
Skim: Draw 3 cards.
Hotfix [Exhaust]: Gain 2 Focus this turn.
Hailstorm: At the end of your turn, if you have Frost, deal 6 damage to ALL enemies.
Stratagem: Whenever you shuffle your Draw Pile, choose a card from it to put into your Hand.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Leap: Gain 9 Block.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Charge Battery: Gain 7 Block. Next turn, gain 1 energy.
Boot Sequence [Exhaust, Innate]: Gain 10 Block.
Boost Away: Gain 6 Block. Add a Dazed into your Discard Pile.
Loop: At the start of your turn, trigger the passive ability of your rightmost Orb<IfUpgraded>.
Shatter [Exhaust]: Deal 7 damage to ALL enemies. Evoke all of your Orbs twice.
White Noise [Exhaust]: Add a random Power into your Hand. It's free to play this turn.
Leap +1: Gain 12 Block.
Flak Cannon: Exhaust ALL your Status cards. Deal 8 damage to a random enemy for each card Exhausted.<InCombat>

Legal moves:
A: buy Hailstorm price 37
B: buy Skim price 38
C: discard potion Power Potion
D: buy Hyperbeam price 75
E: leave or skip
F: buy Stratagem price 44
G: discard potion Skill Potion
H: buy Hotfix price 25
I: discard potion Potion of Binding
J: discard potion Weak Potion
````

</details>

### 构筑20K · SGT00028:655

**教师动作**　`D` buy Skim price 38

````text
Reason: Buy Skim for 38 gold because its extra draw can use the deck's existing energy support, leaving 45 gold for later. Hotfix instead offers Focus.
Action: D
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
shop
Defect act 3, floor 42, HP 83/83, gold 83.
Deck: Ascender's Bane x1, Barrage x1, Boost Away x1, Boot Sequence x2, Bulk Up +1 x1, Charge Battery x2, Clumsy x1, Cold Snap x1, Coolheaded x3, Defend x3, Dualcast x1, Echo Form x2, Flak Cannon x1, Go for the Eyes x1, Go for the Eyes +1 x2, Leap x2, Leap +1 x1, Lightning Rod x2, Loop x1, Master of Strategy x1, Null +1 x1, Shatter x1, White Noise x1, Zap x1. Relics: Cracked Core, Small Capsule, Old Coin, Potion Belt, Red Mask, Anchor, Intimidating Helmet, Pendulum, Venerable Tea Set, Toasty Mittens, Pollinous Core, Meal Ticket, Membership Card, Pear, Mercury Hourglass, Jeweled Mask, Parrying Shield, Gambling Chip. Potions: Skill Potion, Weak Potion, Power Potion, Potion of Binding.
Visible deck role counts (cards may serve several roles): direct damage 6, direct block 11, draw 4, energy 2, Frost 4, Lightning 1, Dark 1, Plasma 0, Focus 0, evoke 2, zero-cost recursion 0, Strength or Dexterity 1, hand retention 0, opening hand access 2.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Hyperbeam: Deal 24 damage to ALL enemies. Lose 3 Focus this turn.
Skim: Draw 3 cards.
Hotfix [Exhaust]: Gain 2 Focus this turn.
Hailstorm: At the end of your turn, if you have Frost, deal 6 damage to ALL enemies.
Stratagem: Whenever you shuffle your Draw Pile, choose a card from it to put into your Hand.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Leap: Gain 9 Block.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Charge Battery: Gain 7 Block. Next turn, gain 1 energy.
Boot Sequence [Exhaust, Innate]: Gain 10 Block.
Boost Away: Gain 6 Block. Add a Dazed into your Discard Pile.
Loop: At the start of your turn, trigger the passive ability of your rightmost Orb<IfUpgraded>.
Shatter [Exhaust]: Deal 7 damage to ALL enemies. Evoke all of your Orbs twice.
White Noise [Exhaust]: Add a random Power into your Hand. It's free to play this turn.
Leap +1: Gain 12 Block.
Flak Cannon: Exhaust ALL your Status cards. Deal 8 damage to a random enemy for each card Exhausted.<InCombat>

Legal moves:
A: discard potion Potion of Binding
B: buy Hotfix price 25
C: buy Stratagem price 44
D: buy Skim price 38
E: buy Hailstorm price 37
F: buy Hyperbeam price 75
G: discard potion Power Potion
H: leave or skip
I: discard potion Skill Potion
J: discard potion Weak Potion
````

</details>

### 效果49K · SGT00028:655

**教师动作**　`J` buy Skim price 38

````text
Action: J
Reason: buy Skim price 38 provides Draw 3 cards. The deck has 4 listed draw sources. Cost 38 gold, leaving 45. The alternative is leave or skip.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
shop
Defect act 3, floor 42, HP 83/83, gold 83.
Deck: Ascender's Bane x1, Barrage x1, Boost Away x1, Boot Sequence x2, Bulk Up +1 x1, Charge Battery x2, Clumsy x1, Cold Snap x1, Coolheaded x3, Defend x3, Dualcast x1, Echo Form x2, Flak Cannon x1, Go for the Eyes x1, Go for the Eyes +1 x2, Leap x2, Leap +1 x1, Lightning Rod x2, Loop x1, Master of Strategy x1, Null +1 x1, Shatter x1, White Noise x1, Zap x1. Relics: Cracked Core, Small Capsule, Old Coin, Potion Belt, Red Mask, Anchor, Intimidating Helmet, Pendulum, Venerable Tea Set, Toasty Mittens, Pollinous Core, Meal Ticket, Membership Card, Pear, Mercury Hourglass, Jeweled Mask, Parrying Shield, Gambling Chip. Potions: Skill Potion, Weak Potion, Power Potion, Potion of Binding.
Visible deck role counts (cards may serve several roles): direct damage 6, direct block 11, draw 4, energy 2, Frost 4, Lightning 1, Dark 1, Plasma 0, Focus 0, evoke 2, zero-cost recursion 0, Strength or Dexterity 1, hand retention 0, opening hand access 2.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Hyperbeam: Deal 24 damage to ALL enemies. Lose 3 Focus this turn.
Skim: Draw 3 cards.
Hotfix [Exhaust]: Gain 2 Focus this turn.
Hailstorm: At the end of your turn, if you have Frost, deal 6 damage to ALL enemies.
Stratagem: Whenever you shuffle your Draw Pile, choose a card from it to put into your Hand.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Leap: Gain 9 Block.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Charge Battery: Gain 7 Block. Next turn, gain 1 energy.
Boot Sequence [Exhaust, Innate]: Gain 10 Block.
Boost Away: Gain 6 Block. Add a Dazed into your Discard Pile.
Loop: At the start of your turn, trigger the passive ability of your rightmost Orb<IfUpgraded>.
Shatter [Exhaust]: Deal 7 damage to ALL enemies. Evoke all of your Orbs twice.
White Noise [Exhaust]: Add a random Power into your Hand. It's free to play this turn.
Leap +1: Gain 12 Block.
Flak Cannon: Exhaust ALL your Status cards. Deal 8 damage to a random enemy for each card Exhausted.<InCombat>

Legal moves:
A: buy Hailstorm price 37
B: buy Hyperbeam price 75
C: discard potion Skill Potion
D: buy Hotfix price 25
E: buy Stratagem price 44
F: discard potion Potion of Binding
G: discard potion Weak Potion
H: leave or skip
I: discard potion Power Potion
J: buy Skim price 38
````

</details>

### 战术14K · SGT00028:655

**教师动作**　`J` buy Skim price 38

````text
Situation: 83/83 HP and 83 gold. Visible deck sources: 6 direct damage, 11 direct block, 4 draw, 2 energy.
Compare: buy Hyperbeam price 75 versus buy Skim price 38.
Payoff: buy Hyperbeam price 75: Deal 24 damage to ALL enemies. Lose 3 Focus this turn. This can support offense alongside 6 direct damage sources; spending 75 leaves 8 gold. buy Skim price 38: Draw 3 cards. Extra draws can reach other cards; the deck lists 2 energy sources to support follow-ups; spending 38 leaves 45 gold.
Action: J
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
shop
Defect act 3, floor 42, HP 83/83, gold 83.
Deck: Ascender's Bane x1, Barrage x1, Boost Away x1, Boot Sequence x2, Bulk Up +1 x1, Charge Battery x2, Clumsy x1, Cold Snap x1, Coolheaded x3, Defend x3, Dualcast x1, Echo Form x2, Flak Cannon x1, Go for the Eyes x1, Go for the Eyes +1 x2, Leap x2, Leap +1 x1, Lightning Rod x2, Loop x1, Master of Strategy x1, Null +1 x1, Shatter x1, White Noise x1, Zap x1. Relics: Cracked Core, Small Capsule, Old Coin, Potion Belt, Red Mask, Anchor, Intimidating Helmet, Pendulum, Venerable Tea Set, Toasty Mittens, Pollinous Core, Meal Ticket, Membership Card, Pear, Mercury Hourglass, Jeweled Mask, Parrying Shield, Gambling Chip. Potions: Skill Potion, Weak Potion, Power Potion, Potion of Binding.
Visible deck role counts (cards may serve several roles): direct damage 6, direct block 11, draw 4, energy 2, Frost 4, Lightning 1, Dark 1, Plasma 0, Focus 0, evoke 2, zero-cost recursion 0, Strength or Dexterity 1, hand retention 0, opening hand access 2.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Hyperbeam: Deal 24 damage to ALL enemies. Lose 3 Focus this turn.
Skim: Draw 3 cards.
Hotfix [Exhaust]: Gain 2 Focus this turn.
Hailstorm: At the end of your turn, if you have Frost, deal 6 damage to ALL enemies.
Stratagem: Whenever you shuffle your Draw Pile, choose a card from it to put into your Hand.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Leap: Gain 9 Block.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Charge Battery: Gain 7 Block. Next turn, gain 1 energy.
Boot Sequence [Exhaust, Innate]: Gain 10 Block.
Boost Away: Gain 6 Block. Add a Dazed into your Discard Pile.
Loop: At the start of your turn, trigger the passive ability of your rightmost Orb<IfUpgraded>.
Shatter [Exhaust]: Deal 7 damage to ALL enemies. Evoke all of your Orbs twice.
White Noise [Exhaust]: Add a random Power into your Hand. It's free to play this turn.
Leap +1: Gain 12 Block.
Flak Cannon: Exhaust ALL your Status cards. Deal 8 damage to a random enemy for each card Exhausted.<InCombat>

Legal moves:
A: buy Hailstorm price 37
B: buy Hyperbeam price 75
C: discard potion Skill Potion
D: buy Hotfix price 25
E: buy Stratagem price 44
F: discard potion Potion of Binding
G: discard potion Weak Potion
H: leave or skip
I: discard potion Power Potion
J: buy Skim price 38
````

</details>

## 08 · 路线 · SGT00030:1

### 规则2K · SGT00030:1

**教师动作**　`B` move on map Monster row 1 column 5 boss in 15, rest in 6, shop in 3, minimum elites 0, minimum fights 2

````text
Reason: This route shows rest in 6 floors, shop in 3 floors, and at least 0 elites before the next rest.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
map
Defect act 1, floor 1, HP 60/75, gold 99.
Deck: Ascender's Bane x1, Defend x4, Dualcast x1, Strike x4, Zap x1. Relics: Cracked Core, Stone Humidifier. Potions: none.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.

Legal moves:
A: move on map Monster row 1 column 1 boss in 15, rest in 7, shop in 11, minimum elites 1, minimum fights 4
B: move on map Monster row 1 column 5 boss in 15, rest in 6, shop in 3, minimum elites 0, minimum fights 2
````

</details>

### 构筑20K · SGT00030:1

**教师动作**　`A` move on map Monster row 1 column 5 boss in 15, rest in 6, shop in 3, minimum elites 0, minimum fights 2

````text
Reason: At 60/75 HP, an earlier rest site in 6 floors offers a sooner heal or upgrade while the 11-card deck prepares for later fights.
Action: A
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
map
Defect act 1, floor 1, HP 60/75, gold 99.
Deck: Ascender's Bane x1, Defend x4, Dualcast x1, Strike x4, Zap x1. Relics: Cracked Core, Stone Humidifier. Potions: none.
Visible deck role counts (cards may serve several roles): direct damage 4, direct block 4, draw 0, energy 0, Frost 0, Lightning 1, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.

Legal moves:
A: move on map Monster row 1 column 5 boss in 15, rest in 6, shop in 3, minimum elites 0, minimum fights 2
B: move on map Monster row 1 column 1 boss in 15, rest in 7, shop in 11, minimum elites 1, minimum fights 4
````

</details>

### 效果49K · SGT00030:1

**教师动作**　`A` move on map Monster row 1 column 5 boss in 15, rest in 6, shop in 3, minimum elites 0, minimum fights 2

````text
Action: A
Reason: At 60/75 HP and 99 gold, compare this route's rest and shop distances (6, 3) with (7, 11) on the other route, where -1 means unavailable. It shows at least 0 elite and 2 fights versus 1 and 4. Rest sites preserve HP or upgrade the deck. Shops can buy attack, block, energy, or draw support.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
map
Defect act 1, floor 1, HP 60/75, gold 99.
Deck: Ascender's Bane x1, Defend x4, Dualcast x1, Strike x4, Zap x1. Relics: Cracked Core, Stone Humidifier. Potions: none.
Visible deck role counts (cards may serve several roles): direct damage 4, direct block 4, draw 0, energy 0, Frost 0, Lightning 1, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.

Legal moves:
A: move on map Monster row 1 column 5 boss in 15, rest in 6, shop in 3, minimum elites 0, minimum fights 2
B: move on map Monster row 1 column 1 boss in 15, rest in 7, shop in 11, minimum elites 1, minimum fights 4
````

</details>

### 战术14K · SGT00030:1

**教师动作**　`A` move on map Monster row 1 column 5 boss in 15, rest in 6, shop in 3, minimum elites 0, minimum fights 2

````text
Situation: 60/75 HP and 99 gold. Visible deck sources: 4 direct damage, 4 direct block, 0 draw, 0 energy.
Compare: move on map Monster row 1 column 1 versus move on map Monster row 1 column 5.
Payoff: move on map Monster row 1 column 1: rest distance 7, shop distance 11, at least 1 elites and 4 fights; healing or shopping depends on the chosen route. move on map Monster row 1 column 5: rest distance 6, shop distance 3, at least 0 elites and 2 fights; healing or shopping depends on the chosen route.
Action: A
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
map
Defect act 1, floor 1, HP 60/75, gold 99.
Deck: Ascender's Bane x1, Defend x4, Dualcast x1, Strike x4, Zap x1. Relics: Cracked Core, Stone Humidifier. Potions: none.
Visible deck role counts (cards may serve several roles): direct damage 4, direct block 4, draw 0, energy 0, Frost 0, Lightning 1, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.

Legal moves:
A: move on map Monster row 1 column 5 boss in 15, rest in 6, shop in 3, minimum elites 0, minimum fights 2
B: move on map Monster row 1 column 1 boss in 15, rest in 7, shop in 11, minimum elites 1, minimum fights 4
````

</details>

## 09 · 休息与升级 · SGT00034:226

### 规则2K · SGT00034:226

**教师动作**　`B` rest site choice Rest

````text
Reason: Use this rest site to recover from 28/75 HP.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
rest site
Defect act 1, floor 16, HP 28/75, gold 266.
Deck: Ascender's Bane x1, Ball Lightning x1, Barrage x1, Boost Away x1, Capacitor x1, Chill x1, Cold Snap x2, Compile Driver x1, Defend x4, Dualcast x1, Glacier x1, Lightning Rod x1, Skim x1, Strike x4, Zap x1. Relics: Cracked Core, Lava Rock, Gremlin Horn, Book of Five Rings, Lantern, Happy Flower, Bowler Hat. Potions: Attack Potion, Attack Potion.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Ball Lightning: Deal 7 damage. Channel 1 Lightning.
Cold Snap: Deal 6 damage. Channel 1 Frost.
Chill [Exhaust]: Channel 1 Frost for each enemy.
Boost Away: Gain 6 Block. Add a Dazed into your Discard Pile.
Compile Driver: Deal 7 damage. Draw 1 card for each unique Orb you have.<InCombat>
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Barrage: Deal 5 damage for each Channeled Orb.<InCombat>
Glacier: Gain 6 Block. Channel 2 Frost.
Skim: Draw 3 cards.
Capacitor: Gain 2 Orb Slots.

Legal moves:
A: rest site choice Smith
B: rest site choice Rest
````

</details>

### 构筑20K · SGT00034:226

**教师动作**　`B` rest site choice Rest

````text
Reason: Heal from 28/75 HP for the upcoming fights, deferring a permanent upgrade to the 22-card deck.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
rest site
Defect act 1, floor 16, HP 28/75, gold 266.
Deck: Ascender's Bane x1, Ball Lightning x1, Barrage x1, Boost Away x1, Capacitor x1, Chill x1, Cold Snap x2, Compile Driver x1, Defend x4, Dualcast x1, Glacier x1, Lightning Rod x1, Skim x1, Strike x4, Zap x1. Relics: Cracked Core, Lava Rock, Gremlin Horn, Book of Five Rings, Lantern, Happy Flower, Bowler Hat. Potions: Attack Potion, Attack Potion.
Visible deck role counts (cards may serve several roles): direct damage 7, direct block 6, draw 1, energy 0, Frost 4, Lightning 2, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Ball Lightning: Deal 7 damage. Channel 1 Lightning.
Cold Snap: Deal 6 damage. Channel 1 Frost.
Chill [Exhaust]: Channel 1 Frost for each enemy.
Boost Away: Gain 6 Block. Add a Dazed into your Discard Pile.
Compile Driver: Deal 7 damage. Draw 1 card for each unique Orb you have.<InCombat>
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Barrage: Deal 5 damage for each Channeled Orb.<InCombat>
Glacier: Gain 6 Block. Channel 2 Frost.
Skim: Draw 3 cards.
Capacitor: Gain 2 Orb Slots.

Legal moves:
A: rest site choice Smith
B: rest site choice Rest
````

</details>

### 效果49K · SGT00034:226

**教师动作**　`A` rest site choice Rest

````text
Action: A
Reason: At 28/75 HP, rest improves survival in the next fight. Compared with rest site choice Smith, the deck gives up an opportunity to improve attack, block, energy, or draw through an upgrade.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
rest site
Defect act 1, floor 16, HP 28/75, gold 266.
Deck: Ascender's Bane x1, Ball Lightning x1, Barrage x1, Boost Away x1, Capacitor x1, Chill x1, Cold Snap x2, Compile Driver x1, Defend x4, Dualcast x1, Glacier x1, Lightning Rod x1, Skim x1, Strike x4, Zap x1. Relics: Cracked Core, Lava Rock, Gremlin Horn, Book of Five Rings, Lantern, Happy Flower, Bowler Hat. Potions: Attack Potion, Attack Potion.
Visible deck role counts (cards may serve several roles): direct damage 7, direct block 6, draw 1, energy 0, Frost 4, Lightning 2, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Ball Lightning: Deal 7 damage. Channel 1 Lightning.
Cold Snap: Deal 6 damage. Channel 1 Frost.
Chill [Exhaust]: Channel 1 Frost for each enemy.
Boost Away: Gain 6 Block. Add a Dazed into your Discard Pile.
Compile Driver: Deal 7 damage. Draw 1 card for each unique Orb you have.<InCombat>
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Barrage: Deal 5 damage for each Channeled Orb.<InCombat>
Glacier: Gain 6 Block. Channel 2 Frost.
Skim: Draw 3 cards.
Capacitor: Gain 2 Orb Slots.

Legal moves:
A: rest site choice Rest
B: rest site choice Smith
````

</details>

### 战术14K · SGT00034:226

**教师动作**　`A` rest site choice Rest

````text
Situation: 28/75 HP and 266 gold. Visible deck sources: 7 direct damage, 6 direct block, 1 draw, 0 energy.
Compare: rest site choice Rest versus rest site choice Smith.
Payoff: rest site choice Rest: recover HP before future fights, with 47 HP currently missing. rest site choice Smith: upgrade an existing card without adding another draw.
Action: A
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
rest site
Defect act 1, floor 16, HP 28/75, gold 266.
Deck: Ascender's Bane x1, Ball Lightning x1, Barrage x1, Boost Away x1, Capacitor x1, Chill x1, Cold Snap x2, Compile Driver x1, Defend x4, Dualcast x1, Glacier x1, Lightning Rod x1, Skim x1, Strike x4, Zap x1. Relics: Cracked Core, Lava Rock, Gremlin Horn, Book of Five Rings, Lantern, Happy Flower, Bowler Hat. Potions: Attack Potion, Attack Potion.
Visible deck role counts (cards may serve several roles): direct damage 7, direct block 6, draw 1, energy 0, Frost 4, Lightning 2, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 0.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Ball Lightning: Deal 7 damage. Channel 1 Lightning.
Cold Snap: Deal 6 damage. Channel 1 Frost.
Chill [Exhaust]: Channel 1 Frost for each enemy.
Boost Away: Gain 6 Block. Add a Dazed into your Discard Pile.
Compile Driver: Deal 7 damage. Draw 1 card for each unique Orb you have.<InCombat>
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Barrage: Deal 5 damage for each Channeled Orb.<InCombat>
Glacier: Gain 6 Block. Channel 2 Frost.
Skim: Draw 3 cards.
Capacitor: Gain 2 Orb Slots.

Legal moves:
A: rest site choice Rest
B: rest site choice Smith
````

</details>

## 10 · 事件

### 规则2K · SGT00006:0

**教师动作**　`B` event choice Booming Conch

````text
Reason: Pick the event option listing the relic Booming Conch.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
event
Defect act 1, floor 1, HP 60/75, gold 99.
Deck: Ascender's Bane x1, Defend x4, Dualcast x1, Strike x4, Zap x1. Relics: Cracked Core. Potions: none.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Booming Conch: At the start of Elite combats, draw <Cards> additional <Cards> and gain <Energy>.
Precise Scissors: Upon pickup, remove <Cards> <Cards> from your Deck.
Silken Tress: Upon pickup, lose all Gold. Enchant all cards in your first card reward with Glam.

Legal moves:
A: event choice Silken Tress
B: event choice Booming Conch
C: event choice Precise Scissors
````

</details>

### 构筑20K · SGT00068:197

**教师动作**　`B` event choice Runic Pyramid

````text
Reason: Take Runic Pyramid to gain access to hand retention, alongside the 0 cards with that role in the current deck.
Action: B
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
event
Defect act 2, floor 18, HP 68/75, gold 249.
Deck: Ascender's Bane x1, Barrage x1, Boot Sequence x1, Coolheaded x1, Defend x2, Defend +1 x2, Dualcast x1, Go for the Eyes x1, Ice Lance x1, Shockwave +1 x1, Strike x3, Strike +1 x1, White Noise x1, Zap +1 x1. Relics: Cracked Core, Neow's Talisman, Lantern, Pen Nib, Planisphere, The Courier. Potions: Orobic Acid, Strength Potion.
Visible deck role counts (cards may serve several roles): direct damage 6, direct block 5, draw 1, energy 0, Frost 2, Lightning 1, Dark 0, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 0, hand retention 0, opening hand access 1.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Strike: Deal 6 damage.
Strike +1: Deal 9 damage.
Defend: Gain 5 Block.
Defend +1: Gain 8 Block.
Zap +1: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
White Noise [Exhaust]: Add a random Power into your Hand. It's free to play this turn.
Barrage: Deal 5 damage for each Channeled Orb.<InCombat>
Shockwave +1 [Exhaust]: Apply 5 Weak and Vulnerable to ALL enemies.
Go for the Eyes: Deal 3 damage. If the enemy intends to attack, apply 1 Weak.
Coolheaded: Channel 1 Frost. Draw 1 card.
Boot Sequence [Exhaust, Innate]: Gain 10 Block.
Ice Lance: Deal 19 damage. Channel 3 Frost.
Astrolabe: Upon pickup, Transform <Cards> <Cards>, then Upgrade them.
Empty Cage: Upon pickup, remove <Cards> <Cards> from your Deck.
Runic Pyramid: At the end of your turn, you no longer discard your Hand.

Legal moves:
A: event choice Astrolabe
B: event choice Runic Pyramid
C: event choice Empty Cage
````

</details>

### 效果49K · SGT00244:524

**教师动作**　`A` event choice Reflections snoitcelfeR · Touch a Mirror | Outcome: Downgrade 2 random cards. Upgrade 4 random cards.

````text
Action: A
Reason: event choice Reflections snoitcelfeR · Touch a Mirror: Downgrade 2 random cards. Upgrade 4 random cards. Compared with event choice Reflections snoitcelfeR · Shatter target: Bad Luck: Duplicate your Deck. Receive Bad Luck.
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
event
Defect act 3, floor 38, HP 88/92, gold 1176.
Deck: All for One x1, Ascender's Bane x1, Buffer x1, Bulk Up +1 x1, Charge Battery x1, Chill x2, Compile Driver x1, Defend x4, Dualcast x1, Exterminate x1, Fight Through x1, FTL x1, Glasswork x1, Go for the Eyes +1 x2, Greed x1, Lightning Rod x1, Null +1 x1, Overclock x1, Skim x1, Strike x3, White Noise +1 x2, Zap +1 x1. Relics: Cracked Core, Small Capsule, Book of Five Rings, Intimidating Helmet, Permafrost, Meal Ticket, Gorget, Eternal Feather, Mango, Stone Calendar, Toy Box, Pendulum, Strike Dummy, Orichalcum, Nunchaku, Bowler Hat, Regal Pillow, Juzu Bracelet, Akabeko, Letter Opener, Signet Ring, Happy Flower???, Anchor???, Venerable Tea Set???, Mango???, Blood Vial???. Potions: Liquid Memories, Block Potion.
Visible deck role counts (cards may serve several roles): direct damage 9, direct block 7, draw 3, energy 1, Frost 2, Lightning 1, Dark 1, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 1, hand retention 0, opening hand access 0.
Value resources by how they support future attack, block, energy, and draw.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Bad Luck [Eternal, Unplayable]: At the end of your turn, if this is in your Hand, lose 13 HP.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap +1: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Glasswork: Gain 5 Block. Channel 1 Glass.
Overclock: Draw 2 cards. Add a Burn into your Discard Pile.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Null +1: Deal 13 damage. Apply 2 Weak. Channel 1 Dark.
Bulk Up +1: Lose 1 Orb Slot. Gain 3 Strength. Gain 3 Dexterity.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
White Noise +1 [Exhaust]: Add a random Power into your Hand. It's free to play this turn.
All for One: Deal 10 damage. Put ALL 01 energy cards from your Discard Pile into your Hand.
Chill [Exhaust]: Channel 1 Frost for each enemy.
FTL: Deal 5 damage. If you have played fewer than 3 cards this turn, draw 1 card.
Exterminate: Deal 3 damage to ALL enemies 4 times.
Fight Through: Gain 13 Block. Add 2 Wounds into your Discard Pile.
Charge Battery: Gain 7 Block. Next turn, gain 1 energy.

Legal moves:
A: event choice Reflections snoitcelfeR · Touch a Mirror | Outcome: Downgrade 2 random cards. Upgrade 4 random cards.
B: event choice Reflections snoitcelfeR · Shatter target: Bad Luck | Outcome: Duplicate your Deck. Receive Bad Luck.
````

</details>

### 战术14K · SGT00244:524

**教师动作**　`A` event choice Reflections snoitcelfeR · Touch a Mirror | Outcome: Downgrade 2 random cards. Upgrade 4 random cards.

````text
Situation: 88/92 HP and 1176 gold. Visible deck sources: 9 direct damage, 7 direct block, 3 draw, 1 energy.
Compare: event choice Reflections snoitcelfeR · Touch a Mirror versus event choice Reflections snoitcelfeR · Shatter target: Bad Luck.
Payoff: event choice Reflections snoitcelfeR · Touch a Mirror: Downgrade 2 random cards. Upgrade 4 random cards.. event choice Reflections snoitcelfeR · Shatter target: Bad Luck: Duplicate your Deck. Receive Bad Luck..
Action: A
````

<details>
<summary>完整训练 Prompt 与合法动作</summary>

````text
event
Defect act 3, floor 38, HP 88/92, gold 1176.
Deck: All for One x1, Ascender's Bane x1, Buffer x1, Bulk Up +1 x1, Charge Battery x1, Chill x2, Compile Driver x1, Defend x4, Dualcast x1, Exterminate x1, Fight Through x1, FTL x1, Glasswork x1, Go for the Eyes +1 x2, Greed x1, Lightning Rod x1, Null +1 x1, Overclock x1, Skim x1, Strike x3, White Noise +1 x2, Zap +1 x1. Relics: Cracked Core, Small Capsule, Book of Five Rings, Intimidating Helmet, Permafrost, Meal Ticket, Gorget, Eternal Feather, Mango, Stone Calendar, Toy Box, Pendulum, Strike Dummy, Orichalcum, Nunchaku, Bowler Hat, Regal Pillow, Juzu Bracelet, Akabeko, Letter Opener, Signet Ring, Happy Flower???, Anchor???, Venerable Tea Set???, Mango???, Blood Vial???. Potions: Liquid Memories, Block Potion.
Visible deck role counts (cards may serve several roles): direct damage 9, direct block 7, draw 3, energy 1, Frost 2, Lightning 1, Dark 1, Plasma 0, Focus 0, evoke 1, zero-cost recursion 0, Strength or Dexterity 1, hand retention 0, opening hand access 0.
Value resources by how they support future attack, block, energy, and draw.

Relevant rules and card effects:
Channel creates an orb. With all slots occupied, it evokes the oldest orb. Evoke triggers an orb's active effect. Focus increases orb effectiveness, except Plasma. Frost gains Block; Lightning damages a random enemy. Card effects use the displayed in-fight numbers when available.
Bad Luck [Eternal, Unplayable]: At the end of your turn, if this is in your Hand, lose 13 HP.
Strike: Deal 6 damage.
Defend: Gain 5 Block.
Zap +1: Channel 1 Lightning.
Dualcast: Evoke your rightmost Orb twice.
Glasswork: Gain 5 Block. Channel 1 Glass.
Overclock: Draw 2 cards. Add a Burn into your Discard Pile.
Lightning Rod: Gain 4 Block. At the start of the next {LightningRodPower:plural:turn|{:diff()} turns}, Channel 1 Lightning.
Null +1: Deal 13 damage. Apply 2 Weak. Channel 1 Dark.
Bulk Up +1: Lose 1 Orb Slot. Gain 3 Strength. Gain 3 Dexterity.
Go for the Eyes +1: Deal 4 damage. If the enemy intends to attack, apply 2 Weak.
White Noise +1 [Exhaust]: Add a random Power into your Hand. It's free to play this turn.
All for One: Deal 10 damage. Put ALL 01 energy cards from your Discard Pile into your Hand.
Chill [Exhaust]: Channel 1 Frost for each enemy.
FTL: Deal 5 damage. If you have played fewer than 3 cards this turn, draw 1 card.
Exterminate: Deal 3 damage to ALL enemies 4 times.
Fight Through: Gain 13 Block. Add 2 Wounds into your Discard Pile.
Charge Battery: Gain 7 Block. Next turn, gain 1 energy.

Legal moves:
A: event choice Reflections snoitcelfeR · Touch a Mirror | Outcome: Downgrade 2 random cards. Upgrade 4 random cards.
B: event choice Reflections snoitcelfeR · Shatter target: Bad Luck | Outcome: Duplicate your Deck. Receive Bad Luck.
````

</details>
