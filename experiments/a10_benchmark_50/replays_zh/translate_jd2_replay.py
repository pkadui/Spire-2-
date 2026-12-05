"""Chinese rendering of the recorded reasons and actions for JD2GLWKC."""
import gzip
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"defect_qwen4b_a10_retry_20261201"))
from render_replay_zh import Chinese, render

REWRITES = [
    (r"Focus Potion", "集中药水"),
    (r"active enemies' total HP (-?\d+) to (-?\d+)", r"存活敌人总生命 \1 → \2"),
    (r"active enemies' total HP to ", "存活敌人总生命变为 "),
    (r"active enemies'$", "存活敌人的"),
    (r"(?<![A-Za-z])active$", "存活的"),
    (r"player block ([+-]?\d+)", r"玩家格挡 \1"),
    (r"energy ([+-]\d+)", r"能量 \1"),
    (r"hand size ([+-]?\d+)", r"手牌数 \1"),
    (r"hand size( \+)?$", lambda m:"手牌数" + (m[1] or "")),
    (r"draw pile (\d+) to (\d+)", r"抽牌堆 \1 → \2"),
    (r"draw ([+-]\d+)", r"抽牌 \1"),
    (r"estimated HP loss if ending now:\s*", "现在结束回合，预计损失生命 "),
    (r"(\d+(?:\.\d+)?) versus (\d+(?:\.\d+)?) before the action", r"\1，出手前为 \2"),
    (r"(\d+(?:\.\d+)?) versus (\d+(?:\.\d+)?) before(?: the)?(?=$|[. ,])",r"\1，此前为 \2"),
    (r"(\d+(?:\.\d+)?) versus (\d+(?:\.\d+)?)",r"\1 对比 \2"),
    (r"ending immediately spends no further energy and projects (\d+(?:\.\d+)?) HP loss",r"立即结束回合无需再花能量，预计损失 \1 生命"),
    (r"ending immediately spends no further energy and projects", "立即结束回合无需再花能量，预计"),
    (r"ending immediately spends no further energy","立即结束回合无需再花能量"),
    (r"ending(?: the)? turn immediately spends no further|ending immediately spends no further","立即结束回合不再花费额外的"),
    (r"ending immediately spends no","立即结束回合无需花费"),
    (r"ending immediately spends","立即结束回合花费"),
    (r"ending immediately","立即结束回合"),
    (r"advances past this turn or battle, with ([+-]\d+) HP lost on this observed branch",r"推进到下一回合或战斗之后，此条观测分支的生命损失为 \1"),
    (r"advances past this round(?: or battle|'s attack selection), with ([+-]\d+) HP lost on this observed branch",r"推进过本回合，此条观测分支的生命损失为 \1"),
    (r"advances past this turn or battle, with ([+-]\d+) HP lost",r"推进到下一回合或战斗之后，生命损失为 \1"),
    (r"on this observed branch","在此条观测分支中"),
    (r"advances past this turn or battle","推进到下一回合或战斗之后"),
    (r"At (\d+/\d+) HP and (-?\d+) gold",r"在 \1 生命、\2 金币时"),
    (r"At (\d+/\d+) HP",r"在 \1 生命时"),
    (r"at the current (map|event) screen",
     lambda m:"，当前位于" + ("地图" if m[1].lower() == "map" else "事件") + "界面"),
    (r",? compare this route's rest and shop distances \((-?\d+), (-?\d+)\) with \((-?\d+), (-?\d+)\) on the other route",
     r"，这条路线距休息处和商店分别为 \1、\2，另一条为 \3、\4"),
    (r", where -1 means unavailable", "，-1 表示不可达"),
    (r"It shows at least (\d+) elite and (\d+) fights versus (\d+) and (\d+)",r"这条路显示至少 \1 场精英、\2 场战斗，另一条为 \3 场、\4 场"),
    (r"It shows at least (\d+) elite and (\d+) fights",r"这条路显示至少 \1 场精英、\2 场战斗"),
    (r"Rest sites preserve HP or upgrade the deck","休息处可以恢复生命或升级牌组"),
    (r"Shops can buy ","商店可以购买支持以下方面的东西："),
    (r"rest improves survival in the next fight", "休息有助于下一战存活"),
    (r"the deck gives up an opportunity to improve attack, block, energy, or draw through an upgrade",
     "牌组放弃了通过升级改善攻击、格挡、能量或抽牌的机会"),
    (r"Open the card reward(?: selection)? to look for an? improvement to the (\d+)-card draw cycle",
     r"打开卡牌奖励，寻找能改善这套 \1 张牌循环的选项"),
    (r"The deck has (\d+) cards",r"牌组有 \1 张牌"),
    (r"The deck has (?:\d+ listed \w+ sources(?:, )?)+",
     lambda m:"牌组有"+re.sub(r"(\d+) listed (\w+) sources",r"\1 个可见的\2来源",m[0][len("The deck has"):])),
    (r"(\d+) listed (\w+) sources",r"\1 个可见的\2来源"),
    (r"Cost (\d+) gold, leaving (-?\d+)",r"花 \1 金币，剩 \2"),
    (r"price (\d+)",r"价格 \1 金币"),
    (r"Deal (\d+) damage",r"造成 \1 点伤害"),
    (r"Channel (\d+) (Frost|Lightning|Dark|Plasma|Glass)",r"生成 \1 个\2球"),
    (r"for each enemy","，每个敌人各一次"),
    (r"Draw (\d+) cards?",r"抽 \1 张牌"),
    (r"Apply (\d+) Weak",r"施加 \1 层虚弱"),
    (r"Gain (\d+) (Block|energy|Strength|Dexterity|Focus)",r"获得 \1 点\2"),
    (r"Whenever you play a Power,","每当打出一张能力牌，"),
    (r"For each unique Orb you have","，每种已有充能球各算一次"),
    (r"Next turn,", "下回合，"),
    (r"Add a random Power into your Hand","将一张随机能力牌加入手牌"),
    (r"It's free to play this turn","本回合可免费打出"),
    (r"Add a Void into your Discard Pile","将一张「虚空」加入弃牌堆"),
    (r"The first card you play each turn is played an extra time","每回合打出的第一张牌会额外打出一次"),
    (r"the alternative is","另一选择是"),
    (r"the other choice was","另一选择是"),
    (r"compared with existing deck","对照现有牌组"),
    (r"compared with","对照"),
    (r"target:\s*([^:;]*?) slot (\d+)",r"目标：\1（槽位 \2）"),
    (r"target:\s*", "目标："),
    (r"rest site choice Smith","休息处选择升级"),
    (r"rest site choice Rest","休息处选择休息"),
    (r"card reward alternative Skip","跳过卡牌奖励"),
    (r"take card reward", "领取卡牌奖励"),
    (r"take reward", "领取奖励"),
    (r"card reward", "卡牌奖励"),
    (r"event choice", "事件选项"),
    (r"leave or skip", "离开或跳过"),
    (r"confirm selection", "确认选择"),
    (r"discard potion", "丢弃药水"),
    (r"use use potion", "使用，使用药水"),
    (r"use potion", "使用药水"),
    (r"^use (?=[A-Z])", "使用 "),
    (r"\bplay (?=[A-Z])", "打出 "),
    (r"\bbuy (?=[A-Z])", "购买 "),
    (r"\bselect (?=[A-Z])", "选择 "),
    (r"\bend turn\b", "结束回合"),
    (r"\bprovides\b", "提供"),
    (r"\boffers\b","提供"),
    (r"(?<![A-Za-z])(?:frost|lightning|dark|plasma|glass)(?=球|来源)",lambda m:{"frost":"冰霜","lightning":"闪电",
         "dark":"黑暗","plasma":"等离子","glass":"玻璃"}[m[0].lower()]),
    (r"The Defect", "故障机器人"),
    (r"draw pile(?=\s|\Z|[.])", "抽牌堆"),
    (r"the state before the action", "动作之前的局面"),
    (r"one card named ", "一张名为 "),
    (r"player HP (\d+) to (\d+)",r"玩家生命 \1 → \2"),
    (r"gold (-?\d+) to (-?\d+)",r"金币 \1 → \2"),
    (r"End the turn with (\d+) energy remaining and (\d+) HP loss projected at the current board state, with no legal draw remaining",
     r"以 \1 点剩余能量结束回合。当前局面预计损失 \2 生命，且没有合法抽牌动作"),
    (r"End the turn with (\d+) energy remaining",r"以 \1 点剩余能量结束回合"),
    (r"(?<![A-Za-z])(?:Ending|versus|and|Rest(?: sites?)?|The alternative)(?=$|\.?$)",
     lambda m:{"ending":"结束…","versus":"对比…","and":"并且…",
               "rest":"休息…","rest site":"休息处…","rest sites":"休息处…",
               "the alternative":"另一个选项…"}[m[0].lower()]),
    (r"\battack, block, energy, or draw\b","攻击、格挡、能量或抽牌"),
    (r"(?<![A-Za-z])(?:attack|block|energy|draw|strength|dexterity|focus|HP|Action)(?![A-Za-z])",
     lambda m:{"attack":"攻击","block":"格挡","energy":"能量","draw":"抽牌","strength":"力量",
               "dexterity":"敏捷","focus":"集中","hp":"生命","action":"动作"}[m[0].lower()]),
]

# Render the most common training-style sentences literally. Other passages are
# reviewed against the archived text and translated by step number below.
OVERRIDES = {
    0: "拿取「沉重石板」，目标是「受伤」，因为它会向牌组加入 1 张「受伤」。对照事件选项「卷轴箱」，它能提供抽牌。",
    19: "打开卡牌奖励，去往黑暗高塔。玩家攻击造成 3 至 4 点直接伤害，玩家格挡 4 至 5 点。",
    25: "购买「能力药水」，价格 49 金币。从 3 张随机能力牌中选 1 张加入手牌，本回合可免费打出。牌组有 12 张牌。花 49 金币，剩 8 金币。",
    28: "升级牌组中的一张牌。该事件提供事件卡牌奖励，事件选项「混沌芳香 · 维持理智」。另一个选项是「混沌芳香 · 放任自流」。另一个选项是「混沌芳香 · 维持理智」。另一个选项是「混沌芳香 · 维持理智」。另一个选项",
    29: "在 1 张同名牌中选 1 张升级。「冷静头脑+1」生成 1 个冰霜球，抽 2 张牌。这填补了列出的 1 个缺口，改善了抽牌。另一选择是选中「冷静头脑」，目标为「冷静头脑+1」，提供攻击、格挡。",
    48: "剩余 0 能量时结束回合，可见格挡对应 4 点生命损失。结束回合：剩 0 能量，损失 4 生命，剩 0 个动作。",
    50: "打开卡牌奖励，寻找能改善这套 14 张牌循环的选项。玩家有 14 张牌。可选领取卡牌奖励，或离开或跳过。",
    75: "领取卡牌奖励：选一张牌加入 16 张牌的抽牌循环。领取卡牌奖励：选一张牌加入 16 张牌的抽牌循环。牌组中其他可用牌已列在上面。",
    77: "领取「稳定血清」，立即提供手牌保留。牌组中列出的牌有 0 张具备这个作用。",
    78: "领取「剃刀牙」。每当打出攻击牌或技能牌，将其升级，直至本场战斗结束。牌组有 6 个可见的攻击来源。另一选择是离开或跳过。",
    95: "领取卡牌奖励「雷霆」，它提供攻击。它给予攻击。当前牌组已有 6 个可见的攻击来源，它再添一个。牌组有 14 张牌。拿取「雷霆」后会有 14 张牌要循环。另一选择是跳过卡牌奖励。",
    110: "使用「稳定血清」，目标为故障机器人（槽位 0）：存活敌人总生命 83 → 83，玩家格挡 +0，能量 +0，手牌数 +0，牌组变化 +0。",
    124: "领取「虚弱药水」：存活敌人总生命 30 → 30，玩家生命 3 → 3，牌组有 14 个攻击来源。",
    125: "领取卡牌奖励，为当前牌组提供卡牌优势。冰霜提供格挡或闪避支持。「冷静头脑+1」从能量抽牌循环中抽牌。",
    126: "领取卡牌奖励「充电」：存活敌人总生命 30 → 30，玩家生命 3 → 3，表内可用能量 +0。",
    133: "结束回合：玩家 1 当前能量等级 0、格挡 0、攻击 1、能量 0、手牌数 1、抽牌堆 12；动作前预计损失 0 生命，文本给出的回合结束预测为生命损失 0、0.0。",
    151: "领取「铁心药水」：存活敌人总生命 100 → 100，玩家生命 20 → 20，反应前牌组有 18 张牌。",
    169: "领取卡牌奖励，提供" + "卡牌奖励 " * 28 + "卡牌",
    173: "当前在事件界面，生命 19/75，金币 146。休息有助于在下一战存活。领取卡牌奖励可提供另一种抽牌支持。",
    191: "领取卡牌奖励：存活敌人总生命变为 27/75，金币 158 → 158，从奖励提供的卡牌奖励中找到它。",
    192: "领取卡牌奖励「白噪声」：存活敌人总生命 35 → 35，玩家格挡 +0，能量 +0，手牌数 +0，抽牌堆 19 → 19。当前局面下战斗预计生命为 27，动作前为 27。卡牌奖励",
    242: "领取卡牌奖励，为可用牌组提供卡牌优势。" + "离开或跳过：领取卡牌奖励，为可用牌组提供卡牌优势。" * 3 + "离开或跳过：",
    243: "领取卡牌奖励「碎片整理」：存活敌人总生命 24 → 24，玩家格挡 +0，能量 +0，手牌数 +0，抽牌堆 19 → 19。立即开始时预计生命为 24。",
    244: "打开卡牌奖励的奖励卡牌奖励库，将预计加入的卡牌与当前牌组比较。牌组有 21 张牌，其中 18 个抽牌支持。领取卡牌奖励可以移除一张牌并换上另一张。",
    247: "拿取「碎片整理」，得知牌组有 1 点集中。事件选项「碎片整理」。",
    248: "生命 64/75，金币 233。这条路线距休息处和商店分别为 6 步、3 步，另一条为 9 步、13 步，-1 表示不可达。休息有助于在下一战存活。3 层后的商店提供 2",
    274: "领取卡牌奖励，提供额外 2 个格挡来源。牌组有 5 个可见的格挡来源。另一选择是离开或跳过。",
    276: "领取「瓶装潜能」：存活敌人总生命 60 → 60，玩家格挡 +0，能量 +0，手牌数 +0，抽牌堆 21 → 21。物品「瓶装潜能」：将所有牌洗入抽牌堆。抽〈卡牌〉〈",
    279: "读完整本书可存下 100 金币。按当前生命和能量水平，牌组列出了 19 张牌。对照事件选项「佩尔之血」，它提供攻击。",
    283: "购买移除卡牌服务，价格 100 金币，可从牌组提供的 1 次抽牌中得到 1 次抽牌。花 100 金币，剩 97 金币。",
    284: "移除「打击」，让牌组少一次抽牌，同时放弃这张牌的攻击。另一选择是离开或跳过。",
    285: "购买「无色药水」，价格 52 金币，提供一次攻击升级。牌组有 8 个可见的攻击来源。花 52 金币，剩 45 金币。另一选择是花 90 金币购买「无休手斧」，可提供攻击和抽牌。",
    314: "打开卡牌奖励选项，寻找能改善当前牌组的选项。奖励牌列表上有花 100 金币买一张牌的选项。",
    315: "领取卡牌奖励「寒流」，提供攻击和格挡。对照现有牌组，牌组有 8 个可见的攻击来源。另一选择是跳过卡牌奖励。",
    316: "打开卡牌奖励，寻找能改善这套 24 张牌循环的选项。另一选择是在当前局面把它弃掉。",
    401: "打开卡牌奖励的卡牌奖励选项。领取卡牌奖励：启动流程 1。领取卡牌奖励：子程序 1。领取卡牌奖励：碎片整理 1。领取卡牌奖励：雷暴 1。领取卡牌奖励：寒流+1 1。领取卡牌奖励：",
    404: "生命 2/75，从当前位置再走 1 层可休息，提供 10 生命 75。另一选择是去 2 层后的下一处休息点，在那里牌组可增加攻击、格挡或能量支持。对照 1 层后休息，牌组仍是",
    405: "生命 2/75，再走 1 层休息 27：地图上走到第 6 行第 3 列的休息处，距首领 9。对照 1 层后休息 27：地图上走到第 9 行第 3 列的休息处，距首领 6，可用的恢复手段在",
    430: "领取卡牌奖励，提供休息处。休息处选择休息，提供 23 生命 75。",
    431: "领取卡牌奖励「迭代+1」。每回合第一次抽到状态牌时，抽 3 张牌。牌组有 1 个可见的抽牌来源。另一选择是领取「内核加速+1」，它提供能量。",
    440: "结束回合：玩家 1 当前能量等级 0、格挡 15、攻击 1、手牌数 2、抽牌堆 22、牌组 27、能量币 0、格挡 +0、生命 45、意图 -1、能量 -0、攻击 +0、手牌",
    470: "结束回合：推过本回合的攻击选择。预计生命损失 0.0、能量 0、手牌数 1。估计 AC 为 52，对照 27 生命与 13 × 1。",
    475: "领取「技能药水」：存活敌人总生命 60 → 60，玩家格挡 +0，能量 +0，手牌数 +0，抽牌堆 28 → 28。立即开始时预计生命为 43，战斗前为 43。预计生命，如果",
    476: "领取「技能药水」，提供 3 份攻击。如果这张牌获得攻击支持，它能有所帮助。另一选择是休息处选择休息。",
    477: "领取卡牌奖励「技能药水」，提供一件物品来升级 28 张牌中的一张。另一选择是跳过卡牌奖励。",
    530: "结束回合：玩家 1 当前能量等级 0，防护 26，预计生命损失 0。预测：生命损失 0。动作：C",
    555: "结束回合：玩家 1 当前能量等级 0、格挡 38、损失 0、抽牌堆还剩 12。手牌：「受伤」（费用为不可打出）；「虚空」（费用为不可打出）；「打击」（费用 1，不可打出，伤害 6）。立即结束回合不再花费额外的",
    569: "事件选项「领主阳伞」。结果：遇到商人时，立即获得他卖的所有东西。",
    596: "领取卡牌奖励：给这套牌组的高级卡牌奖励。",
    603: "结束回合：玩家 1 当前能量等级 0、格挡 0、手牌数 22、抽牌堆 25、净能量 -0。",
    628: "领取卡牌奖励，额外提供 1 点格挡。牌组有 7 个可见的格挡来源。另一选择是离开或跳过。",
    633: "选「滑脚木桥 · 再撑一会」：存活敌人总生命变为 27、28、29、30、31、32、33、34、35、36、37、38、3",
    634: "拿取「碎片整理」，永久提高牌组效率。事件选项「滑脚木桥 · 再撑一会」。",
    636: "移除「打击」，让牌组少一次抽牌，同时放弃这张牌的攻击。另一选择是选择「双重释放」。",
    637: "留着 109 金币，买下提供的卡牌奖励，让牌组保持 37 张牌。在这里丢掉一张牌要花 1 金币。",
    641: "获得 2 件随机遗物。牌组有 29 张牌。这个事件选项可获得 2 件随机遗物。",
    644: "移除「打击」，让牌组少一次抽牌，同时放弃这张牌的攻击。另一选择是选择「双重释放」。",
    645: "保留 201 金币，去 3 层后的下一家商店，离开或跳过这一家。",
    651: "剩 0 点能量时结束回合：选择结束回合。手牌：「防御」（费用 1，格挡 5）；「打击」（费用 1，不可打出，伤害 6）；「防御」（费用 1，不可打出，格挡 5）；「雷霆」（费用 1，不可打出）。",
    656: "结束回合：玩家 1 当前能量等级 0、格挡 0、损失 14、抽牌堆 33、手牌数 28、短期收益 0、未来长期收益 0。",
    683: "领取卡牌奖励，提供攻击、格挡、能量或抽牌。与离开或跳过相比，它增加了攻击、格挡、能量或抽牌。",
    684: "打开卡牌奖励选择界面，将看到的效果与现有牌组的效果比较。菜单将在 1 分钟后自动关闭。",
    728: "领取卡牌奖励，为 48 张牌的抽牌循环增添分量。另一选择是离开或跳过。",
    735: "结束回合：玩家 1 当前能量等级 0，总能量 0。选择结束回合：推进到下一回合。",
    771: "领取卡牌奖励：存活敌人 1 名、玩家生命 28、可用动作是领取卡牌奖励。",
}

COMPILED = [(re.compile(pattern,re.I), replacement) for pattern,replacement in REWRITES]


def glossary(zh):
    names={}
    for i,entry in enumerate(zh.vocab):
        english=entry["name"]
        family=entry["key"].split(".",1)[0]
        if len(english)<3 or family not in {"CARD","MONSTER","POWER","POTION","RELIC"} and not entry["key"].startswith("EVENTOPT:"):
            continue
        if i in zh.names and re.search(r"[\u4e00-\u9fff]",zh.names[i]):
            if english.casefold() not in {"block","attack","draw","energy","focus","rest","strength","dexterity","weak"}:
                names[english]=zh.names[i]
    pattern=re.compile(r"(?<![A-Za-z0-9])(?:"+"|".join(map(re.escape,sorted(names,key=len,reverse=True)))+r")(?![A-Za-z0-9])")
    return pattern,names


def translate(step,text,names,hit_limit=False):
    if step in OVERRIDES:
        translated = OVERRIDES[step]
    else:
        translated = text.removeprefix("Reason:").strip()
        for pattern, replacement in COMPILED:
            translated = pattern.sub(replacement, translated)
        pattern, mapping = names
        translated = pattern.sub(lambda match: mapping[match.group()], translated)
        translated = translated.replace(", ", "，").replace(". ", "。").replace(": ", "：").replace("\n"," ")
    if translated.endswith("."):
        return translated[:-1] + "。"
    if translated.endswith(("。", "？", "！", "…")):
        return translated
    return translated.rstrip("：:") + ("……" if hit_limit else "。")


def highlights(run):
    rows = run["rows"]
    result = run["result"]
    entry = next(row for row in rows if row["before"]["g"][1] == result["floor"])
    last = rows[-1]
    wins = last["after"]["battles_won"] - rows[0]["battles_won_before"]
    notes = [
        "## 这局怎么打到第 48 层", "",
        "- **第一幕**　开局选择沉重石板，牌组加入「受伤」和随后选中的「回响形态」。第 3 层买「冷静头脑」，第 4 层升级为生成 1 个冰霜球并抽 2 张牌。第 11 层打完旧日雕像只剩 3 生命，第 12 层休息至 25。第 17 层以 24 生命击败墨影幻灵。",
        "- **第二幕**　第 18 层拿「佩尔之血」，效果是回合开始多抽 1 张。模型理由却写成拿「碎片整理」。第 25 层以 2 生命打过残杀千足虫，第 27 层休息至 24。第 33 层打了 14 回合，以 9 生命击败知识恶魔。",
        "- **第三幕**　第 34 层拿「领主阳伞」，遇见商人时直接获取其商品。第 47 层休息前牌组有 48 张，生命从 48 恢复到 68，以 68/69 进入女王战。",
        "", "## 女王战的六个回合", "",
        "| 回合 | 结束回合前后生命 | 关键动作 |",
        "| ---: | ---: | --- |",
    ]
    turn_notes = (
        "扩容、寒流、充电、启动流程。",
        "两张防御后打出「吞噬暗影」。",
        "用「冰寒」补冰霜球，打出「暴涨」和「寒流」，对女王用药水形状的石头，随后使用速度药水。",
        "打出「充电」，再用「编译冲击」和「集中打击」攻击女王。",
        "两次用「内核加速」补能量，最后一张可打出的牌选「打击」打女王。之后仅能结束回合，剩 3 点能量。",
        "以 10 生命开局。打「寒流+1」，经「秘密技法」拿到「全息影像」，随后从弃牌堆拿「雷暴」并打出，最后用「内核加速」接「骚动」。",
    )
    ending_rows = [row for row in rows[entry["step"]:] if row["candidates_en"][row["action"]] == "end turn"]
    for row, note in zip(ending_rows, turn_notes, strict=True):
        _, _, hp, _, _, _, _, turn, _, _ = row["before"]["g"]
        notes.append(f"| {turn} | {hp} → {row['after']['hp']} | {note}（结束回合为步骤 {row['step']:03d}） |")
    attack, hits, _ = last["before"]["en"][0]["it"]
    before = rows[813]["before"]
    after = last["before"]
    before_hp = sum(enemy["hp"] for enemy in before["en"] if enemy["al"])
    after_hp = sum(enemy["hp"] for enemy in after["en"] if enemy["al"])
    notes.extend([
        "",
        "**第 6 回合的取舍**　开局时，「防御」「冷静头脑+1」「秘密技法」均带有魂缚。每回合只能打出一张魂缚牌。模型选择「秘密技法」后，手里还有「防御」和「冷静头脑+1」，两张都从合法候选中消失。",
        "",
        f"> **步骤 813 · 模型理由（译文）**　{rows[813]['reason_zh']}",
        "",
        f"**引擎结果**　「骚动」之后，存活敌人总生命 {before_hp} → {after_hp}。下一帧玩家剩 {after['g'][2]} 生命、"
        f"{after['pl']['b']} 格挡、{after['g'][5]} 能量，火炬头聚合体的攻击意图为 {attack} × {hits}。"
        f"步骤 814 只有结束回合可选，执行后生命归零。",
        "",
    ])
    if result["battles_won"] != wins:
        notes.extend([
            f"**计数差异**　原评测汇总记录 {result['battles_won']} 场胜利，逐步引擎重放记录 {wins} 次战斗胜利。"
            "下表用逐步重放计数。两份记录的动作序列、楼层和终局生命一致。",
            "",
        ])
    return notes


def main():
    mode=sys.argv[1] if len(sys.argv)>1 else "render"
    with gzip.open(HERE/"JD2GLWKC_reason_engine.json.gz","rt",encoding="utf-8") as handle:
        run=json.load(handle)
    zh=Chinese(run["vocab"])
    lexicon=glossary(zh)
    rows=run["rows"]
    for row in rows:
        if "reason_used" in row:
            row["reason_zh"]=translate(row["step"],row["reason_used"],lexicon,row["hit_token_limit"])
    if mode=="audit":
        for row in rows:
            if ans:=row.get("reason_zh"):
                if re.search(r"[A-Za-z]{2,}",ans):
                    print(row["step"],ans)
        return
    overview=highlights(run)
    render(run,HERE,overview)


if __name__=="__main__":
    main()
