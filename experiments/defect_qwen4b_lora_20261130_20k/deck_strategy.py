"""Describe visible deck mechanics and explain replayed operating decisions."""

from collections import Counter
from functools import lru_cache
import re

from compact_rules import CompactRenderer


ROLES = {
    "direct damage": r"\bdeal \d+ damage",
    "direct block": r"\bgain \d+ block",
    "draw": r"\bdraw \d+ cards?",
    "energy": r"\bgain \d+ energy",
    "Frost": r"\bchannel \d+ frost",
    "Lightning": r"\bchannel \d+ lightning",
    "Dark": r"\bchannel \d+ dark",
    "Plasma": r"\bchannel \d+ plasma",
    "Focus": r"\bgain \d+ focus",
    "evoke": r"\bevoke\b",
    "zero-cost recursion": r"\b(?:put|return)\b.*\b0\b.*\bdiscard pile\b",
    "Strength or Dexterity": r"\bgain \d+ (?:strength|dexterity)\b",
    "hand retention": r"\b(?:no longer discard your hand|do not discard your hand|retain your hand)\b",
    "opening hand access": r"\binnate\b",
}
ORB_ROLES = {"Frost", "Lightning", "Dark"}
ROUTE = re.compile(r"boss in (-?\d+), rest in (-?\d+), shop in (-?\d+), minimum elites (\d+), minimum fights (\d+)$")


def detected_roles(text):
    return tuple(role for role, pattern in ROLES.items() if re.search(pattern, text or "", re.I))


def precise_effect(text):
    return text if text and not any(c in text for c in "{}<>") and len(text) <= 220 else None


class StrategyRenderer(CompactRenderer):
    @lru_cache(maxsize=4096)
    def effect(self, card, upgrade):
        return precise_effect(self.card_effect(card, upgrade, {}))

    def profile(self, raw):
        cards = Counter(tuple(card) for card in raw["deck"])
        counts = Counter()
        for (card, upgrade), n in cards.items():
            for role in detected_roles(self.effect(card, upgrade)):
                counts[role] += n
        return cards, counts

    def render(self, raw):
        rendered = super().render(raw)
        if rendered["combat"]:
            return rendered
        _, counts = self.profile(raw)
        profile = ", ".join(f"{role} {counts[role]}" for role in ROLES)
        state = rendered["state"] + f"\nVisible deck role counts (cards may serve several roles): {profile}."
        if raw.get("sel") and raw["sel"][0] == 5:
            previews = dict.fromkeys(self.effect(obj[1], obj[3] + 1) for kind, obj, *_ in raw["c"]
                                     if kind == 5 and obj and obj[0] == 4)
            lines = [line for line in previews if line]
            if lines:
                state += "\nPossible upgrade effects: " + " | ".join(lines[:16])
        return {**rendered, "state": state}

    def describe_option(self, obj):
        if not obj:
            return "", ()
        name = self.renderer.entity(obj)
        if obj[0] == 4:
            effect = self.effect(obj[1], obj[3])
        else:
            entity = obj[3][1] if obj[0] == 9 and isinstance(obj[3], list) else obj[1]
            effect = precise_effect(self.renderer.rules.get(entity))
        return name, detected_roles(effect)


def deck_value(roles, counts):
    if {"opening hand access", "direct block"} <= set(roles):
        return "it puts Block in the opening hand instead of waiting for a later draw"
    if set(roles) & ORB_ROLES and counts["Focus"]:
        return "its orb generation can benefit from the deck's existing Focus"
    if set(roles) & {"Focus", "evoke"} and any(counts[role] for role in ORB_ROLES):
        return "it can make use of the deck's existing orb generation"
    if "draw" in roles and (counts["energy"] or counts["Plasma"]):
        return "its extra draw can use the deck's existing energy support"
    if "energy" in roles and counts["draw"]:
        return "its energy helps pay for cards found by the deck's existing draw"
    role = min(roles, key=lambda key: counts[key])
    return (f"it adds {role}, a role supplied by {counts[role]} cards in the current deck"
            if counts[role] <= 2 else
            f"it adds another source of {role} to the {counts[role]} already in the deck")


def counterpoint(raw, renderer, roles, counts):
    candidates = []
    for i, (kind, obj, _, _, price, _, _) in enumerate(raw["c"]):
        if i == raw["a"] or kind not in (7, 14):
            continue
        name, other = renderer.describe_option(obj)
        distinct = set(other) - set(roles)
        if name and distinct:
            role = min(distinct, key=lambda key: (counts[key], key))
            candidates.append((counts[role], price, i, name, role))
    return min(candidates) if candidates else None


def macro_family(row):
    kind = row["c"][row["a"]][0]
    return {5: "macro_select", 7: "card_take", 8: "card_skip", 10: "reward",
            12: "event", 13: "rest", 14: "shop", 15: "map"}.get(
        kind, "shop" if kind == 11 and row["d"] == 8 else None)


def explain_macro(raw, rendered, family, renderer):
    kind, obj, _, _, price, _, _ = raw["c"][raw["a"]]
    action = rendered["actions"][raw["a"]]
    _, _, hp, max_hp, gold = raw["g"][:5]
    cards, counts = renderer.profile(raw)
    size = len(raw["deck"])
    if not size:
        return None
    name, roles = renderer.describe_option(obj)
    other = counterpoint(raw, renderer, roles, counts) if family in {"card_take", "card_skip", "shop"} else None
    contrast = f". {other[3]} instead offers {other[4]}" if other else ""
    reason = None

    if family == "card_take" and roles:
        reason = f"Take {name} because {deck_value(roles, counts)}{contrast or ', while skipping keeps the deck smaller'}"
    elif family == "card_skip" and other:
        reason = (f"Skip the reward to keep the {size}-card deck at its current size, "
                  f"trading away the {other[4]} offered by {other[3]} for fewer cards to cycle through")
    elif family == "shop":
        if kind == 14 and 0 < price <= gold:
            budget = f"leaving {gold - price} gold for later"
            if obj and obj[0] == 4 and roles:
                reason = f"Buy {name} for {price} gold because {deck_value(roles, counts)}, {budget}{contrast}"
            elif obj and obj[0] == 5 and roles:
                reason = f"Buy {name} for a persistent source of {roles[0]}, alongside {counts[roles[0]]} cards with that role, {budget}"
            elif obj and obj[0] == 6 and roles:
                reason = f"Buy {name} for one-use {roles[0]} without adding a card to the {size}-card deck, {budget}"
            elif "removal" in action.lower():
                reason = (f"Spend {price} gold on removal to thin the {size}-card deck if a weak card is selected, "
                          f"which can improve access to its remaining cards while {budget}")
        elif kind == 11 and other:
            reason = (f"Keep the {gold} gold and the {size}-card deck intact for now, "
                      f"giving up the {other[4]} offered by {other[3]} in this shop")
    elif family == "macro_select" and obj and obj[0] == 4 and raw.get("sel"):
        purpose = raw["sel"][0]
        if purpose in (0, 2) and (obj[1], obj[3]) in cards:
            role = min(roles, key=lambda key: counts[key]) if roles else None
            verb = "Transform" if purpose == 0 else "Remove"
            result = "to replace that draw with an uncertain new card" if purpose == 0 else "to cut one draw from the current deck cycle"
            trade = f", giving up one of its {counts[role]} sources of {role}" if role else ""
            reason = f"{verb} {name} {result}{trade}"
        elif purpose == 5:
            base = renderer.effect(obj[1], obj[3])
            upgraded = renderer.effect(obj[1], obj[3] + 1)
            if base and upgraded and base.split(": ", 1)[-1] != upgraded.split(": ", 1)[-1]:
                upgraded_text = upgraded.split(": ", 1)[-1].rstrip(".")
                reason = (f"Upgrade {name} to strengthen an existing draw in the {size}-card deck. "
                          f"The upgraded card reads {upgraded_text}")
    elif family == "map":
        routes = [(i, ROUTE.search(move)) for i, move in enumerate(rendered["actions"])]
        chosen = next((tuple(map(int, m.groups())) for i, m in routes if i == raw["a"] and m), None)
        if chosen:
            for i, match in routes:
                if i == raw["a"] or not match:
                    continue
                _, alt_rest, alt_shop, alt_elites, alt_fights = map(int, match.groups())
                _, rest, shop, elites, fights = chosen
                if rest >= 0 and (alt_rest < 0 or rest < alt_rest):
                    distance = f"{rest} floor" + ("s" if rest != 1 else "")
                    reason = (f"At {hp}/{max_hp} HP, an earlier rest site in {distance} offers a sooner "
                              f"heal or upgrade while the {size}-card deck prepares for later fights")
                elif shop >= 0 and gold >= 80 and (alt_shop < 0 or shop < alt_shop):
                    distance = f"{shop} floor" + ("s" if shop != 1 else "")
                    reason = (f"With {gold} gold, the earlier shop in {distance} gives the {size}-card "
                              "deck a sooner chance to buy support or remove a card")
                elif elites != alt_elites or fights != alt_fights:
                    reason = (f"This route has minimum {elites} elites and {fights} fights before the anchor shown, "
                              f"versus {alt_elites} and {alt_fights} on another route, a trade-off at {hp}/{max_hp} HP")
                if reason:
                    break
    elif family == "rest":
        option = action.removeprefix("rest site choice ").lower()
        if option == "rest" and hp < max_hp:
            reason = f"Heal from {hp}/{max_hp} HP for the upcoming fights, deferring a permanent upgrade to the {size}-card deck"
        elif option in {"smith", "upgrade"}:
            reason = f"Improve a card already in the {size}-card deck without adding a draw, accepting {hp}/{max_hp} HP for the next encounter"
    elif family in {"event", "reward"} and obj:
        effect_roles = roles
        if effect_roles and name and name != "unknown":
            role = min(effect_roles, key=lambda key: counts[key])
            reason = f"Take {name} to gain access to {role}, alongside the {counts[role]} cards with that role in the current deck"
        elif family == "reward" and "card reward" in action.lower():
            reason = f"Open the card reward to look for an improvement to the {size}-card deck while retaining the option to skip"

    if reason:
        return reason, {"deck_size": size, "roles": dict(counts), "picked_roles": roles,
                        "alternative_index": other[2] if other else None}
    return None
