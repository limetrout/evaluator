"""Deep dive on the two big payoffs (Quantum Riddler, Overlord of the Balemurk) and on where blink value comes from.

1. Decomposition: value of the trigger on cast, the re-trigger, and the body a blink converts.
2. Sensitivity: Riddler's extra card (chance of <=1 card in hand) and Overlord's hit rate (creature count, graveyard).
3. "Cheap mode -> full body": every Esper-castable card whose cheapest mode leaves a smaller/temporary body that a
   blink converts into the full creature, ranked by what one blink adds per mana spent.
Writes output/blink/deep_dive.txt, output/blink/body_conversion.csv
"""
import math, json, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "output/blink"
LOG = open(OUT / "deep_dive.txt", "w")
def log(*a):
    print(*a); print(*a, file=LOG)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 100)
d = pd.read_csv(OUT / "etb_values.csv")
A = json.loads((OUT / "assumptions.json").read_text())
anch = pd.read_csv(OUT / "pure_spell_lines.csv").set_index("atom")
CARD = float(anch.loc["draw", "b"])

log("=" * 100); log("1. WHERE THE VALUE COMES FROM (mana-equivalents)"); log("=" * 100)
for n in ["Quantum Riddler", "Overlord of the Balemurk", "Solitude", "Overlord of the Mistmoors", "Starfield Shepherd", "Mulldrifter"]:
    r = d[d.name == n]
    if not len(r): continue
    r = r.iloc[0]
    body_conv = r.one_blink_gain - r.blink_retrigger
    log(f"\n{n}: cast via {r.cheapest_mode} for {r.cheapest_cost:.2f}")
    log(f"   trigger on cast {r.etb_ev:.2f} | body you keep without a blink {r.body_in_mode:.2f} | cast value / cost {r.cast_ratio:.2f}")
    log(f"   one blink adds {r.one_blink_gain:.2f} = re-trigger {r.blink_retrigger:.2f} + body conversion {body_conv:.2f} "
        f"({body_conv / max(r.one_blink_gain, 1e-9):.0%} of the blink's value is the body)")
    log(f"   full body worth {r.full_body:.2f} mana; context: {r.context if isinstance(r.context, str) else '-'}")

log("\n" + "=" * 100); log("2. SENSITIVITY"); log("=" * 100)
r = d[d.name == "Quantum Riddler"].iloc[0]
base = r.etb_ev - A["p_hand_le1"] * CARD
log("\nQuantum Riddler trigger value by chance of holding <=1 card when the draw resolves:")
for p in (0.0, 0.15, 0.3, 0.5, 0.7, 1.0):
    v = base + p * CARD
    log(f"   p={p:.2f}: trigger {v:.2f} mana ({1 + p:.2f} cards)   cast ratio at warp {(v + r.body_in_mode + A['warp_recast_share'] * CARD) / 2:.2f}"
        f"   one-blink gain {r.one_blink_gain - r.etb_ev + v:.2f}")
log("   (the static also upgrades your draw steps while Riddler stays: worth about p x 1.15 mana per turn on top)")

def p_hit(crit, deck=60, mill=4, gy=0.0):
    miss = math.comb(int(deck - crit), mill) / math.comb(deck, mill)
    return 1 - miss * (1 - gy)
log("\nOverlord of the Balemurk: chance mill-4 + graveyard has a returnable creature/planeswalker card")
log("   creature cards in 60 | empty graveyard | 25% chance one is already there | 50%")
for c in (12, 16, 20, 24):
    log(f"   {c:20d} | {p_hit(c * 0.8):.0%}            | {p_hit(c * 0.8, gy=0.25):.0%}                           | {p_hit(c * 0.8, gy=0.5):.0%}")
log(f"   (blink decks in the data average {A['deck_creatures']:.1f} creature/planeswalker cards including MDFCs like Witch Enchanter)")

log("\n" + "=" * 100); log("3. CHEAP MODE -> FULL BODY: what one blink converts, Esper-castable"); log("=" * 100)
pool = d[d.esper_castable & ~d.is_land & (d.cheapest_mode != "hardcast")].copy()
pool["body_converted"] = (pool.one_blink_gain - pool.blink_retrigger).round(2)
pool["blink_gain_per_mana"] = (pool.one_blink_gain / pool.cheapest_cost.clip(lower=0.5)).round(2)
cols = ["name", "mana_cost", "cheapest_mode", "cheapest_cost", "etb_ev", "blink_retrigger", "body_converted", "one_blink_gain",
        "blink_gain_per_mana", "cast_ratio", "ephemerate_ok", "blink_deck_play", "modern_play"]
pool = pool.sort_values("blink_gain_per_mana", ascending=False)
pool[cols + ["mode_note", "context"]].to_csv(OUT / "body_conversion.csv", index=False)
log(pool[cols].head(30).to_string(index=False))
log("\nBy mode (median over Esper-castable cards):")
log(pool.groupby("cheapest_mode")[["cheapest_cost", "etb_ev", "body_converted", "blink_gain_per_mana"]].median().round(2).to_string())
