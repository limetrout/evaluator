"""Which cards in the whole Modern pool (all colours) could replace slots in current Esper Blink?

1. The average Esper Blink list (64 recent MTGO Challenge decks): how often each card appears and with how many copies.
2. Colour cost of every ETB card, judged on its CHEAPEST mode (the warp/evoke/impending cost, not the full cost):
     esper          castable with W/U/B (hybrid and Phyrexian symbols count as payable)
     splash X       exactly one off-colour pip -> a light splash
     pitch X        free evoke that exiles an X card from hand -> X has to be a main colour
     shell XY       two or more off-colour pips -> the deck changes colours
3. Role of each trigger (card advantage, removal, board, mana, disruption), from its main effect.
4. Replacement test: a candidate "beats a slot" if its blink efficiency is above the current card in that role that
   the lists play and the model rates lowest.
Writes output/blink/replacements.txt, output/blink/candidates_all_colors.csv, output/blink/current_list.csv
"""
import re, json, glob, pathlib, collections
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "output/blink"
LOG = open(OUT / "replacements.txt", "w")
def log(*a):
    print(*a); print(*a, file=LOG)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 48); pd.set_option("display.max_rows", 200)

d = pd.read_csv(OUT / "etb_values.csv")
d["front"] = d.name.str.split(" // ").str[0]

# ---------------------------------------------------------------- 1. the average list
BLINKERS = {"Phelia, Exuberant Shepherd", "Flickerwisp", "Ephemerate", "Restoration Angel", "Soulherder", "Emiel the Blessed", "Charming Prince"}
decks = []
for f in glob.glob(str(ROOT / "data/raw/mtgo/modern-*.json")):
    dd = json.loads(open(f).read())
    for dl in dd.get("decklists", []):
        m, s = collections.Counter(), collections.Counter()
        for c in dl.get("main_deck", []): m[c["card_attributes"]["card_name"]] += int(c["qty"])
        for c in dl.get("sideboard_deck", []): s[c["card_attributes"]["card_name"]] += int(c["qty"])
        if sum(m.values()) >= 40: decks.append((m, s))
blink = [(m, s) for m, s in decks if sum(m[b] for b in BLINKERS) >= 6]
rows = []
for n in {n for m, s in blink for n in list(m) + list(s)}:
    inm = [m[n] for m, s in blink if m[n]]
    rows.append(dict(card=n, main_share=len(inm) / len(blink), avg_main_copies=np.mean(inm) if inm else 0,
                     side_share=np.mean([s[n] > 0 for m, s in blink])))
cur = pd.DataFrame(rows).sort_values(["main_share", "avg_main_copies"], ascending=False)
cur.to_csv(OUT / "current_list.csv", index=False)
log(f"Esper Blink decks: {len(blink)} of {len(decks)} Modern Challenge decks (Sept-Dec 2026)")
log("\nTHE AVERAGE LIST (main deck: share of lists, average copies when played; nonland cards in 15%+ of lists)")
tl = d.set_index("front")
show = cur[(cur.main_share >= 0.15)].copy()
lands = {"Plains", "Island", "Swamp"} | {n for n in show.card if re.search(r"Strand|Flats|Delta|Mesa|Tarn|Heath|Mire|Foothills|Catacomb|Fountain|Shrine|Grave|Archive|Backstreet|Sewers|Verge|Tundra|Fields|Temple|Tower|Vents|Mansion|Ruins|Bog$|Cradle", n)}
show = show[~show.card.isin(lands)]
show["model_efficiency"] = show.card.map(tl.blink_efficiency) if "blink_efficiency" in tl else np.nan
show["etb_value"] = show.card.map(tl.etb_ev)
log(show.head(40).round(2).to_string(index=False))

# ---------------------------------------------------------------- 2. colour fit
ESPER_PARTS = set("WUBP") | set("0123456789") | {"C", "S", "X"}
def off_pips(cost):
    syms = re.findall(r"\{([^}]*)\}", cost or "")
    off = collections.Counter()
    for sym in syms:
        parts = sym.split("/")
        if not any(p in ESPER_PARTS or p.isdigit() for p in parts):
            for p in parts: off[p] += 1 / len(parts)
    return off
def fit(r):
    mc = str(r.mode_cost_str) if isinstance(r.mode_cost_str, str) else ""
    if mc.startswith("pitch:"):
        col = {"white": "W", "blue": "U", "black": "B", "red": "R", "green": "G"}.get(mc.split(":")[1], "?")
        return ("esper", "") if col in "WUB" else ("pitch " + col, col)
    if not mc.strip():   # no printed cost (meld / back faces): judge by colour identity
        off = collections.Counter({c: 1 for c in str(r.color_identity) if c in "RG"})
    else:
        off = off_pips(mc)
    n = round(sum(off.values()))
    if n == 0: return "esper", ""
    cols = "".join(sorted(off, key=lambda c: "WUBRG".index(c) if c in "WUBRG" else 9))
    return ("splash " + cols, cols) if n == 1 else ("shell +" + cols, cols)
d[["color_fit", "added_colors"]] = d.apply(lambda r: pd.Series(fit(r)), axis=1)

# ---------------------------------------------------------------- 3. roles
ROLE = {}
for k in ("draw", "dig", "reveal_take", "impulse_play", "regrow_creature", "regrow_any", "tutor_restricted", "tutor_any", "clue", "connive", "explore", "discover", "free_cast", "reanimate", "surveil", "scry", "mill_self", "loot"):
    ROLE[k] = "card advantage"
for k in ("destroy_creature", "exile_creature", "exile_creature_until", "removal_perm", "exile_perm_until", "minus_pt", "dmg_any", "dmg_creature", "dmg_sweep", "edict", "fight", "gain_control", "bounce_creature", "bounce_perm"):
    ROLE[k] = "removal"
for k in ("handattack_choice", "discard_opp", "counter_spell", "tuck_spell", "removal_artench", "gy_hate", "tap_down", "stun", "dmg_face", "drain"):
    ROLE[k] = "disruption"
for k in ("token_body", "counters", "token_copy", "amass", "incubate", "pump_eot"):
    ROLE[k] = "board"
for k in ("tutor_land_bf", "tutor_land_hand", "treasure", "add_mana", "land_from_hand", "untap_lands", "lander"):
    ROLE[k] = "mana"
d["role"] = d.main_effect.map(ROLE).fillna("other")
d.loc[d.main_effect == "flicker", "role"] = "blinker"

# ---------------------------------------------------------------- 4. replacements
inlist = cur.set_index("card")
d["list_share"] = d.front.map(inlist.main_share).fillna(0)
usable = d[~d.is_land & ~d.kicked_only & (d.blink_retrigger > 0) & (d.etb_ev > 0.3)].copy()
core = usable[(usable.list_share >= 0.25) & (usable.role != "blinker") & ~usable.mdfc_land]
log("\nCURRENT ETB PAYOFFS IN THE LISTS (25%+ of lists) and their model numbers")
cols_core = ["name", "role", "cheapest_mode", "cheapest_cost", "etb_ev", "one_blink_gain", "blink_efficiency", "list_share"]
log(core.sort_values("blink_efficiency", ascending=False)[cols_core].round(2).to_string(index=False))
bar_overall = core.blink_efficiency.min() if len(core) else 2.0
log(f"\nreplacement bar = weakest current payoff's blink efficiency: {bar_overall:.2f}")

cand = usable[(usable.list_share < 0.25) & (usable.cheapest_cost <= 4)].copy()   # 5+ mana is too slow for Modern blink
# effects whose PRINTED price flatters them in Modern (lifegain, milling the opponent, scry/surveil, small pumps ...)
FLATTERED = {"lifegain", "mill_opp", "scry", "surveil", "pump_eot", "counters", "explore", "food", "land_from_hand", "dig", "cant_block"}
cand["flattered"] = cand.main_effect.isin(FLATTERED)
cand["beats_bar"] = cand.blink_efficiency >= bar_overall
cols = ["name", "mana_cost", "color_fit", "role", "cheapest_mode", "cheapest_cost", "etb_ev", "full_body", "cast_ratio",
        "one_blink_gain", "blink_efficiency", "ephemerate_ok", "modern_play", "list_share"]
cand.sort_values("blink_efficiency", ascending=False)[cols + ["main_effect", "flattered", "context", "etb_text", "mode_note"]].to_csv(OUT / "candidates_all_colors.csv", index=False)

log("\n" + "=" * 110); log("TOP CANDIDATES, ALL COLOURS (not a regular in current lists), by blink efficiency"); log("=" * 110)
log(cand[~cand.flattered].sort_values("blink_efficiency", ascending=False)[cols].head(45).round(2).to_string(index=False))
log("(cards whose main effect is lifegain / mill opponent / scry / small pump are listed separately in the CSV: printed prices flatter them)")

log("\n" + "=" * 110); log("CHEAP-MODE PAYOFFS (warp / impending / evoke / dash / blitz / unearth / prototype), ALL COLOURS"); log("=" * 110)
cm = cand[(cand.cheapest_mode != "hardcast")].sort_values("blink_efficiency", ascending=False)
log(cm[cols].head(30).round(2).to_string(index=False))

for col, label in (("R", "RED"), ("G", "GREEN")):
    sub = cand[cand.added_colors.fillna("").str.contains(col) & ~cand.flattered].sort_values("blink_efficiency", ascending=False)
    log("\n" + "=" * 110); log(f"BEST {label} ADDITIONS (splash = one {col} pip in the cheap mode; shell/pitch = {col} becomes a main colour)"); log("=" * 110)
    log(sub[cols].head(15).round(2).to_string(index=False))

log("\n" + "=" * 110); log("BY ROLE: current best in the lists vs best candidates in any colour"); log("=" * 110)
for role in ("card advantage", "removal", "disruption", "board", "mana"):
    c0 = core[core.role == role].sort_values("blink_efficiency", ascending=False)
    c1 = cand[(cand.role == role) & ~cand.flattered].sort_values("blink_efficiency", ascending=False).head(8)
    log(f"\n[{role}] in lists: " + (", ".join(f"{r.name} {r.blink_efficiency:.2f}" for r in c0.itertuples()) or "none"))
    log(c1[["name", "color_fit", "cheapest_mode", "cheapest_cost", "etb_ev", "one_blink_gain", "blink_efficiency", "ephemerate_ok", "modern_play"]].round(2).to_string(index=False))

FLEX = 2.25   # about Starfield Shepherd: the level of the cards lists use as 4th-payoff / flex slots
log(f"\nCandidates at core level (>= {bar_overall:.2f}, an Overlord-quality payoff) and flex level (>= {FLEX}), by colour fit:")
log(pd.DataFrame({"core level": cand[cand.blink_efficiency >= bar_overall].color_fit.str.split(" ").str[0].value_counts(),
                  "flex level": cand[cand.blink_efficiency >= FLEX].color_fit.str.split(" ").str[0].value_counts()}).fillna(0).astype(int).to_string())
