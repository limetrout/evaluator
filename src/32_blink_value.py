"""Esper Blink: what is each Modern ETB worth, and what does it cost to get it onto the battlefield?

Layer 1 (31_effect_prices.py): mana price of every effect atom, learned from printed costs.
Layer 2 (here): turn atoms into the value of one trigger, *in a blink deck*:
   * SPELL-EQUIVALENT value: what a sorcery with exactly this effect would cost (headline number;
     a blink re-trigger is a free copy of that sorcery). Frontier and creature-tax prices are kept as cross-checks,
     plus a tree-model ablation (card cost with the trigger minus without).
   * context: chance a conditional trigger actually does something (Riddler's extra card, Overlord finding a
     creature, removal finding a target), measured or stated as an explicit, editable assumption below.
Layer 3: costs. Cheapest way to cast it (warp, impending, evoke, dash, blitz, prototype, disguise/morph, unearth or
   full cost), in mana; cards spent are converted at the sorcery model's price of one extra card.
   Then: surplus with no blink, value one blink adds (trigger again + converting a temporary body into the full
   creature), and which blinkers can reach it (Ephemerate: creatures only; Phelia: nonland permanents;
   Flickerwisp: any other permanent).
Layer 4: real Modern play (recent MTGO Challenges) to separate known blink cards from untested ones.

Writes output/blink/etb_values.csv, output/blink/blink_targets.csv, output/blink/run_log.txt
"""
import sys, re, json, glob, pathlib, pickle, collections, math
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blink_atoms import mana_value, atoms as parse_atoms

OUT = ROOT / "output/blink"
LOG = open(OUT / "run_log.txt", "w")
def log(*a):
    print(*a); print(*a, file=LOG); LOG.flush()

# ------------------------------------------------------------------ assumptions (edit here)
A = dict(
    p_hand_le1=0.30,        # Riddler: chance you hold <=1 card when its draw resolves (blink deck, mid-game)
    riddler_static_turns=1.5,  # turns the full Riddler stays and boosts draw steps (only with <=1 card in hand)
    deck_creatures=18,      # creature / planeswalker cards in a 60-card Esper Blink list (replaced by decklist data)
    p_creature_target=0.85, # opponent has a creature worth hitting when the trigger resolves (Modern average)
    p_artench_target=0.55,  # ... an artifact or enchantment
    p_nonland_target=0.95,  # ... any nonland permanent
    p_spell_target=0.35,    # a flash ETB that hits a spell on the stack (Subtlety-like) finds one at instant speed
    temp_body_share=0.15,   # value kept from a body that leaves at end of turn (it can block / chump once)
    warp_recast_share=0.5,  # a warped card can be cast again later from exile: count half a card for that
    impending_body_share=0.35,  # an impending Overlord becomes a creature after N turns: discounted body
    blink_cost=1.5,         # mana-equivalent of one blink (Ephemerate: W + half a card for each of its two blinks;
                            # Phelia / Flickerwisp: a body you'd play anyway, but slower)
)

cards = pd.read_parquet(ROOT / "data/processed/cards.parquet")
cards = cards[cards.legal_modern == "legal"].set_index("oracle_id")
from blink_atoms import parse_card
parsed = {oid: parse_card(dict(r, oracle_id=oid)) for oid, r in cards.iterrows()}   # fresh parse (parser may be newer than the fit)
models = pickle.load(open(ROOT / "data/processed/blink_models.pkl", "rb"))
prices = pd.read_csv(OUT / "atom_prices.csv")

def coef_table(kind, which):
    m = models[kind]; c = getattr(m[which], "coef_")
    return dict(zip(m["cols"], c)), m[which].intercept_
SP, SP0 = coef_table("spell", "huber"); SPF, SPF0 = coef_table("spell", "quant")
CR, CR0 = coef_table("creature", "huber"); CRF, CRF0 = coef_table("creature", "quant")

CARD = SP.get("a_draw_extra", 0.6)     # mana price of one more card, from sorceries (Divination vs Concentrate etc.)
log(f"price of one extra card (sorcery model): {CARD:.2f} mana")
# reference sorcery: 2023+, uncommon, one colour
REF_SPELL = SP0 + SP.get("era_23+", 0) + SP.get("rar_uncommon", 0) + SP.get("n_colors", 0)
REF_SPELL_F = SPF0 + SPF.get("era_23+", 0) + SPF.get("rar_uncommon", 0) + SPF.get("n_colors", 0)
log(f"baseline cost of being a sorcery at all (intercept, 2023+, uncommon, mono): {REF_SPELL:.2f}  frontier {REF_SPELL_F:.2f}")

LOGMAG = {"scry", "surveil", "mill_self", "mill_opp", "dig", "reveal_take", "impulse_play", "token_body", "energy", "dmg_sweep"}
# ratio used when the sorcery model has no price for an atom (too few clean sorceries): creature tax x median ratio
pairs = [(SP.get(f"a_{n}_any"), CR.get(f"a_{n}_any")) for n in {c[2:-4] for c in SP if c.endswith("_any")}]
ratios = [s / c for s, c in pairs if s is not None and c is not None and c > 0.2 and s > 0]
FALLBACK = float(np.median(ratios)) if ratios else 1.5
log(f"fallback ratio spell/creature-tax for atoms missing from the sorcery model: {FALLBACK:.2f}")

# Shrinkage: a sorcery price resting on few clean cards is pulled toward the creature-model price x FALLBACK,
# weight n / (n + 15). ("mill N" has 7 clean sorceries; "draw" has 150.)
NCLEAN = {(r.model, r.feature): r.n_clean_cards for r in prices.itertuples()}
def shrunk(table, fb_table, kind_tab, kind_fb, ratio):
    out = dict(table)
    for f, v in table.items():
        if not f.startswith("a_") or f not in fb_table: continue
        n = NCLEAN.get((kind_tab, f), 0); w = n / (n + 15)
        out[f] = w * v + (1 - w) * fb_table[f] * ratio
    return out

def price_atoms(a, table, fallback_table=None, fb_ratio=1.0, floor=None):
    """Sum of atom prices. Returns (value, list of (atom, value))."""
    tot, parts = 0.0, []
    for k, v in a.items():
        if k == "removal_restricted":
            p = table.get("a_removal_restricted", 0); tot += p; parts.append((k, p)); continue
        extra = max(float(v) - 1, 0)
        extra = np.log1p(extra) if k in LOGMAG else extra
        pa, pe = table.get(f"a_{k}_any"), table.get(f"a_{k}_extra")
        if pa is None and fallback_table is not None and f"a_{k}_any" in fallback_table:
            pa = fallback_table[f"a_{k}_any"] * fb_ratio
            pe = fallback_table.get(f"a_{k}_extra", 0) * fb_ratio
        if pa is None: pa = 0.0
        if pe is None: pe = table.get(f"a_{k}_any", 0) * 0.5 if extra else 0.0
        val = pa + pe * extra
        tot += val; parts.append((k, val))
    return tot, parts

def value_of(a, modes, n_choose, table, intercept, fb=None):
    base, parts = price_atoms(a, table, fb, FALLBACK)
    if modes:
        mv = sorted((price_atoms(m, table, fb, FALLBACK)[0] for m in modes), reverse=True)
        k = max(1, n_choose or 1)
        base += sum(mv[:k]) + 0.25 * sum(mv[k:k + 2])     # best mode(s) + a little for flexibility
        parts.append(("modes", sum(mv[:k])))
    return base, parts

SP_RAW = SP
SP = shrunk(SP, CR, "spell", "creature", FALLBACK); SPF = shrunk(SPF, CRF, "spell", "creature", FALLBACK)
log("sorcery prices after shrinkage (mana): " + ", ".join(f"{k[2:]} {SP_RAW[k]:+.2f}->{SP[k]:+.2f}" for k in
    ["a_draw_any", "a_draw_extra", "a_mill_self_any", "a_mill_self_extra", "a_regrow_creature_any", "a_exile_creature_any", "a_destroy_creature_any"] if k in SP))

# ------------------------------------------------------------------ anchored prices (33_pure_spell_anchors.py)
# Main effect: the real mana value of sorceries/instants that do only that (median = fair, 25th pct = efficient).
# Riders (extra effects on the same trigger): the regression's marginal price, de-attenuated by the
# reduced-major-axis factor (the fitted model compresses prices toward the mean: sd(pred)/sd(actual) = K below).
ANCH = pd.read_csv(OUT / "pure_spell_anchors.csv"); LINES = pd.read_csv(OUT / "pure_spell_lines.csv").set_index("atom")
LINE_ATOMS = {"draw", "dmg_any", "dmg_creature", "token_body", "minus_pt", "tutor_land_bf", "counters", "pump_eot", "dmg_creature|restricted"}
_m = models["spell"]; _c = _m["M"].clean.values; _y = _m["M"].cmc.values[_c]; _p = _m["huber"].predict(_m["X"][_c].values)
K = float(np.std(_p) / np.std(_y)); log(f"de-attenuation factor K = sd(pred)/sd(actual) = {K:.2f}")
CARD = float(LINES.loc["draw", "b"]) if "draw" in LINES.index else CARD
log(f"price of one card from pure draw spells (Divination -> Concentrate slope): {CARD:.2f} mana")
def anchor_price(atom, mag, restricted=False):
    key = atom + ("|restricted" if restricted and atom in ("destroy_creature", "exile_creature", "dmg_creature") else "")
    if key in LINE_ATOMS and key in LINES.index:
        L = LINES.loc[key]; return max(L.a + L.b * mag, 0.5), max(L.a_eff + L.b * mag, 0.5), "line"
    g = ANCH[(ANCH.atom == key) & (ANCH.n >= 2)]
    if len(g):
        r = g.iloc[(g.mag - mag).abs().argsort().iloc[0]]
        scale = min(1.0, mag / r.mag) if r.mag > 0 else 1.0     # smaller effect than any pure spell: scale down
        return r.fair * scale, r.efficient * scale, "anchor"
    return None
DRAWBACKS = {"discard_self", "life_loss_self", "opp_lifegain", "each_player_loses", "bounce_own", "pay_or_sac", "draw_each_player", "mill_opp_self"}
def rider_price(atom, mag, table):
    if atom == "opp_draw": return -CARD * float(mag)          # a card for the opponent
    if atom == "discard_self": return -0.75 * CARD * float(mag)   # you pick the worst card: 3/4 of a card each
    if atom in DRAWBACKS: return min(_rider_price(atom, mag, table), 0.0)
    return _rider_price(atom, mag, table)
def _rider_price(atom, mag, table):
    extra = max(float(mag) - 1, 0); extra = np.log1p(extra) if atom in LOGMAG else extra
    pa, pe = table.get(f"a_{atom}_any"), table.get(f"a_{atom}_extra", 0.0)
    if pa is None:
        pa, pe = CR.get(f"a_{atom}_any", 0.0) * FALLBACK, CR.get(f"a_{atom}_extra", 0.0) * FALLBACK
    return max((pa + (pe or 0) * extra) / K, -CARD)
def anchored_value(a, modes, n_choose):
    """(fair, efficient, main atom, how) for one trigger."""
    def one(d):
        restricted = "removal_restricted" in d
        items = [(k, v) for k, v in d.items() if k != "removal_restricted"]
        if not items: return 0.0, 0.0, "", ""
        best, best_floor = None, None
        for k, v in items:
            ap = anchor_price(k, v, restricted)
            if ap is None: ap = (1.0 + max(rider_price(k, v, SP), 0), 1.0 + max(rider_price(k, v, SPF), 0), "floor")
            riders = [rider_price(k2, v2, SP) for k2, v2 in items if k2 != k]
            ridersf = [rider_price(k2, v2, SPF) for k2, v2 in items if k2 != k]
            cand = (ap[0] + sum(riders), ap[1] + sum(ridersf), k, ap[2])
            if ap[2] == "floor":   # unanchored main effect: only used when nothing on the trigger has an anchor
                if best_floor is None or cand[0] + cand[1] > best_floor[0] + best_floor[1]: best_floor = cand
            elif best is None or cand[0] + cand[1] > best[0] + best[1]: best = cand
        return best or best_floor
    f, e, main, how = one(a) if a else (0.0, 0.0, "", "")
    if modes:
        mv = sorted((one(m) for m in modes), key=lambda t: -(t[0] + t[1]))
        k = max(1, n_choose or 1)
        f += sum(t[0] for t in mv[:k]) + 0.25 * sum(t[0] for t in mv[k:k + 2])
        e += sum(t[1] for t in mv[:k]) + 0.25 * sum(t[1] for t in mv[k:k + 2])
        main = main or mv[0][2]; how = how or "modal"
    return max(f, 0.0), max(e, 0.0), main, how

# ------------------------------------------------------------------ Modern decklists
decks = []
for f in glob.glob(str(ROOT / "data/raw/mtgo/modern-*.json")):
    d = json.loads(open(f).read())
    for dl in d.get("decklists", []):
        main = collections.Counter()
        for c in dl.get("main_deck", []): main[c["card_attributes"]["card_name"]] += int(c["qty"])
        side = collections.Counter()
        for c in dl.get("sideboard_deck", []): side[c["card_attributes"]["card_name"]] += int(c["qty"])
        if sum(main.values()) >= 40: decks.append((main, side))
BLINKERS = {"Phelia, Exuberant Shepherd", "Flickerwisp", "Ephemerate", "Restoration Angel", "Soulherder", "Emiel the Blessed", "Charming Prince"}
blink_decks = [(m, s) for m, s in decks if sum(m[b] for b in BLINKERS) >= 6]
log(f"\nModern decklists loaded: {len(decks)} (recent MTGO Challenges); blink decks (6+ blinkers): {len(blink_decks)}")
def share(name, ds, side=False):
    if not ds: return 0.0
    return float(np.mean([(m[name] > 0) or (side and s[name] > 0) for m, s in ds]))
def avg_copies(name, ds):
    v = [m[name] for m, s in ds if m[name] > 0]; return float(np.mean(v)) if v else 0.0

name_by_lower = {n.lower(): n for n in cards.name}
if blink_decks:
    cnt = collections.Counter()
    for m, s in blink_decks:
        for n in m: cnt[n] += 1
    log("most-played cards in blink decks: " + ", ".join(f"{n} {c/len(blink_decks):.0%}" for n, c in cnt.most_common(30)))
    # creature / planeswalker density for Overlord
    tl = cards.assign(front=cards.name.str.split(" // ").str[0]).drop_duplicates("front").set_index("front").type_line
    dens = [sum(q for n, q in m.items() if n in tl.index and re.search("Creature|Planeswalker", str(tl[n]).split(" // ")[0]) and not str(tl[n]).startswith("Land"))
            for m, s in blink_decks]
    A["deck_creatures"] = float(np.mean(dens))
    log(f"creature/planeswalker cards per blink main deck: {A['deck_creatures']:.1f}")

def p_hit_creature(mill=4, deck=60, crit=None, already=0.25):
    """Chance Overlord's 'mill 4, return a creature' finds one: in the 4 milled, or already in the graveyard."""
    crit = crit or A["deck_creatures"] * 0.8      # Avatars / cards already drawn removed
    miss = math.comb(int(deck - crit), mill) / math.comb(deck, mill)
    return 1 - miss * (1 - already)

# ------------------------------------------------------------------ per-card values
ESPER = set("WUB")
def castable_esper(r, alt):
    ci = set(r["colors"]) if r["colors"] is not None else set()
    cost = (r["mana_cost"] or "") or (list(r["face_costs"])[0] if r["face_costs"] is not None and len(r["face_costs"]) else "")
    if not cost: return ci <= ESPER
    for sym in re.findall(r"\{([^}]*)\}", cost):
        parts = sym.split("/")
        if any(p in "RG" for p in parts) and not any(p in "WUBP" or p.isdigit() for p in parts): return False
    return True

def body_value(p, power=None, toughness=None, table=None, intercept=None):
    table = table or CR; intercept = CR0 if intercept is None else intercept
    b = p["body"]
    if not b: return 0.0
    pw = b["power"] if power is None else power; tg = b["toughness"] if toughness is None else toughness
    v = intercept + table.get("era_23+", 0) + table.get("rar_uncommon", 0) + table.get("n_colors", 0)
    v += table.get("power", 0) * min(pw, 12) + table.get("toughness", 0) * min(tg, 12)
    for k, x in b.items():
        if k.startswith("kw_") and x: v += table.get(k, 0)
    v += table.get("ward_n", 0) * b.get("ward_n", 0)
    for k in ("n_static", "n_activated", "n_trigger", "death_trigger"):
        v += table.get("o_" + k, 0) * min(p["other"][k], 3)
    v += table.get("o_drawback", 0) * min(p["other"]["drawback"], 3)
    return max(v, 0.0)

def context_multiplier(name, a, modes, flags, text):
    """Expected share of the printed effect you actually get in a blink deck. Returns (mult, notes, extra_value)."""
    mult, notes, extra = 1.0, [], 0.0
    if "up to one" in text or "target" in text:
        if any(k in a for k in ("exile_creature", "destroy_creature", "bounce_creature", "exile_creature_until", "minus_pt", "dmg_creature", "edict", "tap_down", "stun")) and "you control" not in text:
            mult *= A["p_creature_target"]; notes.append(f"needs an enemy creature ({A['p_creature_target']:.0%})")
        elif any(k in a for k in ("removal_artench",)):
            mult *= A["p_artench_target"]; notes.append(f"needs an artifact/enchantment ({A['p_artench_target']:.0%})")
        elif any(k in a for k in ("removal_perm", "exile_perm_until", "bounce_perm")):
            mult *= A["p_nonland_target"]
    if any(k in a for k in ("counter_spell", "tuck_spell")) and flags.get("from_permanent", True):
        mult *= A["p_spell_target"]; notes.append(f"blinked at sorcery timing it rarely has a spell to hit ({A['p_spell_target']:.0%})")
    if "regrow_creature" in a or "reanimate" in a:
        ph = p_hit_creature(4 if "mill_self" in a else 0) if "mill_self" in a else 0.6
        notes.append(f"finds a creature card {ph:.0%} of the time")
        return mult, notes, ("regrow", ph)
    if "draw" in a and re.search(r"one or fewer cards in hand", text or ""):
        pass
    return mult, notes, extra

rows = []
for oid, r in cards.iterrows():
    p = parsed.get(oid)
    if p is None or not p["flags"]["has_etb"]: continue
    if not (r["mana_cost"] or "") and r["layout"] == "meld" and "Land" not in r["type_line"]: continue   # melded back face: not castable
    tl = r["type_line"].split(" // ")[0]
    if "Land" in tl and "Creature" not in tl: kind_land = True
    else: kind_land = False
    fl = p["flags"]
    a = dict(p["etb"]); modes = p["etb_modes"]
    if not a and not modes: continue
    # ---- value of one trigger
    v_sp, parts = value_of(a, modes, p["n_choose"], SP, SP0, CR)
    v_spf, _ = value_of(a, modes, p["n_choose"], SPF, SPF0, CRF)
    v_tax, _ = value_of(a, modes, p["n_choose"], CR, CR0, SP)
    v_taxf, _ = value_of(a, modes, p["n_choose"], CRF, CRF0, SPF)
    spell_equiv = max(REF_SPELL + v_sp, 0.0)
    spell_equiv_f = max(REF_SPELL_F + v_spf, 0.0)
    # context
    mult, notes, extra = context_multiplier(r["name"], a, modes, fl, p["etb_text"])
    ev_adj = 0.0
    if isinstance(extra, tuple) and extra[0] == "regrow":
        _ap = anchor_price("regrow_creature" if "regrow_creature" in a else "reanimate", 1)
        rv = (_ap[0] + _ap[1]) / 2
        ev_adj -= (1 - extra[1]) * rv
    if "one or fewer cards in hand" in p["text"] and "draw" in a:
        ev_adj += A["p_hand_le1"] * CARD
        notes.append(f"draws 2 instead of 1 {A['p_hand_le1']:.0%} of the time (+{A['p_hand_le1']*CARD:.2f})")
    if fl["etb_symmetric"]: notes.append("symmetric (opponent gets it too)")
    if re.search(r"discards? (?:a|one|two|three) cards? at random", p["etb_text"]):
        n_r = {"a": 1, "one": 1, "two": 2, "three": 3}[re.search(r"discards? (a|one|two|three) cards? at random", p["etb_text"]).group(1)]
        ev_adj -= 0.25 * CARD * n_r; notes.append(f"random discard of {n_r} (a full card each)")
    if fl.get("etb_sac_cost"): ev_adj -= 1.5; notes.append("you must sacrifice another creature (-1.5)")
    if re.search(r"each player discards", p["etb_text"]): ev_adj -= 0.75 * CARD; notes.append("each player discards: you lose a card too")
    if "greater power" in p["etb_text"]: mult *= 0.5; notes.append("target needs greater power (50%)")
    if "opp_draw" in a or any("opp_draw" in m for m in modes):
        notes.append("opponent draws a card (priced at -1.15 per card)")
    if re.search(r"that was dealt damage this turn|attacking or blocking|that attacked", p["etb_text"]):
        mult *= 0.35; notes.append("target must have been dealt damage / be in combat (35%)")
    if fl["etb_kicked_only"]: notes.append("trigger needs kicker/extra cost: blink re-trigger does nothing")
    cast_only = bool(fl["etb_needs_cast"]) and bool(re.search(r"spent to cast|you cast (?:it|name)|(?:it|name) was cast|was (?:evoked|warped|foretold|plotted)", p["etb_text"])) \
        and not re.search(r"graveyard|library|exile", p["etb_text"].split(",")[0])
    if fl["etb_conditional"] and not cast_only: notes.append("conditional trigger (intervening if): counted at 60%"); mult *= 0.6
    anc_f, anc_e, main_atom, how = anchored_value(a, modes, p["n_choose"])
    headline = (anc_f + anc_e) / 2          # pure-sorcery fair and efficient prices, averaged
    etb_ev = max((headline + ev_adj) * mult, 0.0)
    if fl.get("etb_pay"): etb_ev = max(etb_ev - fl["etb_pay"], 0.0); notes.append(f"trigger asks you to pay {fl['etb_pay']} more mana")
    retrigger = etb_ev
    if "{X}" in (r["mana_cost"] or "") and re.search(r"\bx\b", p["etb_text"]): fl["etb_x"] = 1
    if fl["etb_kicked_only"] or fl.get("etb_x"):
        retrigger = 0.0; notes.append("trigger depends on kicker / X: a blink re-trigger gets nothing")
        if fl["etb_kicked_only"]: etb_ev = 0.0
    elif re.search(r"until (?:name|this \w+) leaves the battlefield", p["etb_text"]) or re.search(r"return the exiled card|exiled cards? to the battlefield", p.get("ltb_text", "")):
        retrigger = 0.2 * etb_ev
        notes.append("O-ring style: a blink returns the old target, so re-triggering only swaps targets (20%)")
    elif cast_only:
        retrigger = 0.0; notes.append("trigger needs the card to be CAST (e.g. 'if {W}{W} was spent'): blink re-trigger gets nothing, blink only saves the body")
    elif fl["etb_needs_cast"]:
        etb_ev = retrigger = 0.0; notes.append("trigger needs it to enter from graveyard/library: never from a blink")
    # leaves-the-battlefield trigger fires on every blink
    ltb = 0.0
    if p.get("ltb_text"):
        la, _ = parse_atoms(p["ltb_text"])
        lv, _ = value_of(la, [], 0, SP, SP0, CR)
        ltb = -abs(lv) if re.search(r"owner|opponent|you discard|you lose|sacrifice", p["ltb_text"]) else lv
        ms = re.search(r"sacrifice (a|one|two|three|four) (?:creatures?|permanents?)", p["ltb_text"])
        if ms: ltb -= 1.5 * {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4}[ms.group(1)]
        if la: notes.append(f"leaves-the-battlefield trigger on each blink: {ltb:+.2f}")
    if fl["etb_sacrifice_self"]: notes.append("sacrifices itself unless...: blink resets it")
    # ---- trees ablation (creatures only)
    v_tree = np.nan
    if "Creature" in tl and p["body"]:
        m = models["creature"]; cols = m["cols"]
        X = m["X"]; M = m["M"]
        idx = M.index[M.oracle_id == oid]
        if len(idx):
            x = X.loc[idx[:1]].copy(); x0 = x.copy()
            for c in cols:
                if c.startswith("a_"): x0[c] = 0
            v_tree = float(np.mean([t.predict(x)[0] - t.predict(x0)[0] for t in m["trees"]]))
    # ---- cast modes and costs (mana equivalents)
    mv = r["cmc"]; modes_cost = [("hardcast", mv, "full creature/permanent")]
    alt = p["alt"]
    full_body = body_value(p)
    is_creature = "Creature" in tl
    if "warp" in alt: modes_cost.append(("warp", mana_value(alt["warp"][0])[0], "exiled at end step (recast later); blink keeps it"))
    if "impending" in alt: modes_cost.append(("impending", mana_value(alt["impending"][1])[0], f"not a creature for {alt['impending'][0]} turns; Ephemerate can't target"))
    if "evoke" in alt:
        ev = alt["evoke"][0]
        if ev.startswith("{"): modes_cost.append(("evoke", mana_value(ev)[0], "sacrificed on entry; blink in response keeps it"))
        else: modes_cost.append(("evoke(pitch)", CARD, f"0 mana + pitch a card ({ev.split(' from')[0].replace('exile ', '')}) ; blink in response keeps it"))
    if "dash" in alt: modes_cost.append(("dash", mana_value(alt["dash"][0])[0], "returns to hand at end step; blink keeps it"))
    if "blitz" in alt: modes_cost.append(("blitz", mana_value(alt["blitz"][0])[0], "sacrificed at end step (draws a card); blink keeps it"))
    if "prototype" in alt: modes_cost.append(("prototype", mana_value(alt["prototype"][0])[0], f"small {alt['prototype'][1]}/{alt['prototype'][2]}; blink returns the full card"))
    if "disguise" in alt or "morph" in alt: modes_cost.append(("face-down", 3, "face-down 2/2 for {3}; blink returns it face up and the ETB triggers"))
    if "unearth" in alt: modes_cost.append(("unearth", mana_value(alt["unearth"][0])[0], "from graveyard; exiled at end step; blink keeps it"))
    addc = p.get("additional_cost", 0)
    if addc:
        add = addc if addc > 0 else CARD
        modes_cost = [(m, c + add, note + f" (+{add:.1f} additional cost)") for m, c, note in modes_cost]
    best = min(modes_cost, key=lambda t: t[1])
    mode, cost, mode_note = best
    hard_cost = (r["mana_cost"] or "") or (list(r["face_costs"])[0] if r["face_costs"] is not None and len(r["face_costs"]) else "")
    mode_cost_str = {"warp": lambda: alt["warp"][0], "impending": lambda: alt["impending"][1], "dash": lambda: alt["dash"][0],
                     "blitz": lambda: alt["blitz"][0], "prototype": lambda: alt["prototype"][0], "unearth": lambda: alt["unearth"][0],
                     "evoke": lambda: alt["evoke"][0], "face-down": lambda: "{3}",
                     "evoke(pitch)": lambda: "pitch:" + (re.search(r"(white|blue|black|red|green)", alt["evoke"][0]) or re.search("(.*)", "")).group(1)
                     }.get(mode, lambda: hard_cost)()
    mode_cost_str = mode_cost_str.lower() if mode_cost_str.startswith("pitch:") else mode_cost_str.upper()
    # body you get in the cheap mode without a blink (mana value of the temporary/smaller body)
    if mode == "hardcast": body_mode = full_body; residual = 0.0
    elif mode == "warp": body_mode = A["temp_body_share"] * full_body; residual = A["warp_recast_share"] * CARD
    elif mode == "impending": body_mode = A["impending_body_share"] * full_body; residual = 0.0
    elif mode.startswith("evoke"): body_mode = 0.0; residual = 0.0
    elif mode == "dash": body_mode = A["temp_body_share"] * full_body; residual = CARD * 0.8
    elif mode == "blitz": body_mode = A["temp_body_share"] * full_body; residual = CARD
    elif mode == "prototype":
        body_mode = body_value(p, float(alt["prototype"][1]), float(alt["prototype"][2])); residual = 0.0
    elif mode == "face-down": body_mode = body_value({"body": {"power": 2, "toughness": 2}, "other": {k: 0 for k in p["other"]}}); residual = 0.0
    elif mode == "unearth": body_mode = A["temp_body_share"] * full_body; residual = 0.0
    else: body_mode = full_body; residual = 0.0
    etb_on_cast = etb_ev if not (mode == "face-down") else 0.0   # face-down: no ETB until blinked/turned up
    if fl["etb_sacrifice_self"]:   # "sacrifice it unless it escaped": each blink re-triggers the sacrifice too
        body_mode = 0.0; full_body_kept = 0.0
        notes.append("its own 'sacrifice unless' trigger fires again on every blink: body is never kept")
    else:
        full_body_kept = full_body
    no_blink_value = etb_on_cast + body_mode + residual
    one_blink_gain = retrigger + ltb + max(full_body_kept - body_mode, 0) - (residual if mode in ("warp", "dash", "blitz") else 0.0)
    # who can blink it in the cheap mode
    perm_nonland = "Land" not in tl
    eph = is_creature and mode != "impending"
    rows.append(dict(
        name=r["name"], type=tl, mana_cost=r["mana_cost"], mv=mv, colors="".join(r["colors"]) if r["colors"] is not None else "",
        rarity=r["rarity"], first_release=r["first_release"],
        etb_text=p["etb_text"].strip()[:220],
        atoms="; ".join(f"{k}={v:g}" for k, v in a.items()) + (f" | modes={len(modes)}" if modes else ""),
        etb_anchor_fair=round(anc_f, 2), etb_anchor_efficient=round(anc_e, 2), main_effect=main_atom, priced_by=how,
        etb_regression_spell=round(spell_equiv, 2), etb_regression_frontier=round(spell_equiv_f, 2), etb_headline=round(headline, 2),
        etb_creature_tax=round(v_tax, 2), etb_tax_frontier=round(v_taxf, 2), etb_tree_ablation=round(v_tree, 2) if v_tree == v_tree else np.nan,
        etb_ev=round(etb_ev, 2), context=" ; ".join(notes),
        full_body=round(full_body, 2), cheapest_mode=mode, cheapest_cost=round(cost, 2), mode_note=mode_note,
        mode_cost_str=mode_cost_str, hard_cost_str=hard_cost,
        mdfc_land=bool(r["layout"] == "modal_dfc" and "Land" in r["type_line"].split(" // ")[-1]), color_identity="".join(r["color_identity"]) if r["color_identity"] is not None else "",
        body_in_mode=round(body_mode, 2),
        no_blink_value=round(no_blink_value, 2), no_blink_surplus=round(no_blink_value - cost, 2),
        etb_per_mana=round(etb_ev / max(cost, 0.5), 2),
        one_blink_gain=round(one_blink_gain, 2), two_blink_total=round(no_blink_value + one_blink_gain + retrigger, 2),
        blink_retrigger=round(retrigger, 2), cast_only_trigger=cast_only,
        blink_surplus=round(no_blink_value + one_blink_gain - cost, 2),
        cast_ratio=round(no_blink_value / max(cost, 0.5), 2),
        blink_efficiency=round((no_blink_value + one_blink_gain) / (max(cost, 0.5) + A["blink_cost"]), 2),
        ephemerate_ok=eph, phelia_ok=perm_nonland, flickerwisp_ok=True,
        esper_castable=castable_esper(r, alt), is_land=kind_land,
        etb_or_attack=bool(fl["etb_or_attack"]), needs_cast=bool(fl["etb_needs_cast"]), kicked_only=bool(fl["etb_kicked_only"]),
        modern_play=round(share(r["name"].split(" // ")[0], decks), 3), blink_deck_play=round(share(r["name"].split(" // ")[0], blink_decks, side=True), 3),
        blink_deck_copies=round(avg_copies(r["name"].split(" // ")[0], blink_decks), 2),
    ))

df = pd.DataFrame(rows)
traps = df[(df.cast_only_trigger | (df.needs_cast & ~df.cast_only_trigger)) & df.esper_castable & (df.cheapest_cost <= 3)]
df = df[~(df.needs_cast & ~df.cast_only_trigger)]
df.sort_values("blink_efficiency", ascending=False).to_csv(OUT / "etb_values.csv", index=False)
log(f"\nModern-legal permanents with their own ETB trigger: {len(df)}")
log("agreement between value lenses (Spearman rank correlation with the headline):  " + ", ".join(
    f"{c} {df.etb_headline.corr(df[c], method='spearman'):.2f}" for c in ["etb_regression_spell", "etb_regression_frontier", "etb_creature_tax", "etb_tree_ablation"]))

# ------------------------------------------------------------------ reporting
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 200)
def table(t, cols, title, n=30):
    log(f"\n{title}"); log(t[cols].head(n).to_string(index=False))

anchors = ["Quantum Riddler", "Overlord of the Balemurk", "Solitude", "Subtlety", "Endurance", "Mulldrifter", "Wall of Omens",
           "Ravenous Chupacabra", "Man-o'-War", "Gravedigger", "Eternal Witness", "Skyclave Apparition", "Archon of Cruelty",
           "Flickerwisp", "Orcish Bowmasters", "Thraben Inspector", "Ice-Fang Coatl", "Recruiter of the Guard", "Stoneforge Mystic",
           "Atraxa, Grand Unifier", "Grief", "Emry, Lurker of the Loch", "Spell Queller", "Omnath, Locus of Creation"]
an = df[df.name.isin(anchors)].sort_values("etb_ev", ascending=False)
table(an, ["name", "atoms", "etb_anchor_fair", "etb_anchor_efficient", "etb_regression_spell", "etb_creature_tax", "etb_tree_ablation", "etb_ev", "cheapest_mode", "cheapest_cost",
           "no_blink_surplus", "one_blink_gain", "blink_surplus", "blink_deck_play"], "ANCHOR CARDS: value of one trigger by each lens (mana)", 40)

pool = df[(df.esper_castable) & (~df.is_land) & (~df.kicked_only)]
table(pool.sort_values("blink_efficiency", ascending=False),
      ["name", "mana_cost", "cheapest_mode", "cheapest_cost", "etb_ev", "full_body", "cast_ratio", "one_blink_gain", "blink_efficiency", "ephemerate_ok", "blink_deck_play", "modern_play"],
      "ESPER-CASTABLE: blink efficiency = (value of cast + value of one blink) / (cost + cost of a blink)", 50)
cheap = pool[pool.cheapest_cost <= 2.5]
table(cheap.sort_values("one_blink_gain", ascending=False),
      ["name", "mana_cost", "cheapest_mode", "cheapest_cost", "etb_ev", "full_body", "body_in_mode", "one_blink_gain", "blink_surplus", "ephemerate_ok", "blink_deck_play", "context"],
      "CASTABLE FOR <=2 MANA-EQUIVALENT: value one blink adds", 40)
alt = pool[pool.cheapest_mode != "hardcast"]
table(alt.sort_values("blink_surplus", ascending=False),
      ["name", "mana_cost", "cheapest_mode", "cheapest_cost", "etb_ev", "full_body", "one_blink_gain", "blink_surplus", "ephemerate_ok", "blink_deck_play", "modern_play", "mode_note"],
      "ALTERNATIVE-COST CARDS (Riddler/Overlord family)", 40)
unt = pool[(pool.blink_deck_play < 0.05) & (pool.cheapest_cost <= 3)]
table(unt.sort_values("blink_efficiency", ascending=False),
      ["name", "mana_cost", "cheapest_mode", "cheapest_cost", "etb_ev", "cast_ratio", "one_blink_gain", "blink_efficiency", "ephemerate_ok", "modern_play", "context"],
      "UNDER-PLAYED IN BLINK (<5% of blink decks), cost <=3", 40)
table(traps.sort_values("etb_headline", ascending=False), ["name", "mana_cost", "cheapest_mode", "cheapest_cost", "etb_headline", "blink_retrigger", "one_blink_gain", "context"],
      "TRAPS: look like blink targets but the trigger needs the card to be cast / enter from elsewhere", 25)
json.dump(A, open(OUT / "assumptions.json", "w"), indent=1)
