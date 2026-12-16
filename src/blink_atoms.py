"""Effect atoms: turn a card's rules text into priced building blocks.

Used by the Esper Blink study (31_effect_prices.py, 32_blink_value.py). The same extractor reads the whole text of
an instant/sorcery and the effect half of an enters-the-battlefield (ETB) trigger, so one price list covers both.

parse_card(row) -> dict with
  body     : power / toughness / keyword flags (creatures)
  etb      : atoms found in the card's own ETB trigger(s) ("When this creature enters, ...")
  spell    : atoms found in an instant/sorcery's text
  other    : counts of the card's other abilities (activated, triggered, static) and drawbacks
  alt      : alternative ways to cast it (evoke, warp, impending, dash, ...) and their costs
  flags    : ETB details that matter for blinking (needs-cast, kicker-only, enters-or-attacks, ...)
  coverage : share of the effect text the atoms explain (used to pick clean training cards)
"""
import re

WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "x": 2, "that many": 2, "twice": 2}
NUM = r"(a|an|one|two|three|four|five|six|seven|eight|nine|ten|x|\d+)"
def num(s):
    s = (s or "").lower().strip()
    return int(s) if s.isdigit() else WORDS.get(s, 1)

KEYWORDS = ["flying", "first strike", "double strike", "deathtouch", "lifelink", "vigilance", "trample", "haste",
            "reach", "menace", "hexproof", "indestructible", "flash", "defender", "prowess", "shroud", "ward",
            "protection", "can't block", "skulk", "intimidate", "fear", "shadow", "flanking", "persist", "undying",
            "exalted", "infect", "wither", "toxic", "afflict", "annihilator", "changeling", "convoke", "delve",
            "affinity", "improvise", "cascade", "storm", "split second", "landwalk"]

ALT_PATTERNS = {   # alternative casting modes that a blink converts into the full creature
    "evoke":     r"^evoke(?:—| )(.*?)(?:\(|$)",
    "warp":      r"^warp (\{[^ ]*\})",
    "impending": r"^impending (\d+)—(\{[^ ]*\})",
    "dash":      r"^dash (\{[^ ]*\})",
    "blitz":     r"^blitz(?:—| )(\{[^ ]*\})",
    "prototype": r"^prototype (\{[^ ]*\}) — (\d+)/(\d+)",
    "unearth":   r"^unearth (\{[^ ]*\})",
    "disguise":  r"^disguise (\{[^ ]*\})",
    "morph":     r"^(?:mega)?morph (\{[^ ]*\})",
    "bestow":    r"^bestow (\{[^ ]*\})",
    "emerge":    r"^emerge (\{[^ ]*\})",
    "plot":      r"^plot (\{[^ ]*\})",
    "foretell":  r"^foretell (\{[^ ]*\})",
    "mutate":    r"^mutate (\{[^ ]*\})",
    "escape":    r"^escape—(\{[^ ]*\})",
    "sneak":     r"^sneak (\{[^ ]*\})",
}

def mana_value(cost):
    """{1}{U} -> (mv, pips). Hybrid/phyrexian count 1. X counts 0."""
    mv, pips = 0, 0
    for sym in re.findall(r"\{([^}]*)\}", cost or ""):
        if sym.isdigit(): mv += int(sym)
        elif sym in ("X", "Y"): pass
        else: mv += 1; pips += 1
    return mv, pips

# ---------------------------------------------------------------- atoms
# Each entry: name, regex, magnitude function (match -> number). Magnitude 1 = indicator.
def g(i, default=1):
    return lambda m: num(m.group(i)) if m.group(i) else default

ATOMS = [
    # card flow
    ("loot",           r"\bdraws? (a|one|two|three|\w+) cards?,? (?:and |then )?(?:then )?discards? (a|one|two|three) cards?", lambda m: (num(m.group(1)), num(m.group(2)))),
    ("rummage",        r"\bdiscards? (a|one|two|three|up to two|up to three|any number of) cards?(?:,| and)? (?:then|if you do,) draws? (a|one|two|three|that many) cards?", lambda m: (num(m.group(2).replace("that many", m.group(1).replace("up to ", "").replace("any number of", "two"))), num(m.group(1).replace("up to ", "").replace("any number of", "two")))),
    ("draw",           r"\b(?<!opponent )(?<!each player )draws? (a|an|one|two|three|four|five|six|seven|x|\d+) (?:additional )?cards?", g(1)),
    ("draw_each_player", r"\beach player draws (a|one|two|three) cards?", g(1)),
    ("discard_self",   r"\b(?<!opponent )(?<!player )discards? (a|one|two|three) cards?(?! from)", g(1)),
    ("handattack_choice", r"reveals? (?:their|his or her) hand\. you (?:choose|may choose) (?:a|an|up to one) ", lambda m: 1),
    ("discard_opp",    r"\b(?:target|each) (?:opponent|player) discards? (a|one|two|three) cards?", g(1)),
    ("scry",           r"\bscry (\d+|x)", g(1)),
    ("surveil",        r"\bsurveil (\d+|x)", g(1)),
    ("mill_opp",       r"\b(?:target|each) (?:opponent|player) mills? (\w+) cards?", g(1)),
    ("mill_self",      r"(?<!opponent )(?<!player )\bmills? (\w+) cards?", g(1)),
    ("dig",            r"look at the top (\w+) cards? of your library[^.]*\.(?:[^.]*\.)?[^.]*?(?:put|reveal) (?:one|a card|up to one|any number|a \w+ card|an? [a-z ]*?card|two|that card) [^.]*?(?:into your hand|from among them)", g(1)),
    ("reveal_take",    r"reveal the top (\w+) cards? of your library[^.]*\.[^.]*?(?:put|into your hand)", g(1)),
    ("impulse_play",   r"exile the top (?:(\w+) )?cards? of your library\.[^.]*?(?:you may (?:play|cast))", g(1)),
    # graveyard -> hand / battlefield
    ("reanimate",      r"return (?:target|up to one target|a|another target|up to one other target)? ?[^.]*?creature card[^.]*?from (?:your|a|target player's) graveyard to the battlefield", lambda m: 1),
    ("regrow_creature", r"return (?:target|up to one target|a|another target|up to one other target|up to (?:two|three) target)? ?[^.]*?creature (?:card|or planeswalker card)[^.]*?from your graveyard to your hand", lambda m: 1),
    ("regrow_any",     r"return (?:target|up to one target|a|another target|up to (?:two|three) target)? ?(?:permanent |nonland |nonland permanent |artifact |enchantment |instant or sorcery |instant |sorcery |land |historic )?cards? (?:with [^.]*? )?from your graveyard to your hand", lambda m: 1),
    ("regrow_land_bf", r"return (?:target|up to one target|a) land card from your graveyard to the battlefield", lambda m: 1),
    # tutors / ramp
    ("tutor_land_bf",  r"search your library for (?:up to (\w+) |a |an )?(?:basic |snow |\w+ or \w+ |plains |island |swamp |mountain |forest )*land cards?[^.]*?onto the battlefield", g(1)),
    ("tutor_land_hand", r"search your library for (?:up to (\w+) |a |an )?(?:basic |\w+ or \w+ |plains |island |swamp |mountain |forest )*land cards?[^.]*?into your hand", g(1)),
    ("tutor_any",      r"search your library for a card(?:,| and)[^.]*?(?:into your hand|on top)", lambda m: 1),
    ("tutor_restricted", r"search your library for (?:a|an|up to one) (?!card\b)(?![a-z ]*land card)[^.]*?card[^.]*?(?:into your hand|onto the battlefield)", lambda m: 1),
    ("land_from_hand", r"put (?:a|up to one|up to two) (?:basic )?land cards? from your hand onto the battlefield", lambda m: 1),
    ("add_mana",       r"\badd ((?:\{[wubrgcs]\})+)", lambda m: len(re.findall(r"\{", m.group(1)))),
    ("add_mana_any",   r"\badd (one|two|three) mana of any (?:one )?colou?r", g(1)),
    ("treasure",       r"create (a|an|one|two|three|x|\w+) (?:tapped )?(?:treasure|powerstone|gold) tokens?", g(1)),
    ("untap_lands",    r"untap (?:up to )?(\w+) (?:target )?lands?", g(1)),
    # removal
    ("exile_creature_until", r"exile (?:up to one )?(?:other )?(?:another )?target (?:non\w+ )?creature[^.]*?until (?:name|this \w+) leaves the battlefield", lambda m: 1),
    ("exile_perm_until", r"exile (?:up to one )?(?:other )?(?:another )?target (?:nonland|nontoken|nonland, nontoken|artifact or enchantment|artifact|enchantment)[^.]*?(?:permanent|artifact|enchantment)?[^.]*?until (?:name|this \w+) leaves the battlefield", lambda m: 1),
    ("destroy_creature", r"destroy (?:up to one )?(?:other |another )?target (non\w+ |tapped |attacking |blocking |untapped |attacking or blocking |green or white |\w+ )?creature(?! card)(?: an opponent controls| you don't control)?", lambda m: 1),
    ("exile_creature", r"exile (?:up to one )?(?:other |another )?target (non\w+ |tapped |attacking |blocking |\w+ )?creature(?! card)(?![^.]*until)(?![^.]*\. (?:at the beginning of the next end step, )?return)(?: an opponent controls| you don't control)?", lambda m: 1),
    ("removal_perm",   r"(?:destroy|exile) (?:up to one )?(?:other |another )?target (?:nonland|nonland, nontoken|nontoken|nonenchantment|noncreature)[, ]*(?:nontoken )?permanent(?![^.]*until)", lambda m: 1),
    ("removal_artench", r"(?:destroy|exile) (?:up to one )?target (?:noncreature )?(?:artifact|enchantment|artifact or enchantment|artifact, enchantment, or planeswalker|creature or planeswalker|planeswalker)(?! card)(?![^.]*until)", lambda m: 1),
    ("edict",          r"(?:target|each) (?:opponent|player) sacrifices (?:a|an|one|two) (?:nontoken |attacking |untapped )?(?:creature|nonland permanent|permanent|creature or planeswalker|artifact|enchantment)", lambda m: 1),
    ("bounce_creature", r"return (?:up to one |up to two |another |up to one other )?target (?:non\w+ )?(?:creature|creatures)[^.]*?to (?:its|their) owners?'? ?s?'? hands?", lambda m: 1),
    ("bounce_perm",    r"return (?:up to one |another )?target (?:spell or )?(?:nonland permanent|permanent|artifact or enchantment|artifact|enchantment|spell)[^.]*?to (?:its|their) owners?'? ?s?'? hands?", lambda m: 1),
    ("counter_spell",  r"(?:counter|exile) (?:up to one )?target (?:\w+ )?(?:spell|creature spell|noncreature spell|instant or sorcery spell|activated or triggered ability)", lambda m: 1),
    ("tuck_spell",     r"choose up to one target creature spell or planeswalker spell\. its owner puts it", lambda m: 1),
    ("tap_down",       r"tap (?:up to (\w+) )?target (?:\w+ )?(?:creatures?|permanents?|artifacts? or creatures?)", g(1)),
    ("stun",           r"put (?:a|two) stun counters? on|(?:doesn't|don't) untap during (?:its|their) controllers?'? ?s?'? next untap steps?", lambda m: 1),
    ("minus_pt",       r"(?:(?:up to one )?target creature(?: an opponent controls| you don't control)? )?gets? -(\d+|x)/-(?:[1-9]\d*|x)(?: until end of turn)?", g(1)),
    ("fight",          r"\bfights? (?:target|up to one target|another target)", lambda m: 1),
    ("gain_control",   r"gain control of (?:target|up to one target)", lambda m: 1),
    # damage / life
    ("dmg_any",        r"deals? (\d+|x) damage (?:divided as you choose among (?:one, two, or three|any number of) targets|to any target|to any one target|to target creature or planeswalker|to target creature or player|to target player or planeswalker)", g(1)),
    ("dmg_creature",   r"deals? (\d+|x) damage (?:divided as you choose among any number of target creatures|to (?:up to one )?(?:another )?target (?:creature|attacking or blocking creature|creature an opponent controls|creature you don't control))", g(1)),
    ("dmg_sweep",      r"deals? (\d+|x) damage to each (?:other )?(?:creature|opponent and each creature|creature and each|creature your opponents control|creature you don't control)", g(1)),
    ("dmg_face",       r"deals? (\d+|x) damage to (?:each opponent|target opponent|target player|that player|any opponent)", g(1)),
    ("drain",          r"(?:each opponent|target opponent|target player|defending player|that player)[^.]*?\bloses? (\d+|x) life", g(1)),
    ("opp_lifegain",   r"(?:its|that creature's|that permanent's|their) controller gains (?:\d+ )?life", lambda m: 1),
    ("flicker",        r"exile (?:up to (?:one|two) )?(?:another|other|up to one other)? ?target (?:nontoken |non-\w+ |non\w+ )?(?:creature|permanent|nonland permanent|artifact or creature|creatures|permanents|artifact|creature or artifact)[^.]*?(?:\. |, then )(?:at the beginning of (?:the|your) next end step, )?return (?:that card|it|those cards|that creature|them|the exiled card)", lambda m: 1),
    ("lifegain",       r"(?<!opponent )\bgains? (\d+|x) life", g(1)),
    ("life_loss_self", r"(?:^|\. |and |, )(?:you )?lose (\d+) life", g(1)),
    ("each_player_loses", r"each player loses (\d+) life", g(1)),
    ("cant_block",     r"target creature can't block this turn|target creature an opponent controls can't block", lambda m: 1),
    ("lander",         r"create (a|two) (?:tapped )?lander tokens?", g(1)),
    ("bounce_own",     r"return (?:a|another) (?:land|creature|permanent|nonland permanent|artifact|creature or land) you control to its owner's hand", lambda m: 1),
    ("pay_or_sac",     r"sacrifice (?:it|name) unless you (?:pay|discard|sacrifice|return)", lambda m: 1),
    # bodies / boards
    ("token_body",     r"create (a|an|one|two|three|four|five|x|\w+) (?:tapped )?(?:and attacking )?(\d+)/(\d+)[^.]*?creature tokens?", lambda m: num(m.group(1)) * (int(m.group(2)) + int(m.group(3))) / 2),
    ("token_copy",     r"create (?:a|one) tokens? that's a copy", lambda m: 1),
    ("clue",           r"\binvestigate(?: (twice))?|create (?:a|two) clue tokens?", lambda m: 2 if m.group(1) else 1),
    ("food",           r"create (a|two|three) food tokens?", g(1)),
    ("blood",          r"create (a|two) blood tokens?", g(1)),
    ("map",            r"create (a|two) map tokens?", g(1)),
    ("counters",       r"put (a|one|two|three|four|five|x|\w+) \+1/\+1 counters? on|\b(?:support|bolster|earthbend|endures?|adapt|fabricate) (\d+|x)", lambda m: num(m.group(1) or m.group(2))),
    ("pump_eot",       r"gets? \+(\d+|x)/\+(?:\d+|x) until end of turn", g(1)),
    ("explore",        r"\bexplores?\b", lambda m: 1),
    ("connive",        r"\bconnives?\b", lambda m: 1),
    ("amass",          r"\bamass (?:\w+ )?(\d+)", g(1)),
    ("incubate",       r"\bincubate (\d+|x)", g(1)),
    ("proliferate",    r"\bproliferate\b", lambda m: 1),
    ("energy",         r"you get ((?:\{e\})+)", lambda m: len(re.findall(r"\{e\}", m.group(1)))),
    ("discover",       r"\bdiscover (\d+)", g(1)),
    ("free_cast",      r"cast (?:it|that card|a spell|target [^.]*?card|[^.]*?) without paying its mana cost", lambda m: 1),
    ("manifest",       r"\bmanifest(?: dread)?\b", lambda m: 1),
    ("gy_hate",        r"(?:exile (?:a|one|two) cards? from (?:a|an opponent's) graveyard|exile (?:target player's|each opponent's|all cards from target player's|all graveyards|each player's) graveyards?|exile (?:up to (?:one|two|three|four|five) )?target cards? from (?:a single |an opponent's )?graveyards?|puts all the cards from their graveyard on the bottom)", lambda m: 1),
    ("ring",           r"the ring tempts you", lambda m: 1),
    ("venture",        r"venture into the dungeon|you take the initiative", lambda m: 1),
    ("copy_perm",      r"enter as a copy of|enters as a copy of", lambda m: 1),
]
ATOMS = [(n, re.compile(p), f) for n, p, f in ATOMS]
ATOM_NAMES = [n for n, _, _ in ATOMS]
# loot / rummage already include the draw and discard words
SUPPRESS = {"loot": ("draw", "discard_self"), "rummage": ("draw", "discard_self"),
            "exile_creature_until": ("exile_creature",), "pay_or_sac": ("discard_self",), "exile_perm_until": ("removal_perm", "removal_artench"),
            "tuck_spell": ("counter_spell",), "flicker": ("exile_creature", "removal_perm", "removal_artench"), "draw_each_player": ("draw",), "handattack_choice": ("discard_opp",)}
RESTRICT_WORDS = re.compile(r"(with greater power|with (?:mana value|power|toughness|converted)|non\w+ creature|tapped creature|attacking|blocking|"
                            r"that dealt damage|with flying|without flying|that's|token creature|mana value \d or less)")

def atoms(text):
    """Return ({atom: magnitude}, coverage) for an effect text (already lowercased, name replaced)."""
    out, spans = {}, []
    for name, rx, f in ATOMS:
        for m in rx.finditer(text):
            if any(a <= m.start() < b for a, b in spans if name not in ("counters", "lifegain", "draw", "flicker")):
                continue
            try: v = f(m)
            except Exception: v = 1
            if isinstance(v, tuple):
                o = out.get(name, (0, 0)); out[name] = (o[0] + v[0], o[1] + v[1])
            else:
                out[name] = out.get(name, 0) + v
            spans.append((m.start(), m.end()))
            if name.startswith(("destroy_creature", "exile_creature", "dmg_creature")) and RESTRICT_WORDS.search(text[m.start():m.end() + 60]):
                out["removal_restricted"] = 1
            if name in ("destroy_creature", "exile_creature") and m.lastindex and m.group(1) and m.group(1).strip() not in ("another", "other", "up to one"):
                out["removal_restricted"] = 1     # "target black creature", "target Human creature", "target tapped creature"
            if name in ("destroy_creature", "exile_creature", "bounce_creature", "bounce_perm", "removal_perm", "removal_artench", "tap_down") \
                    and re.search(r"(?:up to )?(two|three) (?:other )?target", text[max(0, m.start() - 5):m.end()]):
                out[name] = out.get(name, 0) + num(re.search(r"(two|three) (?:other )?target", text[max(0, m.start() - 5):m.end()]).group(1)) - 1
    # whose effect is it? look back to the start of the sentence
    OPP = re.compile(r"(target|each) opponent|target player|defending player|that player|its controller|their choice")
    for m in re.finditer(r"\b(discards?|mills?|gains?|draws?) (a|an|one|two|three|four|\d+) (cards?|life)", text):
        pre = text[max(text.rfind(". ", 0, m.start()), 0):m.start()]
        if OPP.search(pre) and not re.search(r"\byou\b", pre[OPP.search(pre).end():]):
            src = {"discard": "discard_self", "mill": "mill_self", "gain": "lifegain", "draw": "draw"}[m.group(1).rstrip("s")]
            dst = {"discard_self": "discard_opp", "mill_self": "mill_opp", "lifegain": "opp_lifegain", "draw": "opp_draw"}[src]
            if src in out:
                out[src] -= num(m.group(2)) if src != "lifegain" else num(m.group(2))
                if out[src] <= 0: out.pop(src)
                out[dst] = out.get(dst, 0) + (num(m.group(2)) if dst != "opp_lifegain" else 1)
    mb = re.search(r"put (a|one|two|three) cards? from your hand on top", text)    # Brainstorm-style give-back
    if mb and "draw" in out: out["draw"] = max(out["draw"] - num(mb.group(1)), 1)
    for k in ("loot", "rummage"):             # split into its parts: draw N + discard M
        if k in out and isinstance(out[k], tuple):
            dn, dm = out.pop(k)
            out["_draw"] = out.get("_draw", 0) + dn; out["_discard"] = out.get("_discard", 0) + dm
    for k, vs in SUPPRESS.items():
        if k in out:
            for v in vs: out.pop(v, None)
    if "_draw" in out:
        out.pop("draw", None); out.pop("discard_self", None)
        out["draw"] = out.pop("_draw"); out["discard_self"] = out.pop("_discard")
    if re.search(r"(?<!controller )\byou gain life equal to", text): out["lifegain"] = out.get("lifegain", 0) + 2
    # coverage: matched characters / meaningful characters
    covered = sum(b - a for a, b in merge(spans))
    core = len(re.sub(r"\b(you may|then|and|if you do|up to one|that|it|the|a|of|this way|shuffle\.?|reveal it)\b|[^a-z0-9]", "", text))
    coverage = min(1.0, covered / max(1, core * 1.0) * 1.0) if core else 1.0
    if re.match(r"^choose [a-z ]+ —\s*$", text.strip()): coverage = 1.0
    return out, coverage

def merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], b))
        else: out.append((a, b))
    return out

# ---------------------------------------------------------------- card parsing
SELF_REF = r"(?:name|this (?:creature|enchantment|artifact|permanent|land|vehicle|aura|equipment|siege|spacecraft|class|case|saga|planeswalker|battle))"
ETB_RX = re.compile(r"^when(?:ever)? " + SELF_REF + r"(?: or another [^,]*?)? (?:enters|is turned face up or enters)(?P<rest>[^,]*),\s*(?P<eff>.*)$")
ETB_OR_ATTACK = re.compile(r"enters or attacks|attacks or enters")
REMINDER = re.compile(r"\([^)]*\)")

def clean(text, name):
    t = REMINDER.sub("", text or "")
    short = name.split(" // ")[0]
    for n in {name, short, short.split(",")[0]}:
        if len(n) > 2: t = t.replace(n, "NAME")
    t = t.lower()
    t = re.sub(r"\bthis (creature|enchantment|artifact|permanent|land|vehicle|aura|equipment|siege|spacecraft|class|case|planeswalker|saga|battle|spell)\b(?!'s? (?:power|toughness))", "name", t)
    return t

def parse_body(power, toughness, kws, text):
    def pt(x):
        try: return float(x)
        except (TypeError, ValueError): return None
    p, t = pt(power), pt(toughness)
    body = {"power": p if p is not None else 0.0, "toughness": t if t is not None else 0.0,
            "pt_variable": int(p is None and power is not None or t is None and toughness is not None)}
    kl = {k.lower() for k in (list(kws) if kws is not None else [])}
    for k in KEYWORDS:
        body["kw_" + k.replace(" ", "_").replace("'", "")] = int(k in kl or bool(re.search(r"(^|\n|, )" + re.escape(k) + r"($|\n|,| \d| \{| from)", text)))
    m = re.search(r"\bward (\{(\d+)\}|—)", text)
    body["ward_n"] = int(m.group(2)) if m and m.group(2) else (1 if m else 0)
    return body

KW_LINE = re.compile(r"^(?:(?:" + "|".join(re.escape(k) for k in KEYWORDS) + r")(?: \d+| \{\d+\}| from [a-z]+)?(?:, | and |$))+$")
ACTIVATED = re.compile(r"^[^\"]*?(?:\{[^}]+\}|tap|sacrifice|discard|exile|pay|remove|return)[^:\"]*:\s")

def parse_card(r):
    """r: dict-like with name, type_line, oracle_text (faces joined with \\n//\\n), mana_cost, power, toughness, keywords."""
    name = r["name"]
    text = clean(r["oracle_text"].split("\n//\n")[0] if r.get("layout") in ("transform", "modal_dfc", "adventure", "flip") else r["oracle_text"], name)
    tl = (r["type_line"] or "").split(" // ")[0].lower()
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    res = {"etb": {}, "spell": {}, "other": {"n_activated": 0, "n_trigger": 0, "n_static": 0, "drawback": 0,
           "leaves_downside": 0, "other_atoms_value_lines": 0, "attack_trigger": 0, "death_trigger": 0},
           "alt": {}, "flags": {"has_etb": 0, "etb_or_attack": 0, "etb_needs_cast": 0, "etb_kicked_only": 0,
           "etb_conditional": 0, "etb_symmetric": 0, "etb_sacrifice_self": 0, "etb_pay": 0, "etb_x": 0, "etb_sac_cost": 0, "etb_lines": []},
           "coverage": 1.0, "etb_text": "", "spell_text": "", "ltb_text": ""}
    is_spell = "instant" in tl or "sorcery" in tl
    covs = []
    last = None   # "etb" / "spell" / None : which ability a "•" mode line belongs to
    res["etb_modes"], res["spell_modes"], res["n_choose"] = [], [], 0
    for l in lines:
        if l.startswith("•"):
            if last in ("etb", "spell"):
                a, c = atoms(l.lstrip("• ")); res[last + "_modes"].append(a); covs.append(c)
                res[last + "_text"] += l + " "
            continue
        last = None
        # alternative casting costs
        hit_alt = False
        for alt, rx in ALT_PATTERNS.items():
            m = re.match(rx, l)
            if m:
                res["alt"][alt] = m.groups(); hit_alt = True
        if hit_alt: continue
        if re.match(r"^(kicker|multikicker|flashback|buyback|cycling|\w+cycling|madness|channel|ninjutsu|overload|retrace|jump-start|cleave|harmonize|entwine|replicate|splice|offspring|squad|casualty|bargain|gift|spree|suspend|level up|equip|crew|reconfigure|craft|saddle|station|fuse|aftermath|escape|eternalize|embalm|encore|scavenge|transmute|forecast|outlast|exhaust|enlist|backup|mobilize|reinforce|bloodrush)\b", l):
            res["other"]["n_activated"] += 1; continue
        ma = re.match(r"^as an additional cost to cast (?:this spell|name), (?:(?:waterbend|pay) \{(\d+)\}|(.*))", l)
        if ma:
            res["additional_cost"] = int(ma.group(1)) if ma.group(1) else -1   # -1: costs a card/creature/other resource
            continue
        if KW_LINE.match(l) or l in ("flash", "flying"):
            continue
        if is_spell:
            a, c = atoms(l); covs.append(c)
            for k, v in a.items(): res["spell"][k] = res["spell"].get(k, 0) + v
            res["spell_text"] += l + " "
            mm = re.search(r"choose (one|two|three|up to one|one or both|one or more|any number)", l)
            if mm: res["n_choose"] = {"one or both": 1, "one or more": 1, "any number": 2, "up to one": 1}.get(mm.group(1), num(mm.group(1))); last = "spell"
            continue
        m = ETB_RX.match(l)
        if m:
            eff, rest = m.group("eff"), m.group("rest")
            f = res["flags"]; f["has_etb"] = 1; f["etb_lines"].append(l)
            if ETB_OR_ATTACK.search(l): f["etb_or_attack"] = 1
            if re.match(r"\s*or dies", rest): res["other"]["death_trigger"] = 1
            if re.match(r"^if (?:you cast it|it was cast|name was cast|you cast name)", eff): f["etb_needs_cast"] = 1
            if re.match(r"\s*from (?:your|a) (?:graveyard|library|hand|exile)", rest): f["etb_needs_cast"] = 1   # "enters from your graveyard"
            if re.match(r"^if (?:it|name|he|she|they) (?:was|were) cast|^if .{0,30}cast using", eff): f["etb_needs_cast"] = 1
            if re.match(r"^pay (?:\{[^}]+\})+\s*\.?\s*if you (?:can't|don't)", eff): f["etb_kicked_only"] = 1   # energy/mana tax or bounce
            if re.search(r"you may sacrifice (?:another|a) (?:creature|permanent|artifact)[^.]*\. (?:when|if) you do", eff): f["etb_sac_cost"] = 1
            if re.match(r"^if (?:\{[^}]+\})+ was spent to cast (?:it|name)|^if (?:it|name) was (?:cast|foretold|plotted|warped|evoked)|^if (?:its|the) (?:\w+ )?cost was paid", eff):
                f["etb_needs_cast"] = 1       # Lorwyn Eclipsed Incarnations: "if {W}{W} was spent to cast it" -> nothing on a blink
            if re.search(r"\bif (?:an opponent|you control|you have|you've|a creature died|you attacked|it's your)", eff): f["etb_conditional"] = 1
            if re.match(r"^if (?:it|name|he|she|they) (?:entered from|was cast from)|^if you cast (?:it|name|him|her) from|you cast it from your graveyard", eff): f["etb_needs_cast"] = 1
            if re.match(r"^if (?:it|name|he|she|they) (?:was|were) (?:kicked|bargained|bargained or kicked)|^if (?:its|the) (?:kicker|gift) cost was paid|^if (?:the )?gift was promised|^if (?:its )?(?:offspring|squad|blitz|dash) cost was paid|^if (?:it|name) was cast for its", eff): f["etb_kicked_only"] = 1
            elif eff.startswith("if "): f["etb_conditional"] = 1
            if re.match(r"^sacrifice (?:it|name)", eff) or re.search(r"sacrifice (?:it|name) unless", eff): f["etb_sacrifice_self"] = 1
            if re.search(r"\beach player\b", eff): f["etb_symmetric"] = 1
            # "if <origin>, draw two cards instead": the upgrade doesn't happen on a blink -> drop it
            eff_core = re.sub(r"(?:^|(?<=\. ))if [^.]*instead\.", "", eff).strip() or eff
            mpay = re.search(r"you may pay (\{[^ .]*\})", eff_core)
            if mpay: f["etb_pay"] = mana_value(mpay.group(1))[0]
            if re.search(r"\bx\b", eff_core) and "{X}" in (r.get("mana_cost") or ""): f["etb_x"] = 1
            a, c = atoms(eff_core); covs.append(c)
            for k, v in a.items(): res["etb"][k] = res["etb"].get(k, 0) + v
            res["etb_text"] += eff + " "
            mm = re.search(r"choose (one|two|three|up to one|one or both|one or more|any number)", eff)
            if mm: res["n_choose"] = {"one or both": 1, "one or more": 1, "any number": 2, "up to one": 1}.get(mm.group(1), num(mm.group(1))); last = "etb"
            if f["etb_or_attack"]: res["other"]["attack_trigger"] = 1
            continue
        o = res["other"]
        if re.search(r"when(?:ever)? name leaves the battlefield", l):
            o["leaves_downside"] = 1; o["n_trigger"] += 1
            res["ltb_text"] += l.split(",", 1)[-1].strip() + " "; continue
        if re.match(r"^(when|whenever|at the beginning|at end)", l):
            o["n_trigger"] += 1
            if re.search(r"name attacks", l): o["attack_trigger"] = 1
            if re.search(r"name dies", l): o["death_trigger"] = 1
            if re.search(r"(sacrifice name|sacrifice it|you lose|deals \d+ damage to you|exile name)", l) and re.match(r"^at the beginning", l): o["drawback"] += 1
            continue
        if ACTIVATED.match(l) or re.match(r"^\{", l) or ": " in l[:40]:
            o["n_activated"] += 1; continue
        if re.search(r"(can't block|can't attack|enters tapped|doesn't untap|attacks each combat if able|can block only|can't be blocked except)", l):
            o["drawback"] += 1; continue
        o["n_static"] += 1
    res["coverage"] = min(covs) if covs else 1.0
    res["body"] = parse_body(r.get("power"), r.get("toughness"), r.get("keywords"), text) if "creature" in tl else {}
    res["text"] = text
    return res
