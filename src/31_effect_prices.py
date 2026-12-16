"""What does Magic charge for an effect? Hedonic price models over the Modern card pool.

Three models learn a mana price for every effect atom (src/blink_atoms.py) from printed mana costs:

  SPELL model    instants + sorceries:   mana value = speed + effects + era + rarity + colour
                 -> "spell-equivalent" price: what you would pay to cast the effect on its own
  CREATURE model creatures:              mana value = body (P/T, keywords) + ETB effects + other abilities + era ...
                 -> "ETB tax": how much extra mana a creature costs for carrying that trigger
  FRONTIER       same features, 25th-percentile (quantile) regression on cards from 2015 on
                 -> the price on the *efficient* cards, which is what constructed formats play
  TREES          LightGBM on the same features; ETB value = prediction with the trigger minus prediction without

Each atom enters as "has it" + "each extra unit", so the first card drawn and the second card drawn get separate
prices. Training uses only cards whose text the atoms explain well (coverage >= 0.6) and drops X spells, cost
reducers, modal cards and lands. 5-fold cross-validation and a time split (train < 2021, test 2021+) check fit.

Writes output/blink/atom_prices.csv, output/blink/model_fit.txt, data/processed/blink_parsed.pkl
"""
import sys, re, pathlib, pickle, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import HuberRegressor, QuantileRegressor
from sklearn.model_selection import KFold
import lightgbm as lgb
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blink_atoms import parse_card, ATOM_NAMES, mana_value

OUT = ROOT / "output/blink"; OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "model_fit.txt", "w")
def log(*a):
    print(*a); print(*a, file=LOG); LOG.flush()

cards = pd.read_parquet(ROOT / "data/processed/cards.parquet")
cards = cards[cards.legal_modern.isin(["legal", "banned"])].copy()
log("Modern-legal (or banned) cards:", len(cards))
parsed = {r["oracle_id"]: parse_card(r) for r in cards.to_dict("records")}
pickle.dump(parsed, open(ROOT / "data/processed/blink_parsed.pkl", "wb"))

LOGMAG = {"scry", "surveil", "mill_self", "mill_opp", "dig", "reveal_take", "impulse_play", "token_body", "energy", "dmg_sweep"}
def atom_feats(a, prefix):
    f = {}
    for k, v in a.items():
        if k == "removal_restricted": f[prefix + k] = 1; continue
        f[prefix + k + "_any"] = 1.0
        extra = max(float(v) - 1, 0)
        if extra: f[prefix + k + "_extra"] = np.log1p(extra) if k in LOGMAG else extra
    return f

KW_SKIP = {"kw_convoke", "kw_delve", "kw_affinity", "kw_improvise", "kw_cascade", "kw_storm", "kw_split_second"}
def era(y):
    return "era_" + ("<2008" if y < 2008 else "08-12" if y < 2013 else "13-16" if y < 2017 else "17-19" if y < 2020 else "20-22" if y < 2023 else "23+")

def row_features(r, p, kind):
    f = {}
    y = int(str(r["first_release"])[:4]) if isinstance(r["first_release"], str) else 2010
    f[era(y)] = 1; f["rar_" + str(r["rarity"])] = 1
    mv, pips = mana_value(r["mana_cost"])
    f["n_colors"] = len(r["colors"]) if r["colors"] is not None else 0
    # (no pip counts: they are computed from the mana cost itself and would leak the answer)
    if kind == "spell":
        f["instant"] = int("Instant" in r["type_line"])
        if p["other"]["n_activated"]: f["o_extra_mode"] = min(p["other"]["n_activated"], 2)   # flashback, cycling, buyback ...
        f.update(atom_feats(p["spell"], "a_"))
    else:
        b = p["body"]
        f["power"] = min(b["power"], 12); f["toughness"] = min(b["toughness"], 12)
        f["pt_variable"] = b["pt_variable"]; f["ward_n"] = b["ward_n"]
        for k, v in b.items():
            if k.startswith("kw_") and k not in KW_SKIP and v: f[k] = 1
        f["legendary"] = int("Legendary" in r["type_line"])
        f["artifact_creature"] = int("Artifact" in r["type_line"]); f["ench_creature"] = int("Enchantment" in r["type_line"])
        f.update(atom_feats(p["etb"], "a_"))
        fl = p["flags"]
        for k in ("etb_or_attack", "etb_conditional", "etb_kicked_only", "etb_sacrifice_self", "etb_symmetric"):
            if fl[k]: f[k] = 1
        for k, v in p["other"].items():
            if v: f["o_" + k] = min(v, 3)
        for alt in p["alt"]: f["alt_" + alt] = 1
    return f

def build(kind):
    rows, meta = [], []
    for r in cards.to_dict("records"):
        p = parsed[r["oracle_id"]]; tl = r["type_line"]
        if r["layout"] != "normal" or pd.isna(r["first_release"]) or pd.isna(r["first_set_type"]): continue
        if "{X}" in (r["mana_cost"] or "") or "Land" in tl or "Planeswalker" in tl or "Battle" in tl: continue
        if re.search(r"costs? \{?\d*\}? ?less|costs \{1\} less|affinity|convoke|delve|improvise|domain —", p["text"]): continue
        if kind == "spell" and not ("Instant" in tl or "Sorcery" in tl): continue
        if kind == "creature" and "Creature" not in tl: continue
        modal = bool(p["etb_modes"] or p["spell_modes"])
        clean_ = p["coverage"] >= 0.6 and not modal
        # printed cost doesn't describe the effect: suspend (cost 0), kicker / spree / storm / overload, "for each" scaling
        if r["cmc"] == 0 or re.search(r"\bfor each\b|kicked|kicker|spree|\bstorm\b|suspend|overload|entwine|cleave|equal to the number|\bx\b", p["text"]):
            clean_ = False
        if kind == "spell": clean_ = clean_ and p["coverage"] >= 0.75
        if kind == "creature":   # creature training: every ability line must be ETB, keyword or simple
            clean_ = clean_ and (p["other"]["n_activated"] + p["other"]["n_trigger"] + p["other"]["n_static"]) <= 1
        rows.append(row_features(r, p, kind))
        meta.append(dict(oracle_id=r["oracle_id"], name=r["name"], cmc=r["cmc"], year=int(str(r["first_release"])[:4]),
                         rarity=r["rarity"], clean=clean_, has_etb=p["flags"]["has_etb"]))
    X = pd.DataFrame(rows).fillna(0.0); M = pd.DataFrame(meta)
    return X, M

def prune(X, M, min_n=6):
    keep = [c for c in X.columns if not c.startswith("a_") or (X.loc[M.clean.values, c] != 0).sum() >= min_n]
    dropped = [c for c in X.columns if c not in keep]
    return X[keep], dropped

def weights(M):
    return (1 + (M.year - 2003).clip(0) / 8).values

def fit_huber(X, y, w):
    m = HuberRegressor(epsilon=1.5, alpha=1e-3, max_iter=2000).fit(X.values, y, sample_weight=w); return m

def fit_quant(X, y, w, q=0.25):
    m = QuantileRegressor(quantile=q, alpha=1e-4, solver="highs").fit(X.values, y, sample_weight=w); return m

def fit_lgb(X, y, w, seed=0):
    mono = [1 if c.startswith("a_") and c.endswith(("_any", "_extra")) and not any(n in c for n in
            ("discard_self", "life_loss", "opp_lifegain", "each_player", "bounce_own", "pay_or_sac", "draw_each", "mill_self", "restricted"))
            else 0 for c in X.columns]
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, monotone_constraints=mono, verbose=-1, random_state=seed)
    return m.fit(X, y, sample_weight=w)

def evaluate(kind, X, M):
    c = M.clean.values; Xc, yc, wc, Mc = X[c], M.cmc.values[c], weights(M)[c], M[c].reset_index(drop=True)
    res = {"huber": [], "quantile25": [], "trees": [], "baseline_mean": []}
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Xc):
        h = fit_huber(Xc.iloc[tr], yc[tr], wc[tr]); res["huber"].append(np.abs(h.predict(Xc.iloc[te].values) - yc[te]).mean())
        t = fit_lgb(Xc.iloc[tr], yc[tr], wc[tr]); res["trees"].append(np.abs(t.predict(Xc.iloc[te]) - yc[te]).mean())
        res["baseline_mean"].append(np.abs(yc[tr].mean() - yc[te]).mean())
    log(f"\n[{kind}] clean training cards: {c.sum()} of {len(M)}   5-fold CV mean absolute error (mana):")
    for k in ("huber", "trees", "baseline_mean"): log(f"   {k:14s} {np.mean(res[k]):.3f}")
    old, new = Mc.year < 2021, Mc.year >= 2021
    h = fit_huber(Xc[old.values], yc[old.values], wc[old.values]); t = fit_lgb(Xc[old.values], yc[old.values], wc[old.values])
    log(f"   time split (train <2021 -> test 2021+, n={new.sum()}): huber {np.abs(h.predict(Xc[new.values].values) - yc[new.values]).mean():.3f}"
        f"  trees {np.abs(t.predict(Xc[new.values]) - yc[new.values]).mean():.3f}  (mean bias huber {np.mean(h.predict(Xc[new.values].values) - yc[new.values]):+.2f})")

def bootstrap(X, y, w, n=40):
    cs = []
    rng = np.random.default_rng(0)
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        cs.append(fit_huber(X.iloc[i], y[i], w[i]).coef_)
    return np.array(cs)

models = {}
price_rows = []
for kind in ("spell", "creature"):
    X, M = build(kind)
    X, dropped = prune(X, M)
    log(f"[{kind}] atoms too rare to price (<6 clean cards):", ", ".join(sorted(d[2:] for d in dropped)))
    evaluate(kind, X, M)
    c = M.clean.values; Xc, yc, wc = X[c], M.cmc.values[c], weights(M)[c]
    hub = fit_huber(Xc, yc, wc)
    recent = (M.year.values[c] >= 2015)
    qua = fit_quant(Xc[recent], yc[recent], wc[recent])
    trees = [fit_lgb(Xc, yc, wc, seed=s) for s in range(3)]
    boot = bootstrap(Xc, yc, wc)
    models[kind] = dict(cols=list(X.columns), huber=hub, quant=qua, trees=trees, X=X, M=M)
    for j, col in enumerate(X.columns):
        n_cards = int((Xc[col] != 0).sum())
        price_rows.append(dict(model=kind, feature=col, n_clean_cards=n_cards, price=hub.coef_[j],
                               ci_lo=np.percentile(boot[:, j], 5), ci_hi=np.percentile(boot[:, j], 95), frontier_price=qua.coef_[j]))
    log(f"[{kind}] intercept huber {hub.intercept_:.2f}  frontier {qua.intercept_:.2f}")

prices = pd.DataFrame(price_rows)
prices.to_csv(OUT / "atom_prices.csv", index=False)
pickle.dump(models, open(ROOT / "data/processed/blink_models.pkl", "wb"))

def show(kind, pattern, title):
    t = prices[(prices.model == kind) & prices.feature.str.contains(pattern)].sort_values("price", ascending=False)
    log(f"\n{title}")
    for r in t.itertuples():
        log(f"   {r.feature:34s} {r.price:+.2f}  [{r.ci_lo:+.2f},{r.ci_hi:+.2f}]  frontier {r.frontier_price:+.2f}  n={r.n_clean_cards}")
show("spell", r"^a_", "SPELL model: mana price per effect atom (90% bootstrap interval)")
show("creature", r"^a_", "CREATURE model: ETB tax per effect atom")
show("creature", r"^(power|toughness|kw_|ward|o_|etb_|alt_|legendary|artifact|ench)", "CREATURE model: body and other terms")
show("spell", r"^(instant|era|rar|n_col|pip|colorless)", "SPELL model: speed / era / rarity / colour")
