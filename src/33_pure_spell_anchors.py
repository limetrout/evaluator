"""Price each effect from the sorceries/instants that do ONLY that effect (Divination, Murder, Raise Dead, Shock ...).

For every effect atom and magnitude: the real mana values of the pure spells, their median ("fair") and 25th
percentile ("efficient"), with recent printings (2015+) weighted double and instants counted at -0.15 mana
(the instant premium from the sorcery regression is about +0.15; we price at sorcery speed).
A per-atom line  MV = a + b x magnitude  is fitted (robust) when there are several magnitudes, so draw 2 / draw 3 /
draw 4 give a per-card slope. Writes output/blink/pure_spell_anchors.csv (+ examples).
"""
import sys, re, pathlib, collections
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blink_atoms import parse_card
OUT = ROOT / "output/blink"
cards = pd.read_parquet(ROOT / "data/processed/cards.parquet")
cards = cards[cards.legal_modern.isin(["legal", "banned"]) & (cards.layout == "normal") & cards.first_release.notna()]
rows = []
for r in cards.to_dict("records"):
    tl = r["type_line"]
    if not ("Instant" in tl or "Sorcery" in tl) or "{X}" in (r["mana_cost"] or "") or r["cmc"] == 0: continue
    p = parse_card(r)
    a = {k: v for k, v in p["spell"].items()}
    if len(a) != 1 and not (len(a) == 2 and "removal_restricted" in a): continue
    if p["coverage"] < 0.8 or p["spell_modes"] or p["other"]["n_activated"] or p.get("additional_cost"): continue
    if re.search(r"\bfor each\b|kicked|spree|\bstorm\b|suspend|overload|equal to|\bx\b|can't be countered|split second|convoke|delve|affinity|costs? \{?\d|additional cost|sacrifice a|discard a card|exile a|pay \d+ life|you lose", p["text"]): continue
    atom = [k for k in a if k != "removal_restricted"][0]
    rows.append(dict(atom=atom + ("|restricted" if "removal_restricted" in a else ""), mag=float(a[atom]), name=r["name"],
                     mv=r["cmc"] - (0.15 if "Instant" in tl else 0), year=int(r["first_release"][:4]), rarity=r["rarity"]))
P = pd.DataFrame(rows)
P["w"] = np.where(P.year >= 2015, 2.0, 1.0)

def wq(x, w, q):
    i = np.argsort(x); x, w = np.asarray(x)[i], np.asarray(w)[i]; c = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(c, q)])

out = []
for (atom, mag), g in P.groupby(["atom", "mag"]):
    out.append(dict(atom=atom, mag=mag, n=len(g), fair=wq(g.mv, g.w, 0.5), efficient=wq(g.mv, g.w, 0.25),
                    examples=", ".join(g.sort_values("mv").name.head(6))))
T = pd.DataFrame(out)
# per-atom line over magnitudes (Theil-Sen style median of pairwise slopes, intercept by median)
lines = []
for atom, g in P.groupby("atom"):
    if g.mag.nunique() >= 2 and len(g) >= 4:
        x, y = g.mag.values, g.mv.values
        sl = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)) if x[j] != x[i]]
        b = float(np.median(sl)); a = float(np.median(y - b * x))
        q = float(np.percentile(y - b * x, 25))
        lines.append(dict(atom=atom, a=a, b=b, a_eff=q, n=len(g)))
L = pd.DataFrame(lines)
T.to_csv(OUT / "pure_spell_anchors.csv", index=False); L.to_csv(OUT / "pure_spell_lines.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 80); pd.set_option("display.max_rows", 300)
print(T[T.n >= 2].sort_values(["atom", "mag"]).to_string(index=False))
print("\nper-unit lines (MV = a + b*magnitude):"); print(L.to_string(index=False))
