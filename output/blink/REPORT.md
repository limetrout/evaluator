# Esper Blink in Modern: what is each ETB worth, and what does it cost?

Study for Pro Tour preparation (Modern, February 2027). Scripts: `src/blink_atoms.py`, `src/30`–`34_*.py`.
Data: Scryfall Oracle text for all 23,064 Modern-legal cards, plus 2,304 decklists from MTGO Modern Challenges
(Sept–Dec 2026), 64 of them Esper Blink (6+ copies of Phelia, Ephemerate, Flickerwisp and similar blinkers).

## Short version

1. **The model finds the deck on its own.** It was built from printed card text, with no play data. Ranked by
   value per mana with one blink, the top three Esper-castable cards are **Solitude, Quantum Riddler and
   Overlord of the Balemurk**. Those are the three most-played payoffs in real Esper Blink lists (100%, 86% and
   78% of lists).
2. **The ETB pays for the cheap mode by itself.** Riddler's trigger is worth **2.1 mana** and Overlord's
   **2.3 mana**. Both are cast for 2, so the trigger alone covers the warp/impending cost before any blink.
3. **The blink's value is mostly the body, not the second trigger.** One blink adds about 6.6 mana to Riddler
   and 5.6 to Overlord, and **68% and 59% of that is turning the 2-mana mode into the full 5-drop**. So the
   right search question is "which cheap modes hide a big body?" rather than "which ETBs are strongest?".
4. **Untapped cards that fit the pattern:** Overlord of the Floodpits and Overlord of the Mistmoors (both
   impending), Starfield Shepherd (warp), and Mulldrifter (evoke). Details below.
5. **Traps:** the new Lorwyn Eclipsed Incarnations (Emptiness, Deceit, Wistfulness) only trigger
   "if {W}{W}/{U}{U}/{B}{B} was spent to cast it". A blink never casts, so **a blink re-trigger does nothing**.
   A blink only saves the body after an evoke.

## How a mana value gets attached to an ETB

### Step 1: price each effect from sorceries that do only that one thing (headline)

The parser (`src/blink_atoms.py`) splits rules text into about 70 effect "atoms": draw N, mill N, destroy
creature, return a creature card, make tokens, and so on. For each atom, `src/33_pure_spell_anchors.py` collects
the instants and sorceries whose whole text is that single effect, then reads off their real mana values:

* **Fair price:** the median.
* **Efficient price:** the 25th percentile.

Printings from 2015 on count double, and instants are priced 0.15 mana cheaper so everything is at sorcery speed.

| Effect | Fair | Efficient | Pure spells it comes from |
|---|---|---|---|
| Draw N cards | 0.70 + **1.15 per card** | 0.55 + 1.15 per card | Divination, Quick Study, Concentrate, Harmonize |
| Destroy target creature | 2.85 | 2.85 | Murder, Fell, Eviscerate |
| ... with a restriction (nonblack, tapped, ...) | 1.85 | 1.85 | Smite, Human Frailty, Deathmark |
| Exile target creature | 4.85 | 3.85 | Unmake, Final Death |
| Return creature card, graveyard to hand | 3.00 | 1.00 | Raise Dead, Disentomb, Echoing Return |
| Return creature card to the battlefield | 4.85 | 3.00 | Zombify, Persist, Helping Hand |
| Return any card to hand | 2.00 | 2.00 | Regrowth, Flood of Recollection |
| Restricted tutor (Equipment, small creature, ...) | 2.85 | 2.00 | Steelshaper's Gift, Merchant Scroll |
| Counter target spell | 1.85 | 1.85 | Negate, Essence Scatter |
| Bounce a creature | 0.85 | 0.85 | Unsummon |
| Destroy artifact/enchantment | 0.85 | 0.85 | Shatter, Erase |
| Edict | 2.00 | 1.85 | Diabolic Edict, Cruel Edict |
| Deal N damage to any target | -0.45 + 1.08 per point | -1.45 + 1.08 per point | Shock, Lightning Bolt, Lava Axe |
| Tokens (total P+T / 2) | 1.18 + 0.83 per point | 0.42 + 0.83 per point | Raise the Alarm, Hordeling Outburst |

Each ETB's headline value averages its fair and efficient prices. The main effect is priced from the table.
Extra effects on the same trigger (riders) use the regression's marginal price (step 2).

Card currency: one card = **1.15 mana**, the per-card slope of pure draw spells. This rate is used for pitch
costs, for Riddler's extra card, and for cards an opponent draws.

### Step 2: whole-pool regressions (cross-checks and rider prices)

`src/31_effect_prices.py` fits printed mana value against every atom, with separate terms for "has it" and
"each extra unit":

* **Sorcery model:** 1,082 clean instants and sorceries.
* **Creature model:** 7,608 clean creatures, with power, toughness and keywords priced separately, so what's
  left is the ETB tax.
* **Frontier model:** 25th-percentile regression on cards printed since 2015.
* **Tree model:** LightGBM ablation (card cost with the trigger minus card cost without it).

Fit:

* **Creature model:** 0.62 mana mean error in cross-validation, against 1.29 for a constant guess. Holds up on a
  time split (train before 2021, test on 2021+).
* **Sorcery model:** much weaker, 0.96 against 1.17. Printed sorcery costs are noisy: overcosted Limited filler,
  cheap sideboard hosers. Linear fits also compress prices toward the average; the predictions have 0.69 times
  the spread of real costs. That's why the pure-sorcery anchors are the headline, and regression riders are
  divided by 0.69.

Two problems the checks caught:

* **Leak:** a "share of coloured pips" feature leaked the answer (it is computed from the mana cost) and was
  removed.
* **Wrong sign:** "its controller draws a card" came out with a positive price, because it rides along on strong
  removal. Drawbacks now have a fixed sign.

Rank agreement of the headline with the other lenses (Spearman): sorcery regression 0.77, creature ETB tax 0.71,
frontier 0.68, tree ablation 0.41.

### Step 3: context in a blink deck

All of these assumptions can be edited at the top of `src/32_blink_value.py`, and they are saved to
`assumptions.json`.

* **Riddler:** draws 2 instead of 1 when you hold one card or fewer. The default chance of that is 30%,
  worth +0.34. See the sensitivity table below.
* **Overlord:** "mill 4, return a non-Avatar creature or planeswalker card" finds one **90%** of the time. The
  average blink list in the data has 28 creature/planeswalker cards including MDFCs (counted at 80% for Avatars
  and cards already drawn), plus a chance one is already in the graveyard. The regrowth half is weighted by that
  hit rate.
* **Removal triggers:** need an enemy target (creature 85%, artifact/enchantment 55%). Spell-hitting triggers,
  blinked at sorcery speed, find a spell 35% of the time.
* **Blink-dead triggers:**
  * kicker / X / "if it was cast" triggers re-trigger for 0
  * "enters from your graveyard" triggers are worth 0
  * leaves-the-battlefield triggers fire on every blink and are counted
  * "you may pay {N}" is subtracted

### Step 4: costs and the blink comparison

The cheapest way to cast each card is compared:
* warp, impending, evoke (mana or pitch: a pitch costs 1 card = 1.15)
* dash, blitz, prototype, disguise/morph, unearth
* the full cost

For each card the model reports:

* `cast_ratio`: (trigger + body kept in the cheap mode + leftovers) / cost. Leftovers: a warped card can be cast
  again from exile, counted as half a card.
* `one_blink_gain`: the re-trigger, plus turning the temporary or small body into the full creature.
* `blink_efficiency`: (cast value + one blink) / (cost + 1.5 for the blink). The 1.5 is Ephemerate's W plus half
  a card for each of its two blinks.

Blinker reach: **Ephemerate hits creatures only, so it cannot blink an impending Overlord.** Phelia (nonland
permanents, on attack) and Flickerwisp (any other permanent) can.

## Results

### The two payoffs you named

| | Cast | Trigger value | Body kept without blink | Cast value / cost | One blink adds | ...of which body | Full body worth |
|---|---|---|---|---|---|---|---|
| **Quantum Riddler** | warp {1}{U} = 2 | **2.12** (1.78 for one card + 0.34 for the Riddler bonus) | 0.89 (+0.58 recast later) | 1.79 | **6.58** | 4.46 (68%) | 5.92 (4/6 flier) |
| **Overlord of the Balemurk** | impending {1}{B} = 2 | **2.29** (regrowth at 90% + mill 4) | 1.78 (a 5/5 that arrives in 5 turns, discounted) | 2.03 | **5.59** | 3.30 (59%) | 5.08 |
| Solitude (reference) | evoke, pitch a white card = 1.15 | 3.70 (exile at 85% target rate) | 0 | 3.22 | 6.61 | 2.91 (44%) | 2.91 |

Riddler's trigger depends on how often you hold one card or fewer when its draw resolves:

| Chance of <=1 card in hand | 0 | 0.15 | 0.30 | 0.50 | 0.70 | 1.0 |
|---|---|---|---|---|---|---|
| Trigger value (mana) | 1.78 | 1.95 | 2.12 | 2.35 | 2.58 | 2.92 |

The static also upgrades draw steps while Riddler stays (about +1.15 x that chance per turn). That isn't in the
numbers above.

Overlord's hit rate by creature count, with an empty graveyard: 12 creatures 53%, 16 creatures 63%, 20 creatures
72%, 24 creatures 81%. Current lists sit at about 90% once a graveyard has some creatures in it. Each 10 points of
hit rate is worth 0.2 mana. With an empty graveyard and fewer than about 21 creature cards, the trigger alone is
worth less than the 2 mana paid; the body is what still makes the card good.

### Top Esper-castable targets by blink efficiency

| Card | Cheapest mode | Cost | Trigger | Full body | Cast ratio | One blink adds | Efficiency | Ephemerate? | In blink lists |
|---|---|---|---|---|---|---|---|---|---|
| Solitude | evoke (pitch) | 1.15 | 3.70 | 2.91 | 3.22 | 6.61 | **3.89** | yes | 100% |
| Quantum Riddler | warp | 2 | 2.12 | 5.92 | 1.79 | 6.58 | **2.90** | yes | 86% |
| Overlord of the Balemurk | impending | 2 | 2.29 | 5.08 | 2.03 | 5.59 | **2.76** | **no** | 78% |
| Overlord of the Mistmoors | impending | 4 | 3.30 | 6.09 | 1.36 | **7.26** | 2.31 | no | 0% |
| Starfield Shepherd | warp | 2 | 2.42 | 3.19 | 1.74 | 4.57 | 2.30 | yes | 8% |
| Precursor Golem | hardcast | 5 | 5.80 | 3.30 | 1.82 | 5.80 | 2.29 | yes | 0% |
| Overlord of the Floodpits | impending | 3 | 2.66 | 4.75 | 1.44 | 5.75 | 2.24 | no | 0% |
| Ruthless Lawbringer | hardcast | 3 | 3.66 | 2.56 | 2.07 | 3.66 | 2.19 | yes | 0% |
| Wistfulness (trap: no re-trigger) | evoke {U}{U} | 2 | 2.00 | 5.61 | 1.00 | 5.61 | 2.18 | yes | 0% (4% of Modern) |
| Charming Prince | hardcast | 2 | 2.78 | 2.02 | 2.40 | 2.78 | 2.16 | yes | 0% |
| Skyclave Apparition | hardcast | 3 | 3.66 | 2.29 | 1.98 | 3.66 | 2.13 | yes | 0% |
| Mulldrifter | evoke | 3 | 2.92 | 2.66 | 0.98 | 5.58 | 1.90 | yes | 0% |

Full table: `etb_values.csv` (2,656 cards with their own ETB).
Cheap-mode table: `body_conversion.csv`.

### What we hadn't seen

* **Value comes from the body, so the search should be for cheap modes with big bodies.** Across Esper-castable
  cards, the median one-blink body conversion is:
  * pitch evoke: 3.4 mana
  * impending: 3.3 mana
  * warp: 2.2 mana
  * prototype: 2.0 mana

  Prototype and disguise/morph convert little, because their full bodies are small for the price.
* **The Overlord cycle is under-explored.** Balemurk is the only Overlord in the lists, but it isn't alone in
  the cycle:
  * **Floodpits** (impending {1}{U}{U}): "draw two, then discard one" on every enter or attack. One blink adds
    5.75 mana.
  * **Mistmoors** (impending {2}{W}{W}): two 2/1 fliers per trigger. Its one-blink gain is the highest of any
    card in the pool, 7.26 mana. But it costs 4, so it only pays off with Phelia or Flickerwisp.

  The catch: none of the impending Overlords can be Ephemerated. More Overlords means the blinker mix should lean
  toward Phelia and Flickerwisp rather than Ephemerate.
* **Starfield Shepherd** (warp {1}{W}) is the next-best warp creature after Riddler. Its trigger (fetch a basic
  Plains or a creature with mana value 1 or less) is priced at 2.4. It's already in 8% of lists.
* **Mulldrifter** (evoke {2}{U}) is the classic evoke-and-blink card. Its trigger (2.9) is worth more than
  Riddler's, but 3 mana is slower than warp.
* **Traps to skip:** Emptiness, Deceit and Wistfulness (Lorwyn Eclipsed) look like Solitude-style Incarnations,
  but a blink re-trigger does nothing. Their only blink use is keeping the 5–6 mana body after an evoke. Also:
  Archfiend's Vessel and Phyrexian Dragon Engine (trigger only from the graveyard), and kicker/X creatures like
  Josu Vess and Triceraton Commander.
* **Subtlety** (5% of lists) rates low as a blink target (0.35 per trigger). Its value is instant-speed
  interaction, and a sorcery-speed blink rarely finds a spell to hit. Keep it for the evoke-at-instant-speed use.

## Limits

* Prices are what Magic **prints**, not what wins Modern games. Lifegain and small tokens sit at their printed
  rates, which flatters Haliya and friends.
* The context probabilities are stated assumptions, not simulated games. Edit them and rerun `32` and `34`
  (2–3 minutes).
* The efficiency metric counts **one** blink. The real deck often gets two or three, which favours big triggers
  (Solitude, Mistmoors) over big bodies.
* MDFC lands with an ETB (Witch Enchanter, 89% of lists) cost a land slot, not mana. The model doesn't see that
  they're nearly free.
* Instant-speed value (flash Incarnations, Subtlety) is under-counted, because a blink is valued at sorcery speed.

## Rerunning

```bash
python src/02_cards.py                 # Scryfall bulk files in data/raw
python src/30_scrape_modern_recent.py  # recent Modern Challenge decklists (about 1 h, rate-limited)
python src/31_effect_prices.py         # regressions (about 10 min)
python src/33_pure_spell_anchors.py    # pure-sorcery anchor prices
python src/32_blink_value.py           # ETB values, costs, blink metrics -> etb_values.csv, run_log.txt
python src/34_blink_deep_dive.py       # Riddler/Overlord decomposition, sensitivity, body_conversion.csv
```
