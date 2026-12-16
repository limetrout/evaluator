"""Download recent Modern Challenge / Qualifier / Showcase decklists from mtgo.com (official Wizards site).
Used by the blink study to (a) find what current Esper Blink lists play and (b) measure Modern play of ETB cards.
Saved to data/raw/mtgo/<slug>.json (same format as 01_scrape_mtgo.py). Resumable, one request at a time."""
import re, sys, time, json, pathlib, requests
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/mtgo"; OUT.mkdir(parents=True, exist_ok=True)
MONTHS = sys.argv[1:] or ["2026/09", "2026/10", "2026/11", "2026/12"]
KEEP = re.compile(r"^modern-(challenge-(32|64)|.*qualifier|.*showcase|.*champ|.*super)", re.I)
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0 (card-research; low-rate)"
slugs = []
for m in MONTHS:
    html = S.get(f"https://www.mtgo.com/decklists/{m}", timeout=90).text
    slugs += sorted({s for s in re.findall(r"/decklist/([a-z0-9-]+)", html) if KEEP.match(s)})
todo = [s for s in slugs if not (OUT / f"{s}.json").exists()]
print("events:", len(slugs), "to fetch:", len(todo), flush=True)
for i, slug in enumerate(todo):
    for attempt in range(5):
        try: html = S.get(f"https://www.mtgo.com/decklist/{slug}", timeout=90).text
        except requests.RequestException: html = ""
        m = re.search(r"window\.MTGO\.decklists\.data\s*=\s*(\{.*?\});\s*\n", html, re.S)
        if m: (OUT / f"{slug}.json").write_text(m.group(1)); break
        time.sleep(45 * (attempt + 1))
    time.sleep(4)
    if i % 20 == 0: print(f"{i}/{len(todo)} {slug}", flush=True)
print("done", flush=True)
