"""Keep our own copy of every image the site references on VLR's image host.

    python3 scrapers/LocalizeVlrImages.py            # download whatever is missing
    python3 scrapers/LocalizeVlrImages.py --check    # list what is missing, download nothing

Why: since December 2026 VLR's image host (owcdn.net) answers 403 to any image
request whose referrer is bobo-gg.net, and to browser image requests that send
no referrer at all. Other sites, and a page opened from 127.0.0.1, still get the
image, so the photos look fine locally and are broken on the live site.

So the site serves its own copies. BobosHome.py rewrites every
`https://owcdn.net/img/<file>` in an HTML or JSON response to
`/static/vlrimg/<file>` when that file exists here; nothing else in the code or
the data has to change, and data/headshots.json keeps VLR's URLs as its record
of where each photo came from. Run this after anything that adds players
(the headshot scraper, a new roster file, a new article) and commit the files.
"""
import os, re, sys, glob, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "static", "vlrimg")
PAT = re.compile(r"(?:https?:)?//owcdn\.net/img/([A-Za-z0-9_.\-]+)")
# everything the site can put in a page: its modules, and the data files they read
SOURCES = ["*.py", "data/*.json", "data/enriched/*.json"]


def referenced():
    names = set()
    for pat in SOURCES:
        for path in glob.glob(os.path.join(ROOT, pat)):
            try:
                with open(path, encoding="utf-8", errors="ignore") as f:
                    names.update(PAT.findall(f.read()))
            except OSError:
                pass
    return sorted(n for n in names if "." in n)


def main():
    os.makedirs(OUT, exist_ok=True)
    names = referenced()
    missing = [n for n in names if not os.path.exists(os.path.join(OUT, n))]
    print(f"{len(names)} images referenced, {len(names) - len(missing)} already here, {len(missing)} missing")
    if "--check" in sys.argv:
        for n in missing:
            print("  missing", n)
        return 0
    ok = bad = 0
    for n in missing:
        req = urllib.request.Request("https://owcdn.net/img/" + n, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
                ctype = r.headers.get("Content-Type", "")
            if not data or not ctype.startswith("image/"):
                raise ValueError(f"not an image ({ctype}, {len(data)} bytes)")
            tmp = os.path.join(OUT, n + ".tmp")
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, os.path.join(OUT, n))
            ok += 1
        except Exception as e:
            bad += 1
            print(f"  could not fetch {n}: {e}")
        time.sleep(0.05)
    print(f"downloaded {ok}, failed {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
