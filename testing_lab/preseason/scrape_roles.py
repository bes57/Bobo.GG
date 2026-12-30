"""Agent usage per player per event (from VLR's event stats pages) -> testing_lab/out/player_event_roles.csv.
The per-map CSVs carry no agents, and RGT's role adjustment needs them. Role = the role a player used on a
majority of his maps in that event, else "Flex" (the over/underperformers article's rule)."""
import os, re, sys, csv, time, json
from bs4 import BeautifulSoup
from curl_cffi import requests
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import MoreTestingMaybeFiles as MTF
from IdentifyingOverUnderPerformers import AGENT_ROLES
OUT = os.path.join(ROOT, "testing_lab", "out", "player_event_roles.csv")

def get(u):
    for k in range(4):
        try:
            r = requests.get(u, impersonate="chrome", timeout=40)
            if r.status_code == 200: return r.text
        except Exception: pass
        time.sleep(2 + 2 * k)
    return None

rows = []; fails = []
events = [e for e in MTF.ALL_EVENTS if e.get("year", 0) <= 2026]
for n, e in enumerate(events):
    for region, url in e["regions"].items():
        h = get(url)
        if h is None: fails.append((e["id"], region)); continue
        soup = BeautifulSoup(h, "html.parser")
        table = next((t for t in soup.find_all("table") if t.select_one("td.mod-player")), None)
        if table is None: fails.append((e["id"], region)); continue
        for tr in table.select("tbody tr"):
            cell = tr.select_one("td.mod-player"); a = cell.find("a", href=True) if cell else None
            ag = tr.select_one("td.mod-agents")
            if not a or ag is None: continue
            use = {}
            spans = ag.select("span.st-agent") or ag.find_all("img")
            for sp in spans:
                img = sp if sp.name == "img" else sp.find("img")
                m = re.search(r"/agents/([^./]+)\.png", img.get("src", "") if img else "")
                if not m: continue
                pc = sp.select_one(".st-agent-n") if sp.name != "img" else None
                use[m.group(1).lower()] = float(pc.get_text(strip=True).replace("%", "")) if pc and pc.get_text(strip=True) else None
            if not use: continue
            known = [v for v in use.values() if v is not None]
            rest = max(100.0 - sum(known), 0.0); miss = [k for k, v in use.items() if v is None]
            for k in miss: use[k] = rest / len(miss) if miss else 0.0
            role_share = {}
            for agent, pct in use.items():
                r_ = AGENT_ROLES.get(agent)
                if r_: role_share[r_] = role_share.get(r_, 0.0) + pct
            tot = sum(role_share.values())
            role = "Flex"
            if tot > 0:
                top = max(role_share, key=role_share.get)
                if role_share[top] / tot >= 0.5: role = top
            else:
                role = ""
            rows.append({"eid": e["id"], "region": region, "url": "https://www.vlr.gg" + a["href"], "role": role, "agents": json.dumps(use)})
        time.sleep(0.5)
    if n % 10 == 0: print(n, e["id"], len(rows), flush=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["eid", "region", "url", "role", "agents"]); w.writeheader(); w.writerows(rows)
print("wrote", OUT, len(rows), "rows; failed pages:", fails)
