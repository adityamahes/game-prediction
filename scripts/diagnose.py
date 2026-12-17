"""Probe the ESPN scoreboard API formats (2)."""
import gzip, json, urllib.request, urllib.error
from collections import Counter
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=30))
    except urllib.error.HTTPError as e:
        b = e.read()
        try: b = gzip.decompress(b)
        except Exception: pass
        return {"error": e.code, "body": b[:300].decode(errors="replace")}
B = "https://site.api.espn.com/apis/site/v2/sports/soccer"
print(get(f"{B}/eng.1/scoreboard?dates=20261201-20261217"))
for q in ["all/scoreboard?dates=20261209", "all/scoreboard?dates=20261213", "eng.1/scoreboard?dates=202612", "eng.1/scoreboard?dates=2026",
          "eng.1/scoreboard?dates=20261213", "nor.1/scoreboard?dates=20261130", "aut.1/scoreboard?dates=20261213", "aze.1/scoreboard?dates=20261213",
          "uefa.champions/scoreboard?dates=20270120", "uefa.champions/scoreboard?dates=20260819", "uefa.champions_qual/scoreboard?dates=20260722",
          "uefa.champions/scoreboard?dates=20260530", "uefa.europa/scoreboard?dates=20261211", "eng.1/scoreboard?dates=20260412"]:
    d = get(f"{B}/{q}")
    if "error" in d: print("ERR", q, d); continue
    ev = d.get("events", [])
    lg = Counter()
    for e in ev:
        lg[(e.get("season", {}).get("slug"), (e.get("league") or {}).get("slug") if isinstance(e.get("league"), dict) else None)] += 1
    print(f"\n== {q}: {len(ev)} events, leagues={[(l.get('slug'), l.get('season',{}).get('year')) for l in d.get('leagues',[])][:40]}")
    if q.startswith("all/") and ev:
        print(" all-event keys", list(ev[0].keys()))
        print(" sample uid/links", ev[0].get("uid"), [l.get("href") for l in ev[0].get("links", [])][:1])
        print(" uids", Counter(e.get("uid", "").split("~")[1] if "~" in e.get("uid","") else "" for e in ev).most_common(60))
    for x in ev[:4]:
        cc = x["competitions"][0]["competitors"]
        h = [c for c in cc if c["homeAway"] == "home"][0]; a = [c for c in cc if c["homeAway"] == "away"][0]
        print(f"   {x['date']} {x['status']['type']['state']} {x.get('season',{}).get('slug')} uid={x.get('uid')} | {h['team']['id']} {h['team']['displayName']} {h.get('score')}-{a.get('score')} {a['team']['displayName']} {a['team']['id']}")
