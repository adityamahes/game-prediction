"""Probe the ESPN scoreboard API formats."""
import json, urllib.request, urllib.error
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=30))
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read()[:300].decode(errors="replace")}
B = "https://site.api.espn.com/apis/site/v2/sports/soccer"
for q in ["uefa.champions/scoreboard", "uefa.champions/scoreboard?dates=20261209", "uefa.champions/scoreboard?dates=20261201-20261217",
          "uefa.champions/scoreboard?dates=20261201-20261217&limit=200", "uefa.champions/scoreboard?dates=20260901-20261217&limit=500",
          "uefa.champions/scoreboard?dates=20270119-20270128", "eng.1/scoreboard?dates=20261201-20261217", "eng.1/scoreboard?dates=20260801-20261217&limit=500",
          "uefa.champions/scoreboard?dates=20260301-20260531", "uefa.champions_qual/scoreboard?dates=20260701-20260831", "nor.1/scoreboard?dates=20261101-20261130",
          "aut.1/scoreboard?dates=20261101-20261130", "aze.1/scoreboard?dates=20261101-20261130", "svk.1/scoreboard?dates=20261101-20261130", "cze.1/scoreboard?dates=20261101-20261130"]:
    d = get(f"{B}/{q}")
    if "error" in d:
        print("ERR", q, d); continue
    ev = d.get("events", [])
    print(f"\n== {q}: {len(ev)} events, leagues={[(l.get('slug'), l.get('season',{}).get('year'), l.get('season',{}).get('type',{}).get('name')) for l in d.get('leagues',[])]}")
    if ev and q.endswith("20261217"):
        e = ev[0]; comp = e["competitions"][0]
        print(" event keys", list(e.keys())); print(" season", e.get("season")); print(" status", e["status"])
        print(" comp keys", list(comp.keys())); 
        for k in ["notes", "leg", "series", "neutralSite", "type", "venue"]: print("  ", k, json.dumps(comp.get(k))[:300])
        for c in comp["competitors"]: print("   team", json.dumps({k: c.get(k) for k in ["homeAway", "score", "winner", "aggregateScore"]}), json.dumps(c["team"])[:400])
    for x in ev[:6] + ev[-3:]:
        cc = x["competitions"][0]["competitors"]
        h = [c for c in cc if c["homeAway"] == "home"][0]; a = [c for c in cc if c["homeAway"] == "away"][0]
        print(f"   {x['date']} {x['status']['type']['state']} {x.get('season',{}).get('slug')} | {h['team']['id']} {h['team']['displayName']} {h.get('score')}-{a.get('score')} {a['team']['displayName']} {a['team']['id']} | notes={[n.get('headline') for n in x['competitions'][0].get('notes',[])]}")
