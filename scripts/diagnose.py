"""One-off diagnostic: inspect the Transfermarkt tables and the ESPN live feed."""
import json, urllib.request
import pandas as pd
from common.data import download, load

download(["competitions", "clubs", "games", "players", "player_valuations", "transfers", "appearances"])
comps = load("competitions")
print("COMPETITIONS columns:", list(comps.columns))
print(comps[[c for c in ["competition_id", "name", "type", "sub_type", "country_name"] if c in comps]].to_string())
g = load("games")
print("GAMES columns:", list(g.columns))
print(g.groupby("competition_id").agg(n=("game_id", "size"), first=("date", "min"), last=("date", "max"),
      seasons=("season", "nunique")).sort_values("n", ascending=False).head(60).to_string())
cl = g[g.competition_id == "CL"]
print("CL rounds:", cl.groupby("round").size().sort_values(ascending=False).head(40).to_dict())
print("CL per season:", cl.groupby("season").size().to_dict())
print(cl.sort_values("date").tail(8).to_string())
for c in ["aggregate", "competition_type", "home_club_position"]:
    if c in g: print(c, g[c].dropna().astype(str).head(5).tolist())
v = load("player_valuations"); print("VALUATIONS max date", v.date.max(), "rows", len(v), list(v.columns))
p = load("players"); print("PLAYERS last_season counts", p.last_season.value_counts().head(5).to_dict(), list(p.columns))
t = load("transfers"); print("TRANSFERS columns", list(t.columns)); print(t.tail(5).to_string())
print("TRANSFERS by season", t.groupby(t.columns[t.columns.str.contains("season")][0]).size().tail(12).to_dict() if t.columns.str.contains("season").any() else "")
a = load("appearances"); print("APPEARANCES max date", a.date.max())
clubs = load("clubs"); print("CLUBS columns", list(clubs.columns)); print(clubs.head(3).to_string())

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(req, timeout=30))
for slug, dates in [("uefa.champions", "20261101-20261217"), ("uefa.champions", "20270101-20270131"),
                    ("eng.1", "20261210-20261217"), ("uefa.champions", "20260301-20260320")]:
    try:
        d = get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={dates}&limit=1000")
        ev = d.get("events", [])
        print(f"\nESPN {slug} {dates}: {len(ev)} events; top keys {list(d.keys())}; leagues={[(l.get('slug'), l.get('season', {}).get('year')) for l in d.get('leagues', [])]}")
        if ev:
            e = ev[0]
            print(" event keys", list(e.keys()))
            print(" season", e.get("season"), "| status", e["status"]["type"])
            comp = e["competitions"][0]
            print(" comp keys", list(comp.keys()), "| notes", comp.get("notes"), "| leg", comp.get("leg"), "| series", comp.get("series"))
            for c in comp["competitors"]:
                print("  ", c.get("homeAway"), c["team"].get("id"), c["team"].get("displayName"), c["team"].get("shortDisplayName"), c.get("score"), c.get("winner"), c.get("aggregateScore"))
            for x in ev[:40]:
                cc = x["competitions"][0]["competitors"]
                h = [c for c in cc if c["homeAway"] == "home"][0]; a_ = [c for c in cc if c["homeAway"] == "away"][0]
                print(f"   {x['date'][:10]} {x['status']['type']['state']} {x.get('season',{}).get('slug')} {h['team']['displayName']} {h.get('score')}-{a_.get('score')} {a_['team']['displayName']}")
    except Exception as exc:
        print("ESPN error", slug, exc)
for name in ["teams"]:
    try:
        d = get("https://site.api.espn.com/apis/site/v2/sports/soccer/uefa.champions/teams")
        teams = d["sports"][0]["leagues"][0]["teams"]
        print("\nESPN UCL teams", len(teams), [t["team"]["displayName"] for t in teams])
    except Exception as exc:
        print("teams error", exc)
