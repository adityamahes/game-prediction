"""Telegram alerts from the learning workflow (free: Telegram's Bot API costs nothing).

    python -m notify.telegram

Sends:
  * a preview on Champions League match days (first run after 06:00 UTC),
  * results after games: score, what the model said, right or wrong,
  * a Monday digest: title odds and how the model is doing.

Setup: create a bot with @BotFather in Telegram, save its token as the
repository secret TELEGRAM_BOT_TOKEN, then send your bot any message. The next
run finds your chat and says hello. Your chat id and what has been sent are kept
in the workflow cache (``.notify/``), never in this public repo. To skip the
discovery step, also set the secret TELEGRAM_CHAT_ID.
Without a token this script does nothing.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from common.data import ROOT
from ucl.config import STATE_DIR

STORE = Path(os.environ.get("NOTIFY_DIR", ROOT / ".notify")) / "telegram.json"
DASHBOARD = "https://adityamahes.github.io/uefa-champions-league/"


def api(token: str, method: str, **params) -> dict:
    data = urllib.parse.urlencode(params).encode() if params else None
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/{method}", data=data)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def pct(x) -> str:
    return f"{round(100 * x)}%"


def preview(games: pd.DataFrame) -> str:
    lines = ["🔮 <b>Champions League tonight</b>", ""]
    for r in games.sort_values("kickoff").itertuples():
        t = str(r.kickoff)[11:16] if isinstance(r.kickoff, str) and len(r.kickoff) > 12 else ""
        pick = {"home win": r.home, "away win": r.away, "draw": "draw"}[r.pick]
        lines.append(f"<b>{r.home}</b> v <b>{r.away}</b> {('· ' + t + ' UTC') if t else ''}\n"
                     f"   {pct(r.p_home)} / {pct(r.p_draw)} / {pct(r.p_away)} → {pick}, likely {r.likely_score}")
    lines += ["", f'<a href="{DASHBOARD}">Dashboard</a>']
    return "\n".join(lines)


def results(rows: pd.DataFrame, season: pd.DataFrame) -> str:
    lines = ["⚽ <b>Results vs predictions</b>", ""]
    for r in rows.sort_values("date").itertuples():
        p = [r.p_home, r.p_draw, r.p_away][int(r.result)]
        lines.append(f"{'✅' if r.correct else '❌'} {r.home} {int(r.home_goals)}-{int(r.away_goals)} {r.away}"
                     f"  (gave it {pct(p)})")
    right = int(rows.correct.sum())
    lines += ["", f"{right}/{len(rows)} right. This season: {pct(season.correct.mean())} of {len(season)} games."]
    return "\n".join(lines)


def digest() -> str | None:
    sim_path = STATE_DIR / "season_simulation.csv"
    if not sim_path.exists():
        return None
    sim = pd.read_csv(sim_path).head(5)
    lines = ["📊 <b>Weekly Champions League outlook</b>", "", "Chances of winning it:"]
    lines += [f"  {r.club}: {pct(r.win)}" for r in sim.itertuples()]
    led = STATE_DIR / "ledger.csv"
    if led.exists():
        s = pd.read_csv(led)
        s = s[s.status == "scored"]
        if len(s):
            lines += ["", f"Model this season: {pct(s.correct.mean())} right over {len(s)} games "
                          f"(log loss {s.log_loss.mean():.3f}, Elo-only {s.elo_log_loss.mean():.3f})."]
    lines += ["", f'<a href="{DASHBOARD}">Dashboard</a>']
    return "\n".join(lines)


def main(now: datetime | None = None) -> list[str]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("  Telegram: no TELEGRAM_BOT_TOKEN secret set, skipping")
        return []
    now = now or datetime.now(timezone.utc)
    STORE.parent.mkdir(parents=True, exist_ok=True)
    st = json.loads(STORE.read_text()) if STORE.exists() else {}
    sent_msgs: list[str] = []

    def send(text: str):
        api(token, "sendMessage", chat_id=st["chat_id"], text=text, parse_mode="HTML", disable_web_page_preview="true")
        sent_msgs.append(text)

    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip() or st.get("chat_id")
    if not chat_id:
        updates = api(token, "getUpdates").get("result", [])
        chats = [u["message"]["chat"]["id"] for u in updates if "message" in u and u["message"]["chat"].get("type") == "private"]
        if not chats:
            print("  Telegram: bot token found - send your bot a message in Telegram to connect it")
            return []
        chat_id = chats[-1]
    if st.get("chat_id") != chat_id:
        st["chat_id"] = chat_id
        send("👋 Connected! I'll send a preview on Champions League match days, results after the games "
             f"(and whether I called them), and a weekly outlook on Mondays.\n\n<a href=\"{DASHBOARD}\">Dashboard</a>")

    today = now.strftime("%Y-%m-%d")
    preds_path, ledger_path = STATE_DIR / "predictions.csv", STATE_DIR / "ledger.csv"
    # 1. match-day preview
    if preds_path.exists() and now.hour >= 6 and st.get("preview_sent") != today:
        p = pd.read_csv(preds_path)
        todays = p[p.date.astype(str).str[:10] == today]
        if len(todays):
            send(preview(todays))
            st["preview_sent"] = today
    # 2. new results (live predictions only, from the last 3 days)
    if ledger_path.exists():
        led = pd.read_csv(ledger_path)
        scored = led[led.status == "scored"]
        live = scored[~scored.model.astype(str).str.contains("backfilled")]
        recent = live[pd.to_datetime(live.date) >= pd.Timestamp(now.date()) - pd.Timedelta(days=3)]
        done = set(st.get("results_sent", []))
        new = recent[~recent.game_id.isin(done)]
        if len(new):
            send(results(new, scored))
            st["results_sent"] = sorted(done | set(int(g) for g in new.game_id))[-500:]
    # 3. Monday digest
    week = now.strftime("%G-%V")
    if now.weekday() == 0 and now.hour >= 6 and st.get("digest_sent") != week:
        text = digest()
        if text:
            send(text)
            st["digest_sent"] = week

    STORE.write_text(json.dumps(st))
    print(f"  Telegram: sent {len(sent_msgs)} message(s)")
    return sent_msgs


if __name__ == "__main__":
    main()
