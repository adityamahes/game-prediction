"""Write the real-data results to the GitHub Actions job summary (and as annotations)."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
notes, md = [], ["# Real-data results\n"]

m = ROOT / "outputs" / "match_predictor_metrics.json"
if m.exists():
    r = json.loads(m.read_text())
    best = r["results"][r["best_model"]]["test"]
    base = r["results"]["baseline_prior"]["test"]
    notes.append(f"Match predictor ({r['best_model']}), test season {r['test_season']}: accuracy "
                 f"{best['accuracy']:.1%}, log loss {best['log_loss']:.3f} (baseline {base['log_loss']:.3f}), "
                 f"RPS {best['rps']:.4f}")
    for name, res in r["results"].items():
        t = res["test"]
        notes.append(f"  match/{name}: acc {t['accuracy']:.3f} logloss {t['log_loss']:.4f} rps {t['rps']:.4f}")

v = ROOT / "outputs" / "player_value_metrics.json"
if v.exists():
    r = json.loads(v.read_text())
    for name, t in r["results"].items():
        notes.append(f"Player value/{name}, test season {r['test_season']}: R2(log) {t['r2_log']:.3f}, "
                     f"median abs error {t['median_abs_pct_error']:.0%}, within 25% {t['within_25pct']:.0%}")
    notes.append("Top value drivers: " + ", ".join(list(r["top_features"])[:6]))

for f in ["outputs_match.txt", "outputs_value.txt", "outputs_scout.txt"]:
    p = ROOT / f
    if p.exists():
        md.append(f"## {f}\n```\n{p.read_text()[-12000:]}\n```\n")

for n in notes[:10]:
    print(f"::notice::{n}")
md.insert(1, "\n".join(f"- {n}" for n in notes) + "\n")
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
        fh.write("\n".join(md))
else:
    print("\n".join(md))
