import argparse
import json
import os
import pandas as pd

HIT_COL_GUESSES = ["hit", "hit_id", "hit_frame", "center_frame", "hit_idx"]

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="data/smash1_hit_windows.csv")
ap.add_argument("--hit-col", default=None, help="column that identifies the hit")
ap.add_argument("--floor", type=float, default=15.0,
                help="degrees away from baseline before flagging (arbitrary starting value)")
args = ap.parse_args()

df = pd.read_csv(args.csv)
hit_col = args.hit_col or next((c for c in HIT_COL_GUESSES if c in df.columns), None)
if hit_col is None:
    raise SystemExit("Couldn't guess the hit column. Re-run with --hit-col <name>")

angle_cols = [
    c for c in df.select_dtypes("number").columns
    if c != hit_col and not any(w in c.lower() for w in ["frame", "time", "offset", "idx"])
]

means = df.groupby(hit_col)[angle_cols].mean()
print("=== per-hit values (deg) ===")
print(means.round(1).to_string(), "\n")

flags = []
for hit in means.index:
    baseline = means.drop(index=hit).median()
    for col in angle_cols:
        d = means.loc[hit, col] - baseline[col]
        if pd.notna(d) and abs(d) > args.floor:
            flags.append({
                "hit": int(hit),
                "column": col,
                "diff_deg": round(float(d), 1),
                "direction": "higher" if d > 0 else "lower",
                "value": round(float(means.loc[hit, col]), 1),
                "baseline": round(float(baseline[col]), 1),
            })
            print(f"hit {hit}: {col} is {abs(d):.0f} deg {flags[-1]['direction']} than your other hits "
                  f"({flags[-1]['value']:.0f} vs baseline {flags[-1]['baseline']:.0f})")
if not flags:
    print("no flags")

clip = os.path.basename(args.csv).replace("_hit_windows.csv", "")
out = os.path.join(os.path.dirname(args.csv) or ".", f"{clip}_flags.json")
result = {
    "clip": clip,
    "n_hits": int(len(means)),
    "floor_deg": args.floor,
    "per_hit": json.loads(means.round(1).reset_index().to_json(orient="records")),
    "flags": flags,
}
with open(out, "w") as f:
    json.dump(result, f, indent=2)
print("saved", out)