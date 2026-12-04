"""villa_checks.py - the villa checks of Section 6.3 / Online Resource 8 with the final fit. The rows of the three villa keys
(heldout_villa_close, heldout_villa_location, heldout_villa_tagged) keep their buildings, weights, smod and area; qAV / storeys_mean /
p_3plus are replaced by the final fit's predictions on the national sample (national_pred_final) by source + id; rows without a
prediction (split pieces of the all-buildings frame) are dropped and counted. Then heldout.py --test villa runs on a data json that
points the three keys to the swapped rows. Writes villa_checks/heldout_rows/*.parquet, data_villa.json, villa_rows.txt and
out/heldout_villa_*.txt under 'out'. Usage: python -I -X utf8 villa_checks.py   (data json named by EXPOSURE_DATA)"""
import json, os, subprocess, sys
os.environ["NUMEXPR_MAX_THREADS"] = "1"
import pandas as pd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common; common.set_data(os.environ["EXPOSURE_DATA"])
OD = os.path.join(common.data_path("out"), "villa_checks"); RD = f"{OD}/heldout_rows"
os.makedirs(RD, exist_ok=True); os.makedirs(f"{OD}/out", exist_ok=True)
J = dict(common.DATA)
P = pd.read_parquet(common.data_path("national_pred_final"), columns=["source", "id", "qAV", "storeys_mean", "p_3plus"])
P["id"] = P.id.astype(str); assert not P.duplicated(["source", "id"]).any()
L = []
for key, cols in (("heldout_villa_close", ["qAV", "storeys_mean", "p_3plus"]), ("heldout_villa_location", ["qAV", "p_3plus"]),
                  ("heldout_villa_tagged", ["p_3plus"])):
    X = pd.read_parquet(J[key]); n0 = len(X); X["id"] = X.id.astype(str); order = list(X.columns)
    Y = X.drop(columns=cols).merge(P[["source", "id"] + cols], on=["source", "id"], how="inner", validate="m:1")[order]
    f = f"{RD}/{os.path.basename(J[key])}"; Y.to_parquet(f, index=False); J[key] = f
    L.append(f"{key}: release rows {n0:,}; with a final-fit prediction {len(Y):,} ({len(Y) / n0:.3f}); dropped {n0 - len(Y):,}")
json.dump(J, open(f"{OD}/data_villa.json", "w", encoding="utf-8"), indent=1)
open(f"{OD}/villa_rows.txt", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)
r = subprocess.run([sys.executable, "-I", "-X", "utf8", f"{HERE}/heldout.py", "--data", f"{OD}/data_villa.json",
                    "--out", f"{OD}/out", "--test", "villa"], capture_output=True, text=True, encoding="utf-8")
print(r.stdout[-4000:], r.stderr[-3000:]); assert r.returncode == 0
