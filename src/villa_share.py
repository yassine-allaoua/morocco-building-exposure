"""villa_share.py - census villa and apartment dwellings per commune (RGPH 2024), the part the model-fit and zone-frame
scripts execute (everything above the line G["v"] = ...): RG (rural douars, villa col 10 'villa ou niveau de villa', apartment col 11
'appartement', shares scaled to households), UG (urban communes, cols 7 / 8, scaled to dwellings), with the four model classes;
CHECK V: (V + A) / all class counts = the AV share of census_targets (1e-9) for every commune. Executed as a slice by its callers
(not run on its own)."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False); sys.stdout.reconfigure(encoding="utf-8")
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
OUT = open(os.devnull, "w", encoding="utf-8")   # messages are printed only
def say(s=""): print(s, flush=True); OUT.write(str(s) + "\n"); OUT.flush()
C = ["PS", "CH", "AV", "MK"]
iso = set(gpd.read_file(common.data_path("communes"), ignore_geometry=True).ISO); key = {"-".join(i.split("-")[2:]): i for i in iso}
# ---- rural (villa / apartment kept apart)
R = pd.read_excel(common.data_path("census_douars"), sheet_name=1, header=None, skiprows=4, dtype={0: str})
R = R[R[0].astype(str).str.fullmatch(r"\d{11,13}")].copy(); R[0] = R[0].str.zfill(13)
for c in [8] + list(range(10, 18)): R[c] = pd.to_numeric(R[c], errors="coerce")
R["iso"] = (R[0].str[:3] + "-" + R[0].str[3:7]).map(key); R = R[R.iso.notna() & (R[8] > 0)]
sh = R[list(range(10, 18))].fillna(0); R["PS"], R["CH"], R["AV"], R["MK"] = sh[15], sh[12] + sh[13] + sh[16], sh[10] + sh[11], sh[14] + sh[17]
R["V"], R["A"] = sh[10], sh[11]; R["tot"] = R[C].sum(1); R = R[R.tot > 0]
for c in C + ["V", "A"]: R[c] = R[c] / R.tot * R[8]
RG = R.groupby("iso")[C + ["V", "A"]].sum()
# ---- urban
U = pd.read_excel(common.data_path("census_urban"), sheet_name=0, header=None, skiprows=5, dtype={0: str}); U = U[U[0].notna()].copy()
def uiso(code):
    for r in (1, 2):
        b = code[r:]
        if len(b) in (7, 8) and b[:3] + "-" + b[3:7] in key: return key[b[:3] + "-" + b[3:7]]
    return None
U = U[U[1].astype(str).str.match(r"(Commune|Arrondissement) ")].copy(); U["iso"] = U[0].map(uiso); U = U[U.iso.notna()].copy()
num = lambda s: pd.to_numeric(s, errors="coerce")
U["n"], villa, apt, somm, aut, wo = num(U[2]), num(U[7]), num(U[8]), num(U[12]), num(U[14]), num(U[48])
ok = U.n.notna() & villa.notna() & apt.notna() & somm.notna() & aut.notna() & wo.notna()
U = U[ok].assign(PS=wo[ok], AV=villa[ok] + apt[ok], MK=somm[ok] + aut[ok], V=villa[ok], A=apt[ok]); U["CH"] = (100 - U.PS - U.AV - U.MK).clip(lower=0)
U["tot"] = U[C].sum(1)
for c in C + ["V", "A"]: U[c] = U[c] / U.tot * U.n
UG = U.groupby("iso")[C + ["V", "A"]].sum()
G = RG.add(UG, fill_value=0)
T = pd.read_csv(common.data_path("census_targets")).set_index("iso")
gv = np.abs((G.V + G.A) / G[C].sum(1) - T.AV.reindex(G.index)).max()
say(f"CHECK V: communes {len(G)}; max |(V + A) / all - census AV share| {gv:.1e}"); assert gv < 1e-9, "CHECK V failed"
G["v"] = np.where(G.V + G.A > 0, G.V / (G.V + G.A).where(G.V + G.A > 0, 1), np.nan)
