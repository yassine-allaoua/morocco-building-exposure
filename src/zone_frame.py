"""zone_frame.py - the frame chain for one commune at a time (nothing is refit): the fitted parts are fixed inputs (frozen:
home-score coefficients and residential buildings per size cell; model: the final model weights; villa_fit_model: the villa parameters
of the model fit per commune). Per commune:
  predict   model_train.py head with the storey rule (storey_rule_v2_patch.py, storey_params): vis_probs, in_medina, v32_storeys;
            logits of the national weights of the final model;
  match     dwelling multiplier (dwelling_rule_v4.py parts, villa parameters from a dict) and the census prior shift adjust() of
            two_stage.py on the commune's residential frame outlines; dw_070 = sum of q x multiplier;
            villa parameters: the commune's villa_fit_model row where it has one; otherwise villa=own: pass 1 with the height-only rule
            (regime h), the villa_fit_v4.py closed form on the commune's own residential urban-cell outlines (census villa target from
            villa_share.py), pass 2 with it, the drift of the fitted share after pass 2 reported; villa=h: height only;
  occupancy dispersed, bands, home score, capacity max(1, round(dw_070)); systematic whole-number fill (zone_lib.systematic);
            residential buildings per outline from the frozen cells;
  quality   residential buildings per census unit > 2 (low-occupancy flag);
  final     the frame file the placement reads ('frame'), sorted by iso, source, id.
Communes: every zone commune outside the 15 labelled communes (in15) that has prep rows (zone_frame_prep.py), attributes
(zone_attributes.py) and image features (zone_gpu_features.py parts in feat=, default the data key zone_features_dir: <region>/
part_<gob|gba>_<nnnn>.npz; a manifest key -> part, row is built once). Per-commune checkpoint folder <out>/frame/out/<iso>/
(exposure_final.parquet, occupancy_sys.parquet, city_w.parquet, villa.json, quality.json, done.json); a commune whose inputs are not
there yet is recorded as waiting, a failure is recorded and skipped. Guards: census row missing, U = 0, NaN shares, no residential
frame outline, missing image features, -511- -> record, skip.
Usage (data json named by EXPOSURE_DATA): python -I -X utf8 zone_frame.py mode=zone [regions=MA-03] [isos=a,b] [villa=own|h] [feat=<folder>] [limit=n]"""
import os, sys, json, time, pickle, glob, traceback, functools
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, shapely, pyarrow.parquet as pq
pd.set_option("compute.use_numexpr", False); pd.set_option("compute.use_bottleneck", False)
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []   # python -I: own folder
import common; common.set_data(os.environ["EXPOSURE_DATA"])
ZR = Path(common.data_path("out")) / "frame"; PREP = ZR / "prep"; AD = ZR / "attr"; ZR.mkdir(parents=True, exist_ok=True)
import zone_lib as ZL
KW = dict(a.split("=", 1) for a in sys.argv[1:])
assert set(KW) <= {"mode", "regions", "isos", "villa", "feat", "limit"} and KW.get("mode") == "zone", KW
MODE = KW["mode"]; VILLA = KW.get("villa", "own"); assert VILLA in ("own", "h"); FEAT = Path(KW.get("feat", common.data_path("zone_features_dir")))
L = []; t0 = time.time()
def say(s=""):
    print(s, flush=True); L.append(str(s)); (ZR / f"zone_frame_{MODE}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
def mins(): return f"({(time.time() - t0) / 60:.1f} min)"
class Skip(Exception): pass
C = ZL.C4; QC = ["qPS", "qCH", "qAV", "qMK"]
FRZ = json.loads(Path(common.data_path("frozen")).read_text())
say(f"zone_frame.py {MODE} {time.strftime('%Y-%m-%d %H:%M:%S')}; frozen set of {FRZ['made']}; villa={VILLA}")

# ---- model_train.py head with the storey rule
import storey_rule_v2 as V2, storey_rule_v2_patch as V2P
RULE = json.load(open(common.data_path("storey_params"), encoding="utf-8"))
src = V2P.patch_model_train(open(HERE / "model_train.py", encoding="utf-8").read(), RULE)
H = {"__name__": "model_train_head"}; argv0 = sys.argv; sys.argv = ["model_train.py"]
exec(compile(src[:src.index("# ---------------- bags (national sample)")], "model_train.py (head, storey rule)", "exec"), H); sys.argv = argv0
rfeat, vis_probs, in_medina, v32_storeys, stack = H["rfeat"], H["vis_probs"], H["in_medina"], H["v32_storeys"], H["stack"]
ts = open(HERE / "two_stage.py", encoding="utf-8").read(); T2 = {"np": np}
exec(ts[ts.index("def sm(z)"):ts.index("def klv(")], T2); exec(ts[ts.index("def adjust("):ts.index("def ece(")], T2)
sm, adjust = T2["sm"], T2["adjust"]
M = pickle.load(open(common.data_path("model"), "rb")); W, b, cov, med = M["W2_national"], M["b2_national"], M["cov_cols"], M["median"]
nc = len(cov); assert W.shape == (nc + 1536, 4) and M["classes"] == C
def logits(a, img, step=20000):
    a = a.reset_index(drop=True); z = np.empty((len(a), 4))
    for c0 in range(0, len(a), step):
        x = np.hstack([rfeat(a.iloc[c0:c0 + step].reset_index(drop=True))[cov].fillna(med).values, img[c0:c0 + step].astype(np.float64)]); z[c0:c0 + step] = x @ W + b
    return z
# ---- census and villa targets (villa_share.py, CHECK V inside)
T = ZL.census_T()
vs = open(HERE / "villa_share.py", encoding="utf-8").read(); cut = 'G["v"] = np.where('; assert vs.count(cut) == 1; vh = vs.split(cut)[0]
ns_ = {"__name__": "villa_census", "os": os}; sys.argv = ["villa_share.py", "unused"]; exec(compile(vh, "villa_share.py (head)", "exec"), ns_); sys.argv = argv0
RG, UG = ns_["RG"], ns_["UG"]; vu = (UG.V / (UG.V + UG.A)).where(UG.V + UG.A > 0); vr = (RG.V / (RG.V + RG.A)).where(RG.V + RG.A > 0)
def v_census(iso):
    v = vu.get(iso, np.nan)
    if pd.notna(v): return float(v), "urban"
    v = vr.get(iso, np.nan); return (float(v), "rural") if pd.notna(v) else (np.nan, "")
V4 = pd.read_csv(common.data_path("villa_fit_model")); VP4 = {r.iso: (r.regime, float(r.f), float(r.g)) for r in V4.itertuples()}
say(f"census rows {len(T)}; villa fit rows {len(VP4)}; villa census targets urban {int(vu.notna().sum())}, rural {int(vr.notna().sum())}")

def mult(a, st, p3, VP):
    """dwelling_rule_v4.py parts, villa parameters from VP (iso -> regime, f, g) in place of the table"""
    RE, FF, GG = {k: v[0] for k, v in VP.items()}, {k: v[1] for k, v in VP.items()}, {k: v[2] for k, v in VP.items()}
    st, p3, area = (np.asarray(x, float) for x in (st, p3, a.area_m2.values)); iso = pd.Series(np.asarray(a.iso.values))
    urb = np.nan_to_num(np.asarray(a.smod.values, float), nan=-1.0) >= 21
    reg = iso.map(RE).fillna("h").values; f = iso.map(FF).fillna(1.0).values.astype(float); g = iso.map(GG).fillna(0.0).values.astype(float)
    pi0 = 1.0 - p3; pi = np.where(reg == "f", f * pi0, np.where(reg == "g", pi0 + g * p3, pi0)); k = np.maximum(1.0, st * area / 80.0)
    Mx = np.ones((len(st), 4)); Mx[:, 1] = np.where(urb, np.maximum(1.0, st), 1.0); Mx[:, 2] = np.where(urb, pi + (1.0 - pi) * k, np.maximum(1.0, st))
    return Mx

def predict(A, IMG):
    PV = vis_probs(A, lambda c0, c1: IMG[c0:c1]); MED = in_medina(A); ST, P3, FLAG, WUC = v32_storeys(A, PV, MED)
    return ST, P3, FLAG, logits(A, IMG), np.asarray(WUC, float), np.asarray(MED, bool)

def match(Z, ci, RES, LF, MULT, Tt):
    rr = np.where(LF & RES)[0]; aF, it, err = adjust(Z[rr], ci[rr], MULT[rr], Tt); assert err < 1e-9, err
    P = np.full((len(Z), 4), np.nan); P[LF] = sm(Z[LF] + aF[ci[LF]]); dw = np.where(LF & RES, np.nansum(P * MULT, 1), 0.0)
    return P, dw, it, err

def v_eval(S, reg, f, g):
    """villa share of AV dwellings given sums S and fixed parameters (villa_fit_v4.py v_fit)"""
    piN = f * S["N0"] if reg == "f" else (S["N0"] + g * S["Pp"] if reg == "g" else S["N0"])
    piM = f * S["M0"] if reg == "f" else (S["M0"] + g * S["Q"] if reg == "g" else S["M0"])
    return piN / (S["K"] - piM) if S["K"] - piM != 0 else np.nan

def occupancy(X):
    """X: frame rows (source, id, iso, ctype, U, area, rectang, isolated10, smod, storeys_mean, dw_070, qPS..qMK) in the fill order"""
    X = X.copy(); X["isolated10"] = X.isolated10.astype(bool); X["dispersed"] = X.smod.isin([10, 11, 12])
    X["band6"] = ZL.band6(X.area.values); X["band7"] = ZL.band7(X.area.values)
    rur = (X.ctype != "urban").values; s = np.empty(len(X)); HS = FRZ["home_score"]
    s[rur] = ZL.home_score(X.area.values[rur], X.dispersed.values[rur], X.isolated10.values[rur], True, HS["rural"])
    s[~rur] = ZL.home_score(X.area.values[~rur], X.dispersed.values[~rur], X.isolated10.values[~rur], False, HS["urban"]); X["score"] = s
    X["cap"] = np.maximum(1, np.round(X.dw_070.values)).astype(int); X["floor"] = X.storeys_mean * X.area
    cell = np.empty(len(X), dtype=object)
    cell[rur] = ZL.nres_cell(X.area.values[rur], X.smod.values[rur], X.rectang.values[rur], False); cell[~rur] = ZL.nres_cell(X.area.values[~rur], None, None, True)
    NR = FRZ["n_res_bld"]; X["n_res_bld"] = [NR["rural_mixed" if r else "urban"][c] for r, c in zip(rur, cell)]
    return pd.concat([ZL.systematic(g) for _, g in X.groupby("iso", sort=False)]).loc[X.index]

def quality(O, names):
    Q = O.groupby("iso", sort=False).agg(ctype=("ctype", "first"), census_units=("U", "first"), outlines=("id", "size"), res_buildings=("n_res_bld", "sum"))
    Q.insert(0, "name", names.reindex(Q.index).values); Q["res_bld_per_census_unit"] = Q.res_buildings / Q.census_units
    Q["flag_low_occupancy"] = Q.res_bld_per_census_unit > 2; return Q

UK = {"rural": "household", "mixed": "household_or_dwelling", "urban": "dwelling"}
def final(X, Q, geom):
    """frame file layout; X: occupancy rows + residential, p_3plus, height_fallback, lon, lat, gba_height_m (+ smod); geom: WKB 4326"""
    X = X.reset_index(drop=True).merge(Q[["name", "flag_low_occupancy", "res_buildings"]].rename_axis("iso").reset_index(), on="iso", how="left", validate="m:1")
    F = pd.DataFrame({
        "source": X.source, "id": X.id, "iso": X.iso, "commune_name": X.name, "census_type": X.ctype, "lon": X.lon, "lat": X.lat,
        "area_m2": X.area, "area_band": X.band7, "smod": X.smod.astype(int), "dispersed": X.dispersed.astype(bool), "isolated10": X.isolated10.astype(bool),
        "obat_residential": X.residential.astype(bool),
        "qPS": X.qPS, "qCH": X.qCH, "qAV": X.qAV, "qMK": X.qMK, "likely_type": X.cls,
        "storeys_mean": X.storeys_mean, "p_3plus": X.p_3plus, "height_fallback": X.height_fallback.astype(bool), "gba_height_m": X.gba_height_m,
        "n_res_bld": X.n_res_bld, "home_score": X.score, "capacity": X.cap.astype(int),
        "units_expected": X.e, "units": X.units_sys.astype(int), "unit_kind": X.ctype.map(UK),
        "commune_census_units": X.U.round().astype(int), "commune_flag_low_occupancy": X.flag_low_occupancy.astype(bool)})
    must = [c for c in F.columns if c != "gba_height_m"]; assert F[must].notna().all().all(), "CHECK missing values"
    assert (F[QC].sum(axis=1) - 1).abs().max() < 1e-9, "CHECK q sum"
    for iso, g in F.groupby("iso"):
        Uc = g.commune_census_units.iloc[0]
        assert g.units.sum() == Uc and abs(g.units_expected.sum() - Uc) <= 1e-6 * Uc, f"CHECK units {iso}"
        assert abs(g.n_res_bld.sum() - Q.loc[iso, "res_buildings"]) <= 1e-9 * Q.loc[iso, "res_buildings"], f"CHECK res {iso}"
        if not X.loc[g.index, "topup"].iloc[0]: assert (g.units <= g.capacity).all(), f"CHECK cap {iso}"
    G = gpd.GeoSeries.from_wkb(geom.reindex(pd.MultiIndex.from_arrays([F.source, F.id])).values, crs=4326); assert G.notna().all(), "geometry missing"
    order = F.sort_values(["iso", "source", "id"], kind="mergesort").index.values
    return gpd.GeoDataFrame(F.loc[order].reset_index(drop=True), geometry=G.iloc[order].reset_index(drop=True))

def run_commune(iso, Ac, IMGc, geom, villa=VILLA, VPfix=None):
    """the chain for one commune; Ac = its frame outlines (attributes + area, rectang, isolated10 of the prep step), IMGc = image rows"""
    if "-511-" in iso: raise Skip("Tanger-Assilah stays out")
    if iso not in T.index: raise Skip("no census row")
    U = ZL.census_units(T, iso); Tt = T.loc[[iso], C].values.astype(float)
    if not U > 0: raise Skip(f"census units {U}")
    if not np.isfinite(Tt).all() or abs(Tt.sum() - 1) > 1e-6: raise Skip(f"census shares {Tt.round(4).tolist()}")
    Ac = Ac.reset_index(drop=True); RES = Ac.obat_use.values != 2; LF = np.ones(len(Ac), bool); ci = np.zeros(len(Ac), int)
    if not RES.any(): raise Skip("no residential frame outline")
    ST, P3, FLAG, Z, WUC, MED = predict(Ac, IMGc); urbres = RES & (np.nan_to_num(Ac.smod.values.astype(float), nan=-1) >= 21)
    v, vsrc = v_census(iso); info = dict(iso=iso, v_target=v, v_src=vsrc, n_urban_cell_res=int(urbres.sum()))
    if VPfix is not None: VP = VPfix; info.update(source="given", regime=VP.get(iso, ("h",))[0])
    elif iso in VP4: VP = {iso: VP4[iso]}; info.update(source="villa fit table", regime=VP4[iso][0], f=VP4[iso][1], g=VP4[iso][2])
    elif villa == "h" or not np.isfinite(v) or not urbres.any():
        VP = {}; info.update(source="height only (regime h)", regime="h", why="villa=h" if villa == "h" else ("no census villa target" if not np.isfinite(v) else "no residential urban-cell outline"))
    else:
        P0, _, _, _ = match(Z, ci, RES, LF, mult(Ac, ST, P3, {}), Tt)
        S0 = ZL.villa_sums(P0[urbres, 2], P3[urbres], ST[urbres], Ac.area_m2.values[urbres]); r0 = ZL.villa_row(S0, v)
        VP = {iso: (r0["regime"], r0["f"], r0["g"])}; info.update(source="own fit (two passes)", regime=r0["regime"], f=r0["f"], g=r0["g"],
                                                                     v_height=r0["v_height"], v_fit_pass1=r0["v_fit"])
    MULT = mult(Ac, ST, P3, VP); P, dw, it, err = match(Z, ci, RES, LF, MULT, Tt); info.update(adjust_iterations=int(it), adjust_err=float(err))
    if info.get("source") == "own fit (two passes)":
        S1 = ZL.villa_sums(P[urbres, 2], P3[urbres], ST[urbres], Ac.area_m2.values[urbres]); info["v_fit_pass2"] = v_eval(S1, *VP[iso])
        info["drift"] = info["v_fit_pass2"] - v
    t_ = T.loc[iso]
    X = Ac[["source", "id", "iso", "area", "rectang", "isolated10", "smod", "lon", "lat", "gba_height_m"]].assign(
        ctype=t_.ctype, U=U, storeys_mean=ST, dw_070=dw, p_3plus=P3, height_fallback=FLAG, residential=RES, **{q: P[:, j] for j, q in enumerate(QC)})
    O = occupancy(X); Q = quality(O, Ac.groupby("iso").commune_name.first()); F = final(O, Q, geom)
    CW = pd.DataFrame({"city_w": WUC, "medina": MED}, index=pd.MultiIndex.from_arrays([Ac.source.values, Ac.id.values]))
    CW = CW.reindex(pd.MultiIndex.from_arrays([F.source.values, F.id.values])); assert CW.city_w.notna().all(), "city weight missing"
    CW = pd.DataFrame({"source": F.source.values, "id": F.id.values, "city_w": CW.city_w.values, "medina": CW.medina.values.astype(bool)})
    return F, O, Q, info, CW

OCOLS = ["source", "id", "iso", "ctype", "area", "dw_070", "U", "storeys_mean", "isolated10", "dispersed", "band6", "band7", "score", "cap", "floor",
         "qPS", "qCH", "qAV", "qMK", "cls", "e", "units_sys", "topup", "n_res_bld"]
# ---- image rows of the zone (GPU parts): manifest key -> part, row; parts cached
def manifest():
    mf, ml = ZR / "feature_manifest.parquet", ZR / "feature_manifest_files.json"
    files = sorted(str(f) for f in FEAT.glob("MA-*/part_*.npz"))
    if mf.exists() and json.loads(ml.read_text()) == files: return pd.read_parquet(mf).set_index("key"), files
    rows = []
    for i, f in enumerate(files):
        z = np.load(f, allow_pickle=False); k = np.char.add(np.char.add(z["source"].astype(str), "|"), z["id"].astype(str))
        rows.append(pd.DataFrame({"key": k, "file": i, "row": np.arange(len(k))}))
    Mf = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["key", "file", "row"])
    Mf = Mf[~Mf.key.duplicated()]; Mf.to_parquet(mf, index=False); ml.write_text(json.dumps(files))
    return Mf.set_index("key"), files

def image_rows(Ac, Mf, files):
    pos = Mf.reindex(Ac.source.astype(str) + "|" + Ac.id.astype(str)); miss = int(pos.file.isna().sum())
    if miss: return None, miss
    fi, ri = pos.file.values.astype(int), pos.row.values.astype(int); out = np.empty((len(Ac), 1536), np.float32)
    for f in np.unique(fi):
        m = fi == f; out[m] = part(files[f])[ri[m]]
    return out, 0

@functools.lru_cache(maxsize=8)
def part(f): return stack([np.load(f, allow_pickle=False)])

PCOLS = ["source", "id", "iso", "in_frame", "in15", "area", "rectang", "isolated10"]
def geom_of(r, iso):
    G = pd.read_parquet(PREP / f"prep_{r}.parquet", columns=["source", "id", "geometry"], filters=[("iso", "==", iso)]); G["id"] = G.id.astype(str)
    return G.set_index(["source", "id"]).geometry

# =====================================================================================================================================
# mode=zone
OD = ZR / "out"; OD.mkdir(parents=True, exist_ok=True)
Mf, files = manifest(); say(f"image feature parts {len(files)}, keys {len(Mf):,} {mins()}")
IXA = json.loads((AD / "zone" / "iso_batch.json").read_text()) if (AD / "zone" / "iso_batch.json").exists() else {}
REGS = sorted(f.stem.split("_")[1] for f in PREP.glob("prep_MA-*.parquet")); REG = KW["regions"].split(",") if "regions" in KW else REGS
WANT = set(KW["isos"].split(",")) if "isos" in KW else None; LIM = int(KW.get("limit", 10 ** 9)); n_run = 0; LOGR = []
for r in REG:
    PR = pd.read_parquet(PREP / f"prep_{r}.parquet", columns=PCOLS); PR["id"] = PR.id.astype(str); PR = PR[PR.in_frame.astype(bool) & ~PR.in15.astype(bool)]
    isos = sorted(set(PR.iso) if WANT is None else set(PR.iso) & WANT); say(f"{r}: {len(isos)} communes, {len(PR):,} frame outlines {mins()}")
    for iso in isos:
        od = OD / iso
        if (od / "done.json").exists(): continue
        if n_run >= LIM: break
        t1 = time.time(); rec = dict(iso=iso, region=r)
        try:
            if iso not in IXA: raise Skip("attributes not made yet")
            Aa = pd.read_parquet(AD / "zone" / IXA[iso], filters=[("iso", "==", iso)]); Aa["id"] = Aa.id.astype(str)
            Ac = PR[PR.iso == iso].drop(columns=["in_frame", "in15", "iso"]).merge(Aa, on=["source", "id"], how="left", validate="1:1")
            if Ac.iso.isna().any(): raise Skip(f"{int(Ac.iso.isna().sum())} frame outlines without attributes")
            IMGc, miss = image_rows(Ac, Mf, files)
            if miss: raise Skip(f"{miss} of {len(Ac)} frame outlines without image features")
            Fc, Oc, Qc, info, CWc = run_commune(iso, Ac, IMGc, geom_of(r, iso)); n_run += 1
            od.mkdir(parents=True, exist_ok=True)
            Fc.to_parquet(od / "exposure_final.parquet", index=False); Oc[OCOLS].to_parquet(od / "occupancy_sys.parquet", index=False)
            CWc.to_parquet(od / "city_w.parquet", index=False)   # city weight of the storey step (heights step input, zone_heights.py)
            (od / "villa.json").write_text(json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in info.items()}, indent=1))
            (od / "quality.json").write_text(Qc.reset_index().to_json(orient="records", indent=1))
            rec.update(status="done", outlines=len(Fc), units=int(Fc.units.sum()), villa=info["source"], regime=info.get("regime"),
                       drift=info.get("drift"), flag=bool(Qc.flag_low_occupancy.iloc[0]), minutes=round((time.time() - t1) / 60, 2))
            (od / "done.json").write_text(json.dumps(rec))
        except Skip as e:
            rec.update(status="waiting / skipped", why=str(e))
        except Exception as e:
            rec.update(status="FAILED", why=repr(e)[:300], tb=traceback.format_exc()[-800:])
        LOGR.append(rec); say(f"  {iso}: {rec.get('status')} {rec.get('why', '')} {rec.get('villa', '')} {mins()}")
    if n_run >= LIM: break
if LOGR: pd.DataFrame(LOGR).to_csv(OD / f"run_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)
say(f"done: {sum(1 for x in LOGR if x.get('status') == 'done')} communes made this run, "
    f"{sum(1 for x in LOGR if x.get('status') == 'FAILED')} failed, {sum(1 for x in LOGR if x.get('status', '').startswith('waiting'))} waiting {mins()}")
