"""heldout_rerun_tail3.py - eval_final_tail.py (used as it is) with the in-memory patches of heldout_rerun.py random_province:
(1) event MULTE line -> the dwelling rule (dwelling_rule_v4.patch_tail, CHECK D event); (2) the development-split check GATE K
(numbers of the earlier configuration) is reported instead of asserted; (3) batch-4 "ADOPTED" model = the final model
final_model_<tag>.pkl in 'out', pre-event version (W2_event / b2_event), checked against event_pred_final_<tag>.parquet (max |diff| < 1e-6)."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
def tail(vf, se, ft):
    s = open(HERE / "eval_final_tail.py", encoding="utf-8").read()
    s = __import__("dwelling_rule_v4").patch_tail(s, vf, se)
    reps = [
        ('assert g == {"EVENT": (0.799, 0.5522), "NATIONAL": (0.778, 0.5741), "STAGE 2 ALONE": (0.856, 0.4195)}, g',
         'say("  GATE K reported, not asserted (final configuration); earlier configuration: EVENT (0.799, 0.5522), NATIONAL (0.778, 0.5741), '
         'STAGE 2 ALONE (0.856, 0.4195)")'),
        ('MA = pickle.load(open(Path(common.data_path("two_stage_model")), "rb")); st = MA["stage1_state"]; assert MA["cov_cols"] == cov_cols',
         f'MA = pickle.load(open(Path(common.data_path("out")) / "final_model_{ft}.pkl", "rb")); MA["W2"], MA["b2"] = MA["W2_event"], MA["b2_event"]; st = MA["stage1_state"]; '
         f'assert MA["cov_cols"] == cov_cols; say("  batch-4 ADOPTED model = final_model_{ft}.pkl, event version")'),
        ('R0 = pd.read_parquet(Path(common.data_path("event_pred_two_stage")))', f'R0 = pd.read_parquet(Path(common.data_path("out")) / "event_pred_final_{ft}.parquet")'),
        ('CHECK adopted EVENT vs the two-stage event predictions', f'CHECK final EVENT version vs event_pred_final_{ft}.parquet'),
    ]
    for a, b in reps:
        assert s.count(a) == 1, f"eval_final_tail.py: patch target found {s.count(a)} times: {a[:70]}"; s = s.replace(a, b)
    return s
