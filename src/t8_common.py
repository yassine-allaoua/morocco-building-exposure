"""t8_common.py - shared definitions of the Table 8 sensitivity runs. Fifteen communes: the 14 demonstration communes and one commune
of the study zone (MA-07-427-0715). Each case changes one option of the chain (several in the joint cases); its frame and heights are
in the case folders (data keys table8_frame and table8_heights; the case 'sfr' uses the base frame and heights and changes the
apartment size only). Every case is placed with the final rules: no flat under 50 m2 of apartment floor in every commune
(ZONE_MIN50_HARD=1) and urban outlines under 20 m2 not buildings (ZONE_MIN_AREA=20) in the urban communes."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zone_settings as ZS          # noqa: E402

SIDI = "MA-07-427-0715"
DEMO14 = sorted(ZS.DEMONSTRATION)
ISOS = DEMO14 + [SIDI]
# case -> options. storey: storey-rule parameters of the case; w: urban-centre weight corrected (refit); model: refit of the final
# configuration with that option; villa: villa target by height only where the commune has no urban census row; enl: 2012 dwelling
# sizes in urban cells (85 m2 per flat, 101 m2 per house dwelling); sfr: apartment size S from the final model's own frame rows.
CASES = {
    "base": {},
    "lo": dict(storey="storey mixes, low end"),
    "hi": dict(storey="storey mixes, high end"),
    "w6": dict(w=True, model="refit with the corrected urban-centre weight"),
    "h3": dict(storey="medina storeys all 2", model="refit with that storey rule"),
    "vs": dict(villa=True),
    "enl": dict(enl=True),
    "jlo": dict(storey="storey mixes, low end (joint)", w=True, villa=True, enl=True),
    "jhi": dict(storey="storey mixes, high end (joint)", w=True, villa=True, enl=True),
    "sfr": dict(sfr=True),
}
LABEL = {"base": "Final model", "lo": "Storey mixes, low end", "hi": "Storey mixes, high end", "w6": "Urban-centre weight corrected (refit)",
         "h3": "Medina storeys all 2 (refit)", "vs": "Villa target: height only where no urban census",
         "enl": "Dwelling sizes, 2012 national housing survey (urban cells)", "jlo": "Joint, storeys low", "jhi": "Joint, storeys high",
         "sfr": "Apartment size from the final model's own buildings"}
NEWKEY = "zone_apartment_min_50m2_hard"   # summary key of the 50 m2 rule (placement.py)


def frame_case(case):
    """the case whose frame / heights a case uses (sfr changes placement inputs only)"""
    return "base" if CASES[case].get("sfr") else case
