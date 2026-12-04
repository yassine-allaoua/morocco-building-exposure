"""storey_rule_v2_patch.py - in-memory patch of model_train.py: its storey lines (v32_storeys) are routed through
storey_rule_v2.kinds() with the parameters R; model_train.py itself stays as it is."""
OLD_V32 = ("    E_rc, P_rc = np.where(ok3, k, 2.5), np.where(ok3, (k >= 3).astype(float), 0.5)"
           "                       # RC suburban / rural: H2 / H3\n"
           "    E_uc = np.where(med, np.where(ok3, k, 1.5), np.where(ok5, k, 3.5))                                    # urban city: H3 / H4; medina H1 / H2\n"
           "    P_uc = np.where(med, np.where(ok3, k >= 3, False), np.where(ok5, k >= 3, True)).astype(float)")
def patch_model_train(src, R):
    new = ("    _K = __import__('storey_rule_v2').kinds(h, a.smod.values, med, %r)   # storey rule\n"
           "    E_rc, P_rc, E_uc, P_uc = _K['s']['E'], _K['s']['P3'], _K['c']['E'], _K['c']['P3']" % (R,))
    assert src.count(OLD_V32) == 1, "v32_storeys lines not found exactly once"
    return src.replace(OLD_V32, new)
