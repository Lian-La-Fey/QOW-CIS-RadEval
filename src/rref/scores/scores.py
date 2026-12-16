CLINICAL_WEIGHTS = {
    "urgent": 1.0,
    "actionable_not_urgent": 0.5,
    "not_actionable_not_urgent": 0.25,
    "benign_expected": 0.0,
}

CRIMSON_ATTR_WEIGHTS = {
    "significant": 0.5,
    "negligible": 0.0
}

W_MAX = max(CLINICAL_WEIGHTS.values())
K_ZERO = 3


def clinical_weight(level, weights=CLINICAL_WEIGHTS):
    return weights[level]


# ================================
# GREEN
# ================================
def green_score(matched, significant_errors):
    """M / (M + sum E_sig), or 0 if M = 0"""
    return matched / (matched + significant_errors) if matched > 0 else 0.0


# ================================
# CRIMSON
# ================================
def crimson_attr_error(severities, attr_weights=CRIMSON_ATTR_WEIGHTS):
    """E_attr,i = sum_j w_attr(e_j,i)"""
    return sum(attr_weights[s] for s in severities)


def crimson_credit(matched, weights=CLINICAL_WEIGHTS, attr_weights=CRIMSON_ATTR_WEIGHTS):
    """C = sum_i w_i * w_i / (w_i + E_attr,i)"""
    credit = 0.0
    for level, severities in matched:
        w = clinical_weight(level, weights)
        if w <= 0:
            continue  # a finding with w_i = 0 adds no credit (avoids 0/0)
        e_attr = crimson_attr_error(severities, attr_weights)
        credit += w * w / (w + e_attr)
    return credit


def crimson_raw(credit, w_ref, e_false):
    """raw score S"""
    if w_ref > 0:
        return (credit - e_false) / w_ref
    if e_false > 0:
        return -e_false
    return 1.0  # no positive findings in either report


def crimson_from_masses(credit, w_ref, e_false):
    """negative raw scores mapped to -A/(1+A), A = E_false - C"""
    s = crimson_raw(credit, w_ref, e_false)
    if s >= 0:
        return s
    a = e_false - credit
    return -a / (1.0 + a)


def crimson_masses(matched, false, missing, w_ref_all, weights=CLINICAL_WEIGHTS, attr_weights=CRIMSON_ATTR_WEIGHTS):
    """
    C       : matched-finding credit
    W_ref   : total clinical weight of the reference findings
    E_false : total clinical weight of the false findings
    """
    credit = crimson_credit(matched, weights, attr_weights)
    w_ref = w_ref_all if w_ref_all is not None else (
        sum(clinical_weight(l, weights) for l, _ in matched)
        + sum(clinical_weight(l, weights) for l in missing))
    e_false = sum(clinical_weight(l, weights) for l in false)
    return credit, w_ref, e_false


def crimson_score(matched, false, missing, w_ref_all,
                  weights=CLINICAL_WEIGHTS, attr_weights=CRIMSON_ATTR_WEIGHTS):
    return crimson_from_masses(*crimson_masses(matched, false, missing, w_ref_all, weights, attr_weights))


# ================================
# NCS
# ================================
def attr_norm_weight(severity, tiers):
    """Normalized tier weight n_t = raw_t / max raw """
    return tiers.get(severity) / max(tiers.values())


def retained_fraction(severities, tiers, k_zero):
    """q_i = max(0, 1 - sum_j n_t(j) / K)"""
    return max(0.0, 1.0 - sum(attr_norm_weight(s, tiers) for s in severities) / k_zero)


def ncs_masses(matched, false, missing, weights=CLINICAL_WEIGHTS, tiers=CRIMSON_ATTR_WEIGHTS, k_zero=K_ZERO):
    """weighted masses (TP_w, TP_pw, FP_w, FN_w)"""
    tp_w = tp_pw = 0.0
    for level, severities in matched:
        w = clinical_weight(level, weights)
        tp_w += w
        tp_pw += w * retained_fraction(severities, tiers, k_zero)
    fp_w = sum(clinical_weight(l, weights) for l in false)
    fn_w = sum(clinical_weight(l, weights) for l in missing)
    return tp_w, tp_pw, fp_w, fn_w


def ncs_value(tp_w, tp_pw, fp_w, fn_w, eps=1e-9):
    """NCS of one pair or of summed masses (no damping)"""
    return (tp_pw - fp_w - fn_w) / (tp_w + fp_w + fn_w + eps)


def ncs_pair(tp_w, tp_pw, fp_w, fn_w, kappa=W_MAX, eps=1e-9):
    """negative values damped by U = E / (E + kappa)"""
    base = ncs_value(tp_w, tp_pw, fp_w, fn_w, eps)
    err = fp_w + fn_w
    damping = err / (err + kappa)
    return base, (base if base >= 0 else damping * base)


def ncs_dataset(pair_masses, eps=1e-9):
    """
    dataset-level NCS (micro-averaged).
    pair_masses: list of (TP_w, TP_pw, FP_w, FN_w) tuples, one per pair.
    """
    tp_w = sum(m[0] for m in pair_masses)
    tp_pw = sum(m[1] for m in pair_masses)
    fp_w = sum(m[2] for m in pair_masses)
    fn_w = sum(m[3] for m in pair_masses)
    return ncs_value(tp_w, tp_pw, fp_w, fn_w, eps)


def evaluate_pair(matched, false, missing, w_ref_all):
    """Return CRIMSON, NCS, NCS_pair and all weighted masses."""
    tp_w, tp_pw, fp_w, fn_w = ncs_masses(matched, false, missing)
    C, W_ref, E_false = crimson_masses(matched, false, missing, w_ref_all)
    ncs, ncs_p = ncs_pair(tp_w, tp_pw, fp_w, fn_w)
    return {
        "crimson": crimson_from_masses(C, W_ref, E_false),
        "ncs": ncs,
        "ncs_pair": ncs_p,
        # NCS masses
        "tp_w": tp_w,
        "tp_pw": tp_pw,
        "fp_w": fp_w,
        "fn_w": fn_w,
        # CRIMSON masses
        "C": C,
        "W_ref": W_ref,
        "E_false": E_false,
    }