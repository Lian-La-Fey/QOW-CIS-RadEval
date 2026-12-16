import json
import re

from src.rref.scores.scores import evaluate_pair, CLINICAL_WEIGHTS, CRIMSON_ATTR_WEIGHTS


# Unknown clinical_significance -> level equal to the old default weight of 0.25
UNKNOWN_LEVEL = "not_actionable_not_urgent"

# Id not found in the report -> zero-weight level
ZERO_LEVEL = "benign_expected"

# Unknown attribute-error severity -> conservatively treated as "significant"
UNKNOWN_SEVERITY = "significant"

RESULT_KEYS = [
    "crimson", "ncs", "ncs_pair", 
    "tp_w", "tp_pw", "fp_w", "fn_w", 
    "C", "W_ref", "E_false"
]


# ----------------------------------------------------------------------
# PARSING
# ----------------------------------------------------------------------
def extract_json(raw):
    """Extract the first JSON object with an 'errors' key from llm_custom_raw."""
    if isinstance(raw, dict):
        return raw if "errors" in raw else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = re.sub(r"```(?:json)?", "", raw).strip()
    dec = json.JSONDecoder()
    for m in list(re.finditer(r"\{", text))[:60]:
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and "errors" in obj:
            return obj
    return None


def get_evaluation(rec, raw_col="llm_custom_raw", parsed_col="llm_custom_parsed"):
    ev = rec.get(parsed_col)
    if isinstance(ev, str):
        ev = extract_json(ev)
    if isinstance(ev, dict) and "errors" in ev:
        return ev
    return extract_json(rec.get(raw_col))


def _level(finding):
    lvl = str(finding.get("clinical_significance", "")).strip().lower()
    return lvl if lvl in CLINICAL_WEIGHTS else UNKNOWN_LEVEL


def _severity(err):
    sev = str(err.get("severity", "")).strip().lower()
    return sev if sev in CRIMSON_ATTR_WEIGHTS else UNKNOWN_SEVERITY


def to_pair_inputs(ev):
    """
    Convert an LLM evaluation into evaluate_pair() inputs:
      matched : [(level, [severity, ...]), ...]   (one item per unique ref_id)
      false   : [level, ...]                      (false predicted findings)
      missing : [level, ...]                      (missing reference findings)
    """
    errors = ev.get("errors") or {}
    refs = ev.get("reference_findings") or []
    preds = ev.get("predicted_findings") or []

    ref_level = {r.get("id"): _level(r) for r in refs if isinstance(r, dict)}
    pred_level = {p.get("id"): _level(p) for p in preds if isinstance(p, dict)}

    attr_by_ref = {}
    for e in errors.get("attribute_errors") or []:
        if isinstance(e, dict):
            attr_by_ref.setdefault(e.get("ref_id"), []).append(_severity(e))

    matched, seen = [], set()
    for m in ev.get("matched_findings") or []:
        rid = m.get("ref_id") if isinstance(m, dict) else None
        if rid is None or rid in seen:
            continue
        seen.add(rid)
        matched.append((ref_level.get(rid, ZERO_LEVEL), attr_by_ref.get(rid, [])))

    false = [pred_level.get(i, ZERO_LEVEL)
             for i in dict.fromkeys(errors.get("false_findings") or [])]
    missing = [ref_level.get(i, ZERO_LEVEL)
               for i in dict.fromkeys(errors.get("missing_findings") or [])]
    w_ref_all = sum(CLINICAL_WEIGHTS[l] for l in ref_level.values())
    return matched, false, missing, w_ref_all


def score_record(rec, raw_col="llm_custom_raw", parsed_col="llm_custom_parsed"):
    ev = get_evaluation(rec, raw_col=raw_col, parsed_col=parsed_col)
    result = None
    if ev is not None:
        try:
            result = evaluate_pair(*to_pair_inputs(ev))
        except (TypeError, KeyError, AttributeError, ValueError, ZeroDivisionError):
            result = None
    if result is None:
        rec.update({k: None for k in RESULT_KEYS})
        rec["crimson_parse_ok"] = False
        return False
    rec.update(result)
    rec["crimson_parse_ok"] = True
    return True