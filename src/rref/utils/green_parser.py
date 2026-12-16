import json
import math
import re

from src.rref.scores.scores import green_score


CAT_LETTER_MAP = {
    "cat1": "a", "cat2": "b", "cat3": "c",
    "cat4": "d", "cat5": "e", "cat6": "f",
}

# Header regexes: square brackets are REQUIRED, so free phrases such as
# "clinically significant errors" in the explanation are not taken as headers.
_H_SIG = r"\[\s*clinically significant errors\s*\]"
_H_INSIG = r"\[\s*clinically insignificant errors\s*\]"
_H_MATCHED = r"\[\s*matched findings\s*\]"

LLM_KEYS = (
    [f"llm_{c}_{s}" for s in ("significant", "insignificant", "total") for c in CAT_LETTER_MAP]
    + ["llm_avg_total_significant", "llm_avg_total_insignificant",
       "llm_avg_total_errors", "llm_matched_findings"]
)

NAN = float("nan")


def _is_nan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)


# --------------------------------------------------------------------------
# Parsing (identical to rexval_correlation_analysis.py)
# --------------------------------------------------------------------------
def _normalize_key(k: str) -> str:
    return re.sub(r"[^a-z]", "", k.lower())


def _extract_section_text(raw: str, section: str):
    """Returns the text of the 'significant' / 'insignificant' section.
    Returns None if the section is not found (distinct from an empty section)."""
    section = section.lower()

    # --- 1) JSON format ---
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            for k, v in data.items():
                nk = _normalize_key(k)
                if section == "significant" and nk == "clinicallysignificanterrors":
                    return str(v)
                if section == "insignificant" and nk == "clinicallyinsignificanterrors":
                    return str(v)
            for k, v in data.items():
                nk = _normalize_key(k)
                if section in nk and "error" in nk:
                    return str(v)
    except (json.JSONDecodeError, TypeError):
        pass

    # --- 2) Plain text format ---
    if section == "significant":
        pattern = rf"{_H_SIG}\s*:?(.*?)(?={_H_INSIG}|{_H_MATCHED}|$)"
    else:
        pattern = rf"{_H_INSIG}\s*:?(.*?)(?={_H_MATCHED}|$)"

    m = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1)

    return None


def _count_items_for_letter(section_text, letter: str) -> int:
    if not section_text:
        return 0

    # Take this letter's line up to the next "(x) Header:" pattern.
    pattern = rf"\({letter}\)[^:\n]*:\s*(.*?)(?=\(\s*[a-fA-F]\s*\)\s*[A-Z][^:\n]*:|$)"
    m = re.search(pattern, section_text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return 0

    content = m.group(1).strip().strip(" .;\n\t`")

    if content == "" or content.lower() in {"none", "n/a", "-"}:
        return 0

    # Primary: leading number ("3. ...", "0.", "0", "2: ...")
    m_num = re.match(r"^(\d+)\s*(?:[.:)\-]|$|\s)", content)
    if m_num:
        return int(m_num.group(1))

    # Fallback: no number -> count ';'-separated items
    parts = [p for p in content.split(";") if p.strip()]
    return len(parts) if parts else 1


def _extract_matched_text(raw: str):
    """Returns the text of the [Matched Findings] section; None if not found."""
    # --- JSON format ---
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            for k, v in data.items():
                if _normalize_key(k) == "matchedfindings":
                    return str(v)
    except (json.JSONDecodeError, TypeError):
        pass

    # --- Plain text format (square brackets required) ---
    m = re.search(rf"{_H_MATCHED}\s*:?(.*)$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1)
    return None


def _count_matched_findings(text):
    """Prompt format: '<number>. <Finding 1>; <Finding 2>; ...'
    Takes the leading number first; otherwise counts ';'-separated items.
    Returns NaN if the section is missing (not counted as 0)."""
    if text is None:
        return NAN

    content = text.strip().strip(" .;\n\t`")
    if content == "" or content.lower() in {"none", "n/a", "-"}:
        return 0

    m = re.match(r"^(\d+)\s*(?:[.:)\-]|$|\s)", content)
    if m:
        return int(m.group(1))

    parts = [p for p in content.split(";") if p.strip()]
    return len(parts) if parts else 0


def parse_llm_counts(raw):
    """Returns the llm_* counts parsed from the raw text.
    Returns None if it cannot be parsed (empty/invalid text or a missing section)."""
    if not isinstance(raw, str) or not raw.strip():
        return None

    sig_text = _extract_section_text(raw, "significant")
    insig_text = _extract_section_text(raw, "insignificant")

    # Both sections are REQUIRED; otherwise the missing one would silently be 0.
    if sig_text is None or insig_text is None:
        return None

    out = {}
    total_sig = total_insig = 0
    for cat, letter in CAT_LETTER_MAP.items():
        s = _count_items_for_letter(sig_text, letter)
        i = _count_items_for_letter(insig_text, letter)
        out[f"llm_{cat}_significant"] = s
        out[f"llm_{cat}_insignificant"] = i
        out[f"llm_{cat}_total"] = s + i
        total_sig += s
        total_insig += i

    out["llm_avg_total_significant"] = total_sig
    out["llm_avg_total_insignificant"] = total_insig
    out["llm_avg_total_errors"] = total_sig + total_insig

    matched = _count_matched_findings(_extract_matched_text(raw))
    out["llm_matched_findings"] = matched
    # GREEN needs the matched count; without it the score is undefined.
    out["llm_green_score"] = NAN if _is_nan(matched) else green_score(matched, total_sig)
    return out


def _clean_nan(obj):
    """Converts NaN values to null for valid JSON."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nan(v) for v in obj]
    return obj