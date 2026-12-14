"""Grounded scorer (paper §6.1 and Appendix C), applied to the CORD adapter.

Fixed denominators: every requested header field of every document is scored whether or
not a system emits it.  Missing, duplicated or malformed records are invalid outputs with
correctness zero.  Field correctness requires the decoded state, and for PRESENT fields a
normalized raw-value match with ONE annotated occurrence together with the two-sided 80%
source-unit overlap with that same occurrence's mapped unit set (Appendix C, C_f).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .contract import STATES, normalize_primary, serialize

OVERLAP = Fraction(4, 5)
# v1 = the frozen Phase B scorer (reports/RESULTS.json; reuse rule "none"); v2 = review fixes + Appendix C reuse rule
# "void_all" (docs/COMPARISON-PROTOCOL.md).  Every v2 summary carries this tag; reports refuse mixed versions.
SCORER_VERSION = "v2"


def overlap_ok(selected: set, mapped: set, threshold: Fraction = OVERLAP) -> bool:
    if not mapped or not selected:
        return False
    common = len(selected & mapped)
    return (common * threshold.denominator >= len(mapped) * threshold.numerator and
            common * threshold.denominator >= len(selected) * threshold.numerator)


def occurrence_correct(text: str, units: set, occ: dict, norm: Callable = normalize_primary,
                       threshold: Fraction = OVERLAP) -> bool:
    mapped = set(occ["units"])
    if not mapped:
        return False
    return norm(text) == norm(occ["text"]) and overlap_ok(units, mapped, threshold)


# --------------------------------------------------------------------------- output contract
def check_field_record(rec: dict | None, doc: dict) -> tuple[bool, str]:
    """Common output contract (§6.2).  Returns (valid, reason)."""
    if rec is None:
        return False, "missing_record"
    if rec.get("valid") is not True:
        return False, rec.get("invalid_reason", "declared_invalid")
    state = rec.get("state")
    if state not in STATES:
        return False, "invalid_state"
    units = rec.get("units")
    text = rec.get("text")
    if not isinstance(units, list) or not isinstance(text, str) or not all(isinstance(u, str) for u in units):
        return False, "malformed"
    if state != "PRESENT":
        if units or text:
            return False, "empty_state_with_value"
        return True, "ok"
    if not units:
        return False, "present_without_units"
    try:
        ser = serialize(units, doc["units"])
    except ValueError as exc:
        return False, f"bad_units:{exc}"
    pages = {u["page"] for u in doc["units"] if u["id"] in set(units)}
    if len(pages) < 1:
        return False, "bad_pages"
    if ser != text or not text:
        return False, "text_not_unchanged_serialization"
    return True, "ok"


# --------------------------------------------------------------------------- header scoring
def score_header(docs: list[dict], predictions: dict[str, dict], norm: Callable = normalize_primary,
                 threshold: Fraction = OVERLAP) -> dict:
    """predictions: document_id -> {"fields": [record, ...], ...}."""
    records = []
    for doc in docs:
        pred_doc = predictions.get(doc["id"], {})
        by_name = defaultdict(list)
        for r in pred_doc.get("fields", []) or []:
            if isinstance(r, dict) and isinstance(r.get("name"), str):
                by_name[r["name"]].append(r)
        for gold in doc["fields"]:
            cands = by_name.get(gold["name"], [])
            rec = cands[0] if len(cands) == 1 else None
            valid, reason = check_field_record(rec, doc)
            if len(cands) > 1:
                valid, reason = False, "duplicate_record"
            units = set(rec["units"]) if valid else set()
            state = rec["state"] if valid else None
            text = rec["text"] if valid else ""
            correct = False
            matched_occ = None
            if valid and state == gold["state"]:
                if gold["state"] != "PRESENT":
                    correct = True
                else:
                    for oi, occ in enumerate(gold["occurrences"]):
                        if occurrence_correct(text, units, occ, norm, threshold):
                            correct, matched_occ = True, oi
                            break
            # pre-alignment (raw value) correctness: generators may emit text that fails grounding
            raw = rec.get("raw_value", rec.get("text", "")) if rec is not None else ""
            raw_state = rec.get("raw_state", rec.get("state")) if rec is not None else None
            raw_ok = False
            if rec is not None and len(cands) == 1 and raw_state == gold["state"]:
                if gold["state"] != "PRESENT":
                    raw_ok = not raw
                else:
                    raw_ok = isinstance(raw, str) and bool(raw) and any(norm(raw) == norm(o["text"]) for o in gold["occurrences"])
            strict = bool(correct and gold["state"] == "PRESENT" and any(text == o["text"] for o in gold["occurrences"])) or (correct and gold["state"] != "PRESENT")
            exact_set = bool(valid and gold["state"] == "PRESENT" and state == "PRESENT" and any(units == set(o["units"]) and o["units"] for o in gold["occurrences"]))
            records.append({
                "document_id": doc["id"], "field": gold["name"], "gold_state": gold["state"],
                "pred_state": state, "valid": valid, "invalid_reason": None if valid else reason,
                "correct": correct, "raw_value_correct": raw_ok, "strict_correct": strict,
                "exact_unit_set": exact_set, "matched_occurrence": matched_occ,
                "eligible_primary": gold["state"] in ("PRESENT", "ABSENT"),
                # a record that claims PRESENT (including a failed-alignment PRESENT) is a predicted positive (§6.2)
                "claimed_present": bool(len(cands) == 1 and isinstance(rec, dict) and rec.get("state") == "PRESENT"),
            })
    return summarize_header(records) | {"records": records}


def summarize_header(records: list[dict]) -> dict:
    elig = [r for r in records if r["eligible_primary"]]
    present = [r for r in elig if r["gold_state"] == "PRESENT"]

    def acc(rs, key="correct"):
        return (sum(r[key] for r in rs) / len(rs)) if rs else None

    per_field = defaultdict(list)
    for r in elig:
        per_field[r["field"]].append(r)
    field_present = {f: [r for r in rs if r["gold_state"] == "PRESENT"] for f, rs in per_field.items()}
    macro_present = [acc(rs) for rs in field_present.values() if rs]
    docs = defaultdict(list)
    for r in elig:
        docs[r["document_id"]].append(r["correct"])
    confusion = Counter((r["gold_state"], r["pred_state"] if r["valid"] else "INVALID") for r in records)
    # field-level P/R/F1 over PRESENT predictions (a PRESENT prediction is a positive)
    tp = sum(1 for r in elig if r["correct"] and r["gold_state"] == "PRESENT")
    pred_pos = sum(1 for r in elig if r["claimed_present"])
    gold_pos = len(present)
    prec = tp / pred_pos if pred_pos else None
    rec = tp / gold_pos if gold_pos else None
    f1 = (2 * tp / (pred_pos + gold_pos)) if (pred_pos + gold_pos) else None
    return {
        "n_eligible": len(elig), "n_present": len(present),
        "Acc_g": acc(elig), "Acc_g_correct": sum(r["correct"] for r in elig),
        "present_only_acc": acc(present),
        "present_field_macro_acc": (sum(macro_present) / len(macro_present)) if macro_present else None,
        "raw_value_acc": acc(elig, "raw_value_correct"),
        "strict_raw_string_acc": acc(elig, "strict_correct"),
        "exact_unit_set_acc_present": acc(present, "exact_unit_set"),
        "all_header_correct_doc_acc": (sum(all(v) for v in docs.values()) / len(docs)) if docs else None,
        "precision": prec, "recall": rec, "f1": f1,
        "invalid_outputs": sum(1 for r in records if not r["valid"]),
        "invalid_reasons": dict(Counter(r["invalid_reason"] for r in records if not r["valid"])),
        "state_confusion": {f"{g}->{p}": c for (g, p), c in sorted(confusion.items())},
        "per_field_acc": {f: acc(rs) for f, rs in sorted(per_field.items())},
    }


# --------------------------------------------------------------------------- keys
def score_keys(docs: list[dict], predictions: dict[str, dict], header: dict,
               norm: Callable = normalize_primary, threshold: Fraction = OVERLAP) -> dict:
    """End-to-end key-link F1 and no-key accuracy (Appendix C)."""
    rec_by = {(r["document_id"], r["field"]): r for r in header["records"]}
    tp = fp = fn = 0
    nokey_total = nokey_ok = 0
    for doc in docs:
        preds = {r.get("name"): r for r in predictions.get(doc["id"], {}).get("fields", []) or []}
        for gold in doc["fields"]:
            hr = rec_by[(doc["id"], gold["name"])]
            rec = preds.get(gold["name"])
            # any emitted link counts, including one attached to an invalid value record (Appendix C)
            emitted = bool(rec is not None and rec.get("key_units") and not rec.get("no_key", False))
            key_ok = emitted and _ids_ok(rec.get("key_units"), doc)
            key_units = set(rec.get("key_units")) if key_ok else set()
            # a malformed key (repeated, unknown or non-string IDs) is an emitted link that cannot be a true positive (R10)
            has_target = gold["state"] == "PRESENT" and any(o.get("key_units") is not None and o.get("has_key") for o in gold["occurrences"])
            hit = False
            if key_ok and has_target and hr["valid"] and hr["pred_state"] == "PRESENT":
                units = set(rec["units"])
                for occ in gold["occurrences"]:
                    if not occ.get("has_key"):
                        continue
                    if occurrence_correct(rec["text"], units, occ, norm, threshold) and overlap_ok(key_units, set(occ["key_units"] or []), threshold):
                        hit = True
                        break
            if hit:
                tp += 1
            elif emitted:
                fp += 1
            if has_target and not hit:
                fn += 1
            if gold["state"] == "PRESENT" and gold["occurrences"] and all(not o.get("has_key") for o in gold["occurrences"]):
                nokey_total += 1
                if hr["correct"] and rec is not None and rec.get("no_key", False):
                    nokey_ok += 1
    denom = 2 * tp + fp + fn
    return {"key_tp": tp, "key_fp": fp, "key_fn": fn,
            "key_link_f1": (2 * tp / denom) if denom else None,
            "no_key_total": nokey_total, "no_key_acc": (nokey_ok / nokey_total) if nokey_total else None}


def _ids_ok(ids, doc: dict) -> bool:
    """A purported unit set is well formed: a nonempty list of unique IDs that exist in the document."""
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids) or len(ids) != len(set(ids)):
        return False
    known = doc.get("_known_ids")
    if known is None:
        known = {u["id"] for u in doc["units"]}
    return set(ids) <= known


# --------------------------------------------------------------------------- line items
REUSE_RULES = ("void_all", "keep_first", "none")


def cell_valid(cell: dict | None, doc_units) -> bool:
    """A PRESENT cell is valid only when its IDs are unique and known and its text is the unchanged serialization
    of those IDs (the header contract of check_field_record, applied to cells; review R01)."""
    if not isinstance(cell, dict) or cell.get("state") != "PRESENT" or cell.get("invalid"):
        return False
    ids, text = cell.get("units"), cell.get("text")
    if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids)
            or not isinstance(text, str) or not text):
        return False
    try:
        return serialize(ids, doc_units) == text
    except ValueError:
        return False


def _cell_correct(pred_cell: dict | None, gold_cell: dict, norm, threshold, doc_units=None) -> bool:
    if gold_cell["state"] != "PRESENT" or pred_cell is None or pred_cell.get("state") != "PRESENT":
        return False
    if doc_units is not None and not cell_valid(pred_cell, doc_units):
        return False
    return occurrence_correct(pred_cell.get("text", ""), set(pred_cell.get("units", [])),
                              {"text": gold_cell["text"], "units": gold_cell["units"]}, norm, threshold)


def _clean_cell(v):
    """A cell is either a clean ABSENT record (no text, no IDs) or a predicted PRESENT cell.  Anything else -- an
    ABSENT record carrying text or IDs, an unknown state, or a non-object value -- is a malformed nonempty cell and
    becomes an invalid PRESENT cell: a predicted positive that earns nothing and blocks an exact row (review R01)."""
    if v is None:
        return None
    if isinstance(v, dict):
        st = v.get("state")
        if st == "PRESENT":
            return v
        if st in ("ABSENT", "UNREADABLE", None) and not v.get("text") and not v.get("units"):
            return v
    return {"state": "PRESENT", "text": "", "units": [], "invalid": True, "reason": "malformed_cell"}


def _str_ids(cell: dict) -> list:
    """The string IDs of a cell (malformed entries such as nested lists are ignored here; cell_valid rejects them)."""
    ids = cell.get("units")
    return [i for i in ids if isinstance(i, str)] if isinstance(ids, list) else []


def apply_reuse_rule(rows: list[dict], cols: list[str], spanning, rule: str = "void_all"):
    """Appendix C: within an ordinary (non-spanning) column, source units may not be reused across rows.
    Returns (rows with violating cells replaced by an uncredited PRESENT cell, number of cells that share a unit
    with another row's cell in the same ordinary column).  `void_all` invalidates every such cell; `keep_first`
    keeps the first emitted row's cell and invalidates later rows reusing any of its units; `none` reproduces
    the frozen (pre-review) scorer.  Invalid cells stay predicted positives."""
    if rule not in REUSE_RULES:
        raise ValueError(f"reuse_rule must be one of {REUSE_RULES}")
    out = [{**r, "cells": dict(r.get("cells") or {})} for r in rows]
    n_conflict = 0
    for c in cols:
        if c in (spanning or ()):
            continue
        owners: Counter = Counter()
        for r in out:
            cell = r["cells"].get(c)
            if isinstance(cell, dict) and cell.get("state") == "PRESENT":
                for u in set(_str_ids(cell)):
                    owners[u] += 1
        claimed: set = set()
        for r in out:
            cell = r["cells"].get(c)
            if not (isinstance(cell, dict) and cell.get("state") == "PRESENT"):
                continue
            ids = set(_str_ids(cell))
            conflict = any(owners[u] > 1 for u in ids)
            n_conflict += conflict
            if rule == "void_all":
                bad = conflict
            elif rule == "keep_first":
                bad = bool(ids & claimed)
                if not bad:
                    claimed |= ids
            else:
                bad = False
            if bad:
                r["cells"][c] = {"state": "PRESENT", "text": "", "units": [], "invalid": True, "reason": "cross_row_reuse"}
    return out, n_conflict


def score_line_items(docs: list[dict], predictions: dict[str, dict], norm: Callable = normalize_primary,
                     threshold: Fraction = OVERLAP, reuse_rule: str = "void_all") -> dict:
    cell_tp = cell_pred = cell_gold = 0
    n_conflict_cells = n_conflict_docs = n_invalid_cells = 0
    row_tp = row_pred = row_gold = 0
    anchorable = gold_rows_total = 0
    for doc in docs:
        li = doc.get("line_items")
        if not li:
            continue
        cols = li["columns"]
        gold_rows = li["rows"]
        pred_rows = [{**r, "cells": {k: _clean_cell(v) for k, v in (r.get("cells") or {}).items()}}
                     for r in (predictions.get(doc["id"], {}).get("line_items", {}) or {}).get("rows", []) or []
                     if isinstance(r, dict)]
        pred_rows, nc = apply_reuse_rule(pred_rows, cols, li.get("spanning", []), reuse_rule)
        n_conflict_cells += nc
        n_conflict_docs += bool(nc)
        gold_rows_total += len(gold_rows)
        anchorable += sum(1 for r in gold_rows if r.get("anchor"))
        g_present = sum(1 for r in gold_rows for c in cols if r["cells"][c]["state"] == "PRESENT")
        # every emitted PRESENT cell is a predicted positive, including one under an undeclared column (review R01)
        p_present = sum(1 for r in pred_rows for c, v in (r.get("cells") or {}).items()
                        if isinstance(v, dict) and v.get("state") == "PRESENT")
        n_invalid_cells += sum(1 for r in pred_rows for c, v in (r.get("cells") or {}).items()
                               if isinstance(v, dict) and v.get("state") == "PRESENT" and not cell_valid(v, doc["units"]))
        cell_gold += g_present
        cell_pred += p_present
        row_gold += len(gold_rows)
        row_pred += len(pred_rows)
        if not gold_rows or not pred_rows:
            continue
        # cell F1: one-to-one rows maximizing recovered gold PRESENT cells
        W = np.zeros((len(gold_rows), len(pred_rows)), dtype=np.int64)
        exact = np.zeros_like(W, dtype=bool)
        for gi, g in enumerate(gold_rows):
            for pi, p in enumerate(pred_rows):
                pc = p.get("cells", {})
                W[gi, pi] = sum(_cell_correct(pc.get(c), g["cells"][c], norm, threshold, doc["units"]) for c in cols)
                # exact-row edge: no extra nonempty cell outside the schema columns either
                ok = not any(isinstance(v, dict) and v.get("state") == "PRESENT" for k, v in pc.items() if k not in cols)
                for c in (cols if ok else ()):
                    gc, pcell = g["cells"][c], pc.get(c)
                    pstate = (pcell or {}).get("state", "ABSENT")
                    if gc["state"] != pstate:
                        ok = False
                        break
                    if gc["state"] == "PRESENT" and not _cell_correct(pcell, gc, norm, threshold, doc["units"]):
                        ok = False
                        break
                exact[gi, pi] = ok
        ri, ci = linear_sum_assignment(-W)
        cell_tp += int(W[ri, ci].sum())
        # row F1: separate maximum-cardinality matching on exact-row edges
        m = maximum_bipartite_matching(csr_matrix(exact.astype(np.int8)), perm_type="column")
        row_tp += int((m >= 0).sum())

    def f1(tp, p, g):
        d = p + g
        return (2 * tp / d) if d else None
    return {"cell_tp": cell_tp, "cell_pred": cell_pred, "cell_gold": cell_gold,
            "cell_f1": f1(cell_tp, cell_pred, cell_gold),
            "row_tp": row_tp, "row_pred": row_pred, "row_gold": row_gold,
            "row_f1": f1(row_tp, row_pred, row_gold),
            "reuse_rule": reuse_rule, "cells_in_cross_row_conflict": n_conflict_cells,
            "docs_with_cross_row_conflict": n_conflict_docs, "invalid_predicted_cells": n_invalid_cells,
            "gold_rows": gold_rows_total, "gold_rows_with_anchor": anchorable,
            "anchor_coverage": (anchorable / gold_rows_total) if gold_rows_total else None}


def score_all(docs, predictions, norm=normalize_primary, reuse_rule: str = "void_all") -> dict:
    header = score_header(docs, predictions, norm)
    keys = score_keys(docs, predictions, header, norm)
    rows = score_line_items(docs, predictions, norm, reuse_rule=reuse_rule)
    out = {k: v for k, v in header.items() if k != "records"}
    out.update(keys)
    out.update(rows)
    out["scorer_version"] = SCORER_VERSION if reuse_rule == "void_all" else f"{SCORER_VERSION}-reuse_{reuse_rule}"
    out["records"] = header["records"]
    return out
