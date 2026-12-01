"""Task 2 error taxonomy: assigns every unmatched gold span and every unmatched prediction to one cause.

Causes of a missed gold span: missed, boundary too short / too long, split, merged, wrong category, multi-category span partly
found; the marker "(long span > window)" is appended to missed / split / boundary too short when the gold span is longer than
one window. Causes of an extra prediction: boundary / split / merge (same category), wrong category, spurious (span-free
contract), spurious. Matching is the same one-to-one IoU >= 0.5 rule as the main metric (span_metrics.match).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import span_metrics as M
from src import task2_data as D


def error_taxonomy(pred: pd.DataFrame, gold: pd.DataFrame, contracts, categories, offsets_of, window: int,
                   span_free: set, name: str) -> pd.DataFrame:
    rows = []
    for c in contracts:
        gc, pcn = gold[gold.contract == c], pred[pred.contract == c]
        offs = offsets_of(c)
        for k in categories:
            gk, pk = gc[gc.category == k], pcn[pcn.category == k]
            gl = list(zip(gk.start, gk.end, gk.n_categories_on_span))
            pl = list(zip(pk.start, pk.end, pk.confidence))
            _, _, _, pairs = M.match([(s, e) for s, e, _ in gl], pl)
            matched_gold, matched_pred = {j for _, j in pairs}, {i for i, _ in pairs}
            other = pcn[pcn.category != k]
            for j, (s, e, ncat) in enumerate(gl):
                if j in matched_gold:
                    continue
                overlapping = [p for p in pl if min(p[1], e) > max(p[0], s)]
                rng = D.span_token_range(offs, s, e)
                long_span = bool(rng) and (rng[1] - rng[0] + 1) > window
                if len(overlapping) >= 2:
                    cause = "split"
                elif len(overlapping) == 1:
                    p = overlapping[0]
                    covers = sum(1 for s2, e2, _ in gl if min(p[1], e2) > max(p[0], s2))
                    cause = "merged" if covers >= 2 else ("boundary too short" if (p[1] - p[0]) < (e - s) else "boundary too long")
                elif any(M.char_iou((r.start, r.end), (s, e)) >= 0.5 for r in other.itertuples()):
                    cause = "wrong category"
                elif ncat > 1 and any(M.char_iou((r.start, r.end), (s, e)) >= 0.5 for r in pcn.itertuples()):
                    cause = "multi-category span partly found"
                else:
                    cause = "missed"
                if long_span and cause in ("missed", "split", "boundary too short"):
                    cause += " (long span > window)"
                rows.append({"model": name, "contract": c, "category": k, "kind": "false negative", "cause": cause,
                             "start": s, "end": e, "confidence": np.nan})
            for i, p in enumerate(pl):
                if i in matched_pred:
                    continue
                same = any(min(p[1], e) > max(p[0], s) for s, e, _ in gl)
                any_gold = any(min(p[1], r.end) > max(p[0], r.start) for r in gc.itertuples())
                cause = ("boundary / split / merge (same category)" if same else "wrong category" if any_gold else
                         "spurious (span-free contract)" if c in span_free else "spurious")
                rows.append({"model": name, "contract": c, "category": k, "kind": "false positive", "cause": cause,
                             "start": p[0], "end": p[1], "confidence": p[2]})
    return pd.DataFrame(rows)
