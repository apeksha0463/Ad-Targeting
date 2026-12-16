"""evaluation/metrics.py: hand-checked values for the capstone metric set (no GAUC)."""
from __future__ import annotations

import numpy as np
import pytest

from evaluation.metrics import coverage_gini, evaluate, evaluate_lists


def test_evaluate_has_no_gauc_and_has_map_hitrate():
    m = evaluate([1, 1, 1, 2, 2], [0, 1, 1, 1, 0], [0.9, 0.8, 0.1, 0.2, 0.9])
    assert "GAUC" not in m
    # user 1: hits at ranks 2, 3 -> AP = (1/2 + 2/3) / 2 ; user 2: hit at rank 2 -> AP = 1/2
    assert m["MAP@10"] == pytest.approx(((0.5 + 2 / 3) / 2 + 0.5) / 2)
    assert m["HitRate@10"] == 1.0 and m["MRR"] == pytest.approx(0.5)


def test_evaluate_lists_counts_missed_clicks_as_misses():
    r = evaluate_lists({1: [5, 6, 7], 2: [1, 2]}, {1: {6, 9}, 2: {3}}, k=10)
    ndcg_u1 = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
    assert r["NDCG@10"] == pytest.approx(ndcg_u1 / 2)
    assert r["HitRate@10"] == 0.5 and r["Recall@10"] == pytest.approx(0.25)
    assert r["MAP@10"] == pytest.approx(0.125) and r["MRR"] == pytest.approx(0.25)
    assert evaluate_lists({}, {1: {1}})["NDCG@10"] == 0.0          # user with no list


def test_coverage_and_gini():
    even = coverage_gini({1: [1, 2], 2: [3, 4]}, catalog_size=10)
    skew = coverage_gini({1: [1, 2], 2: [1, 2], 3: [1, 3]}, catalog_size=10)
    assert even["Coverage@10"] == pytest.approx(0.4) and even["Gini@10"] == pytest.approx(0.0)
    assert skew["Gini@10"] > 0
