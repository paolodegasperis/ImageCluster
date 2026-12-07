"""Regression coverage for tie-aware Shepard rank correlation."""

import json

import numpy as np
import pytest

from backend import shepard


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ([1, 1, 1], [1, 2, 3], None),
        ([1, 2, 3], [1, 1, 1], None),
        ([1, 1, 1], [2, 2, 2], None),
        ([1, 2], [2, 1], None),
        ([0, 0, 1, 2], [0, 1, 2, 3], np.sqrt(0.9)),
        ([0, 0, 1, 2], [3, 2, 1, 0], -np.sqrt(0.9)),
        ([0, 0, 1, 2, 2, 2], [0, 1, 1, 2, 2, 3], 14.25 / np.sqrt(247.5)),
        ([1, 2, 3], [3, 2, 1], -1),
    ],
)
def test_rank_correlation(first, second, expected):
    rho = shepard._rank_correlation(np.array(first), np.array(second))
    if expected is None:
        assert rho is None
    else:
        assert rho == pytest.approx(expected)


def test_tied_rank_correlation_is_invariant_to_pair_order():
    first = np.array([0, 0, 1, 2])
    second = np.arange(4)
    order = [1, 0, 3, 2]
    assert shepard._rank_correlation(first[order], second[order]) == pytest.approx(
        shepard._rank_correlation(first, second)
    )


def test_rank_correlation_matches_scipy_with_ties():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(42)
    for size in (3, 25, 1000):
        for _ in range(10):
            first = rng.integers(0, 5, size=size)
            second = rng.integers(0, 7, size=size)
            if np.ptp(first) and np.ptp(second):
                assert shepard._rank_correlation(first, second) == pytest.approx(
                    stats.spearmanr(first, second).statistic, abs=1e-14
                )


def test_shepard_serializes_undefined_correlation_as_null(monkeypatch, tmp_path):
    rows = [{"x": str(x), "y": "0"} for x in (0, 1, 3)]
    vectors = np.eye(3)  # All pairwise cosine distances are exactly one.
    path = tmp_path / "projection.tsv"
    monkeypatch.setattr(shepard, "ROOT", tmp_path)
    monkeypatch.setattr(shepard, "load_projection", lambda _: (path, rows, vectors))
    monkeypatch.setattr(shepard, "projection_sidecar", lambda _: {})

    result = shepard.shepard_diagram(str(path), worst=0)
    assert result["pairs"] == 3
    assert result["rank_correlation"] is None
    assert json.loads(json.dumps(result, allow_nan=False))["rank_correlation"] is None
