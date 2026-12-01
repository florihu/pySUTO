"""
test_collector.py
=================
pytest test suite for collector.py

Covers:
    - FeedCollector.select()       (validation, chaining, tuple form)
    - FeedCollector._load_arrays() (sigma=0→NaN convention, shapes, values)
    - FeedCollector.aggregate()    (error path, return type, shape)
    - Combination tests            (FeedCollector → AggregationMath end-to-end)

Run with:
    pytest test/test_collector.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pysuto.collector import FeedCollector
from pysuto.agg import AggregationResult


# ---------------------------------------------------------------------------
# Lightweight mocks (no real registry files or AccountingStructure needed)
# ---------------------------------------------------------------------------

class _DirRegistry:
    """A ``FeedRegistry`` over files: ``<root>/<feed_id>_run/{result.npz,metadata.json}``.
    A feed id resolves to its run, ``<fid>_run``; ``root`` is the test's ``tmp_path``."""

    def __init__(self, root, feeds: dict):
        # feeds = {feed_id: {"F_root": np.ndarray, "sigma_root": np.ndarray}}
        self.root = Path(root)
        self._feed_ids = sorted(feeds)
        for fid, arrays in feeds.items():
            run_dir = self.root / f"{fid}_run"
            run_dir.mkdir(parents=True)
            np.savez(run_dir / "result.npz", **arrays)
            (run_dir / "metadata.json").write_text(
                json.dumps({"parents": {"inputs": {"feed": {"id": fid}}}}))

    def resolve(self, key):
        run_id = key if key.endswith("_run") else f"{key}_run"
        if not (self.root / run_id).is_dir():
            raise KeyError(f"No registered run for input feed_id '{key}'. "
                           f"Known input feed_ids: {self._feed_ids}")
        return SimpleNamespace(run_id=run_id, run_dir=str(self.root / run_id))

    def load_sidecar(self, key):
        path = Path(self.resolve(key).run_dir) / "metadata.json"
        return json.loads(path.read_text())

    def load_result(self, key):
        z = np.load(Path(self.resolve(key).run_dir) / "result.npz")
        return {k: z[k] for k in z.files}


class _MockAccStruct:
    """Minimal accounting structure: just needs edge_index with a length."""

    def __init__(self, n_edges: int):
        self.edge_index = list(range(n_edges))


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

N_R = 4   # root edges used across most tests

F_A     = np.array([10.0, 0.0,  0.0, 20.0])   # feed_a covers edges 0 and 3
SIG_A   = np.array([ 2.0, 0.0,  0.0,  4.0])   # 0 means "not covered"

F_B     = np.array([ 0.0, 15.0, 5.0,  0.0])   # feed_b covers edges 1 and 2
SIG_B   = np.array([ 0.0,  3.0, 1.0,  0.0])

F_AB    = np.array([12.0, 18.0, 6.0, 22.0])   # feed_ab covers all four edges
SIG_AB  = np.array([ 3.0,  5.0, 2.0,  6.0])


@pytest.fixture
def registry(tmp_path):
    return _DirRegistry(tmp_path, {
        "feed_a":  {"F_root": F_A.copy(),  "sigma_root": SIG_A.copy()},
        "feed_b":  {"F_root": F_B.copy(),  "sigma_root": SIG_B.copy()},
        "feed_ab": {"F_root": F_AB.copy(), "sigma_root": SIG_AB.copy()},
    })


@pytest.fixture
def acc():
    return _MockAccStruct(N_R)


@pytest.fixture
def collector(registry, acc):
    return FeedCollector(registry=registry, acc_struct=acc)


# ===========================================================================
# 1.  select()
# ===========================================================================

class TestFeedCollectorSelect:

    def test_select_single_valid_feed(self, collector):
        collector.select(["feed_a"])
        assert collector.feed_ids == ["feed_a"]

    def test_select_multiple_valid_feeds(self, collector):
        collector.select(["feed_a", "feed_b"])
        assert collector.feed_ids == ["feed_a", "feed_b"]

    def test_select_unknown_feed_raises_key_error(self, collector):
        with pytest.raises(KeyError, match="Known input feed_ids"):
            collector.select(["no_such_feed"])

    def test_select_with_run_id_tuple_resolves_to_feed_id(self, collector):
        # When the run-id is None (no pinning) the bare feed_id is used.
        collector.select([("feed_a", None)])
        assert collector.feed_ids == ["feed_a"]

    def test_select_returns_self_for_chaining(self, collector):
        result = collector.select(["feed_a"])
        assert result is collector

    def test_select_mixed_str_and_tuple(self, collector):
        collector.select([("feed_a", None), "feed_b"])
        assert collector.feed_ids == ["feed_a", "feed_b"]

    def test_select_records_each_feeds_run_id(self, collector):
        """Stage 2's lineage is these run ids; a feed without one drops out of
        ``parents.upstream`` (#53)."""
        collector.select(["feed_a", "feed_b"])
        assert [s["feed_run_id"] for s in collector.selected] == ["feed_a_run", "feed_b_run"]

    def test_a_missing_sidecar_raises(self, registry, acc):
        """No silent label from the requested key: a run without a sidecar has no
        provenance to record."""
        (registry.root / "feed_a_run" / "metadata.json").unlink()
        with pytest.raises(FileNotFoundError):
            FeedCollector(registry=registry, acc_struct=acc).select(["feed_a"])

    def test_a_registry_error_on_resolve_propagates(self, registry, acc):
        """The collector used to swallow TypeError/AttributeError/KeyError here as a
        fallback for test doubles, recording the feed with no run id (#53)."""
        class _Broken(_DirRegistry):
            def resolve(self, key):
                raise KeyError(f"registry index for {key!r} is corrupt")

        broken = _Broken(registry.root / "broken", {})
        with pytest.raises(KeyError, match="corrupt"):
            FeedCollector(registry=broken, acc_struct=acc).select(["feed_a"])


# ===========================================================================
# 2.  _load_arrays()   (sigma=0 → NaN convention)
# ===========================================================================

class TestFeedCollectorLoadArrays:

    def test_sigma_zero_converted_to_nan(self, collector):
        """sigma_root=0 means 'not covered' and must become NaN in the matrix."""
        collector.select(["feed_a"])
        F, Sigma = collector._load_arrays()

        # edges 1 and 2 have sigma=0 in feed_a → must be NaN
        assert np.isnan(Sigma[0, 1])
        assert np.isnan(Sigma[0, 2])

    def test_f_also_nan_where_not_covered(self, collector):
        """F entry must be NaN wherever sigma was 0."""
        collector.select(["feed_a"])
        F, Sigma = collector._load_arrays()

        assert np.isnan(F[0, 1])
        assert np.isnan(F[0, 2])

    def test_covered_values_loaded_correctly(self, collector):
        """Covered entries should match the stored F_root / sigma_root."""
        collector.select(["feed_a"])
        F, Sigma = collector._load_arrays()

        np.testing.assert_allclose(F[0, 0],     F_A[0],   rtol=1e-12)
        np.testing.assert_allclose(Sigma[0, 0], SIG_A[0], rtol=1e-12)
        np.testing.assert_allclose(F[0, 3],     F_A[3],   rtol=1e-12)
        np.testing.assert_allclose(Sigma[0, 3], SIG_A[3], rtol=1e-12)

    def test_shapes_are_nf_by_nr(self, collector):
        collector.select(["feed_a", "feed_b"])
        F, Sigma = collector._load_arrays()
        assert F.shape     == (2, N_R)
        assert Sigma.shape == (2, N_R)

    def test_single_feed_shape(self, collector):
        collector.select(["feed_ab"])
        F, Sigma = collector._load_arrays()
        assert F.shape == (1, N_R)


# ===========================================================================
# 3.  aggregate()
# ===========================================================================

class TestFeedCollectorAggregate:

    def test_aggregate_without_select_raises_runtime_error(self, collector):
        with pytest.raises(RuntimeError, match="No feeds selected"):
            collector.aggregate()

    def test_aggregate_returns_aggregation_result(self, collector):
        result = collector.select(["feed_a"]).aggregate()
        assert isinstance(result, AggregationResult)

    def test_aggregate_f_agg_has_correct_shape(self, collector):
        result = collector.select(["feed_a"]).aggregate()
        assert result.f_agg.shape == (N_R,)

    def test_aggregate_feed_ids_stored(self, collector):
        result = collector.select(["feed_a", "feed_b"]).aggregate()
        assert result.feed_ids == ["feed_a", "feed_b"]


# ===========================================================================
# 4.  Combination tests  (FeedCollector → AggregationMath → AggregationResult)
# ===========================================================================

class TestFeedCollectorCombination:

    def test_single_feed_end_to_end(self, collector):
        """With one fully-covering feed the result should pass through unchanged."""
        result = collector.select(["feed_ab"]).aggregate()

        # Every edge is covered
        assert result.n_covered == N_R
        assert result.n_edges - result.n_covered == 0

        # f_agg == F_AB on all covered edges (single feed, weight=1)
        np.testing.assert_allclose(result.f_agg, F_AB, rtol=1e-12)

        # sigma_agg == SIG_AB (single feed, no diversification)
        np.testing.assert_allclose(result.sigma_agg, SIG_AB, rtol=1e-12)

    def test_all_zero_sigma_gives_no_coverage(self, tmp_path):
        """A feed whose entire sigma_root is 0 contributes nothing."""
        zero_registry = _DirRegistry(tmp_path, {
            "zero_feed": {
                "F_root":     np.array([99.0, 99.0]),
                "sigma_root": np.array([ 0.0,  0.0]),
            }
        })
        fc = FeedCollector(registry=zero_registry, acc_struct=_MockAccStruct(2))
        result = fc.select(["zero_feed"]).aggregate()

        assert result.n_covered == 0
        assert np.all(np.isnan(result.f_agg))

    def test_non_overlapping_feeds_give_full_coverage(self, collector):
        """feed_a covers {0,3} and feed_b covers {1,2} → together all 4 edges."""
        result = collector.select(["feed_a", "feed_b"]).aggregate()
        assert result.n_covered == N_R

    def test_non_overlapping_feeds_passthrough_values(self, collector):
        """When no edge is shared, each covered f_agg equals that feed's F_root."""
        result = collector.select(["feed_a", "feed_b"]).aggregate()

        # feed_a owns edges 0 and 3 → Omega[0, {0,3}] == 1
        np.testing.assert_allclose(result.f_agg[0], F_A[0], rtol=1e-12)
        np.testing.assert_allclose(result.f_agg[3], F_A[3], rtol=1e-12)

        # feed_b owns edges 1 and 2
        np.testing.assert_allclose(result.f_agg[1], F_B[1], rtol=1e-12)
        np.testing.assert_allclose(result.f_agg[2], F_B[2], rtol=1e-12)

    def test_overlapping_feeds_reduce_sigma(self, collector):
        """On edges covered by both feeds, sigma_agg must be < min(sigma_a, sigma_b)."""
        # feed_a and feed_ab both cover edges 0 and 3
        result = collector.select(["feed_a", "feed_ab"]).aggregate()

        for j in [0, 3]:
            min_sigma = min(SIG_A[j], SIG_AB[j])
            assert result.sigma_agg[j] < min_sigma, (
                f"Edge {j}: sigma_agg={result.sigma_agg[j]:.4f} not < min_sigma={min_sigma:.4f}"
            )

    def test_omega_sums_to_one_on_covered_edges(self, collector):
        """Key invariant holds end-to-end."""
        result = collector.select(["feed_a", "feed_b"]).aggregate()
        col_sums = result.Omega.sum(axis=0)
        np.testing.assert_allclose(col_sums[result.coverage], 1.0, atol=1e-12)

    def test_n_feeds_in_result_matches_selection(self, collector):
        result = collector.select(["feed_a", "feed_b", "feed_ab"]).aggregate()
        assert len(result.feed_ids) == 3

# ---------------------------------------------------------------------------
# Observed zeros (#76)
# ---------------------------------------------------------------------------

class TestObservedZero:
    """A feed's observed zero is covered at 0; every other near-zero leg still drops."""

    def _load(self, tmp_path, feed):
        coll = FeedCollector(_DirRegistry(tmp_path, {"icsg": feed}), _MockAccStruct(3),
                             min_flow_kt=0.01).select(["icsg"])
        return coll._load_arrays()

    def test_an_observed_zero_is_covered_at_zero(self, tmp_path):
        F, Sigma = self._load(tmp_path,
                              {"F_root":        np.array([5.0, 0.0, 0.0]),
                               "sigma_root":    np.array([1.0, 0.3, 0.0]),
                               "observed_zero": np.array([False, True, False])})
        assert F[0, 1] == 0.0 and Sigma[0, 1] == pytest.approx(0.3)
        assert np.isnan(F[0, 2]) and np.isnan(Sigma[0, 2])

    def test_a_near_zero_leg_that_is_not_an_observed_zero_still_drops(self, tmp_path):
        F, Sigma = self._load(tmp_path,
                              {"F_root":        np.array([5.0, 0.005, 0.0]),
                               "sigma_root":    np.array([1.0, 0.1, 0.3]),
                               "observed_zero": np.array([False, False, True])})
        assert np.isnan(F[0, 1]) and np.isnan(Sigma[0, 1])
        assert F[0, 2] == 0.0

    def test_a_feed_without_observed_zeros_is_unchanged(self, tmp_path):
        F, _ = self._load(tmp_path,
                          {"F_root":     np.array([5.0, 0.0, 0.005]),
                           "sigma_root": np.array([1.0, 0.3, 0.1])})
        assert F[0, 0] == 5.0 and np.isnan(F[0, 1:]).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
