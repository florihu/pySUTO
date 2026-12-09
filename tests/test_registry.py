"""
test_registry.py
================
Tests for harmonized output registries in ``pysuto.registry``:

* run-id format helpers (``make_run_id``, ``_ts_compact``, ``short_code``)
* ``RegistryEntry`` (trimmed 4-field on-disk, enriched on load with ``run_dir``)
* ``build_sidecar`` schema
* ``DataFeedRegistry`` (Stage 1) — register, sidecar shape, container protocol,
  reverse-index by input-feed-id, lazy loaders, summary_df
* ``ImputationRunRegistry`` (Stage 2) — register, sidecar parents.upstream,
  load round-trip

Stubs replace heavy objects (WeightMatrix, PropagationResult,
AggregationResult).
"""

from __future__ import annotations

import json
import os
import pickle
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pysuto.registry.feed import propagation_summary
from pysuto.registry import (
    NpEncoder,
    RegistryEntry,
    json_dump,
    json_load,
    build_sidecar,
    make_run_id,
    DataFeedMetadata,
    DataFeedRegistry,
    ImputationRunRegistry,
    ConstraintRunRegistry,
    OptimRunRegistry,
)


_RUN_ID_RE = re.compile(r"^(feed|imp|const|opt)_\d{8}_\d{6}_[a-f0-9]{8}$")


# =============================================================================
# Stubs
# =============================================================================


class _Feed:
    """Minimal duck-typed WeightMatrix stub."""

    def __init__(self, feed_id: str):
        self.id = feed_id
        self.save_calls: list[str] = []

    def save(self, **kwargs) -> None:
        path = kwargs["path"]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"id": self.id}, f)
        self.save_calls.append(path)


class _Result:
    def __init__(
        self,
        F_root: np.ndarray | None = None,
        sigma_root: np.ndarray | None = None,
        cv_root: np.ndarray | None = None,
        cv_src: float = 0.022644,
    ):
        self.F_root     = F_root     if F_root     is not None else np.array([100.0, 200.0, 50.0])
        self.sigma_root = sigma_root if sigma_root is not None else np.array([2.0, 4.0, 1.0])
        self.cv_root    = cv_root    if cv_root    is not None else np.array([0.02, 0.02, 0.02])
        self.cv_src     = cv_src


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def parents_feed():
    """Harmonized parents block for a Stage-1 run."""
    return {
        "inputs": {
            "acc":  {"id": "copper", "version": 1},
            "feed": {"id": "icsg",   "version": 1},
        },
        "upstream": {},
    }


@pytest.fixture
def parents_feed_bgs():
    return {
        "inputs": {
            "acc":  {"id": "copper", "version": 1},
            "feed": {"id": "bgs",    "version": 1},
        },
        "upstream": {},
    }


@pytest.fixture
def feed():
    return _Feed("icsg")


@pytest.fixture
def feed2():
    return _Feed("bgs")


@pytest.fixture
def metadata():
    return DataFeedMetadata(
        feed_name="icsg",
        iedc_type="1_F_",
        reliability=1,
        completeness=1,
        temporal_correlation=1,
        geographical_correlation=1,
        other_correlation=1,
        person="Florian_Huber",
        dataset_link="https://example.com/icsg",
    )


@pytest.fixture
def metadata2():
    return DataFeedMetadata(
        feed_name="bgs",
        iedc_type="2_F_",
        person="Jane_Doe",
    )


@pytest.fixture
def result():
    return _Result()


@pytest.fixture
def registry(tmp_path):
    return DataFeedRegistry(odir=str(tmp_path))


@pytest.fixture
def populated_registry(tmp_path, feed, metadata, result, parents_feed):
    reg = DataFeedRegistry(odir=str(tmp_path))
    reg.register(feed, metadata, parents=parents_feed, result=result)
    return reg


# =============================================================================
# JSON helpers (carried forward unchanged)
# =============================================================================


class TestNpEncoder:

    def test_numpy_int(self):
        assert json.loads(json.dumps(np.int64(42), cls=NpEncoder)) == 42

    def test_numpy_float(self):
        out = json.loads(json.dumps(np.float64(3.14), cls=NpEncoder))
        assert out == pytest.approx(3.14)

    def test_numpy_array(self):
        arr = np.array([1.0, 2.0])
        assert json.loads(json.dumps(arr, cls=NpEncoder)) == [1.0, 2.0]

    def test_datetime(self):
        dt = datetime(2025, 6, 11, 12, 0, 0)
        assert "2025-06-11" in json.dumps(dt, cls=NpEncoder)


class TestJsonHelpers:

    def test_round_trip(self, tmp_path):
        path = str(tmp_path / "x.json")
        payload = {"a": 1, "b": [1.0, 2.0], "c": np.array([3, 4])}
        json_dump(payload, path)
        loaded = json_load(path)
        assert loaded["a"] == 1
        assert loaded["b"] == [1.0, 2.0]
        assert loaded["c"] == [3, 4]

    def test_creates_parent_dir(self, tmp_path):
        path = str(tmp_path / "nested" / "deep" / "x.json")
        json_dump({"x": 1}, path)
        assert os.path.isfile(path)


# =============================================================================
# Run-id helpers
# =============================================================================


class TestRunIdFormat:

    @pytest.mark.parametrize("stage", ["feed", "imp", "const", "opt"])
    def test_run_id_matches_pattern(self, stage):
        run_id = make_run_id(stage)
        assert _RUN_ID_RE.match(run_id), f"unexpected format: {run_id}"
        assert run_id.startswith(f"{stage}_")

    def test_two_calls_disambiguate(self):
        # Same second → uuid suffix must differentiate.
        ids = {make_run_id("feed") for _ in range(50)}
        assert len(ids) == 50


# =============================================================================
# RegistryEntry
# =============================================================================


class TestRegistryEntry:

    def test_index_dict_has_four_fields(self):
        entry = RegistryEntry(
            run_id="feed_20260518_143022_a4f1c3d2",
            stage="feed",
            label="icsg",
            created_at="2026-05-18T14:30:22Z",
            run_dir="/some/dir",
        )
        d = entry.to_index_dict()
        assert set(d.keys()) == {"run_id", "stage", "label", "created_at"}
        assert "run_dir" not in d        # run_dir is in-memory only

    def test_from_index_dict_fills_run_dir(self):
        d = {
            "run_id":     "feed_20260518_143022_a4f1c3d2",
            "stage":      "feed",
            "label":      "icsg",
            "created_at": "2026-05-18T14:30:22Z",
        }
        entry = RegistryEntry.from_index_dict(d, storage_dir="/data/proc/feed/registry")
        assert entry.run_dir.endswith("feed_20260518_143022_a4f1c3d2")


# =============================================================================
# build_sidecar
# =============================================================================


class TestSidecarBuilder:

    def test_schema_shape(self):
        sc = build_sidecar(
            run_id     = "imp_20260518_143055_b7e2f3a1",
            stage      = "imp",
            label      = "copper baseline",
            created_at = "2026-05-18T14:30:55Z",
            parents    = {
                "inputs":   {"acc": {"id": "copper", "version": 2}},
                "upstream": {"feed_run_ids": ["feed_..."]},
            },
            stage_config  = {"p": 1.3},
            stage_summary = {"n_total": 100},
        )
        assert sc["run_id"] == "imp_20260518_143055_b7e2f3a1"
        assert sc["stage"]  == "imp"
        assert sc["label"]  == "copper baseline"
        assert sc["parents"]["inputs"]["acc"]["id"] == "copper"
        assert sc["parents"]["upstream"]["feed_run_ids"] == ["feed_..."]
        assert sc["stage_config"] == {"p": 1.3}
        assert sc["stage_summary"] == {"n_total": 100}

    def test_empty_parents_blocks_default_to_dict(self):
        sc = build_sidecar(
            run_id="opt_x", stage="opt", label="", created_at="t",
            parents={},
        )
        assert sc["parents"]["inputs"]   == {}
        assert sc["parents"]["upstream"] == {}

    def test_extra_block_appended(self):
        sc = build_sidecar(
            run_id="feed_x", stage="feed", label="", created_at="t",
            parents={}, extra={"feed_metadata": {"feed_name": "icsg"}},
        )
        assert sc["feed_metadata"]["feed_name"] == "icsg"


# =============================================================================
# DataFeedRegistry — construction
# =============================================================================


class TestRegistryConstruction:

    def test_odir_stored(self, tmp_path):
        reg = DataFeedRegistry(odir=str(tmp_path))
        assert reg.storage_dir == str(tmp_path)

    def test_empty_on_init(self, registry):
        assert len(registry) == 0

    def test_run_ids_empty_on_init(self, registry):
        assert registry.run_ids() == []

    def test_registry_filename_constant(self):
        assert DataFeedRegistry.REGISTRY_FILENAME == "registry.json"


# =============================================================================
# DataFeedRegistry — register
# =============================================================================


class TestRegistryRegister:

    def test_returns_registry_entry(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert isinstance(entry, RegistryEntry)

    def test_run_id_format(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        # DataFeedRegistry embeds the feed_id: feed_<id>_<ts>_<code>
        _feed_run_id_re = re.compile(r"^feed_\w+_\d{8}_\d{6}_[a-f0-9]{8}$")
        assert _feed_run_id_re.match(entry.run_id), f"unexpected format: {entry.run_id}"
        assert entry.stage == "feed"

    def test_label_defaults_to_feed_name(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert entry.label == "icsg"

    def test_explicit_label_overrides_meta(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(
            feed, metadata, parents=parents_feed, result=result, label="explicit-label",
        )
        assert entry.label == "explicit-label"

    def test_created_at_ends_with_z(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert entry.created_at.endswith("Z")

    def test_run_dir_is_under_storage(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert entry.run_dir == os.path.join(registry.storage_dir, entry.run_id)
        assert os.path.isdir(entry.run_dir)

    def test_sidecar_written(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert os.path.isfile(os.path.join(entry.run_dir, "metadata.json"))

    def test_sidecar_contents(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        sc = json_load(os.path.join(entry.run_dir, "metadata.json"))
        assert sc["run_id"] == entry.run_id
        assert sc["stage"]  == "feed"
        assert sc["label"]  == "icsg"
        assert sc["parents"]["inputs"]["feed"]["id"] == "icsg"
        assert sc["parents"]["inputs"]["acc"]["id"]  == "copper"
        assert sc["feed_metadata"]["feed_name"] == "icsg"
        prop = sc["stage_summary"]["propagation"]
        assert prop["cv_total"] == pytest.approx(result.cv_src)
        assert prop["F_root_sum"] == pytest.approx(350.0)
        assert prop["sigma_root_mean"] == pytest.approx(7.0 / 3.0)
        for key in ("cv_total", "F_root_sum", "sigma_root_mean", "computation_timestamp"):
            assert key not in sc["feed_metadata"]

    def test_propagation_keeps_the_callers_stage_summary(self, registry, feed, metadata,
                                                         result, parents_feed):
        summary = {"row_penalty": {"n_penalized": 3}}
        entry = registry.register(feed, metadata, parents=parents_feed, result=result,
                                  stage_summary=summary)
        sc = json_load(os.path.join(entry.run_dir, "metadata.json"))
        assert sc["stage_summary"]["row_penalty"] == {"n_penalized": 3}
        assert "propagation" in sc["stage_summary"]
        assert summary == {"row_penalty": {"n_penalized": 3}}

    def test_pickle_written(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert os.path.isfile(os.path.join(entry.run_dir, "feed.pkl"))

    def test_feed_save_called_with_correct_path(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        expected = os.path.join(entry.run_dir, "feed.pkl")
        assert expected in feed.save_calls

    def test_result_npz_written(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert os.path.isfile(os.path.join(entry.run_dir, "result.npz"))

    def test_no_result_no_npz(self, registry, feed, metadata, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=None)
        assert not os.path.isfile(os.path.join(entry.run_dir, "result.npz"))

    def test_no_result_no_propagation_block(self, registry, feed, metadata, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=None)
        sc = json_load(os.path.join(entry.run_dir, "metadata.json"))
        assert "propagation" not in sc["stage_summary"]
        assert propagation_summary(sc) == {"cv_total": None, "F_root_sum": None,
                                           "sigma_root_mean": None}

    def test_added_to_index_by_run_id(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert entry.run_id in registry

    def test_input_feed_id_resolves(self, registry, feed, metadata, result, parents_feed):
        registry.register(feed, metadata, parents=parents_feed, result=result)
        assert "icsg" in registry            # via reverse index
        latest = registry.latest_by_input_feed_id("icsg")
        assert latest.stage == "feed"
        assert latest.label == "icsg"

    def test_repeat_register_creates_new_run(self, registry, feed, metadata, result, parents_feed):
        e1 = registry.register(feed, metadata, parents=parents_feed, result=result)
        e2 = registry.register(feed, metadata, parents=parents_feed, result=result)
        assert e1.run_id != e2.run_id
        assert len(registry) == 2

    def test_latest_by_input_feed_id_returns_newest(self, registry, feed, metadata, result, parents_feed):
        e1 = registry.register(feed, metadata, parents=parents_feed, result=result)
        e2 = registry.register(feed, metadata, parents=parents_feed, result=result)
        latest = registry.latest_by_input_feed_id("icsg")
        assert latest.run_id in (e1.run_id, e2.run_id)

    def test_parents_required(self, registry, feed, metadata, result):
        with pytest.raises(ValueError, match="parents"):
            registry.register(feed, metadata, parents={}, result=result)

    def test_created_at_is_iso_parseable(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        datetime.fromisoformat(entry.created_at.rstrip("Z"))

    def test_result_arrays_values(self, registry, feed, metadata, result, parents_feed):
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        z = np.load(os.path.join(entry.run_dir, "result.npz"))
        np.testing.assert_allclose(z["F_root"],     result.F_root)
        np.testing.assert_allclose(z["sigma_root"], result.sigma_root)
        assert float(z["cv_src"][0]) == pytest.approx(result.cv_src)


# =============================================================================
# DataFeedRegistry — save / load_index round-trip
# =============================================================================


class TestRegistrySaveLoad:

    def test_save_creates_registry_json(self, populated_registry):
        populated_registry.save()
        path = os.path.join(populated_registry.storage_dir, "registry.json")
        assert os.path.isfile(path)

    def test_registry_json_has_only_four_fields(self, populated_registry):
        populated_registry.save()
        path = os.path.join(populated_registry.storage_dir, "registry.json")
        with open(path) as f:
            payload = json.load(f)
        for run_id, entry in payload.items():
            assert set(entry.keys()) == {"run_id", "stage", "label", "created_at"}

    def test_save_creates_odir_if_absent(self, tmp_path):
        odir = str(tmp_path / "new" / "dir")
        reg = DataFeedRegistry(odir=odir)
        reg.save()
        assert os.path.isdir(odir)

    def test_load_index_no_op_on_missing_file(self, tmp_path):
        reg = DataFeedRegistry(odir=str(tmp_path))
        reg.load_index()
        assert len(reg) == 0

    def test_round_trip_len(self, populated_registry, tmp_path):
        populated_registry.save()
        reg2 = DataFeedRegistry(odir=str(tmp_path))
        reg2.load_index()
        assert len(reg2) == 1

    def test_round_trip_input_feed_id_lookup(self, populated_registry, tmp_path):
        populated_registry.save()
        reg2 = DataFeedRegistry(odir=str(tmp_path))
        reg2.load_index()
        # Reverse index must be rebuilt by reading sidecars.
        assert "icsg" in reg2
        e2 = reg2.latest_by_input_feed_id("icsg")
        e1 = populated_registry.latest_by_input_feed_id("icsg")
        assert e2.run_id == e1.run_id

    def test_round_trip_entry_fields(self, populated_registry, tmp_path):
        populated_registry.save()
        reg2 = DataFeedRegistry(odir=str(tmp_path))
        reg2.load_index()
        run_id = populated_registry.run_ids()[0]
        e1 = populated_registry[run_id]
        e2 = reg2[run_id]
        assert e2.run_id     == e1.run_id
        assert e2.label      == e1.label
        assert e2.stage      == e1.stage
        assert e2.created_at == e1.created_at

    def test_multiple_feeds_round_trip(
        self, tmp_path, feed, feed2, metadata, metadata2, result,
        parents_feed, parents_feed_bgs,
    ):
        reg = DataFeedRegistry(odir=str(tmp_path))
        reg.register(feed,  metadata,  parents=parents_feed,     result=result)
        reg.register(feed2, metadata2, parents=parents_feed_bgs, result=result)
        reg.save()

        reg2 = DataFeedRegistry(odir=str(tmp_path))
        reg2.load_index()
        assert len(reg2) == 2
        assert set(reg2.input_feed_ids()) == {"icsg", "bgs"}


# =============================================================================
# DataFeedRegistry — lazy loaders
# =============================================================================


class TestRegistryLoaders:

    def test_load_sidecar_returns_dict(self, populated_registry):
        sc = populated_registry.load_sidecar("icsg")
        assert sc["stage"] == "feed"
        assert sc["parents"]["inputs"]["feed"]["id"] == "icsg"

    def test_load_metadata_returns_data_feed_metadata(self, populated_registry):
        m = populated_registry.load_metadata("icsg")
        assert isinstance(m, DataFeedMetadata)
        assert m.feed_name == "icsg"

    def test_load_sidecar_propagation_cv_total(self, populated_registry, result):
        sc = populated_registry.load_sidecar("icsg")
        assert propagation_summary(sc)["cv_total"] == pytest.approx(result.cv_src)

    def test_load_metadata_missing_id_raises(self, populated_registry):
        with pytest.raises(KeyError):
            populated_registry.load_metadata("nonexistent")

    def test_load_result_keys(self, populated_registry):
        d = populated_registry.load_result("icsg")
        assert set(d.keys()) == {"F_root", "sigma_root", "cv_root", "cv_src"}

    def test_load_result_values(self, populated_registry, result):
        d = populated_registry.load_result("icsg")
        np.testing.assert_allclose(d["F_root"],     result.F_root)
        np.testing.assert_allclose(d["sigma_root"], result.sigma_root)

    def test_load_result_missing_npz_raises_file_not_found(
        self, tmp_path, feed, metadata, parents_feed,
    ):
        reg = DataFeedRegistry(odir=str(tmp_path))
        reg.register(feed, metadata, parents=parents_feed, result=None)
        with pytest.raises(FileNotFoundError):
            reg.load_result("icsg")


# =============================================================================
# DataFeedRegistry — container protocol
# =============================================================================


class TestRegistryContainerProtocol:

    def test_contains_run_id(self, populated_registry):
        run_id = populated_registry.run_ids()[0]
        assert run_id in populated_registry

    def test_contains_input_feed_id(self, populated_registry):
        assert "icsg" in populated_registry

    def test_not_contains_unregistered(self, populated_registry):
        assert "nope" not in populated_registry

    def test_len(self, populated_registry):
        assert len(populated_registry) == 1

    def test_getitem_returns_entry(self, populated_registry):
        run_id = populated_registry.run_ids()[0]
        assert isinstance(populated_registry[run_id], RegistryEntry)

    def test_getitem_missing_raises_key_error(self, populated_registry):
        with pytest.raises(KeyError):
            _ = populated_registry["nonexistent_run"]

    def test_iter_yields_run_ids(
        self, tmp_path, feed, feed2, metadata, metadata2, result,
        parents_feed, parents_feed_bgs,
    ):
        reg = DataFeedRegistry(odir=str(tmp_path))
        e1 = reg.register(feed,  metadata,  parents=parents_feed,     result=result)
        e2 = reg.register(feed2, metadata2, parents=parents_feed_bgs, result=result)
        assert set(reg) == {e1.run_id, e2.run_id}


# =============================================================================
# DataFeedRegistry — summary_df
# =============================================================================


class TestRegistrySummaryDf:

    def test_returns_dataframe(self, populated_registry):
        df = populated_registry.summary_df()
        assert isinstance(df, pd.DataFrame)

    def test_index_is_run_id(self, populated_registry):
        df = populated_registry.summary_df()
        assert df.index.name == "run_id"

    def test_has_one_row(self, populated_registry):
        df = populated_registry.summary_df()
        assert len(df) == 1

    def test_input_feed_id_column(self, populated_registry):
        df = populated_registry.summary_df()
        assert (df["input_feed_id"] == "icsg").any()

    def test_cv_total_percent_value(self, populated_registry, result):
        df = populated_registry.summary_df()
        expected = round(result.cv_src * 100, 3)
        row = df[df["input_feed_id"] == "icsg"].iloc[0]
        assert row["cv_total_%"] == pytest.approx(expected)

    def test_empty_registry_returns_empty_df(self, registry):
        df = registry.summary_df()
        assert len(df) == 0

    def test_old_layout_sidecar_gives_the_same_summary(self, populated_registry):
        """A sidecar with the computed values in ``feed_metadata`` still reads."""
        new_row = populated_registry.summary_df().iloc[0]
        run_id = populated_registry.summary_df().index[0]
        path = os.path.join(populated_registry[run_id].run_dir, "metadata.json")
        sc = json_load(path)
        new_prop = propagation_summary(sc)
        old = dict(sc)
        old["stage_summary"] = {}
        old["feed_metadata"] = dict(sc["feed_metadata"], **new_prop,
                                    computation_timestamp="2026-01-01T00:00:00Z")
        with open(path, "w") as f:
            json.dump(old, f)
        assert propagation_summary(old) == new_prop
        old_row = populated_registry.summary_df().iloc[0]
        for col in ("cv_total_%", "F_root_sum", "sigma_root_mean"):
            assert old_row[col] == pytest.approx(new_row[col])
        assert populated_registry.load_metadata("icsg").feed_name == "icsg"


# =============================================================================
# ImputationRunRegistry
# =============================================================================


class _ImpLog:
    def __init__(self, n=0):
        self._n = n

    def as_dataframe(self):
        return pd.DataFrame({"edge_id": range(self._n), "step": [0] * self._n})


class _AggResult:
    """Minimal duck-typed AggregationResult stub."""

    def __init__(self, n_edges=4, n_feeds=2, n_imputed=2):
        self.f_agg     = np.array([1.0, 2.0, np.nan, 4.0][:n_edges])
        self.sigma_agg = np.array([0.1, 0.2, np.nan, 0.4][:n_edges])
        self.Omega     = np.ones((n_feeds, n_edges))
        self.F         = np.ones((n_feeds, n_edges))
        self.Sigma     = np.ones((n_feeds, n_edges))
        self.coverage  = np.array([True, True, False, True][:n_edges])
        self.feed_ids  = [f"feed_{i}" for i in range(n_feeds)]
        self.imputation_log      = _ImpLog(n=n_imputed)
        self.imputation_metadata = None
        self.flat_prior          = np.array([False, False, True, False][:n_edges])
        self._imp_run_id         = None


class TestImputationRunRegistry:

    @pytest.fixture
    def imp_registry(self, tmp_path):
        return ImputationRunRegistry(storage_dir=str(tmp_path))

    @pytest.fixture
    def imp_parents(self):
        return {
            "inputs": {
                "acc":    {"id": "copper", "version": 1},
                "params": [
                    {"id": "conc", "version": 1},
                    {"id": "eff",  "version": 1},
                ],
            },
            "upstream": {
                "feed_run_ids": [
                    "feed_20260518_141055_aaaaaaaa",
                    "feed_20260518_141056_bbbbbbbb",
                ],
            },
        }

    def test_register_returns_run_id(self, imp_registry, imp_parents):
        agg = _AggResult()
        run_id = imp_registry.register(agg, label="copper baseline", parents=imp_parents)
        assert _RUN_ID_RE.match(run_id)
        assert run_id.startswith("imp_")

    def test_sidecar_written(self, imp_registry, imp_parents):
        agg = _AggResult()
        run_id = imp_registry.register(agg, label="copper", parents=imp_parents)
        run_dir = os.path.join(imp_registry.storage_dir, run_id)
        assert os.path.isfile(os.path.join(run_dir, "metadata.json"))

    def test_sidecar_parents_upstream(self, imp_registry, imp_parents):
        agg = _AggResult()
        run_id = imp_registry.register(agg, label="copper", parents=imp_parents)
        sc = imp_registry.load_sidecar(run_id)
        assert sc["parents"]["upstream"]["feed_run_ids"] \
            == imp_parents["upstream"]["feed_run_ids"]
        assert sc["parents"]["inputs"]["acc"]["id"] == "copper"
        assert {p["id"] for p in sc["parents"]["inputs"]["params"]} == {"conc", "eff"}

    def test_sidecar_stage_summary(self, imp_registry, imp_parents):
        agg = _AggResult(n_edges=4, n_imputed=2)
        run_id = imp_registry.register(agg, label="copper", parents=imp_parents)
        sc = imp_registry.load_sidecar(run_id)
        assert sc["stage_summary"]["n_total"]    == 4
        assert sc["stage_summary"]["n_imputed"]  == 2

    def test_run_id_stamped_on_agg_result(self, imp_registry, imp_parents):
        agg = _AggResult()
        run_id = imp_registry.register(agg, label="copper", parents=imp_parents)
        assert agg._imp_run_id == run_id

    def test_register_requires_imputation_log(self, imp_registry, imp_parents):
        agg = _AggResult()
        agg.imputation_log = None
        with pytest.raises(ValueError, match="imputation_log"):
            imp_registry.register(agg, label="x", parents=imp_parents)

    def test_register_requires_parents_inputs(self, imp_registry):
        agg = _AggResult()
        with pytest.raises(ValueError, match="parents"):
            imp_registry.register(agg, label="x", parents={})

    def test_index_has_only_four_fields(self, imp_registry, imp_parents):
        agg = _AggResult()
        imp_registry.register(agg, label="copper", parents=imp_parents)
        with open(os.path.join(imp_registry.storage_dir, "registry.json")) as f:
            payload = json.load(f)
        for run_id, entry in payload.items():
            assert set(entry.keys()) == {"run_id", "stage", "label", "created_at"}

    def test_load_round_trip(self, imp_registry, imp_parents):
        agg = _AggResult(n_edges=4, n_feeds=2)
        run_id = imp_registry.register(agg, label="copper", parents=imp_parents)

        # Fresh registry instance — must reload from disk.
        reg2 = ImputationRunRegistry(storage_dir=imp_registry.storage_dir)
        loaded = reg2.load(run_id)
        np.testing.assert_allclose(
            np.nan_to_num(loaded.f_agg), np.nan_to_num(agg.f_agg)
        )
        assert loaded._imp_run_id == run_id

    def test_load_missing_raises(self, imp_registry):
        with pytest.raises(KeyError):
            imp_registry.load("imp_nonexistent")


# =============================================================================
# Stage-3: ConstraintRunRegistry  (direct API; no ConstraintEngine fixtures)
# =============================================================================


def _toy_constraint_run(run_id: str = "const_20260519_000000_aaaa1111"):
    """Hand-rolled ConstraintRun with the smallest possible payload."""
    from pysuto.constraints import ConstraintRun
    import scipy.sparse as sp
    G = sp.csr_matrix(np.array([[1.0, -1.0], [0.0, 1.0]]))
    row_meta = pd.DataFrame({
        "constraint_id": ["c0", "c1"],
        "type":          ["mass_balance", "ratio"],
        "is_hard":       [True, False],
        "sense":         ["eq", "eq"],
    })
    return ConstraintRun(
        G             = G,
        row_meta      = row_meta,
        a0            = np.array([10.0, 20.0]),
        sigma_a       = np.array([1.0, 2.0]),
        u             = np.array([1e9, 1e9]),
        l             = np.array([0.0, 0.0]),
        timestep_data = {"2020": {"c": np.array([0.0, 5.0]),
                                  "sigma_c": np.array([1.0, 1.0]),
                                  "a_prior": np.array([10.0, 20.0])}},
        run_id        = run_id,
        acc_id        = "toy",
        agg_id        = "imp_20260519_000000_bbbb2222",
        created_at    = "2026-05-19T00:00:00Z",
        label         = "toy-const",
        _p            = 1.3,
        G_blocks       = {"2020": G},
        edge_cols_by_t = {"2020": np.arange(2)},
    )


class TestConstraintRunRegistry:

    @pytest.fixture
    def const_registry(self, tmp_path):
        return ConstraintRunRegistry(storage_dir=str(tmp_path / "const"))

    def test_run_id_prefix(self, const_registry):
        assert const_registry.STAGE == "const"

    def test_round_trip(self, const_registry):
        run = _toy_constraint_run()
        const_registry.register(run)
        reg2 = ConstraintRunRegistry(storage_dir=const_registry.storage_dir)
        loaded = reg2.load(run.run_id)
        np.testing.assert_allclose(loaded.a0,      run.a0)
        np.testing.assert_allclose(loaded.sigma_a, run.sigma_a)
        np.testing.assert_allclose(loaded.u,       run.u)
        np.testing.assert_allclose(loaded.l,       run.l)
        np.testing.assert_allclose(
            loaded.timestep_data["2020"]["c"],
            run.timestep_data["2020"]["c"],
        )
        assert loaded.acc_id == "toy"
        assert loaded.agg_id == run.agg_id
        assert loaded._p     == pytest.approx(1.3)

    def test_a_sidecar_without_p_raises_instead_of_assuming_the_default(
            self, const_registry):
        run = _toy_constraint_run()
        const_registry.register(run)
        path = os.path.join(const_registry.storage_dir, run.run_id, "metadata.json")
        with open(path) as f:
            sidecar = json.load(f)
        del sidecar["stage_config"]["p"]
        with open(path, "w") as f:
            json.dump(sidecar, f)
        with pytest.raises(KeyError, match="records no p"):
            ConstraintRunRegistry(storage_dir=const_registry.storage_dir).load(run.run_id)

    def test_index_has_only_four_fields(self, const_registry):
        const_registry.register(_toy_constraint_run())
        with open(os.path.join(const_registry.storage_dir, "registry.json")) as f:
            payload = json.load(f)
        for entry in payload.values():
            assert set(entry.keys()) == {"run_id", "stage", "label", "created_at"}

    def test_sidecar_parents_default(self, const_registry):
        run = _toy_constraint_run()
        const_registry.register(run)
        sc = const_registry.load_sidecar(run.run_id)
        assert sc["parents"]["inputs"]["acc"]["id"] == "toy"
        assert sc["parents"]["upstream"]["imp_run_id"] == run.agg_id

    def test_load_missing_raises(self, const_registry):
        with pytest.raises(KeyError):
            const_registry.load("const_nonexistent")


# =============================================================================
# Stage-4: OptimRunRegistry
# =============================================================================


def _toy_optim_results():
    """Build a 2-timestep dict[str, OptimResult] with no iter_history."""
    from pysuto.solver import OptimResult
    out = {}
    for t, obj in [("2020", 1.23), ("2021", 4.56)]:
        out[t] = OptimResult(
            timestep      = t,
            F_opt         = np.array([1.0, 2.0]),
            eps_opt       = np.array([0.0]),
            c_star        = np.array([0.0, 5.0]),
            residuals     = np.array([0.0, 0.0]),
            objective     = obj,
            iterations    = 5,
            solve_time_s  = 0.01,
            solver_status = "Solved",
            convergence   = {"primal_residual": 1e-9},
            cols_t        = np.array([0, 1]),
            rows_t        = np.array([0, 1]),
            a_prior       = np.array([1.0, 2.0]),
        )
    return out


class TestOptimRunRegistry:

    @pytest.fixture
    def opt_registry(self, tmp_path):
        return OptimRunRegistry(storage_dir=str(tmp_path / "opt"))

    def test_stage_constant(self, opt_registry):
        assert opt_registry.STAGE == "opt"

    def test_register_returns_opt_prefixed_id(self, opt_registry):
        run_id = opt_registry.register(
            _toy_optim_results(),
            parents={"inputs": {}, "upstream": {"const_run_id": "const_x"}},
        )
        assert run_id.startswith("opt_")
        assert _RUN_ID_RE.match(run_id)

    def test_index_has_only_four_fields(self, opt_registry):
        opt_registry.register(
            _toy_optim_results(),
            parents={"inputs": {}, "upstream": {"const_run_id": "const_x"}},
            label="copper-2020-21",
        )
        with open(os.path.join(opt_registry.storage_dir, "registry.json")) as f:
            payload = json.load(f)
        for entry in payload.values():
            assert set(entry.keys()) == {"run_id", "stage", "label", "created_at"}
            assert entry["label"] == "copper-2020-21"

    def test_sidecar_records_parents_and_summary(self, opt_registry):
        run_id = opt_registry.register(
            _toy_optim_results(),
            parents={"inputs": {}, "upstream": {"const_run_id": "const_x"}},
        )
        sc = opt_registry.load_sidecar(run_id)
        assert sc["parents"]["upstream"]["const_run_id"] == "const_x"
        assert sc["stage_summary"]["timesteps"] == ["2020", "2021"]
        assert sc["stage_summary"]["per_timestep"]["2020"]["objective"] == pytest.approx(1.23)
        assert sc["stage_summary"]["per_timestep"]["2021"]["solver_status"] == "Solved"

    def test_load_round_trip(self, opt_registry):
        original = _toy_optim_results()
        run_id = opt_registry.register(
            original,
            parents={"inputs": {}, "upstream": {"const_run_id": "const_x"}},
        )
        reg2 = OptimRunRegistry(storage_dir=opt_registry.storage_dir)
        loaded = reg2.load(run_id)
        assert set(loaded.keys()) == {"2020", "2021"}
        np.testing.assert_allclose(loaded["2020"].F_opt, original["2020"].F_opt)
        assert loaded["2020"].objective    == pytest.approx(1.23)
        assert loaded["2021"].solver_status == "Solved"
        assert loaded["2021"].iterations    == 5

    def test_load_missing_raises(self, opt_registry):
        with pytest.raises(KeyError):
            opt_registry.load("opt_nonexistent")

    def test_telemetry_round_trips_through_the_sidecar(self, opt_registry):
        original = _toy_optim_results()
        tel = {"primal_residual": 1e-9, "dual_residual": 2e-9, "rel_gap": 3e-9,
               "abs_gap": 4e-9, "reused": True, "cold_restart": False}
        original["2020"].telemetry = dict(tel)
        run_id = opt_registry.register(
            original, parents={"inputs": {}, "upstream": {"const_run_id": "const_x"}})
        sc = opt_registry.load_sidecar(run_id)
        assert sc["stage_summary"]["per_timestep"]["2020"]["telemetry"] == tel
        loaded = OptimRunRegistry(storage_dir=opt_registry.storage_dir).load(run_id)
        assert loaded["2020"].telemetry == tel

    def test_old_sidecar_without_telemetry_is_derived_from_convergence(self, opt_registry):
        original = _toy_optim_results()
        # Clarabel's keys; the 2021 snapshot lacks gap_abs and the reuse flags (old run).
        original["2020"].convergence = {"res_primal": 1e-9, "res_dual": 2e-9,
                                        "gap_rel": 3e-9, "gap_abs": 4e-9,
                                        "reused": True, "cold_restart": False}
        original["2021"].convergence = {"res_primal": 5e-9, "res_dual": 6e-9,
                                        "gap_rel": 7e-9}
        for r in original.values():
            r.backend = "clarabel"
        run_id = opt_registry.register(
            original, parents={"inputs": {}, "upstream": {"const_run_id": "const_x"}})
        path = Path(opt_registry.storage_dir) / run_id / "metadata.json"
        sc = json.loads(path.read_text())
        for per in sc["stage_summary"]["per_timestep"].values():
            del per["telemetry"]                     # the sidecar as old runs wrote it
        path.write_text(json.dumps(sc))
        loaded = OptimRunRegistry(storage_dir=opt_registry.storage_dir).load(run_id)
        t20, t21 = loaded["2020"].telemetry, loaded["2021"].telemetry
        assert (t20["primal_residual"], t20["dual_residual"]) == (1e-9, 2e-9)
        assert (t20["rel_gap"], t20["abs_gap"]) == (3e-9, 4e-9)
        assert t20["reused"] is True and t20["cold_restart"] is False
        assert t21["primal_residual"] == 5e-9 and t21["rel_gap"] == 7e-9
        assert np.isnan(t21["abs_gap"])
        assert t21["reused"] is False and t21["cold_restart"] is False

    def test_telemetry_from_convergence_of_an_empty_or_foreign_run(self):
        from pysuto.registry.optim import telemetry_from_convergence
        for conv, backend in (({}, "clarabel"), ({"res_primal": 1.0}, "other")):
            tel = telemetry_from_convergence(conv, backend)
            assert all(np.isnan(tel[k]) for k in
                       ("primal_residual", "dual_residual", "rel_gap", "abs_gap"))
            assert tel["reused"] is False and tel["cold_restart"] is False


# =============================================================================
# ROW-penalty provenance: result.npz round-trips the row_penalized mask
# =============================================================================


class TestRowPenalizedRoundTrip:
    def test_row_penalized_round_trips(self, registry, feed, metadata, parents_feed):
        from pysuto.unc import PropagationResult

        mask = np.array([True, False, True])
        result = PropagationResult(
            F_root=np.array([100.0, 200.0, 50.0]),
            sigma_root=np.array([2.0, 4.0, 1.0]),
            cv_root=np.array([0.02, 0.02, 0.02]),
            cv_src=0.0226,
            row_penalized=mask,
        )
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        loaded = registry.load_result(entry.run_id)
        assert "row_penalized" in loaded
        np.testing.assert_array_equal(loaded["row_penalized"], mask)

    def test_no_row_penalized_key_when_absent(
        self, registry, feed, metadata, result, parents_feed
    ):
        """Feature-off runs must not write the mask (keeps result.npz clean)."""
        entry = registry.register(feed, metadata, parents=parents_feed, result=result)
        loaded = registry.load_result(entry.run_id)
        assert "row_penalized" not in loaded


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestPreBlockRunsAreRefused:
    """A run on disk without the year-local block format raises one ``ValueError`` that
    names the run, the missing piece and the release that reads the format."""

    @staticmethod
    def _registered_const(tmp_path):
        reg = ConstraintRunRegistry(storage_dir=str(tmp_path / "const"))
        run = _toy_constraint_run()
        reg.register(run)
        return reg, Path(reg.storage_dir) / run.run_id, run.run_id

    def test_a_const_run_without_blocks_raises(self, tmp_path):
        import shutil
        reg, run_dir, run_id = self._registered_const(tmp_path)
        shutil.rmtree(run_dir / "blocks")
        with pytest.raises(ValueError, match=rf"{run_id}.*blocks/.*pysuto 0\.1\.1"):
            reg.load(run_id)

    def test_a_const_run_with_cone_type_raises(self, tmp_path):
        reg, run_dir, run_id = self._registered_const(tmp_path)
        p = run_dir / "row_meta.parquet"
        old = pd.read_parquet(p)
        old.insert(old.columns.get_loc("sense"), "cone_type", ["zero", "free"])
        old.drop(columns="sense").to_parquet(p, index=False)
        with pytest.raises(ValueError, match=rf"{run_id}.*sense.*pysuto 0\.1\.1"):
            reg.load(run_id)

    def test_a_const_period_without_a_prior_raises(self, tmp_path):
        reg, run_dir, run_id = self._registered_const(tmp_path)
        p = run_dir / "timesteps" / "t_2020.npz"
        z = np.load(p)
        np.savez(p, c=z["c"], sigma_c=z["sigma_c"])
        with pytest.raises(ValueError, match=rf"{run_id}.*a_prior.*pysuto 0\.1\.1"):
            reg.load(run_id)

    def test_an_opt_run_without_cols_t_raises(self, tmp_path):
        reg = OptimRunRegistry(storage_dir=str(tmp_path / "opt"))
        run_id = reg.register(
            _toy_optim_results(),
            parents={"inputs": {}, "upstream": {"const_run_id": "const_x"}})
        p = Path(reg.storage_dir) / run_id / "timesteps" / "t_2020.npz"
        z = np.load(p)
        np.savez(p, **{k: z[k] for k in z.files if k not in ("cols_t", "rows_t")})
        with pytest.raises(ValueError, match=rf"{run_id}.*cols_t.*pysuto 0\.1\.1"):
            reg.load(run_id)
        np.savez(p, **{k: z[k] for k in z.files if k != "a_prior"})
        with pytest.raises(ValueError, match=rf"{run_id}.*a_prior.*pysuto 0\.1\.1"):
            reg.load(run_id)


# =============================================================================
# Review fixes U8 (#279)
# =============================================================================


class TestRunIdFormatOfEveryStage:
    """U8-S1-3: every registry mints ``{stage}_{YYYYMMDD_HHMMSS}_{8hex}``."""

    _ALL = re.compile(r"^(feed|imp|const|opt|uncprop|psut|sweep)_\d{8}_\d{6}_[a-f0-9]{8}$")

    @pytest.mark.parametrize("cls", ["DataFeedRegistry", "ImputationRunRegistry",
                                     "ConstraintRunRegistry", "OptimRunRegistry",
                                     "UncPropRunRegistry", "PsutRunRegistry",
                                     "SweepRunRegistry"])
    def test_a_registry_stage_names_its_run_ids(self, cls):
        import pysuto.registry as R
        stage = getattr(R, cls).STAGE
        assert self._ALL.match(make_run_id(stage))
        assert make_run_id(stage).startswith(f"{stage}_")

    def test_a_registered_sweep_run_has_the_pattern(self, tmp_path):
        from pysuto.registry import SweepRunRegistry
        sid = SweepRunRegistry(str(tmp_path)).register(
            label="s", parents={"inputs": {}, "upstream": {}}, stage_config={},
            manifest={"points": []})
        assert self._ALL.match(sid) and sid.startswith("sweep_")


class TestAtomicIndexWrites:
    """U8-G3-8 / S1-4b: a crash while writing leaves the previous file whole."""

    def test_a_failed_dump_keeps_the_previous_file_and_leaves_no_temp(self, tmp_path):
        path = str(tmp_path / "registry.json")
        json_dump({"a": 1}, path)
        with pytest.raises(TypeError):
            json_dump({"a": object()}, path)                 # not serialisable
        assert json_load(path) == {"a": 1}
        assert os.listdir(tmp_path) == ["registry.json"]


class TestRegistryLookupFailures:
    """U8-G6-9 with G3-5 / G3-6: one load_sidecar guard, one failure behaviour."""

    @pytest.mark.parametrize("cls", ["ImputationRunRegistry", "ConstraintRunRegistry",
                                     "OptimRunRegistry", "UncPropRunRegistry"])
    def test_load_sidecar_of_an_unknown_run_raises_key_error(self, tmp_path, cls):
        import pysuto.registry as R
        reg = getattr(R, cls)(str(tmp_path))
        with pytest.raises(KeyError, match="not in registry"):
            reg.load_sidecar("nope_20260101_000000_deadbeef")

    def test_latest_by_label_of_an_unknown_label_raises_key_error(self, tmp_path):
        with pytest.raises(KeyError, match="label"):
            ImputationRunRegistry(str(tmp_path)).latest_by_label("nothing")

    def test_the_feed_index_warns_about_a_run_whose_sidecar_is_gone(
            self, tmp_path, feed, metadata, parents_feed, result):
        reg = DataFeedRegistry(odir=str(tmp_path))
        entry = reg.register(feed, metadata, parents=parents_feed, result=result)
        reg.save()
        os.remove(os.path.join(entry.run_dir, "metadata.json"))
        again = DataFeedRegistry(odir=str(tmp_path))
        with pytest.warns(UserWarning, match="no readable sidecar"):
            again.load_index()
        with pytest.raises(KeyError):
            again.latest_by_input_feed_id("icsg")

    def test_the_feed_summary_warns_about_an_unreadable_sidecar(
            self, tmp_path, feed, metadata, parents_feed, result):
        reg = DataFeedRegistry(odir=str(tmp_path))
        entry = reg.register(feed, metadata, parents=parents_feed, result=result)
        with open(os.path.join(entry.run_dir, "metadata.json"), "w") as f:
            f.write("{")
        with pytest.warns(UserWarning, match="Could not load sidecar"):
            assert len(reg.summary_df()) == 1

    def test_the_constraint_and_imputation_summaries_warn_alike(self, tmp_path):
        const = ConstraintRunRegistry(str(tmp_path / "const"))
        run = _toy_constraint_run()
        const.register(run)
        with open(os.path.join(const.storage_dir, run.run_id, "metadata.json"), "w") as f:
            f.write("{")
        with pytest.warns(UserWarning, match="Could not load sidecar"):
            assert len(const.summary_df()) == 1
        imp = ImputationRunRegistry(str(tmp_path / "imp"))
        rid = imp.register(_AggResult(), label="x",
                           parents={"inputs": {}, "upstream": {}})
        with open(os.path.join(imp.storage_dir, rid, "metadata.json"), "w") as f:
            f.write("{")
        with pytest.warns(UserWarning, match="Could not load sidecar"):
            assert len(imp.summary_df()) == 1

    def test_the_constraint_loader_requires_its_exponent(self, tmp_path):
        """U8-G3-7: ``p`` is read, not defaulted to a second copy of 1.3."""
        run = _toy_constraint_run()
        reg = ConstraintRunRegistry(str(tmp_path))
        reg.register(run)
        path = os.path.join(str(tmp_path), run.run_id, "metadata.json")
        sidecar = json_load(path)
        del sidecar["stage_config"]["p"]
        json_dump(sidecar, path)
        with pytest.raises(KeyError, match="p"):
            reg.load(run.run_id)


# =============================================================================
# adopt: a sidecar-only registration
# =============================================================================


class TestAdopt:

    def test_adopt_registers_a_run_from_its_sidecar_alone(self, tmp_path):
        reg = ConstraintRunRegistry(str(tmp_path))
        parents = {"inputs": {"acc": {"id": "toy", "version": 1}}, "upstream": {}}
        run_id = reg.adopt(run_id="const_toy", parents=parents,
                           created_at="2026-01-01T00:00:00Z")
        assert run_id == "const_toy"
        assert run_id in reg
        assert reg[run_id].created_at == "2026-01-01T00:00:00Z"
        side = reg.load_sidecar(run_id)
        assert side["stage"] == "const" and side["parents"] == parents
        # the index is on disk
        fresh = ConstraintRunRegistry(str(tmp_path))
        fresh.load_index()
        assert "const_toy" in fresh

    def test_adopt_mints_a_run_id_and_a_time_by_default(self, tmp_path):
        reg = ImputationRunRegistry(str(tmp_path))
        run_id = reg.adopt(parents={"inputs": {}, "upstream": {}}, label="x")
        assert run_id.startswith("imp_") and reg[run_id].label == "x"
        assert os.path.isdir(reg[run_id].run_dir)
        assert reg[run_id].created_at.endswith("Z")

    def test_adopt_refuses_a_known_run_id(self, tmp_path):
        reg = ImputationRunRegistry(str(tmp_path))
        reg.adopt(run_id="imp_a", parents={})
        with pytest.raises(ValueError, match="imp_a"):
            reg.adopt(run_id="imp_a", parents={})


def test_short_code_is_one_function_of_the_provenance_leaf():
    from pysuto import _provenance, input_registry
    from pysuto.registry import _sidecar
    code = _provenance.short_code()
    assert len(code) == 8 and int(code, 16) >= 0
    assert not hasattr(_sidecar, "_short_code")
    assert not hasattr(input_registry, "_short_code")
