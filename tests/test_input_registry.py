"""
test_input_registry.py
======================
Unit tests for pysuto.input_registry:

* version-bump trigger driven by load-bearing files only
* hardlink dedup for unchanged files across versions
* fresh copy for files that changed
* label fallback chain (override → meta sidecar → carry-forward → id)
* per-id pin override on resolve / entry
* idempotent re-initialize when nothing changed
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

from pysuto.input_registry import InputRegistries, InputRegistry


# =============================================================================
# Helpers
# =============================================================================


def _write(p: Path, content: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _params_id(root: Path, id: str, params_csv: str, extras: dict[str, str] | None = None) -> None:
    """Materialise data/input/params/<id>/current/{params.csv, *extras*}."""
    current = root / "params" / id / "current"
    _write(current / "params.csv", params_csv)
    for name, body in (extras or {}).items():
        _write(current / name, body)


def _acc_id(root: Path, id: str, ods_bytes: dict[str, bytes]) -> None:
    current = root / "acc" / id / "current"
    current.mkdir(parents=True, exist_ok=True)
    for name, body in ods_bytes.items():
        (current / name).write_bytes(body)


def _feed_id(root: Path, id: str, files: dict[str, str]) -> None:
    current = root / "feed" / id / "current"
    for name, body in files.items():
        _write(current / name, body)


# =============================================================================
# Params kind
# =============================================================================


def test_params_first_bump_creates_v1(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "param_id;value_nominal\nfoo;0.5\n")

    reg = InputRegistry("params", root=tmp_path).initialize()

    assert reg.latest_version("conc") == 1
    snap = tmp_path / "params" / "conc" / "v1"
    assert (snap / "params.csv").read_text() == "param_id;value_nominal\nfoo;0.5\n"

    e = reg.entry("conc")
    assert e["id"] == "conc"
    assert e["version"] == 1
    assert e["label"] == "conc"            # default fallback
    assert len(e["code"]) == 8


def test_params_no_change_no_bump(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "param_id;value\nx;1\n")
    InputRegistry("params", root=tmp_path).initialize()

    # Re-initialize without changing anything.
    reg = InputRegistry("params", root=tmp_path).initialize()
    assert reg.latest_version("conc") == 1
    assert not (tmp_path / "params" / "conc" / "v2").exists()


def test_params_load_bearing_change_bumps(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "param_id;value\nx;1\n")
    InputRegistry("params", root=tmp_path).initialize()

    # Edit params.csv → bump.
    _write(tmp_path / "params" / "conc" / "current" / "params.csv",
           "param_id;value\nx;2\n")
    reg = InputRegistry("params", root=tmp_path).initialize()

    assert reg.latest_version("conc") == 2
    assert (tmp_path / "params" / "conc" / "v2" / "params.csv").read_text() \
        == "param_id;value\nx;2\n"
    # v1 contents unchanged
    assert (tmp_path / "params" / "conc" / "v1" / "params.csv").read_text() \
        == "param_id;value\nx;1\n"


def test_pending_lists_an_unregistered_edit_without_bumping(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "param_id;value\nx;1\n")
    _params_id(tmp_path, "eff", "param_id;value\ny;1\n")
    InputRegistry("params", root=tmp_path).initialize()
    index_before = (tmp_path / "params" / "registry.json").read_text()

    _write(tmp_path / "params" / "conc" / "current" / "params.csv",
           "param_id;value\nx;2\n")
    _params_id(tmp_path, "scrap", "param_id;value\nz;1\n")      # never registered
    reg = InputRegistry("params", root=tmp_path)

    assert reg.pending() == {"conc": 1, "scrap": None}            # id -> latest vN
    assert (tmp_path / "params" / "registry.json").read_text() == index_before
    assert not (tmp_path / "params" / "conc" / "v2").exists()


def test_params_non_load_bearing_change_does_not_bump(tmp_path: Path) -> None:
    _params_id(
        tmp_path, "conc",
        "param_id;value\nx;1\n",
        extras={"copper_conc.bib": "@article{foo,year=2022}"},
    )
    InputRegistry("params", root=tmp_path).initialize()

    # Edit only the non-load-bearing .bib file.
    _write(
        tmp_path / "params" / "conc" / "current" / "copper_conc.bib",
        "@article{foo,year=2024}",
    )
    reg = InputRegistry("params", root=tmp_path).initialize()

    assert reg.latest_version("conc") == 1
    assert not (tmp_path / "params" / "conc" / "v2").exists()


def test_unchanged_files_are_hardlinked_in_new_version(tmp_path: Path) -> None:
    _params_id(
        tmp_path, "conc",
        "param_id;value\nx;1\n",
        extras={"sidecar.txt": "unchanged across versions"},
    )
    InputRegistry("params", root=tmp_path).initialize()

    # Change params.csv (load-bearing) but leave sidecar.txt alone.
    _write(tmp_path / "params" / "conc" / "current" / "params.csv",
           "param_id;value\nx;2\n")
    InputRegistry("params", root=tmp_path).initialize()

    sidecar_v1 = tmp_path / "params" / "conc" / "v1" / "sidecar.txt"
    sidecar_v2 = tmp_path / "params" / "conc" / "v2" / "sidecar.txt"
    csv_v1 = tmp_path / "params" / "conc" / "v1" / "params.csv"
    csv_v2 = tmp_path / "params" / "conc" / "v2" / "params.csv"

    # Hardlink → same inode → link count >= 2 and identical st_ino.
    assert sidecar_v1.stat().st_ino == sidecar_v2.stat().st_ino
    assert sidecar_v1.stat().st_nlink >= 2

    # Changed file → fresh copy → different inodes.
    assert csv_v1.stat().st_ino != csv_v2.stat().st_ino
    assert csv_v1.read_text() != csv_v2.read_text()


def test_resolve_pin_overrides_latest(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "v;1\n")
    InputRegistry("params", root=tmp_path).initialize()
    _write(tmp_path / "params" / "conc" / "current" / "params.csv", "v;2\n")
    InputRegistry("params", root=tmp_path).initialize()
    _write(tmp_path / "params" / "conc" / "current" / "params.csv", "v;3\n")
    InputRegistry("params", root=tmp_path).initialize()

    reg = InputRegistry("params", root=tmp_path).initialize(pins={"conc": 1})

    assert reg.resolve("conc") == (tmp_path / "params" / "conc" / "v1").resolve()
    assert reg.entry("conc")["version"] == 1
    # Explicit version arg overrides pin
    assert reg.entry("conc", version=3)["version"] == 3


def test_label_override_applied(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "x\n")
    reg = InputRegistry("params", root=tmp_path).initialize(
        label_overrides={"conc": "Copper concentration (Schlesinger 2022)"})
    assert reg.entry("conc")["label"] == "Copper concentration (Schlesinger 2022)"


def test_label_carries_forward_across_bumps(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "x\n")
    InputRegistry("params", root=tmp_path).initialize(
        label_overrides={"conc": "Original label"})

    # Change file → bump → new entry should keep the label without re-supplying it.
    _write(tmp_path / "params" / "conc" / "current" / "params.csv", "y\n")
    reg = InputRegistry("params", root=tmp_path).initialize()

    assert reg.entry("conc")["label"] == "Original label"


def test_label_override_updates_without_bump(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "x\n")
    InputRegistry("params", root=tmp_path).initialize(label_overrides={"conc": "Old"})

    # Re-initialize with new label override but no file change.
    reg = InputRegistry("params", root=tmp_path).initialize(label_overrides={"conc": "New"})
    assert reg.latest_version("conc") == 1                       # no bump
    assert reg.entry("conc")["label"] == "New"


# =============================================================================
# Acc kind
# =============================================================================


def test_acc_default_load_bearing_set(tmp_path: Path) -> None:
    _acc_id(tmp_path, "copper", {
        "root.ods":   b"\x01root",
        "bounds.ods": b"\x01bounds",
        "rules.ods":  b"\x01rules",
        "notes.md":   b"# ignored",
    })

    InputRegistry("acc", root=tmp_path).initialize()

    # Change notes.md only → no bump.
    (tmp_path / "acc" / "copper" / "current" / "notes.md").write_bytes(b"# changed")
    reg = InputRegistry("acc", root=tmp_path).initialize()
    assert reg.latest_version("copper") == 1

    # Change root.ods → bump.
    (tmp_path / "acc" / "copper" / "current" / "root.ods").write_bytes(b"\x02root")
    reg = InputRegistry("acc", root=tmp_path).initialize()
    assert reg.latest_version("copper") == 2


def test_an_acc_json_is_load_bearing_where_present(tmp_path: Path) -> None:
    """acc.json declares a whole accounting structure (#57). An id without one is hashed
    as before, so no registered version is re-registered."""
    _acc_id(tmp_path, "toy",    {"acc.json": b'{"regions": ["Montara"]}'})
    _acc_id(tmp_path, "copper", {"root.ods": b"\x01root", "rules.ods": b"\x01rules"})
    InputRegistry("acc", root=tmp_path).initialize()
    (tmp_path / "acc" / "toy" / "current" / "acc.json").write_bytes(b'{"regions": []}')

    assert InputRegistry("acc", root=tmp_path).pending() == {"toy": 1}
    reg = InputRegistry("acc", root=tmp_path).initialize()

    assert reg.latest_version("toy") == 2
    assert reg.latest_version("copper") == 1
    hashes = json.loads((tmp_path / "acc" / "registry.json").read_text())
    assert sorted(hashes["copper"]["versions"][-1]["hashes"]) == [
        "bounds.ods", "masks.csv", "root.ods", "rules.ods"]
    toy = hashes["toy"]["versions"][-1]["hashes"]
    assert len(toy["acc.json"]) == 64 and toy["root.ods"] == ""


def test_input_status_lists_an_edited_acc_json(tmp_path: Path, monkeypatch,
                                                capsys) -> None:
    _acc_id(tmp_path, "toy", {"acc.json": b"{}"})
    InputRegistry("acc", root=tmp_path).initialize()
    (tmp_path / "acc" / "toy" / "current" / "acc.json").write_bytes(b'{"times": ["2001"]}')
    script = Path(__file__).resolve().parents[1] / "tools" / "input_status.py"
    spec = importlib.util.spec_from_file_location("_input_status", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "INPUT_ROOT", str(tmp_path))

    assert mod.main() == 1
    assert "acc/toy: current/ differs from v1" in capsys.readouterr().out


# =============================================================================
# Feed kind
# =============================================================================


def test_feed_default_load_bearing_excludes_bib_md(tmp_path: Path) -> None:
    _feed_id(tmp_path, "baci", {
        "data.csv":      "year,value\n2020,1\n",
        "meta.xlsx":     "(binary surrogate)",
        "citation.bib":  "@article{baci}",
        "README.md":     "# baci feed",
    })
    InputRegistry("feed", root=tmp_path).initialize()

    # Edit a non-load-bearing file → no bump.
    _write(tmp_path / "feed" / "baci" / "current" / "citation.bib", "@article{baci2}")
    _write(tmp_path / "feed" / "baci" / "current" / "README.md", "# baci feed (rev)")
    reg = InputRegistry("feed", root=tmp_path).initialize()
    assert reg.latest_version("baci") == 1

    # Edit data.csv → bump.
    _write(tmp_path / "feed" / "baci" / "current" / "data.csv",
           "year,value\n2020,1\n2021,2\n")
    reg = InputRegistry("feed", root=tmp_path).initialize()
    assert reg.latest_version("baci") == 2


def test_feed_explicit_load_bearing_list(tmp_path: Path) -> None:
    _feed_id(tmp_path, "icsg", {
        "primary.csv":   "x,1\n",
        "secondary.csv": "y,2\n",
    })

    # Declare only primary.csv as load-bearing.
    reg = InputRegistry(
        "feed",
        root=tmp_path,
        feed_load_bearing={"icsg": ["primary.csv"]},
    ).initialize()
    assert reg.latest_version("icsg") == 1

    # Changing secondary.csv does NOT bump.
    _write(tmp_path / "feed" / "icsg" / "current" / "secondary.csv", "y,99\n")
    reg = InputRegistry(
        "feed", root=tmp_path,
        feed_load_bearing={"icsg": ["primary.csv"]},
    ).initialize()
    assert reg.latest_version("icsg") == 1

    # Changing primary.csv DOES bump.
    _write(tmp_path / "feed" / "icsg" / "current" / "primary.csv", "x,42\n")
    reg = InputRegistry(
        "feed", root=tmp_path,
        feed_load_bearing={"icsg": ["primary.csv"]},
    ).initialize()
    assert reg.latest_version("icsg") == 2


# =============================================================================
# InputRegistries convenience wrapper
# =============================================================================


def test_input_registries_initializes_all_three_kinds(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "x\n")
    _acc_id(tmp_path, "copper", {"root.ods": b"r", "bounds.ods": b"b", "rules.ods": b"u"})
    _feed_id(tmp_path, "baci", {"data.csv": "x,1\n"})

    inputs = InputRegistries.initialize(root=tmp_path)

    assert inputs.params.entry("conc")["version"] == 1
    assert inputs.acc.entry("copper")["version"] == 1
    assert inputs.feed.entry("baci")["version"] == 1

    # Per-kind registry files exist.
    assert (tmp_path / "params" / "registry.json").is_file()
    assert (tmp_path / "acc" / "registry.json").is_file()
    assert (tmp_path / "feed" / "registry.json").is_file()


def test_input_registries_pins_per_kind(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "v;1\n")
    InputRegistries.initialize(root=tmp_path)
    _write(tmp_path / "params" / "conc" / "current" / "params.csv", "v;2\n")
    InputRegistries.initialize(root=tmp_path)

    inputs = InputRegistries.initialize(
        root=tmp_path,
        pins={"params": {"conc": 1}},
    )
    assert inputs.params.entry("conc")["version"] == 1


def test_a_params_parents_file_is_load_bearing(tmp_path: Path) -> None:
    """Weights rebuilt from a new feed run can be byte-identical; the version must
    still change, or it keeps naming the old run (#53). An id without the file is
    hashed as before, so no existing version is re-registered."""
    _params_id(tmp_path, "trade_shares", "w\n1\n", {"parents.json": '{"run": "a"}'})
    _params_id(tmp_path, "conc", "x\n")
    InputRegistry("params", root=tmp_path).initialize()
    _write(tmp_path / "params" / "trade_shares" / "current" / "parents.json", '{"run": "b"}')

    reg = InputRegistry("params", root=tmp_path).initialize()

    assert reg.latest_version("trade_shares") == 2
    assert reg.latest_version("conc") == 1
    hashes = json.loads((tmp_path / "params" / "registry.json").read_text())
    assert list(hashes["conc"]["versions"][-1]["hashes"]) == ["params.csv"]


def test_load_reads_the_registered_version_and_registers_nothing(tmp_path: Path) -> None:
    """A read-only caller must not version a mid-edit current/: a diagnostic's
    lookup registered baci v25, a version no run uses (#93)."""
    _params_id(tmp_path, "eff", "v;1\n")
    _feed_id(tmp_path, "baci", {"data.csv": "x,1\n"})
    InputRegistries.initialize(root=tmp_path)
    _write(tmp_path / "params" / "eff" / "current" / "params.csv", "v;2\n")
    _feed_id(tmp_path, "baci", {"data.csv": "x,2\n"})
    before = {k: (tmp_path / k / "registry.json").read_bytes() for k in ("params", "feed")}

    inputs = InputRegistries.load(root=tmp_path)

    assert inputs.params.entry("eff")["version"] == 1
    assert (inputs.params.resolve("eff") / "params.csv").read_text() == "v;1\n"
    assert inputs.feed.entry("baci")["version"] == 1
    assert not (tmp_path / "params" / "eff" / "v2").exists()
    assert not (tmp_path / "feed" / "baci" / "v2").exists()
    assert {k: (tmp_path / k / "registry.json").read_bytes()
            for k in ("params", "feed")} == before


# =============================================================================
# Registry JSON shape
# =============================================================================


def test_registry_json_shape(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "x\n")
    InputRegistry("params", root=tmp_path).initialize(
        label_overrides={"conc": "Cu concentration params"})

    payload = json.loads((tmp_path / "params" / "registry.json").read_text())
    assert "conc" in payload
    rec = payload["conc"]
    assert rec["label"] == "Cu concentration params"
    assert isinstance(rec["versions"], list) and len(rec["versions"]) == 1
    v1 = rec["versions"][0]
    assert v1["version"] == 1
    assert set(v1.keys()) == {"version", "date", "code", "hashes"}
    assert "params.csv" in v1["hashes"]
    assert len(v1["hashes"]["params.csv"]) == 64                  # sha256 hex


def test_current_gets_private_inode_so_in_place_writes_cannot_rewrite_snapshots(tmp_path: Path) -> None:
    # The 2026 migration materialised v1/ as hardlinks back to current/;
    # reproduce that state, then check initialize() breaks the sharing and a
    # truncating write to current/ no longer reaches the snapshot.
    _params_id(tmp_path, "conc", "param_id;value\nx;1\n")
    InputRegistry("params", root=tmp_path).initialize()
    current = tmp_path / "params" / "conc" / "current" / "params.csv"
    v1 = tmp_path / "params" / "conc" / "v1" / "params.csv"
    current.unlink()
    os.link(v1, current)
    assert current.stat().st_ino == v1.stat().st_ino

    InputRegistry("params", root=tmp_path).initialize()   # no content change → no bump
    assert current.stat().st_nlink == 1
    assert current.stat().st_ino != v1.stat().st_ino
    assert current.read_text() == v1.read_text()
    assert not (tmp_path / "params" / "conc" / "v2").exists()

    with open(current, "w", encoding="utf-8") as fh:          # in-place, truncating
        fh.write("param_id;value\nx;2\n")
    assert v1.read_text() == "param_id;value\nx;1\n"

    InputRegistry("params", root=tmp_path).initialize()   # now a real change → v2
    v2 = tmp_path / "params" / "conc" / "v2" / "params.csv"
    assert v2.read_text() == "param_id;value\nx;2\n"
    assert v2.stat().st_ino != current.stat().st_ino


# =============================================================================
# Lineage checks (#53): pins from a sidecar
# =============================================================================


def test_pins_from_inputs_pins_every_version_a_sidecar_records() -> None:
    from pysuto.input_registry import pins_from_inputs
    inputs = {
        "acc":    {"id": "copper", "version": 4, "code": "dd2e5794"},
        "params": [{"id": "conc", "version": 10}, {"id": "eff", "version": 4}],
    }
    assert pins_from_inputs(inputs) == {"acc": {"copper": 4},
                                        "params": {"conc": 10, "eff": 4}}


def test_pins_from_inputs_refuses_an_unknown_kind() -> None:
    """As InputRegistry does for an unknown kind."""
    from pysuto.input_registry import pins_from_inputs
    with pytest.raises(ValueError, match="unknown input kind 'acx'"):
        pins_from_inputs({"acx": {"id": "copper", "version": 4}})


def test_a_pin_to_an_unregistered_version_raises_on_initialize(tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "v;1\n")
    InputRegistry("params", root=tmp_path).initialize()
    with pytest.raises(KeyError, match=r"conc: version 7 not registered"):
        InputRegistries.initialize(root=tmp_path, pins={"params": {"conc": 7}})


def test_a_pin_to_a_version_whose_snapshot_is_gone_raises_on_initialize(tmp_path: Path) -> None:
    import shutil
    _params_id(tmp_path, "conc", "v;1\n")
    InputRegistry("params", root=tmp_path).initialize()
    _write(tmp_path / "params" / "conc" / "current" / "params.csv", "v;2\n")
    InputRegistry("params", root=tmp_path).initialize()
    shutil.rmtree(tmp_path / "params" / "conc" / "v1")
    with pytest.raises(FileNotFoundError, match="v1"):
        InputRegistry("params", root=tmp_path).initialize(pins={"conc": 1})


# =============================================================================
# Failure atomicity (#279, U8-S1-4)
# =============================================================================


def test_a_snapshot_that_fails_midway_leaves_no_partial_version_and_a_retry_works(
        tmp_path: Path, monkeypatch) -> None:
    """A disk-full ``OSError`` inside the snapshot used to leave a partial ``v1/`` and an
    unsaved index, so every later ``initialize`` raised ``FileExistsError``."""
    _params_id(tmp_path, "conc", "param_id;value\nx;1\n")
    real = InputRegistry._snapshot

    def failing(self, src, dst, prior):
        real(self, src, dst, prior)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(InputRegistry, "_snapshot", failing)
    with pytest.raises(OSError):
        InputRegistry("params", root=tmp_path).initialize()
    assert not (tmp_path / "params" / "conc" / "v1").exists()

    monkeypatch.setattr(InputRegistry, "_snapshot", real)
    reg = InputRegistry("params", root=tmp_path).initialize()
    assert reg.latest_version("conc") == 1
    assert (tmp_path / "params" / "conc" / "v1" / "params.csv").is_file()
    assert not list((tmp_path / "params" / "conc").glob("*.tmp"))


def test_a_version_dir_that_the_index_does_not_know_is_refused_not_overwritten(
        tmp_path: Path) -> None:
    _params_id(tmp_path, "conc", "param_id;value\nx;1\n")
    _write(tmp_path / "params" / "conc" / "v1" / "params.csv", "something else")
    with pytest.raises(FileExistsError, match="does not register v1"):
        InputRegistry("params", root=tmp_path).initialize()


def test_an_id_bumped_before_a_later_failure_is_already_in_the_saved_index(
        tmp_path: Path, monkeypatch) -> None:
    """The index is saved after each bump: a later id failing must not orphan the
    ``vN/`` of an earlier one."""
    _params_id(tmp_path, "aaa", "param_id;value\nx;1\n")
    _params_id(tmp_path, "bbb", "param_id;value\nx;1\n")
    real = InputRegistry._snapshot

    def failing(self, src, dst, prior):
        if "bbb" in str(src):
            raise OSError(28, "No space left on device")
        real(self, src, dst, prior)

    monkeypatch.setattr(InputRegistry, "_snapshot", failing)
    with pytest.raises(OSError):
        InputRegistry("params", root=tmp_path).initialize()
    saved = json.loads((tmp_path / "params" / "registry.json").read_text())
    assert list(saved) == ["aaa"]
    monkeypatch.setattr(InputRegistry, "_snapshot", real)
    reg = InputRegistry("params", root=tmp_path).initialize()
    assert (reg.latest_version("aaa"), reg.latest_version("bbb")) == (1, 1)


def test_the_index_is_written_through_a_temp_file(tmp_path: Path, monkeypatch) -> None:
    _params_id(tmp_path, "conc", "param_id;value\nx;1\n")
    InputRegistry("params", root=tmp_path).initialize()
    index = tmp_path / "params" / "registry.json"
    before = index.read_text()
    reg = InputRegistry("params", root=tmp_path)

    def boom(obj, f, **kw):
        f.write("{")
        raise RuntimeError("crash mid-write")

    monkeypatch.setattr("pysuto.input_registry.json.dump", boom)
    with pytest.raises(RuntimeError):
        reg._save_index()
    assert index.read_text() == before


def test_an_unreadable_feed_label_source_warns_and_falls_back(
        tmp_path: Path, caplog) -> None:
    import logging
    _feed_id(tmp_path, "src", {"data.csv": "a\n1\n"})
    _write(tmp_path / "feed" / "src" / "current" / "meta.xlsx", "not a workbook")
    with caplog.at_level(logging.WARNING, logger="pysuto.input_registry"):
        reg = InputRegistry("feed", root=tmp_path,
                            feed_load_bearing={"src": ["data.csv"]}).initialize()
    assert reg.entry("src")["label"] == "src"
    assert "no label from" in caplog.text


def test_the_feed_label_is_read_from_meta_xlsx_and_not_from_the_concordance(
        tmp_path: Path, caplog) -> None:
    import logging
    import pandas as pd
    _feed_id(tmp_path, "src", {"data.csv": "a\n1\n"})
    folder = tmp_path / "feed" / "src" / "current"
    pd.DataFrame({"src_sector": ["a"], "root_sector": ["A"]}).to_excel(
        folder / "conc.xlsx", index=False)
    pd.DataFrame({"Grouping": "Unc", "Meta_name": ["Reliability", "Completeness", "Temporal_correlation",
                                "Geographical_correlation", "Other_correlation", "Feed_name"],
                  "Value": [1, 1, 1, 1, 1, "Named"]}).to_excel(folder / "meta.xlsx", index=False)
    with caplog.at_level(logging.WARNING, logger="pysuto.input_registry"):
        reg = InputRegistry("feed", root=tmp_path,
                            feed_load_bearing={"src": ["data.csv"]}).initialize()
    assert reg.entry("src")["label"] == "Named"
    assert "no label from" not in caplog.text
