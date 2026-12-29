"""Camera IDs (CAM1 -> serial): saved per PC, case-insensitive, one ID per camera."""

from __future__ import annotations

import json

import pytest

from icamera.camera_ids import CameraIdError, CameraIds


def test_set_resolve_save(tmp_path):
    path = tmp_path / "sub" / "camera_ids.json"
    ids = CameraIds(path)
    assert ids.all() == {} and ids.resolve("SN1") == ("SN1", "")
    ids.set("SN1", "CAM1")
    ids.set("SN2", "Line-2_top")
    assert ids.resolve("cam1") == ("SN1", "CAM1")                 # any case
    assert ids.resolve("SN2") == ("SN2", "Line-2_top")            # a serial resolves to itself, with its ID
    assert json.loads(path.read_text("utf-8")) == {"version": 1, "ids": {"CAM1": "SN1", "Line-2_top": "SN2"}}
    ids.set("SN1", "CAM9")                                        # one ID per camera: renamed
    assert ids.all() == {"CAM9": "SN1", "Line-2_top": "SN2"}
    ids.set("SN3", "cam9")                                        # replaced camera takes the ID over
    assert ids.serial_of("CAM9") == "SN3" and ids.id_of("SN1") == ""
    ids.set("SN3", "")                                            # remove
    assert ids.serial_of("cam9") == ""
    assert CameraIds(path).all() == {"Line-2_top": "SN2"}         # read back by a new process


@pytest.mark.parametrize("bad", ["CAM 1", "a/b", "x" * 33, "ไทย"])
def test_invalid_ids(tmp_path, bad):
    ids = CameraIds(tmp_path / "ids.json")
    with pytest.raises(CameraIdError, match="1-32 characters"):
        ids.set("SN1", bad)
    assert ids.all() == {}


def test_broken_file(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text("{not json", encoding="utf-8")
    ids = CameraIds(path)
    assert ids.all() == {} and "could not read" in ids.load_error
    path.write_text(json.dumps({"ids": {"OK1": "SN1", "bad id": "SN2", "EMPTY": ""}}), encoding="utf-8")
    assert CameraIds(path).all() == {"OK1": "SN1"}                # invalid entries ignored
