"""iCamera window smoke test (offscreen Qt, fake camera). Message boxes are replaced so nothing blocks."""

from __future__ import annotations

import os
import time

import pytest
from conftest import mono_frame

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("cv2")


def test_window_open_settings_live_view(fake_sdk, monkeypatch, tmp_path):
    from icamera import gui
    from icamera.camera_ids import CameraIds
    from icamera.manager import CameraManager

    hik, sdk = fake_sdk
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    shown = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *a: shown.append(("warning", a[2])))
    monkeypatch.setattr(gui.QMessageBox, "information", lambda *a: shown.append(("info", a[2])))
    sdk.MvCamera.devices = [(1, "SN1", "MV-CA013"), (4, "SN2", "MV-CS050")]
    manager = CameraManager()
    ids = CameraIds(tmp_path / "ids.json")
    win = gui.ICameraWindow(manager, "Listening on 127.0.0.1:5590", ids)
    try:
        win.enum_devices()
        assert win.cb_devices.count() == 2 and not win.tab_basic.isEnabled()
        win.cb_devices.setCurrentIndex(1)
        win.edit_id.setText("bad id!")
        win.set_camera_id()
        assert shown[-1][0] == "warning" and ids.all() == {}
        win.edit_id.setText("CAM1")
        win.set_camera_id()
        assert ids.all() == {"CAM1": "SN2"} and win.cb_devices.currentText().startswith("[CAM1] ")
        win.open_device()
        session = manager.get("SN2")
        assert session is not None and session.grabbing and win.cb_devices.currentText().startswith(gui.OPEN_MARK)
        assert win.tab_basic.isEnabled() and win.cb_pixel.count() == 3 and win.spin_w.value() == 640

        win.rad_on.setChecked(True)                       # trigger on, Software
        assert session.trigger == "Software" and win.btn_trig.isEnabled()
        win.spin_exp.setValue(2.5)
        win.apply_exposure()
        assert sdk.MvCamera.state["ExposureTime"] == pytest.approx(2500.0)
        win.spin_x.setValue(13)
        win.spin_w.setValue(1001)
        win.apply_roi()
        assert sdk.MvCamera.state["Width"] == 1000 and win.spin_x.value() == 8
        win.cb_pixel.setCurrentText("BayerRG8")
        win.apply_pixel_format()
        assert sdk.MvCamera.state["PixelFormat"] == "BayerRG8" and session.grabbing
        win.chk_flip_v.setChecked(True)
        assert session.transform.flip_v

        sdk.MvCamera.trigger_frame = mono_frame(sdk, 8, 6, 50)
        win.execute_trigger()
        end = time.monotonic() + 2
        while win.image.pixmap() is None or win.image.pixmap().isNull():
            app.processEvents()
            win._tick()
            assert time.monotonic() < end, "no live image"
            time.sleep(0.01)

        win.save_to_camera()
        assert shown[-1][0] == "info" and sdk.MvCamera.state["UserSetDefault"] == "UserSet1"
        def refuse(*_a):
            raise hik.CameraError("set ExposureTime failed (0x80000004)")
        monkeypatch.setattr(session.camera, "set_float", refuse)   # a refused value: message, no crash
        win.apply_exposure()
        assert shown[-1][0] == "warning"

        win.stop_grabbing()
        assert not session.grabbing and win.btn_start.isEnabled()
        win.close_device()
        assert manager.get("SN2") is None and not win.tab_basic.isEnabled()
    finally:
        win.close()
        manager.close_all()
