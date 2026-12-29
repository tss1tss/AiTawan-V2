"""iCamera window: open cameras, change their settings, live view. The platform link runs beside it.

Same layout as the original iCamera window (Enum / Open / Close, Basic settings tab, Start / Stop / Execute
Trigger, live view). Differences:
- several cameras can be open at once; the combo box chooses the camera the window shows and edits
  (open cameras are marked with a dot) - every open camera keeps acquiring and serves the platform
- Open starts the acquisition at once (the platform can only get frames from an acquiring camera)
- every setting is checked: a refused value shows a message and the controls are read back from the camera
- "Save to camera" stores the settings inside the camera (UserSet1, loaded at power-up)
- "Camera ID" gives a camera our own name (e.g. CAM1) that the iCamera box can use instead of the serial
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMessageBox, QPushButton, QRadioButton, QSizePolicy, QSpinBox, QTabWidget,
                               QVBoxLayout, QWidget)

from . import __version__
from .camera_ids import CameraIdError, CameraIds
from .hik import TRIGGER_SOURCES, CameraError
from .manager import CameraManager
from .session import CameraSession

OPEN_MARK = "● "
PRESETS = [("Max Resolution", None), ("1920 x 1080 (1080p)", (1920, 1080)), ("1280 x 720 (720p)", (1280, 720)),
           ("640 x 480 (VGA)", (640, 480)), ("Custom", None)]


class ICameraWindow(QMainWindow):
    def __init__(self, manager: CameraManager, link_text: str, ids: Optional[CameraIds] = None):
        super().__init__()
        self.manager = manager
        self.ids = ids if ids is not None else CameraIds()
        self.setWindowTitle(f"iCamera {__version__}")
        self.resize(1200, 800)
        self._shown_seq = -1
        self._loading = False                     # True while the controls are filled from the camera
        self._build(link_text)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self._select_changed()

    # ------------------------------------------------------------------------------------------------------
    # layout
    # ------------------------------------------------------------------------------------------------------
    def _build(self, link_text: str) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)

        left = QWidget()
        left.setMaximumWidth(460)
        lv = QVBoxLayout(left)
        lv.setAlignment(Qt.AlignTop)
        head = QHBoxLayout()
        self.lbl_vendor = QLabel("<b>-</b>")
        self.lbl_vendor.setStyleSheet("font-size: 16px;")
        self.lbl_model = QLabel("Model: <b>-</b>")
        self.lbl_serial = QLabel("Serial: <b>-</b>")
        for w in (self.lbl_vendor, self.lbl_model, self.lbl_serial):
            head.addWidget(w)
        head.addStretch()
        lv.addLayout(head)

        conn = QHBoxLayout()
        self.btn_enum = QPushButton("Enum")
        self.cb_devices = QComboBox()
        self.cb_devices.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_open = QPushButton("Open")
        self.btn_close = QPushButton("Close")
        self.btn_enum.clicked.connect(self.enum_devices)
        self.cb_devices.currentIndexChanged.connect(self._select_changed)
        self.btn_open.clicked.connect(self.open_device)
        self.btn_close.clicked.connect(self.close_device)
        for w in (self.btn_enum, self.cb_devices, self.btn_open, self.btn_close):
            conn.addWidget(w)
        lv.addLayout(conn)

        id_row = QHBoxLayout()
        self.edit_id = QLineEdit()
        self.edit_id.setPlaceholderText("e.g. CAM1")
        self.edit_id.setMaxLength(32)
        self.edit_id.setToolTip("Our own name for this camera. The iCamera box in the platform can use it instead "
                                "of the serial: a replaced camera only needs the same ID here, flows stay unchanged.")
        self.btn_set_id = QPushButton("Set ID")
        self.btn_set_id.clicked.connect(self.set_camera_id)
        self.edit_id.returnPressed.connect(self.set_camera_id)
        id_row.addWidget(QLabel("Camera ID:"))
        id_row.addWidget(self.edit_id, stretch=1)
        id_row.addWidget(self.btn_set_id)
        lv.addLayout(id_row)

        self.tabs = QTabWidget()
        self.tab_basic = QWidget()
        self._build_basic(self.tab_basic)
        self.tabs.addTab(self.tab_basic, "Basic settings")
        lv.addWidget(self.tabs)

        link = QGroupBox("Platform link")
        ll = QVBoxLayout(link)
        self.lbl_link = QLabel(link_text)
        self.lbl_link.setWordWrap(True)
        self.lbl_requests = QLabel("Requests: 0")
        ll.addWidget(self.lbl_link)
        ll.addWidget(self.lbl_requests)
        lv.addWidget(link)

        right = QWidget()
        rv = QVBoxLayout(right)
        acq = QHBoxLayout()
        self.btn_start = QPushButton("Start Acquisition")
        self.btn_stop = QPushButton("Stop")
        self.btn_trig = QPushButton("Execute Trigger")
        self.lbl_fps = QLabel("FPS: 0.0")
        self.lbl_fps.setStyleSheet("font-weight: bold; color: #2a6fdb; font-size: 14px;")
        self.btn_start.clicked.connect(self.start_grabbing)
        self.btn_stop.clicked.connect(self.stop_grabbing)
        self.btn_trig.clicked.connect(self.execute_trigger)
        acq.addWidget(self.btn_start)
        acq.addWidget(self.btn_stop)
        acq.addSpacing(20)
        acq.addWidget(self.lbl_fps)
        acq.addStretch()
        acq.addWidget(self.btn_trig)
        self.image = QLabel("No Camera Connected")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setStyleSheet("background-color: #222; color: #fff; border: 1px solid #777;")
        self.image.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image.setMinimumSize(400, 300)
        self.lbl_error = QLabel("")
        self.lbl_error.setStyleSheet("color: #d33;")
        self.lbl_error.setWordWrap(True)
        rv.addLayout(acq)
        rv.addWidget(self.image, stretch=1)
        rv.addWidget(self.lbl_error)

        main.addWidget(left)
        main.addWidget(right, stretch=1)

    def _build_basic(self, tab: QWidget) -> None:
        layout = QVBoxLayout(tab)

        g_cam = QGroupBox("Camera")
        f = QFormLayout(g_cam)
        self.cb_pixel = QComboBox()
        self.cb_pixel.activated.connect(self.apply_pixel_format)
        f.addRow("Pixel format:", self.cb_pixel)

        g_trig = QGroupBox("Trigger")
        f = QFormLayout(g_trig)
        radios = QHBoxLayout()
        self.rad_on = QRadioButton("on")
        self.rad_off = QRadioButton("off")
        self.rad_off.setChecked(True)
        self.rad_on.toggled.connect(self.apply_trigger)
        radios.addWidget(self.rad_on)
        radios.addWidget(self.rad_off)
        self.cb_source = QComboBox()
        self.cb_source.addItems(list(TRIGGER_SOURCES))
        self.cb_source.setCurrentText("Software")
        self.cb_source.activated.connect(self.apply_trigger)
        f.addRow("Mode:", radios)
        f.addRow("Source:", self.cb_source)
        hint = QLabel("Platform: off = newest frame · Software = 1 trigger per message · Line = waits for a pulse")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #777;")
        f.addRow(hint)

        g_exp = QGroupBox("Exposure & Gain")
        f = QFormLayout(g_exp)
        row = QHBoxLayout()
        self.spin_exp = QDoubleSpinBox()
        self.spin_exp.setDecimals(3)
        self.spin_exp.setRange(0.001, 1_000_000.0)
        self.spin_exp.setSuffix(" ms")
        self.spin_exp.editingFinished.connect(self.apply_exposure)
        self.chk_exp_auto = QCheckBox("Auto")
        self.chk_exp_auto.toggled.connect(self.apply_exposure_auto)
        row.addWidget(self.spin_exp)
        row.addWidget(self.chk_exp_auto)
        f.addRow("Exposure:", row)
        row = QHBoxLayout()
        self.spin_gain = QDoubleSpinBox()
        self.spin_gain.setRange(0.0, 50.0)
        self.spin_gain.setSuffix(" dB")
        self.spin_gain.editingFinished.connect(self.apply_gain)
        self.chk_gain_auto = QCheckBox("Auto")
        self.chk_gain_auto.toggled.connect(self.apply_gain_auto)
        row.addWidget(self.spin_gain)
        row.addWidget(self.chk_gain_auto)
        f.addRow("Gain:", row)

        g_roi = QGroupBox("Region of interest")
        f = QFormLayout(g_roi)
        self.cb_preset = QComboBox()
        self.cb_preset.addItems([p[0] for p in PRESETS])
        self.cb_preset.activated.connect(self.apply_preset)
        self.spin_x, self.spin_y, self.spin_w, self.spin_h = (QSpinBox() for _ in range(4))
        for s in (self.spin_x, self.spin_y, self.spin_w, self.spin_h):
            s.setRange(0, 100_000)
        btn_roi = QPushButton("Apply ROI")
        btn_roi.clicked.connect(self.apply_roi)
        f.addRow("Preset:", self.cb_preset)
        f.addRow("X of origin:", self.spin_x)
        f.addRow("Y of origin:", self.spin_y)
        f.addRow("Width:", self.spin_w)
        f.addRow("Height:", self.spin_h)
        f.addRow("", btn_roi)

        g_tr = QGroupBox("Transform image")
        v = QVBoxLayout(g_tr)
        self.chk_invert = QCheckBox("Invert colors")
        self.chk_flip_h = QCheckBox("Flip horizontally")
        self.chk_flip_v = QCheckBox("Flip vertically")
        for c in (self.chk_invert, self.chk_flip_h, self.chk_flip_v):
            c.toggled.connect(self.apply_transform)
            v.addWidget(c)
        note = QLabel("Also applied to the frames sent to the platform.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #777;")
        v.addWidget(note)
        v.addStretch()

        self.btn_save = QPushButton("Save to camera (UserSet1)")
        self.btn_save.setToolTip("Store these settings inside the camera; it loads them at power-up.")
        self.btn_save.clicked.connect(self.save_to_camera)

        layout.addWidget(g_cam)
        layout.addWidget(g_trig)
        layout.addWidget(g_exp)
        bottom = QHBoxLayout()
        bottom.addWidget(g_roi)
        bottom.addWidget(g_tr)
        layout.addLayout(bottom)
        layout.addWidget(self.btn_save)
        layout.addStretch()

    # ------------------------------------------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------------------------------------------
    def _serial(self) -> Optional[str]:
        data = self.cb_devices.currentData()
        return str(data) if data else None

    def _session(self) -> Optional[CameraSession]:
        serial = self._serial()
        return self.manager.get(serial) if serial else None

    def _error(self, title: str, exc: Exception) -> None:
        QMessageBox.warning(self, title, str(exc))

    def _do(self, title: str, fn, *args, restart: bool = False) -> bool:
        """Run a camera call on the selected camera; on error show it and read the controls back."""
        session = self._session()
        if session is None or self._loading:
            return False
        try:
            if restart:
                session.restart_after(fn, *args)
            else:
                session.call(fn, *args)
            return True
        except CameraError as exc:
            self._error(title, exc)
            self._load_params()
            return False

    def _fill_devices(self, keep: Optional[str]) -> None:
        self.cb_devices.blockSignals(True)
        self.cb_devices.clear()
        for dev in self.manager.devices:
            mark = OPEN_MARK if self.manager.get(dev.serial) else ""
            cam_id = self.ids.id_of(dev.serial)
            self.cb_devices.addItem(mark + (f"[{cam_id}] " if cam_id else "") + dev.display_name, dev.serial)
        if keep:
            i = self.cb_devices.findData(keep)
            if i >= 0:
                self.cb_devices.setCurrentIndex(i)
        self.cb_devices.blockSignals(False)
        self._select_changed()

    # ------------------------------------------------------------------------------------------------------
    # devices
    # ------------------------------------------------------------------------------------------------------
    def enum_devices(self) -> None:
        try:
            self.manager.enumerate()
        except CameraError as exc:
            self._error("Enum", exc)
            return
        self._fill_devices(self._serial())
        if not self.manager.devices:
            QMessageBox.information(self, "Enum", "No Hikrobot camera found (check cable / power / IP settings).")

    def open_device(self) -> None:
        serial = self._serial()
        if not serial:
            return
        try:
            self.manager.open(serial)
        except CameraError as exc:
            self._error("Open", exc)
            return
        self._fill_devices(serial)

    def close_device(self) -> None:
        serial = self._serial()
        if serial:
            try:
                self.manager.close(serial)
            except CameraError as exc:
                self._error("Close", exc)
            self._fill_devices(serial)

    def set_camera_id(self) -> None:
        serial = self._serial()
        if not serial:
            return
        new_id = self.edit_id.text().strip()
        owner = self.ids.serial_of(new_id) if new_id else ""
        if owner and owner != serial:
            answer = QMessageBox.question(self, "Camera ID",
                                          f"{new_id} is used by camera {owner}.\nMove {new_id} to camera {serial}?")
            if answer != QMessageBox.Yes:
                return
        try:
            self.ids.set(serial, new_id)
        except CameraIdError as exc:
            self._error("Camera ID", exc)
            return
        self._fill_devices(serial)

    def _select_changed(self) -> None:
        session = self._session()
        dev = next((d for d in self.manager.devices if d.serial == self._serial()), None)
        is_open = session is not None
        self.btn_open.setEnabled(dev is not None and not is_open)
        self.btn_close.setEnabled(is_open)
        self.tab_basic.setEnabled(is_open)
        self.lbl_vendor.setText("<b>Hikrobot</b>" if dev else "<b>-</b>")
        self.lbl_model.setText(f"Model: <b>{dev.model if dev else '-'}</b>")
        self.lbl_serial.setText(f"Serial: <b>{dev.serial if dev else '-'}</b>")
        self.edit_id.setText(self.ids.id_of(dev.serial) if dev else "")
        self.edit_id.setEnabled(dev is not None)
        self.btn_set_id.setEnabled(dev is not None)
        self._shown_seq = -1
        self.image.clear()
        self.image.setText("No Camera Connected" if not is_open else "Waiting for frames...")
        if is_open:
            self._load_params()
        self._update_buttons()

    def _update_buttons(self) -> None:
        session = self._session()
        grabbing = session is not None and session.grabbing
        self.btn_start.setEnabled(session is not None and not grabbing)
        self.btn_stop.setEnabled(grabbing)
        self.btn_trig.setEnabled(grabbing and session.trigger == "Software")

    # ------------------------------------------------------------------------------------------------------
    # parameters
    # ------------------------------------------------------------------------------------------------------
    def _load_params(self) -> None:
        session = self._session()
        if session is None:
            return
        try:
            p = session.call(session.camera.read_params)
            session.refresh_trigger()
        except CameraError as exc:
            self.lbl_error.setText(str(exc))
            return
        self._loading = True
        try:
            self.cb_pixel.clear()
            self.cb_pixel.addItems(p["pixel_formats"])
            if p["pixel_format"]:
                self.cb_pixel.setCurrentText(p["pixel_format"])
            for spin, key in ((self.spin_x, "OffsetX"), (self.spin_y, "OffsetY"), (self.spin_w, "Width"),
                              (self.spin_h, "Height")):
                if p.get(key):
                    cur, lo, hi, inc = p[key]
                    spin.setRange(lo, hi)
                    spin.setSingleStep(inc)
                    spin.setValue(cur)
            if p.get("ExposureTime"):
                cur, lo, hi = p["ExposureTime"]
                self.spin_exp.setRange(lo / 1000.0, hi / 1000.0)
                self.spin_exp.setValue(cur / 1000.0)
            exp_auto = p.get("ExposureAuto") not in (None, "Off")
            self.chk_exp_auto.setChecked(exp_auto)
            self.spin_exp.setEnabled(not exp_auto)
            if p.get("Gain"):
                cur, lo, hi = p["Gain"]
                self.spin_gain.setRange(lo, hi)
                self.spin_gain.setValue(cur)
            gain_auto = p.get("GainAuto") not in (None, "Off")
            self.chk_gain_auto.setChecked(gain_auto)
            self.spin_gain.setEnabled(not gain_auto)
            on = session.trigger != "Off"
            self.rad_on.setChecked(on)
            self.rad_off.setChecked(not on)
            if session.trigger in TRIGGER_SOURCES:
                self.cb_source.setCurrentText(session.trigger)
            t = session.transform
            self.chk_flip_h.setChecked(t.flip_h)
            self.chk_flip_v.setChecked(t.flip_v)
            self.chk_invert.setChecked(t.invert)
        finally:
            self._loading = False
        self._update_buttons()

    def apply_pixel_format(self) -> None:
        session = self._session()
        if session is not None:
            self._do("Pixel format", session.camera.set_enum, "PixelFormat", self.cb_pixel.currentText(),
                     restart=True)

    def apply_trigger(self) -> None:
        session = self._session()
        if session is None or self._loading:
            return
        source = self.cb_source.currentText() if self.rad_on.isChecked() else "Off"
        try:
            session.set_trigger(source)
        except CameraError as exc:
            self._error("Trigger", exc)
            self._load_params()
        self._update_buttons()

    def execute_trigger(self) -> None:
        session = self._session()
        if session is not None:
            try:
                session.software_trigger()
            except CameraError as exc:
                self._error("Trigger", exc)

    def apply_exposure_auto(self, on: bool) -> None:
        session = self._session()
        if session is not None and self._do("Exposure", session.camera.set_enum, "ExposureAuto",
                                            "Continuous" if on else "Off"):
            self._load_params()

    def apply_exposure(self) -> None:
        session = self._session()
        if session is not None and not self.chk_exp_auto.isChecked():
            self._do("Exposure", session.camera.set_float, "ExposureTime", self.spin_exp.value() * 1000.0)

    def apply_gain_auto(self, on: bool) -> None:
        session = self._session()
        if session is not None and self._do("Gain", session.camera.set_enum, "GainAuto",
                                            "Continuous" if on else "Off"):
            self._load_params()

    def apply_gain(self) -> None:
        session = self._session()
        if session is not None and not self.chk_gain_auto.isChecked():
            self._do("Gain", session.camera.set_float, "Gain", self.spin_gain.value())

    def apply_preset(self) -> None:
        name = self.cb_preset.currentText()
        size = dict(PRESETS).get(name)
        if name == "Custom":
            return
        if size is None:                                       # max resolution
            size = (self.spin_w.maximum(), self.spin_h.maximum())
        session = self._session()
        if session is None:
            return
        try:
            wmax = session.call(session.camera.get_int, "WidthMax")
            hmax = session.call(session.camera.get_int, "HeightMax")
        except CameraError as exc:
            self._error("ROI", exc)
            return
        w = min(size[0], wmax[0]) if wmax else size[0]
        h = min(size[1], hmax[0]) if hmax else size[1]
        self.spin_x.setValue(0)
        self.spin_y.setValue(0)
        self._set_roi(0, 0, w, h)

    def apply_roi(self) -> None:
        self._set_roi(self.spin_x.value(), self.spin_y.value(), self.spin_w.value(), self.spin_h.value())
        self.cb_preset.setCurrentText("Custom")

    def _set_roi(self, x: int, y: int, w: int, h: int) -> None:
        session = self._session()
        if session is not None and self._do("ROI", session.camera.set_roi, x, y, w, h, restart=True):
            self._load_params()

    def apply_transform(self) -> None:
        session = self._session()
        if session is not None and not self._loading:
            t = session.transform
            t.flip_h, t.flip_v, t.invert = (self.chk_flip_h.isChecked(), self.chk_flip_v.isChecked(),
                                            self.chk_invert.isChecked())

    def save_to_camera(self) -> None:
        session = self._session()
        if session is not None and self._do("Save to camera", session.camera.save_user_set):
            QMessageBox.information(self, "Save to camera", "Settings stored in the camera (UserSet1).\n"
                                    "Image transform (flip / invert) is an iCamera setting and is not stored.")

    # ------------------------------------------------------------------------------------------------------
    # acquisition / live view
    # ------------------------------------------------------------------------------------------------------
    def start_grabbing(self) -> None:
        session = self._session()
        if session is not None:
            try:
                session.start()
            except CameraError as exc:
                self._error("Start", exc)
        self._update_buttons()

    def stop_grabbing(self) -> None:
        session = self._session()
        if session is not None:
            session.stop()
        self.lbl_fps.setText("FPS: 0.0")
        self._update_buttons()

    def _tick(self) -> None:
        service_requests = getattr(self, "requests_source", None)
        if service_requests is not None:
            self.lbl_requests.setText(f"Requests: {service_requests()}")
        session = self._session()
        if session is None:
            self.lbl_error.setText("")
            return
        self.lbl_fps.setText(f"FPS: {session.fps:.1f}" if session.grabbing else "FPS: 0.0")
        self.lbl_error.setText(session.error)
        if self.btn_stop.isEnabled() != session.grabbing:      # acquisition ended by itself (cable unplugged)
            self._update_buttons()
        seq, img, _info = session.latest()
        if img is None or seq == self._shown_seq:
            return
        self._shown_seq = seq
        self._show(img)

    def _show(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        if img.ndim == 2:
            q = QImage(img.data, w, h, img.strides[0], QImage.Format_Grayscale8)
        else:
            q = QImage(img.data, w, h, img.strides[0], QImage.Format_BGR888)
        pix = QPixmap.fromImage(q)                              # copies the pixels
        self.image.setPixmap(pix.scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt name
        self.timer.stop()
        self.manager.close_all()
        event.accept()
