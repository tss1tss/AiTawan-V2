"""Dialog: build an encrypted .aimodel for AiTawan Platform (runs ``aitawan-train aimodel`` in a separate process,
so the GUI never imports torch)."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from aitawan_trainer.gui import logic
from aitawan_trainer.gui.widgets import last_dir, muted, primary, remember_dir, reveal_in_explorer, set_level


def safe_name(text: str) -> str:
    bad = '\\/:*?"<>|'
    out = "".join("_" if c in bad or c.isspace() else c for c in text).strip("_.")
    return out or "model"


def parse_result(output: str) -> dict:
    """Last JSON line printed by ``aitawan-train aimodel``."""
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {"ok": False, "error": output.strip()[-800:] or "ไม่มีผลลัพธ์จากโปรแกรม export"}


class AimodelDialog(QDialog):
    def __init__(self, target: str, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ส่งออก model ไป AiTawan Platform (.aimodel)")
        self.setMinimumWidth(620)
        self.target = target
        self.proc: QProcess | None = None
        self.out = b""
        self.result: dict | None = None
        root = QVBoxLayout(self)
        root.addWidget(muted(QLabel(f"model: {target}")))
        form = QFormLayout()
        self.title_edit = QLineEdit(title)
        self.title_edit.setPlaceholderText("ชื่อที่จะแสดงในกล่องของ AiTawan Platform")
        form.addRow("ชื่อ model", self.title_edit)
        frow = QHBoxLayout()
        self.cb_onnx = QCheckBox("ONNX Runtime (CPU / CUDA)")
        self.cb_onnx.setChecked(True)
        self.cb_ts = QCheckBox("PyTorch (TorchScript)")
        self.cb_ts.setChecked(True)
        frow.addWidget(self.cb_onnx)
        frow.addWidget(self.cb_ts)
        frow.addStretch(1)
        form.addRow("Backend ที่ใส่ในไฟล์", frow)
        prow = QHBoxLayout()
        self.path_edit = QLineEdit(str(Path(last_dir("aimodel")) / f"{safe_name(title)}.aimodel"))
        b = QPushButton("เลือก…")
        b.clicked.connect(self._browse)
        prow.addWidget(self.path_edit, 1)
        prow.addWidget(b)
        form.addRow("บันทึกเป็น", prow)
        root.addLayout(form)
        root.addWidget(muted(QLabel("ไฟล์ถูกเข้ารหัส เปิดได้เฉพาะใน AiTawan Platform · "
                                    "ใส่ทั้ง 2 backend ไฟล์จะใหญ่ขึ้นประมาณ 2 เท่า\n"
                                    "ก่อนบันทึก โปรแกรมเทียบผลของไฟล์ที่ export กับ model จริงเสมอ ถ้าไม่ตรงจะไม่บันทึก")))
        self.status = QLabel("")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        brow = QHBoxLayout()
        brow.addStretch(1)
        self.b_reveal = QPushButton("เปิดตำแหน่งไฟล์")
        self.b_reveal.setVisible(False)
        self.b_reveal.clicked.connect(lambda: reveal_in_explorer(self.path_edit.text()))
        self.b_start = primary(QPushButton("ส่งออก"))
        self.b_start.clicked.connect(self.start)
        self.b_close = QPushButton("ปิด")
        self.b_close.clicked.connect(self.close)
        for w in (self.b_reveal, self.b_start, self.b_close):
            brow.addWidget(w)
        root.addLayout(brow)

    def _browse(self):
        path, _ = QFileDialog.getSaveFileName(self, "บันทึก .aimodel", self.path_edit.text(), "AiTawan model (*.aimodel)")
        if path:
            self.path_edit.setText(path if path.lower().endswith(".aimodel") else path + ".aimodel")

    def formats(self) -> list[str]:
        return [f for f, cb in (("onnx", self.cb_onnx), ("torchscript", self.cb_ts)) if cb.isChecked()]

    def start(self):
        if self.proc is not None:
            return
        formats = self.formats()
        path = self.path_edit.text().strip()
        title = self.title_edit.text().strip()
        if not formats:
            set_level(self.status, "เลือก backend อย่างน้อย 1 อย่าง", "error")
            return
        if not path or not title:
            set_level(self.status, "ใส่ชื่อ model และตำแหน่งไฟล์", "error")
            return
        if not path.lower().endswith(".aimodel"):
            path += ".aimodel"
            self.path_edit.setText(path)
        remember_dir("aimodel", path)
        program, argv = logic.trainer_command("aimodel", self.target, "--out", path, "--title", title,
                                              "--formats", ",".join(formats))
        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for k, v in logic.process_environment().items():
            env.insert(k, v)
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(lambda p=proc: self._read(p))
        proc.finished.connect(lambda code, _st=None, p=proc: self._finished(p, code))
        proc.errorOccurred.connect(lambda err, p=proc: self._error(p, err))
        self.proc, self.out = proc, b""
        self.b_start.setEnabled(False)
        self.b_reveal.setVisible(False)
        set_level(self.status, "กำลังส่งออกและตรวจผล… (model ใหญ่อาจใช้เวลา 1-2 นาที)", "info")
        proc.start(program, argv)

    def _read(self, proc: QProcess):
        if proc is self.proc:
            self.out += bytes(proc.readAllStandardOutput())

    def _finished(self, proc: QProcess, code: int):
        if proc is not self.proc:
            return
        self.out += bytes(proc.readAllStandardOutput())
        self.proc = None
        proc.deleteLater()
        self.b_start.setEnabled(True)
        self.show_result(parse_result(self.out.decode("utf-8", "replace")))

    def _error(self, proc: QProcess, error):
        if proc is self.proc and error == QProcess.ProcessError.FailedToStart:
            self.proc = None
            self.b_start.setEnabled(True)
            set_level(self.status, "เริ่มโปรแกรม export ไม่ได้", "error")

    def show_result(self, result: dict):
        self.result = result
        if result.get("ok"):
            mb = result.get("size", 0) / 1e6
            checks = " · ".join(f"{k}: {v}" for k, v in (result.get("checks") or {}).items())
            set_level(self.status, f"บันทึกแล้ว {result.get('path')} ({mb:.1f} MB)\nตรวจผล: {checks}", "ok")
            self.b_reveal.setVisible(True)
        else:
            set_level(self.status, f"ส่งออกไม่สำเร็จ: {result.get('error')}", "error")

    def closeEvent(self, event):  # noqa: N802 - Qt API
        if self.proc is not None:
            self.proc.kill()
            self.proc.waitForFinished(3000)
            self.proc = None
        super().closeEvent(event)
