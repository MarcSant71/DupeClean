"""
First start of the lite package: ask once, then download and install the AI components (see core.components)
while the splash screen shows the progress. Also offers the GPU components when the CPU pack is installed and
a supported NVIDIA GPU shows up later (upgrade mode: declining or failing keeps the CPU pack and continues).
"""

import html
from typing import Callable, Optional

from PySide6.QtCore import QThread, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox

from dupeclean.core import components
from dupeclean.core.models import format_size

_TITLE = "AI Components - DupeClean"


class ComponentsInstallWorker(QThread):
    progress = Signal(str, "qint64", "qint64")  # (phase: download | install, done, total)
    finished_install = Signal(str, bool)  # (error message, empty on success; True when retrying can help)

    def __init__(self, flavor: str, parent=None):
        super().__init__(parent)
        self.flavor = flavor

    def run(self):
        try:
            components.install_from_catalog(
                self.flavor,
                progress=lambda phase, d, t: self.progress.emit(phase, d, t),
                stop=self.isInterruptionRequested,
            )
            self.finished_install.emit("", False)
        except components.DownloadUnavailable as e:
            self.finished_install.emit(str(e), False)
        except Exception as e:
            self.finished_install.emit(str(e) or type(e).__name__, True)


# One bar for the whole first start: download 0-60%, unpacking 60-90% (about equal times on a fast
# connection; download takes longer on slower ones), then "Warming up..." 90-100%.
DOWNLOAD_END = 60
WARMUP_START = 90


def install_progress(flavor: str, phase: str, done: int, total: int) -> tuple:
    """(bar value, status text) for a download/install progress report. The number in the text is the
    bar's own value, so they always agree. Short, fixed-shape text: the splash status is one centered
    line in a narrow window ("MB / GB" figures clipped and shifted)."""
    frac = min(1.0, max(0.0, done / total)) if total > 0 else 0.0
    if phase == "download":
        pct = int(frac * DOWNLOAD_END)
    else:
        pct = DOWNLOAD_END + int(frac * (WARMUP_START - DOWNLOAD_END))
    kind = "GPU" if flavor == "cuda" else "CPU"
    return pct, f"Installing {kind} components... {pct}%"


class ComponentsSetup:
    """Drives the first-run flow; calls on_ready() when lib/torch is in place, on_abort() otherwise.
    With gpu_upgrade=<GPU name>, offers replacing the CPU pack; every outcome ends in on_ready()."""

    def __init__(self, splash, on_ready: Callable[[], None], on_abort: Callable[[], None],
                 gpu_upgrade: Optional[str] = None):
        self.splash = splash
        self._on_ready = on_ready
        self.upgrade = gpu_upgrade is not None
        self.on_abort = self.on_ready if self.upgrade else on_abort  # the CPU pack still works
        self.worker: Optional[ComponentsInstallWorker] = None
        if self.upgrade:
            self.flavor, self.description = "cuda", gpu_upgrade
        else:
            self.flavor, self.description = components.detect_flavor()
        catalog = components.load_catalog() or {}
        self.entry = catalog.get("packs", {}).get(self.flavor)

    def on_ready(self) -> None:
        """Components in place: hand the splash back to the regular loading animation. After an install
        the bar is at 90% and keeps going from there (one bar, never restarting); otherwise it starts at 5%."""
        start = WARMUP_START if getattr(self, "_installed", False) else 5
        self.splash.resume_animation(start, "Warming up...")
        self._on_ready()

    def _message(self, icon, text: str, buttons) -> QMessageBox:
        box = QMessageBox(icon, _TITLE, "", parent=None)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(text)
        box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        for label, role in buttons:
            box.addButton(label, role)
        return box

    def _fail(self, text: str) -> None:
        self.splash.hide()
        box = self._message(
            QMessageBox.Icon.Warning,
            f"{text}<p>DupeClean will keep using the processor for now.</p>" if self.upgrade else
            f"{text}<p>You can also download the complete package, which includes everything.</p>",
            [("Open download page", QMessageBox.ButtonRole.AcceptRole), ("Close", QMessageBox.ButtonRole.RejectRole)],
        )
        box.exec()
        if box.buttonRole(box.clickedButton()) == QMessageBox.ButtonRole.AcceptRole:
            QDesktopServices.openUrl(QUrl(components.STANDALONE_URL))
        self.on_abort()

    def start(self) -> None:
        if self.upgrade:
            self._offer_gpu()
            return
        if not self.entry:
            self._fail("<b>This copy of DupeClean is missing its AI components.</b>")
            return
        if not components.folder_writable():
            self._fail(
                "<b>DupeClean can't save its AI components in this folder.</b>"
                "<p>Move the DupeClean folder somewhere you can write to (for example Documents or "
                "another drive) and open it again.</p>"
            )
            return
        size = format_size(int(self.entry.get("size", 0)))
        if self.flavor == "cuda":
            what = f"GPU found: <b>{self.description}</b>.<br>DupeClean will download its GPU components (<b>{size}</b>)."
        else:
            what = (f"{self.description}.<br>DupeClean will download its CPU components (<b>{size}</b>); "
                    "scans run on the processor.")
        self.splash.hide()
        box = self._message(
            QMessageBox.Icon.Information,
            f"<b>One more step: AI components</b><p>{what}</p>"
            "<p>This happens only once. The files are saved inside the DupeClean folder; "
            "nothing is installed in Windows.</p>",
            [("Download", QMessageBox.ButtonRole.AcceptRole), ("Cancel", QMessageBox.ButtonRole.RejectRole)],
        )
        box.exec()
        if box.buttonRole(box.clickedButton()) != QMessageBox.ButtonRole.AcceptRole:
            self.on_abort()
            return
        self.splash.show()
        self._run()

    def _offer_gpu(self) -> None:
        if not self.entry or not components.folder_writable():
            self.on_ready()
            return
        size = format_size(int(self.entry.get("size", 0)))
        self.splash.hide()
        box = self._message(
            QMessageBox.Icon.Information,
            f"<b>Your GPU can make scans much faster</b><p>GPU found: <b>{html.escape(self.description)}</b>.<br>"
            f"DupeClean is using its CPU components. Download the GPU components (<b>{size}</b>) to use it?</p>"
            "<p>This happens only once. Your folders and cache are kept.</p>",
            [("Download", QMessageBox.ButtonRole.AcceptRole), ("Not now", QMessageBox.ButtonRole.RejectRole),
             ("Don't ask again", QMessageBox.ButtonRole.DestructiveRole)],
        )
        box.exec()
        role = box.buttonRole(box.clickedButton())
        if role == QMessageBox.ButtonRole.AcceptRole:
            self.splash.show()
            self._run()
            return
        if role == QMessageBox.ButtonRole.DestructiveRole:
            components.decline_gpu_offer(self.description)
        self.splash.show()
        self.on_ready()

    def _run(self) -> None:
        kind = "GPU" if self.flavor == "cuda" else "CPU"
        self.splash.set_exact_progress(0, f"Installing {kind} components... 0%")
        self.worker = ComponentsInstallWorker(self.flavor)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_install.connect(self._on_finished)
        self.worker.start()

    def _on_progress(self, phase: str, done: int, total: int) -> None:
        if total <= 0:
            return
        self.splash.set_exact_progress(*install_progress(self.flavor, phase, done, total))

    def _on_finished(self, error: str, retryable: bool) -> None:
        if not error:
            self._installed = True
            self.on_ready()
            return
        self.splash.hide()
        if not retryable:
            self._fail(f"<b>The AI components couldn't be downloaded.</b><p>{html.escape(error)}</p>")
            return
        box = self._message(
            QMessageBox.Icon.Warning,
            f"<b>The AI components couldn't be downloaded.</b><p>{html.escape(error)}</p>"
            "<p>Check your internet connection. Try again continues where the download stopped.</p>",
            [("Try again", QMessageBox.ButtonRole.AcceptRole)]
            + ([("Continue with the processor", QMessageBox.ButtonRole.RejectRole)] if self.upgrade else
               [("Open download page", QMessageBox.ButtonRole.ActionRole), ("Close", QMessageBox.ButtonRole.RejectRole)]),
        )
        box.exec()
        role = box.buttonRole(box.clickedButton())
        if role == QMessageBox.ButtonRole.AcceptRole:
            self.splash.show()
            self._run()
            return
        if role == QMessageBox.ButtonRole.ActionRole:
            QDesktopServices.openUrl(QUrl(components.STANDALONE_URL))
        if self.upgrade:
            self.splash.show()
        self.on_abort()
