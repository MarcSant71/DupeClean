"""
Update notice for the main window: background check on startup, the "Update to X" button in the
action bar, the confirmation prompt and the small exe-only self-update (see core.updater).
"""

import html
from typing import Callable, Optional

from PySide6.QtCore import QObject, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QLabel, QMessageBox, QPushButton, QWidget

from dupeclean import __version__
from dupeclean.core import updater
from dupeclean.core.cache import CacheManager
from dupeclean.core.models import format_size

SETTING_CHECK_ON_STARTUP = "check_updates_on_startup"
_STARTUP_DELAY_MS = 3000

UPDATE_BUTTON_STYLE = (
    "QPushButton { color: #38bdf8; background: transparent; border: 1.5px solid #38bdf8;"
    " border-radius: 12px; padding: 2px 10px; font-weight: bold; }"
    "QPushButton:hover { background-color: rgba(56, 189, 248, 0.15); }"
    "QPushButton:disabled { color: #52525b; border-color: #3f3f46; }"
)


class UpdateCheckWorker(QThread):
    finished_check = Signal(object, str)  # (UpdateInfo or None, error message)

    def run(self):
        try:
            self.finished_check.emit(updater.fetch_latest(__version__), "")
        except Exception as e:
            self.finished_check.emit(None, str(e) or type(e).__name__)


class UpdateDownloadWorker(QThread):
    progress = Signal("qint64", "qint64")
    finished_download = Signal(str, str)  # (new exe path, error message)

    def __init__(self, info: updater.UpdateInfo, parent=None):
        super().__init__(parent)
        self.info = info

    def run(self):
        try:
            exe = updater.download_update(
                self.info,
                progress_callback=lambda done, total: self.progress.emit(done, total),
                stop_check=self.isInterruptionRequested,
            )
            self.finished_download.emit(str(exe), "")
        except Exception as e:
            self.finished_download.emit("", str(e) or type(e).__name__)


class UpdateController(QObject):
    """Owns the update button state and workers; the window supplies status/progress/busy hooks."""

    def __init__(
        self,
        window: QWidget,
        button: QPushButton,
        set_status: Callable[[str], None],
        set_progress: Callable[[str, int, int], None],
        set_busy: Callable[[bool], None],
    ):
        super().__init__(window)
        self._window = window
        self._button = button
        self._set_status = set_status
        self._set_progress = set_progress
        self._set_busy = set_busy
        self._info: Optional[updater.UpdateInfo] = None
        self._check_worker: Optional[UpdateCheckWorker] = None
        self._download_worker: Optional[UpdateDownloadWorker] = None
        self._manual = False
        self._cancelled = False
        button.setVisible(False)
        button.setStyleSheet(UPDATE_BUTTON_STYLE)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(self.prompt_update)
        if updater.is_frozen():
            updater.cleanup_after_update()

    # ---- settings -------------------------------------------------------------------------
    @staticmethod
    def check_on_startup_enabled() -> bool:
        try:
            return bool(CacheManager().get_setting(SETTING_CHECK_ON_STARTUP, True))
        except Exception:
            return True

    @staticmethod
    def set_check_on_startup(enabled: bool) -> None:
        try:
            CacheManager().save_setting(SETTING_CHECK_ON_STARTUP, bool(enabled))
        except Exception:
            pass

    # ---- checking -------------------------------------------------------------------------
    def schedule_startup_check(self) -> None:
        # Only the packaged app checks by itself; from source, use ⋯ → Check for Updates
        if updater.is_frozen() and self.check_on_startup_enabled():
            QTimer.singleShot(_STARTUP_DELAY_MS, lambda: self.check(manual=False))

    def check(self, manual: bool = True) -> None:
        if self._check_worker and self._check_worker.isRunning():
            return
        self._manual = manual
        if manual:
            self._set_status("Checking for updates...")
        self._check_worker = UpdateCheckWorker(self)
        self._check_worker.finished_check.connect(self._on_checked)
        self._check_worker.start()

    def _on_checked(self, info, error: str) -> None:
        if info is not None:
            self._info = info
            self._button.setText(f"⬆ Update to {info.version}")
            self._button.setToolTip(f"DupeClean {info.version} is available (you have {__version__}).")
            self._button.setVisible(True)
            if self._manual:
                self._set_status(f"DupeClean {info.version} is available.")
                self.prompt_update()
        elif self._manual:
            if error:
                self._set_status("Couldn't check for updates. Check your internet connection and try again.")
            else:
                self._set_status(f"DupeClean is up to date (v{__version__}).")

    # ---- prompting ------------------------------------------------------------------------
    def prompt_update(self) -> None:
        info = self._info
        if info is None:
            return
        small = updater.can_self_update(info)
        link = f'<p><a href="{html.escape(info.html_url)}" style="color:#38bdf8;">See what\'s new</a></p>'
        head = (
            f"<b>Update DupeClean?</b><p>Version <b>{html.escape(info.version)}</b> is available "
            f"(you have {__version__}).</p>"
        )
        box = QMessageBox(self._window)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Update Available")
        box.setTextFormat(Qt.TextFormat.RichText)
        if small:
            total = updater.update_size(info)
            size = f"{format_size(total)}" if total else "a few MB"
            box.setText(
                f"{head}<p>Download: {size}. DupeClean restarts by itself. "
                f"Your folders and cache are kept.</p>{link}"
            )
            btn_go = box.addButton("Update and Restart", QMessageBox.ButtonRole.AcceptRole)
        else:
            if not updater.is_frozen():
                reason = "You're running DupeClean from source: update it with git pull."
            else:
                if info.lite_size:
                    pkg = f" (lite ~{format_size(info.lite_size)}, or full ~{format_size(info.full_size)})" if info.full_size else f" (about {format_size(info.lite_size)})"
                elif info.full_size:
                    pkg = f" (about {format_size(info.full_size)})"
                else:
                    pkg = ""
                reason = (
                    f"Download the new version from the release page{pkg}. "
                    "Extract it into a new folder and copy your <b>data</b> folder into it to keep your cache and saved folders."
                )
            box.setText(f"{head}<p>{reason}</p>{link}")
            btn_go = box.addButton("Open download page", QMessageBox.ButtonRole.AcceptRole)
        btn_later = box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_go)
        box.setEscapeButton(btn_later)
        label = box.findChild(QLabel, "qt_msgbox_label")
        if label is not None:
            label.setOpenExternalLinks(True)
        box.exec()
        if box.clickedButton() is not btn_go:
            return
        if small:
            self._start_download(info)
        else:
            QDesktopServices.openUrl(QUrl(info.html_url))

    # ---- downloading and installing -------------------------------------------------------
    def _start_download(self, info: updater.UpdateInfo) -> None:
        self._cancelled = False
        self._set_busy(True)
        self._set_status(f"Downloading DupeClean {info.version}...")
        self._download_worker = UpdateDownloadWorker(info, self)
        self._download_worker.progress.connect(self._on_download_progress)
        self._download_worker.finished_download.connect(self._on_downloaded)
        self._download_worker.start()

    def _on_download_progress(self, done: int, total: int) -> None:
        if total > 0:
            self._set_progress("Downloading update", done, total)
            self._set_status(f"Downloading update... {format_size(done)} / {format_size(total)}")

    def _on_downloaded(self, exe_path: str, error: str) -> None:
        self._set_progress("", 0, 0)
        if self._cancelled:
            self._set_busy(False)
            self._set_status("Update cancelled.")
            return
        if error or not exe_path:
            self._set_busy(False)
            self._set_status("Update failed.")
            QMessageBox.warning(self._window, "Update Failed", f"DupeClean couldn't be updated:\n\n{error}")
            return
        try:
            from pathlib import Path

            target = Path(exe_path)
            if target.is_dir():
                updater.install_runtime_update(target)
            else:
                new_exe = updater.install_update(target)
                updater.restart_into(new_exe)
        except Exception as e:
            self._set_busy(False)
            self._set_status("Update failed.")
            QMessageBox.warning(self._window, "Update Failed", f"DupeClean couldn't be updated:\n\n{e}")
            return
        self._set_status("Restarting DupeClean...")
        self._set_busy(False)
        self._window.close()

    def cancel(self) -> None:
        if self.is_busy():
            self._cancelled = True
            self._download_worker.requestInterruption()

    def is_busy(self) -> bool:
        return bool(self._download_worker and self._download_worker.isRunning())

    def shutdown(self) -> None:
        for w in (self._check_worker, self._download_worker):
            if w is not None and w.isRunning():
                w.requestInterruption()
                w.wait(3000)
