"""
Main entry point for DupeClean.
Initializes the Hardware Gatekeeper, validates the NVIDIA RTX GPU, and launches the UI.
"""

import sys

if __name__ == "__main__":
    # Show the splash image right away, before the ~40 MB of Qt libraries load (on a first launch
    # Windows checks each of them, which took seconds). The Qt splash replaces it seamlessly.
    from dupeclean.ui import native_splash
    _native_splash = native_splash.show()
else:
    _native_splash = None

import multiprocessing
import os
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import Qt, QThread, QTimer, Signal

from dupeclean.core.hardware import enforce_high_performance_gpu
from dupeclean.ui.theme import apply_app_theme, create_app_icon
from dupeclean.core.instance_lock import app_base_dir
from dupeclean.ui.splash import SplashScreen
from dupeclean.ui.splash_phrases import pick_phrase


class HardwareInitWorker(QThread):
    """Validate hardware, initialize PyTorch, and adapt the database schema without freezing the Splash Screen animation."""
    progress_update = Signal(int, str)
    # Real progress of a cache database upgrade, 0..100; -1 once it is over
    upgrade_progress = Signal(int)
    finished_init = Signal(bool, str, dict, object)

    def run(self):
        try:
            self.progress_update.emit(25, "")
            from dupeclean.core.hardware import check_gpu_compatibility
            is_compatible, error_msg, gpu_info = check_gpu_compatibility()

            self.progress_update.emit(55, "")
            if gpu_info.get("has_cuda", False):
                import torch
                if torch.cuda.is_available():
                    torch.cuda.init()

            if not is_compatible:
                self.finished_init.emit(False, error_msg, gpu_info, ("skipped", None))
                return

            self.progress_update.emit(80, "")
            from dupeclean.core.cache import CacheManager
            from dupeclean.core.db_schema import FutureSchemaError
            try:
                upgraded = []

                def _on_upgrade(fraction: float) -> None:
                    upgraded.append(True)
                    self.upgrade_progress.emit(int(fraction * 100))

                try:
                    cache = CacheManager(
                        status_callback=lambda msg: self.progress_update.emit(82, msg),
                        upgrade_progress_callback=_on_upgrade,
                    )
                finally:
                    if upgraded:
                        self.upgrade_progress.emit(-1)
                db_outcome = ("ok", cache.schema_result)
            except FutureSchemaError as fse:
                db_outcome = ("future", fse)
            except Exception as db_exc:
                db_outcome = ("error", db_exc)

            self.progress_update.emit(90, "")
            self.finished_init.emit(True, "", gpu_info, db_outcome)
        except Exception as e:
            self.finished_init.emit(False, str(e), {}, ("skipped", None))


def excepthook(exc_type, exc_value, exc_tb):
    """Capture unhandled global exceptions and write a sanitized log with 7-day retention."""
    log_file_str = "logs/"
    try:
        from dupeclean.core.crash_logger import log_critical_crash
        log_path = log_critical_crash((exc_type, exc_value, exc_tb))
        if log_path:
            log_file_str = log_path.name
    except Exception:
        pass

    try:
        QMessageBox.critical(
            None,
            "Unexpected Error - DupeClean",
            f"An unexpected critical error occurred:\n\n{exc_value}\n\n"
            f"An error report has been recorded in {log_file_str}."
        )
    except Exception:
        pass


sys.excepthook = excepthook


def claim_single_instance() -> bool:
    """True when no other DupeClean uses this data folder; otherwise show the running one (or say so)."""
    from dupeclean.core import instance_lock
    outcome, computer = instance_lock.acquire_or_activate(instance_lock.app_base_dir() / "data")
    if outcome == "acquired":
        return True
    if _native_splash is not None:
        _native_splash.close()
    if outcome == "busy":
        app = QApplication(sys.argv)
        app.setWindowIcon(create_app_icon())
        apply_app_theme(app)
        where = f" on the computer {computer}" if computer else ""
        QMessageBox.warning(
            None,
            "DupeClean Is Already Running",
            f"Another DupeClean is using this same database{where}.\n\n"
            "Close it first, then open DupeClean again."
        )
    return False


def main():
    # After an in-app update the new exe is started with --wait-pid: let the old instance exit first
    if "--wait-pid" in sys.argv:  # imported only when needed: the updater pulls in the network stack
        from dupeclean.core.updater import wait_for_pid
        wait_for_pid(sys.argv)

    # Only one instance per database, before anything opens it
    if not claim_single_instance():
        os._exit(0)

    # 0. Enforce the high-performance dedicated GPU (NVIDIA RTX)
    enforce_high_performance_gpu()

    # Explicit Windows AppUserModelID to group Splash, dialogs, and main window under one taskbar icon
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ActionSys.DupeClean")
        except Exception:
            pass

    # High DPI support on Windows
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setWindowIcon(create_app_icon())
    apply_app_theme(app)

    # 1. Show the Splash Screen immediately (< 50ms) with smooth animation active
    splash = SplashScreen(phrase=pick_phrase(app_base_dir() / "data"))
    splash.show()
    splash.start_animation()
    if _native_splash is not None:
        # Closed once the event loop runs, so the Qt splash is already painted on top of it
        QTimer.singleShot(150, _native_splash.close)
    app.processEvents()

    # 2. Hardware Gatekeeper: Background validation without freezing the event loop
    worker = HardwareInitWorker()
    worker.progress_update.connect(splash.set_target_progress)

    def on_upgrade_progress(pct: int) -> None:
        # A schema upgrade can read GBs: show its real percentage, then resume the normal animation
        if pct < 0:
            splash.resume_animation(85)
        else:
            splash.set_exact_progress(pct, f"Upgrading database... {pct}%")

    worker.upgrade_progress.connect(on_upgrade_progress)
    main_window_holder = []

    def on_hardware_ready(is_compatible, error_msg, gpu_info, db_outcome):
        if not is_compatible:
            splash.close()
            QMessageBox.critical(
                None,
                "Initialization Error - DupeClean",
                error_msg
            )
            app.exit(1)
            return

        db_kind, db_payload = db_outcome
        if db_kind == "future":
            splash.hide()
            reply = QMessageBox.warning(
                None,
                "Cache Database Version Mismatch - DupeClean",
                f"The cache database on disk was created by a newer version of DupeClean "
                f"(schema v{db_payload.db_version}, expected v{db_payload.expected_version}).\n\n"
                f"Do you want to reset the cache so this version can run? "
                f"(Saved folder lists will be preserved if readable.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Yes:
                splash.close()
                app.exit(0)
                return

            from dupeclean.core.db_schema import reset_database_preserving_settings
            try:
                db_payload = reset_database_preserving_settings(
                    db_payload.db_path, reason="future_schema_reset"
                )
            except Exception as db_exc:
                splash.close()
                QMessageBox.critical(
                    None,
                    "Database Error - DupeClean",
                    f"Could not reset the cache database:\n\n{db_exc}"
                )
                app.exit(1)
                return
        elif db_kind == "error":
            splash.close()
            QMessageBox.critical(
                None,
                "Database Error - DupeClean",
                f"Could not initialize the cache database:\n\n{db_payload}"
            )
            app.exit(1)
            return

        splash.set_target_progress(95)
        app.processEvents()

        # 3. Main UI Initialization
        from dupeclean.ui.main_window import MainWindow
        window = MainWindow(gpu_info=gpu_info)
        main_window_holder.append(window)
        window.show()

        # Close the splash screen after the main window loads
        splash.finish(window)

        if getattr(db_payload, "status", None) == "reset":
            msg = (
                "An incompatible or corrupted cache database was found and had to be reset "
                "for this version of DupeClean. Your cache will be rebuilt on the next scan."
            )
            if getattr(db_payload, "preserved_settings", False):
                msg += "\n\nSaved folder selections were preserved."
            QMessageBox.information(window, "Cache Database Reset - DupeClean", msg)

    worker.finished_init.connect(on_hardware_ready)

    # Lite package: PyTorch (lib/torch) is downloaded on first start; a pack fetched by the updater
    # is swapped in here, before anything imports torch.
    from dupeclean.core import components
    setup_holder = []
    if components.is_frozen():
        components.apply_pending()
        gpu_upgrade = None
        missing = components.needs_install()
        if not missing:
            gpu_upgrade = components.gpu_upgrade_offer()  # CPU pack installed, RTX GPU found since then
        if missing or gpu_upgrade:
            from dupeclean.ui.components_setup import ComponentsSetup

            def abort_setup():
                splash.close()
                app.exit(0)

            setup = ComponentsSetup(splash, on_ready=worker.start, on_abort=abort_setup, gpu_upgrade=gpu_upgrade)
            setup_holder.append(setup)
            QTimer.singleShot(0, setup.start)  # inside app.exec(), so Cancel can end the event loop
        else:
            worker.start()
    else:
        worker.start()

    exit_code = app.exec()
    os._exit(exit_code)


if __name__ == "__main__":
    # Required for PyInstaller Windows standalone builds using ProcessPoolExecutor (Similar Videos)
    multiprocessing.freeze_support()
    main()
