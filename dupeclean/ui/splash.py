"""
Instant splash screen for DupeClean startup.
Displays immediately (< 50ms) while PyTorch and GPU run hardware initialization.
"""

from typing import Optional
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QProgressBar,
    QGraphicsDropShadowEffect, QApplication
)
from PySide6.QtGui import QColor

from dupeclean.ui.theme import create_app_icon


class SplashScreen(QWidget):
    """Modern dark splash screen with loading feedback."""

    def __init__(self, phrase: str = ""):
        """`phrase` is the loading text of this start; the native splash image is drawn without one."""
        super().__init__()
        # Window + FramelessWindowHint keeps the splash on the active Windows virtual desktop.
        # Flags such as WindowStaysOnTopHint and SplashScreen (WS_EX_TOOLWINDOW) are avoided: they make
        # Windows show the window as a global overlay on every virtual desktop.
        self.setWindowFlags(
            Qt.WindowType.Window |
            Qt.WindowType.FramelessWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        app_icon = QApplication.windowIcon()
        self.setWindowIcon(app_icon if not app_icon.isNull() else create_app_icon())
        self._phrase = phrase
        self.setFixedSize(416, 250)  # 376 x 210 card + 20 px shadow margin per side
        self._init_ui(phrase)

    def _init_ui(self, phrase: str):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(20, 20, 20, 20)

        # Card container
        container = QWidget()
        container.setObjectName("splashContainer")
        container.setStyleSheet("""
            QWidget#splashContainer {
                background-color: #18181b;
                border: 1px solid #27272a;
                border-radius: 16px;
            }
        """)

        # Soft shadow
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(40)
        shadow.setColor(QColor(0, 0, 0, 180))
        shadow.setOffset(0, 10)
        container.setGraphicsEffect(shadow)

        layout = QVBoxLayout(container)
        # Measured on the rendered splash: equal space above the title and below the bar, and
        # even gaps between title, subtitle, status and bar (checked by rendering the splash and measuring pixel rows).
        layout.setContentsMargins(30, 12, 30, 26)
        layout.setSpacing(5)

        # 1. Centered title (36 px font, 56 px tall, transparent background)
        lbl_title = QLabel("DupeClean")
        lbl_title.setStyleSheet("font-size: 36px; font-weight: 800; color: #38bdf8; background: transparent;")
        lbl_title.setFixedHeight(56)
        lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_title)

        # 2. Centered subtitle (16 px font, 26 px tall)
        lbl_sub = QLabel("GPU-Powered Duplicate Finder & File Toolkit")
        lbl_sub.setStyleSheet("font-size: 16px; color: #a1a1aa; font-weight: 500; background: transparent;")
        lbl_sub.setFixedHeight(26)
        lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_sub)

        # 3. Centered status text (16 px font, 28 px tall)
        self.lbl_status = QLabel(phrase)
        self.lbl_status.setStyleSheet("color: #e4e4e7; font-size: 16px; background: transparent;")
        self.lbl_status.setFixedHeight(28)
        self.lbl_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.lbl_status)
        layout.addSpacing(9)  # keeps the bar from sitting right under the status text

        # 4. Progress bar (9 px tall)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(9)
        self.progress.setStyleSheet("""
            QProgressBar {
                border: 1px solid #27272a;
                border-radius: 4px;
                background-color: #202024;
                height: 9px;
                min-height: 9px;
                max-height: 9px;
            }
            QProgressBar::chunk {
                background-color: #38bdf8;
                border-radius: 4px;
            }
        """)
        layout.addWidget(self.progress)

        root_layout.addWidget(container)

        # Center on the primary screen
        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            x = (geo.width() - self.width()) // 2
            y = (geo.height() - self.height()) // 2
            self.move(x, y)

    def start_animation(self):
        """Start smooth, continuous progress bar animation during loading."""
        self._current_float_val = 5.0
        self._target_val = 20.0
        self.progress.setValue(5)
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._step_animation)
        self._anim_timer.start(25)  # smooth 40 fps

    def set_target_progress(self, target: int, message: Optional[str] = None):
        """Set a new progress target for smooth bar interpolation."""
        self._target_val = max(self._target_val, float(target))
        if message:
            self.lbl_status.setText(message)

    def set_exact_progress(self, value: int, message: Optional[str] = None):
        """Show a real percentage (component downloads): no smoothing or idle creep, and it may restart at 0."""
        self._exact = True
        self._current_float_val = self._target_val = float(value)
        self.progress.setValue(int(value))
        if message:
            self.lbl_status.setText(message)

    def resume_animation(self, value: int):
        """Leave exact mode: back to the loading phrase and the regular smooth animation, from value."""
        self._exact = False
        self._current_float_val = self._target_val = float(value)
        self.progress.setValue(int(value))
        self.lbl_status.setText(self._phrase)

    def _step_animation(self):
        if getattr(self, "_exact", False):
            return
        if self._current_float_val < self._target_val:
            diff = self._target_val - self._current_float_val
            step = max(0.25, diff * 0.15)
            self._current_float_val = min(self._target_val, self._current_float_val + step)
            self.progress.setValue(int(self._current_float_val))
        elif self._current_float_val < 98.0 and self._target_val < 100.0:
            # Subtle smooth creep while waiting for the next real stage (eliminates any visual freeze)
            self._current_float_val += 0.05
            self.progress.setValue(int(self._current_float_val))

    def set_progress(self, value: int, message: Optional[str] = None):
        """Set the progress value and repaint immediately."""
        self._target_val = max(getattr(self, "_target_val", 0.0), float(value))
        self._current_float_val = float(value)
        self.progress.setValue(value)
        if message:
            self.lbl_status.setText(message)
        QApplication.processEvents()

    def set_status(self, message: str):
        """Update the loading text and process Qt events immediately."""
        self.lbl_status.setText(message)
        QApplication.processEvents()

    def finish(self, main_window=None):
        """Fill the bar to 100%, hand over to the main window and close the splash."""
        if hasattr(self, "_anim_timer") and self._anim_timer.isActive():
            self._anim_timer.stop()
        self.progress.setValue(100)
        QApplication.processEvents()
        self.close()
