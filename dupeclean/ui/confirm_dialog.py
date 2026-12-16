"""
The one Yes/No confirmation dialog used across DupeClean (Clear Cache, Trash, Move, Delete,
Delete Empty Folders): same layout, button colors and size, keyboard shortcuts and warning sound.
"""

import os

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QWidget

# Windows dialog button size (75 x 23 at 100% scale, like Explorer's Yes/No): padding + border add up to
# 3px x 12px on every state, so hovering never resizes a button.
CONFIRM_BTN_PLAIN = (
    "QPushButton { background-color: #3a3a3d; border: 1px solid #3a3a3d; color: #ffffff;"
    " padding: 2px 11px; min-width: 51px; border-radius: 4px; font-weight: 500; }"
)
CONFIRM_BTN_HIGHLIGHT = (
    "QPushButton { background-color: #f3f6fa; border: 2px solid #ffffff; color: #0067c0;"
    " padding: 1px 10px; min-width: 51px; border-radius: 4px; font-weight: 500; }"
    "QPushButton:pressed { background-color: #e3e9f0; }"
)
# Highlight for a destructive choice ("Yes" on Clear Cache, Trash, Delete): Windows red instead of white.
CONFIRM_BTN_DANGER = (
    "QPushButton { background-color: #c42b1c; border: 2px solid #e0584a; color: #ffffff;"
    " padding: 1px 10px; min-width: 51px; border-radius: 4px; font-weight: 500; }"
    "QPushButton:pressed { background-color: #a32315; }"
)


class _HighlightFollowsHover(QObject):
    """Windows-prompt style: the button under the mouse is highlighted, the others plain.
    The default button keeps its highlight only until the mouse first enters one of the buttons;
    after that, leaving them leaves nothing highlighted."""

    def __init__(self, buttons, parent=None, highlights=None):
        super().__init__(parent)
        self._buttons = list(buttons)
        self._highlights = highlights or {}
        for btn in self._buttons:
            btn.installEventFilter(self)

    def eventFilter(self, obj, event):
        if obj in self._buttons:
            if event.type() == QEvent.Type.Enter:
                for btn in self._buttons:
                    btn.setStyleSheet(
                        self._highlights.get(btn, CONFIRM_BTN_HIGHLIGHT) if btn is obj else CONFIRM_BTN_PLAIN
                    )
            elif event.type() == QEvent.Type.Leave:
                obj.setStyleSheet(CONFIRM_BTN_PLAIN)
        return False


def play_warning_sound() -> None:
    """Play the Windows "Exclamation" sound, the one a standard warning prompt makes."""
    # Straight user32 call: the winsound module would add winsound.pyd to lib/ and change the runtime id,
    # which turns every one-click update into a full-package download.
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBeep(0x30)  # MB_ICONEXCLAMATION
        else:
            QApplication.beep()
    except Exception:
        pass


class ConfirmDialog(QMessageBox):
    """Yes/No confirmation that plays the warning sound each time it opens."""

    def showEvent(self, event):
        super().showEvent(event)
        if not event.spontaneous():
            play_warning_sound()


def build_confirm_dialog(parent: QWidget, title: str, message: str, destructive: bool = True) -> ConfirmDialog:
    """
    Build the standard confirmation: rich-text message without a body icon, warning icon in the title bar,
    &Yes / &No (Alt+Y / Alt+N), "No" preselected for Enter and Esc. The highlight follows the mouse and
    turns red on "Yes" when the action removes something (destructive).
    Run it with exec() and compare the result with QMessageBox.StandardButton.Yes.
    """
    from dupeclean.ui.theme import create_warning_icon

    box = ConfirmDialog(parent)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.TextFormat.RichText)
    box.setText(message)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    box.setDefaultButton(QMessageBox.StandardButton.No)
    box.setIcon(QMessageBox.Icon.NoIcon)
    box.setWindowIcon(create_warning_icon())

    # Remove QMessageBox's empty column-0 icon spacer so left/right body margins match cleanly
    layout = box.layout()
    if layout is not None:
        for idx in range(layout.count() - 1, -1, -1):
            _, col, _, _ = layout.getItemPosition(idx)
            item = layout.itemAt(idx)
            if col == 0 and item is not None and item.widget() is None:
                layout.takeAt(idx)
        label = box.findChild(QLabel, "qt_msgbox_label")
        if label is not None:
            layout.removeWidget(label)
            layout.addWidget(label, 0, 0, 1, 2)
        layout.setContentsMargins(16, 14, 16, 14)

    btn_yes = box.button(QMessageBox.StandardButton.Yes)
    btn_no = box.button(QMessageBox.StandardButton.No)
    btn_yes.setText("&Yes")
    btn_no.setText("&No")
    btn_yes.setStyleSheet(CONFIRM_BTN_PLAIN)
    btn_no.setStyleSheet(CONFIRM_BTN_HIGHLIGHT)
    _HighlightFollowsHover(
        (btn_yes, btn_no), box,
        highlights={btn_yes: CONFIRM_BTN_DANGER} if destructive else None,
    )
    box.setEscapeButton(btn_no)
    btn_no.setFocus()
    return box
