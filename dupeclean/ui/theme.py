"""
Modern dark theme with a professional palette.
"""

from PySide6.QtWidgets import QProxyStyle, QStyle

DARK_THEME_QSS = """
QMainWindow, QWidget {
    background-color: #18181b;
    color: #f4f4f5;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    font-size: 13px;
}

/* Panels and Group Boxes */
QGroupBox {
    border: 1px solid #3f3f46;
    border-radius: 6px;
    margin-top: 10px;
    font-weight: bold;
    padding-top: 15px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    color: #38bdf8;
    padding: 0 4px;
}

/* Buttons */
QPushButton {
    background-color: #27272a;
    color: #fafafa;
    border: 1px solid #3f3f46;
    border-radius: 5px;
    padding: 6px 11px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #3f3f46;
    border-color: #71717a;
}
QPushButton:pressed {
    background-color: #18181b;
}
QPushButton:disabled {
    background-color: #27272a;
    color: #71717a;
    border-color: #27272a;
}

/* Primary Action Button (Scan) */
QPushButton#primaryButton {
    background-color: #0284c7;
    color: #ffffff;
    border: none;
    font-weight: bold;
}
QPushButton#primaryButton:hover {
    background-color: #0369a1;
}
QPushButton#primaryButton:disabled {
    background-color: #3f3f46;
    color: #71717a;
    border: 1px solid #27272a;
}

/* Stop Button */
QPushButton#stopButton {
    background-color: #3f3f46;
    color: #f4f4f5;
    border: 1px solid #52525b;
    font-weight: bold;
}
QPushButton#stopButton:hover {
    background-color: #52525b;
}
QPushButton#stopButton:disabled {
    background-color: #27272a;
    color: #52525b;
    border: 1px solid #27272a;
}

/* Delete / Trash Button */
QPushButton#dangerButton {
    background-color: #b91c1c;
    color: #ffffff;
    border: none;
    font-weight: bold;
}
QPushButton#dangerButton:hover {
    background-color: #991b1b;
}
QPushButton#dangerButton:disabled {
    background-color: #27272a;
    color: #52525b;
    border: 1px solid #27272a;
}

/* Circular Help Button (?) */
QPushButton#helpButton, QFrame#topActionBarContainer QPushButton#helpButton {
    background-color: #202024;
    border: 1px solid #3f3f46;
    border-radius: 14px;
    color: #f4f4f5;
    font-size: 13px;
    font-weight: bold;
    min-width: 28px;
    max-width: 28px;
    min-height: 28px;
    max-height: 28px;
    padding: 0px;
    text-align: center;
}
QPushButton#helpButton:hover, QFrame#topActionBarContainer QPushButton#helpButton:hover {
    background-color: #27272a;
    border-color: #38bdf8;
    color: #38bdf8;
}
QPushButton#helpButton:pressed, QFrame#topActionBarContainer QPushButton#helpButton:pressed {
    background-color: #18181b;
    border-color: #0284c7;
    color: #0284c7;
}
QFrame#topActionBarContainer QPushButton#helpButton[moreMenu="true"] {
    font-size: 7px;
    letter-spacing: 1px;
}
QPushButton#helpButton::menu-indicator {
    width: 0px;
    height: 0px;
    image: none;
}

/* Top Action Bar (Unified Container matching Side Menu visuals) */
QFrame#topActionBarContainer {
    background-color: #202024;
    border: 1px solid #2e2e33;
    border-radius: 6px;
    padding: 3px;
}
QFrame#topActionBarContainer QPushButton {
    background-color: transparent;
    border: none;
    border-radius: 4px;
    padding: 8px 14px;
    color: #e4e4e7;
    font-size: 13px;
    font-weight: 500;
    margin: 0px 1px;
}
QFrame#topActionBarContainer QPushButton:hover {
    background-color: #27272a;
    color: #ffffff;
}
QFrame#topActionBarContainer QPushButton:pressed {
    background-color: #242429;
    color: #ffffff;
}
QFrame#topActionBarContainer QPushButton:disabled {
    background-color: transparent;
    color: #52525b;
}

/* Square Checkmark Button for Reference Folder */
QPushButton#refSquare {
    width: 18px;
    height: 18px;
    min-width: 18px;
    max-width: 18px;
    min-height: 18px;
    max-height: 18px;
    border: 1px solid #52525b;
    border-radius: 3px;
    background-color: #202024;
    color: transparent;
    font-size: 12px;
    font-weight: 900;
    padding: 0px;
    text-align: center;
}
QPushButton#refSquare:hover {
    border-color: #38bdf8;
}
QPushButton#refSquare:checked {
    background-color: #38bdf8;
    border-color: #38bdf8;
    color: #0f172a;
}

/* Tables and Trees */
QTreeWidget, QTableWidget, QTableView {
    background-color: #27272a;
    alternate-background-color: #202023;
    border: 1px solid #3f3f46;
    border-radius: 6px;
    gridline-color: #3f3f46;
    color: #f4f4f5;
    outline: none;
}
QTreeWidget::item, QTableWidget::item, QTableView::item {
    padding: 4px;
    border-bottom: 1px solid #2e2e33;
}
QTreeWidget::item:selected, QTableWidget::item:selected, QTableView::item:selected {
    background-color: #0369a1;
    color: #ffffff;
}

/* Table Headers */
QHeaderView {
    background-color: transparent;
    border: none;
}
QHeaderView::section {
    background-color: #1f1f23;
    color: #a1a1aa;
    padding: 6px 8px;
    border: none;
    border-right: 1px solid #3f3f46;
    border-bottom: 1px solid #3f3f46;
    font-weight: bold;
}
QHeaderView::section:first {
    border-top-left-radius: 5px;
}
QHeaderView::section:last {
    border-top-right-radius: 5px;
    border-right: none;
}
QHeaderView::section:hover {
    background-color: #27272a;
    color: #38bdf8;
}

/* Sliders */
QSlider::groove:horizontal {
    border: 1px solid #3f3f46;
    height: 6px;
    background: #27272a;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}
QSlider::sub-page:horizontal:disabled {
    background: #27272a;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    border: 1px solid #0284c7;
    width: 16px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 8px;
}
QSlider::handle:horizontal:disabled {
    background: #52525b;
    border: 1px solid #3f3f46;
}

/* Overall and Stage Progress Bars */
QProgressBar {
    border: 1px solid #3f3f46;
    border-radius: 4px;
    text-align: center;
    background-color: #27272a;
    color: #fafafa;
    font-weight: bold;
    min-height: 18px;
    max-height: 18px;
}
QProgressBar::chunk {
    background-color: #0284c7;
    border-radius: 3px;
}

QProgressBar#progCurrent, QProgressBar#progAll {
    border: 1px solid #3f3f46;
    border-radius: 4px;
    background-color: #18181b;
    height: 8px;
    min-height: 8px;
    max-height: 8px;
}

QProgressBar#progCurrent::chunk, QProgressBar#progAll::chunk {
    background-color: #38bdf8;
    border-radius: 3px;
}

/* Sidebar Container (Continuous Top-to-Bottom Divider) */
QWidget#sidebarContainer {
    background-color: #151518;
    border-right: 1px solid #2e2e33;
}

/* Sidebar section titles ("Search", "Tools") */
QLabel#sidebarSectionLabel {
    color: #71717a;
    font-size: 11px;
    font-weight: 600;
    padding-left: 4px;
    background: transparent;
}

/* Sidebar boxes: Search (the 3 scan modes) and Tools */
QListWidget#sidebarModes, QListWidget#sidebarTools {
    background-color: #202024;
    border: 1px solid #2e2e33;
    border-radius: 6px;
    padding: 3px;
    outline: none;
    font-size: 13px;
    font-weight: 500;
}
QListWidget#sidebarModes:disabled, QListWidget#sidebarTools:disabled {
    background-color: #18181b;
    border: 1px solid #222226;
}
QListWidget#sidebarModes:focus, QListWidget#sidebarTools:focus {
    border: 1px solid #2e2e33;
    outline: none;
}
QListWidget#sidebarModes::item, QListWidget#sidebarTools::item {
    padding: 8px 10px 8px 14px;
    background-color: transparent;
    border: none;
    border-radius: 4px;
    color: #e4e4e7;
    margin: 1px 0px;
}
QListWidget#sidebarModes::item:hover, QListWidget#sidebarTools::item:hover {
    background-color: #27272a;
    color: #ffffff;
}
QListWidget#sidebarModes::item:selected, QListWidget#sidebarTools::item:selected {
    background-color: #242429;
    color: #ffffff;
    border: none;
    font-weight: bold;
}
QListWidget#sidebarModes::item:selected:hover, QListWidget#sidebarTools::item:selected:hover {
    background-color: #28282e;
    color: #ffffff;
}
QListWidget#sidebarModes::item:disabled, QListWidget#sidebarTools::item:disabled {
    color: #52525b;
}
QListWidget#sidebarModes::item:selected:disabled, QListWidget#sidebarTools::item:selected:disabled {
    background-color: #1c1c20;
    color: #71717a;
    border: none;
    font-weight: 500;
}
QListWidget#sidebarModes::item:focus, QListWidget#sidebarTools::item:focus {
    outline: none;
}

/* Rename tool: rules card and its fields */
QFrame#renameRules {
    background-color: #202024;
    border: 1px solid #2e2e33;
    border-radius: 6px;
}
QFrame#renameRules QLabel, QLabel#renameFieldLabel {
    color: #a1a1aa;
    font-size: 12px;
    background: transparent;
}
QLabel#renameSummary {
    color: #a1a1aa;
    font-size: 12px;
}
QFrame#renameRules QLineEdit, QFrame#renameRules QSpinBox, QFrame#renameRules QComboBox {
    background-color: #18181b;
    color: #e4e4e7;
    border: 1px solid #3f3f46;
    border-radius: 4px;
    padding: 3px 6px;
    min-height: 20px;
    selection-background-color: #0369a1;
}
QFrame#renameRules QLineEdit:focus, QFrame#renameRules QSpinBox:focus, QFrame#renameRules QComboBox:focus {
    border: 1px solid #38bdf8;
}
QFrame#renameRules QLineEdit:disabled, QFrame#renameRules QSpinBox:disabled, QFrame#renameRules QComboBox:disabled {
    color: #52525b;
    border: 1px solid #27272a;
}
QFrame#renameRules QComboBox QAbstractItemView {
    background-color: #202024;
    color: #e4e4e7;
    border: 1px solid #3f3f46;
    selection-background-color: #27272a;
}
QWidget#renamePanel QCheckBox {
    color: #e4e4e7;
    font-size: 12px;
    spacing: 6px;
    background: transparent;
}
QWidget#renamePanel QCheckBox:disabled {
    color: #52525b;
}
QWidget#renamePanel QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #52525b;
    border-radius: 3px;
    background-color: #18181b;
}
QWidget#renamePanel QCheckBox::indicator:hover {
    border: 1px solid #38bdf8;
}
QWidget#renamePanel QCheckBox::indicator:checked {
    background-color: #0284c7;
    border: 1px solid #38bdf8;
}
QWidget#renamePanel QCheckBox::indicator:disabled {
    background-color: #18181b;
    border: 1px solid #27272a;
}
QWidget#renamePanel QCheckBox::indicator:checked:disabled {
    background-color: #1e3a4c;
}

/* Selection and Context Menus */
QMenu {
    background-color: #202024;
    color: #f4f4f5;
    border: 1px solid #3f3f46;
    border-radius: 6px;
    padding: 4px;
}
QMenu::item {
    /* Qt adds its own space after the text, so a smaller right padding keeps both sides even */
    padding: 6px 8px 6px 16px;
    border-radius: 4px;
    font-size: 12px;
}
/* Checkmark column (menus with checkable items): narrow, so the text isn't pushed far right */
QMenu::indicator {
    width: 12px;
    height: 12px;
    left: 9px;
}
QMenu::item:selected {
    background-color: #0284c7;
    color: #ffffff;
}
QMenu::item:disabled {
    color: #52525b;
}
QMenu::item:disabled:selected {
    background-color: transparent;
    color: #52525b;
}
QMenu::separator {
    height: 1px;
    background-color: #3f3f46;
    margin: 4px 6px;
}

/* Splitter handles (vertical and horizontal) */
QSplitter::handle {
    background-color: transparent;
}
QSplitter::handle:hover {
    background-color: #38bdf8;
}
QSplitter::handle:horizontal {
    width: 4px;
}
QSplitter::handle:vertical {
    height: 4px;
}
"""


def create_app_icon():
    """Load the official application icon (.ico) or generate a vector fallback."""
    import sys
    from pathlib import Path
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont, QIcon, QPainter, QPixmap

    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "icon.ico")
    candidates.append(Path(__file__).resolve().parent.parent.parent / "assets" / "icon.ico")

    for icon_path in candidates:
        if icon_path.is_file():
            icon = QIcon(str(icon_path))
            if not icon.isNull():
                return icon

    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font_size = int(size * 0.72)
        font = QFont("Segoe UI Emoji", max(10, font_size))
        painter.setFont(font)
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "⚡")
        painter.end()
        icon.addPixmap(pixmap)
    return icon


class AlwaysUnderlineShortcutStyle(QProxyStyle):
    """Ensure button shortcut mnemonics (&Yes/&No) always render underlined on Windows."""

    def styleHint(self, hint, option=None, widget=None, returnData=None):
        if hint == QStyle.StyleHint.SH_UnderlineShortcut:
            return 1
        return super().styleHint(hint, option, widget, returnData)


def apply_app_theme(app):
    """Apply the base shortcut-underline proxy style and the dark QSS theme."""
    app.setStyle(AlwaysUnderlineShortcutStyle())
    app.setStyleSheet(DARK_THEME_QSS)



def create_warning_icon():
    """Generate a crisp vector yellow warning triangle icon for dialog title bars."""
    from PySide6.QtCore import Qt, QPointF, QRectF
    from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

    icon = QIcon()
    for size in (16, 24, 32, 48):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        s = float(size)
        triangle = QPolygonF([
            QPointF(s * 0.50, s * 0.12),
            QPointF(s * 0.90, s * 0.86),
            QPointF(s * 0.10, s * 0.86),
        ])
        fill = QColor("#facc15")
        painter.setBrush(fill)
        painter.setPen(QPen(fill, max(1.5, s * 0.10), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolygon(triangle)

        # Dark exclamation mark centered inside the triangle
        mark_color = QColor("#18181b")
        painter.setBrush(mark_color)
        painter.setPen(Qt.PenStyle.NoPen)
        stem_w = max(1.6, s * 0.12)
        painter.drawRoundedRect(QRectF((s - stem_w) * 0.5, s * 0.35, stem_w, s * 0.29), stem_w * 0.4, stem_w * 0.4)
        dot_d = max(1.8, s * 0.13)
        painter.drawEllipse(QRectF((s - dot_d) * 0.5, s * 0.70, dot_d, dot_d))

        painter.end()
        icon.addPixmap(pixmap)
    return icon
