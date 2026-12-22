"""
Folder panel for included and excluded directories with Windows Drag & Drop support
and Reference Folder (Ref) toggle button.
"""

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional
from PySide6.QtCore import QMimeData, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QGroupBox, QTableWidget,
    QTableWidgetItem, QPushButton, QFileDialog, QHeaderView, QListWidget, QListWidgetItem,
    QAbstractItemView, QLabel
)

from dupeclean.core.models import ScanPath


# Drags between the two lists carry this private type, never file URLs: dropped by mistake on Windows
# Explorer, a drag with URLs would copy or move the real folder.
FOLDER_ROWS_MIME = "application/x-dupeclean-folder-rows"
# Set on an excluded folder that was a Reference folder when it was dragged there
WAS_REFERENCE_ROLE = Qt.ItemDataRole.UserRole + 1


class FolderDragMixin:
    """Folders dropped from Windows Explorer, and rows dragged to the other folder list (`peer`)."""
    peer = None  # the other list, set by FolderPanel

    def selected_paths(self) -> List[str]:
        raise NotImplementedError

    def _enable_drag_and_drop(self):
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)

    def _accepts(self, event) -> bool:
        if event.mimeData().hasFormat(FOLDER_ROWS_MIME):
            return self.peer is not None and event.source() is self.peer
        return event.mimeData().hasUrls()

    def dragEnterEvent(self, event):
        if self._accepts(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):
        if not self._accepts(event):
            event.ignore()
            return
        if not event.mimeData().hasFormat(FOLDER_ROWS_MIME):
            paths = [p for p in (Path(url.toLocalFile()) for url in event.mimeData().urls()) if p.is_dir()]
            if paths:
                self.paths_dropped.emit(paths)
        # Rows from the other list: accepting is enough, startDrag() there moves them once the drag has ended
        event.acceptProposedAction()

    def startDrag(self, supported_actions):
        paths = self.selected_paths()
        if not paths:
            return
        mime = QMimeData()
        mime.setData(FOLDER_ROWS_MIME, b"1")
        drag = QDrag(self)
        drag.setMimeData(mime)
        label = QLabel(paths[0] if len(paths) == 1 else f"{len(paths)} folders")
        label.setStyleSheet("background-color: #27272a; color: #e4e4e7; border: 1px solid #38bdf8; padding: 4px 8px;")
        drag.setPixmap(label.grab())
        drag.setHotSpot(QPoint(-12, -12))
        if drag.exec(Qt.DropAction.MoveAction) == Qt.DropAction.MoveAction:
            self.rows_moved_out.emit(paths)


class DropTableWidget(FolderDragMixin, QTableWidget):
    """Included folders table: Explorer drops, drags to and from the excluded list, Delete-key removal."""
    paths_dropped = Signal(list)
    rows_moved_out = Signal(list)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._enable_drag_and_drop()

    def selected_paths(self) -> List[str]:
        rows = sorted({index.row() for index in self.selectedIndexes()})
        return [self.item(row, 1).text() for row in rows if self.item(row, 1)]

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete:
            selected_rows = set(index.row() for index in self.selectedIndexes())
            for row in sorted(selected_rows, reverse=True):
                self.removeRow(row)
            event.accept()
        else:
            super().keyPressEvent(event)


class DeletableListWidget(FolderDragMixin, QListWidget):
    """Excluded folders list: Explorer drops, drags to and from the scan table, Delete-key removal."""
    paths_dropped = Signal(list)
    rows_moved_out = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._enable_drag_and_drop()

    def selected_paths(self) -> List[str]:
        return [item.text() for item in sorted(self.selectedItems(), key=self.row)]

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete:
            for item in self.selectedItems():
                self.takeItem(self.row(item))
            event.accept()
        else:
            super().keyPressEvent(event)


class FolderPanel(QWidget):
    """Bottom panel with included and excluded folders."""
    folders_cleared = Signal()
    folders_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._batch = False  # several folders changing at once: reported once, at the end
        self._init_ui()

    def _init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(10)

        # -------------------------------------------------------------
        # 1. Folders to Scan (with Ref button and Drag & Drop)
        # -------------------------------------------------------------
        inc_group = QGroupBox("Folders to Scan (Drag && Drop folders here)")
        inc_layout = QVBoxLayout(inc_group)

        self.table_included = DropTableWidget(0, 3)
        self.table_included.setHorizontalHeaderLabels(["Ref", "Folder Path", "Files"])
        self.table_included.verticalHeader().setVisible(False)
        self.table_included.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table_included.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table_included.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table_included.setColumnWidth(0, 50)
        self.table_included.setColumnWidth(2, 80)
        self.table_included.paths_dropped.connect(self._add_multiple_included_paths)
        self.table_included.itemSelectionChanged.connect(self._update_buttons_state)
        self.table_included.model().rowsInserted.connect(self._on_included_rows_inserted)
        self.table_included.model().rowsRemoved.connect(self._on_included_rows_removed)
        self.table_included.model().modelReset.connect(self._on_included_rows_removed)
        inc_layout.addWidget(self.table_included)

        # Action buttons for included folders
        btn_layout_inc = QHBoxLayout()
        self.btn_add_inc = QPushButton("+ Add Folder")
        self.btn_add_inc.clicked.connect(self._browse_included_folder)
        self.btn_remove_inc = QPushButton("- Remove Selected")
        self.btn_remove_inc.clicked.connect(self._remove_selected_included)
        self.btn_clear_inc = QPushButton("Clear All")
        self.btn_clear_inc.clicked.connect(self._clear_all_included)

        btn_layout_inc.addWidget(self.btn_add_inc)
        btn_layout_inc.addWidget(self.btn_remove_inc)
        btn_layout_inc.addWidget(self.btn_clear_inc)
        inc_layout.addLayout(btn_layout_inc)

        main_layout.addWidget(inc_group, stretch=1)

        # -------------------------------------------------------------
        # 2. Excluded Folders (with Drag & Drop support)
        # -------------------------------------------------------------
        exc_group = QGroupBox("Excluded Folders (Drag && Drop folders here)")
        exc_layout = QVBoxLayout(exc_group)

        self.list_excluded = DeletableListWidget()
        self.list_excluded.paths_dropped.connect(self._add_multiple_excluded_paths)
        self.list_excluded.itemSelectionChanged.connect(self._update_buttons_state)
        self.list_excluded.model().rowsInserted.connect(self._update_buttons_state)
        self.list_excluded.model().rowsRemoved.connect(self._update_buttons_state)
        self.list_excluded.model().modelReset.connect(self._update_buttons_state)
        exc_layout.addWidget(self.list_excluded)

        btn_layout_exc = QHBoxLayout()
        # Same three buttons, labels and behavior as the Folders to Scan side
        self.btn_add_exc = QPushButton("+ Add Folder")
        self.btn_add_exc.clicked.connect(self._browse_excluded_folder)
        self.btn_remove_exc = QPushButton("- Remove Selected")
        self.btn_remove_exc.clicked.connect(self._remove_selected_excluded)
        self.btn_clear_exc = QPushButton("Clear All")
        self.btn_clear_exc.clicked.connect(self._clear_all_excluded)

        btn_layout_exc.addWidget(self.btn_add_exc)
        btn_layout_exc.addWidget(self.btn_remove_exc)
        btn_layout_exc.addWidget(self.btn_clear_exc)
        exc_layout.addLayout(btn_layout_exc)

        main_layout.addWidget(exc_group, stretch=1)

        # Rows can be dragged from one list to the other
        self.table_included.peer = self.list_excluded
        self.list_excluded.peer = self.table_included
        self.table_included.rows_moved_out.connect(self._move_to_excluded)
        self.list_excluded.rows_moved_out.connect(self._move_to_included)
        self._update_buttons_state()

    def _browse_included_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder to Scan")
        if folder:
            self.add_included_path(Path(folder), is_reference=False)

    @contextmanager
    def _one_change(self):
        """Report the changes made inside as a single one, with the final list (Rename lists files on each)."""
        before = [sp.path for sp in self.get_scan_paths()]
        self._batch = True
        try:
            yield
        finally:
            self._batch = False
            after = [sp.path for sp in self.get_scan_paths()]
            if len(after) < len(before):
                self._on_included_rows_removed()
            elif after != before:
                self._on_included_rows_inserted()

    def _add_multiple_included_paths(self, paths: List[Path]):
        with self._one_change():
            for p in paths:
                self.add_included_path(p, is_reference=False)

    def _add_multiple_excluded_paths(self, paths: List[Path]):
        for p in paths:
            self.add_excluded_path(p)

    def _move_to_excluded(self, paths: List[str]):
        """Move folders from Folders to Scan to Excluded Folders, remembering which were Reference."""
        moving = {p.lower() for p in paths}
        refs = {str(sp.path).lower() for sp in self.get_scan_paths() if sp.is_reference}
        for p in paths:
            self.add_excluded_path(Path(p))
        for idx in range(self.list_excluded.count()):
            item = self.list_excluded.item(idx)
            if item.text().lower() in moving:
                item.setData(WAS_REFERENCE_ROLE, item.text().lower() in refs)
        with self._one_change():
            for row in reversed(range(self.table_included.rowCount())):
                if self.table_included.item(row, 1).text().lower() in moving:
                    self.table_included.removeRow(row)

    def _move_to_included(self, paths: List[str]):
        """Move folders from Excluded Folders to Folders to Scan; a former Reference folder is one again."""
        moving = {p.lower() for p in paths}
        refs = set()
        for idx in reversed(range(self.list_excluded.count())):
            if self.list_excluded.item(idx).text().lower() in moving:
                item = self.list_excluded.takeItem(idx)
                if item.data(WAS_REFERENCE_ROLE):
                    refs.add(item.text().lower())
        with self._one_change():
            for p in paths:
                self.add_included_path(Path(p), is_reference=p.lower() in refs)

    def add_included_path(self, path: Path, is_reference: bool = False):
        path_str = os.path.normpath(str(path))

        # Avoid duplicates in folder list
        for row in range(self.table_included.rowCount()):
            item = self.table_included.item(row, 1)
            if item and item.text().lower() == path_str.lower():
                return

        self._insert_included_row(path_str, is_reference=is_reference, count_text="—")
        if is_reference and self.table_included.rowCount() > 1:
            self._sort_included_folders(focus_path=path_str)

    def _insert_included_row(self, path_str: str, is_reference: bool = False, count_text: str = "—"):
        """Insert a single folder row into table_included with Ref button, path, and Files count."""
        row = self.table_included.rowCount()
        self.table_included.insertRow(row)

        # Checkmark toggle button
        cell_widget = QWidget()
        cell_widget.setObjectName("refCell")
        cell_widget.setStyleSheet("QWidget#refCell { background: transparent; border: none; }")
        cell_layout = QHBoxLayout(cell_widget)
        cell_layout.setContentsMargins(0, 0, 0, 0)
        cell_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        ref_btn = QPushButton("✓" if is_reference else "")
        ref_btn.setObjectName("refSquare")
        ref_btn.setCheckable(True)
        ref_btn.setChecked(is_reference)
        ref_btn.setToolTip("Mark as Reference Folder.\nFiles in this folder will NEVER be suggested for deletion.")
        ref_btn.toggled.connect(lambda checked, b=ref_btn, p=path_str: self._on_ref_toggled(checked, b, p))

        cell_layout.addWidget(ref_btn)
        self.table_included.setCellWidget(row, 0, cell_widget)

        # Path item
        path_item = QTableWidgetItem(path_str)
        path_item.setFlags(path_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.table_included.setItem(row, 1, path_item)

        # File count item (populated after Stage 1 scan discovery)
        count_item = QTableWidgetItem(count_text)
        count_item.setFlags(count_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        count_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.table_included.setItem(row, 2, count_item)

    def _on_ref_toggled(self, checked: bool, btn: QPushButton, path_str: str):
        btn.setText("✓" if checked else "")
        # Defer row rebuild until after Qt finishes mouseReleaseEvent on btn
        QTimer.singleShot(0, lambda p=path_str: self._sort_included_folders(focus_path=p))

    def _sort_included_folders(self, focus_path: Optional[str] = None):
        """Group Reference (Ref) folders at the top while preserving relative order within each group."""
        row_count = self.table_included.rowCount()
        if row_count <= 1:
            return

        rows_data = []
        selected_paths = set()
        selected_rows = {idx.row() for idx in self.table_included.selectedIndexes()}
        for row in range(row_count):
            path_item = self.table_included.item(row, 1)
            count_item = self.table_included.item(row, 2)
            cell_widget = self.table_included.cellWidget(row, 0)
            btn = cell_widget.findChild(QPushButton) if cell_widget else None
            if not path_item:
                continue
            p_str = path_item.text()
            is_ref = btn.isChecked() if btn else False
            cnt_str = count_item.text() if count_item else "—"
            rows_data.append((is_ref, p_str, cnt_str))
            if row in selected_rows:
                selected_paths.add(p_str)

        sorted_data = sorted(rows_data, key=lambda r: not r[0])
        if sorted_data == rows_data:
            return

        model = self.table_included.model()
        self.table_included.blockSignals(True)
        model.blockSignals(True)
        try:
            self.table_included.setRowCount(0)
            for is_ref, p_str, cnt_str in sorted_data:
                self._insert_included_row(p_str, is_reference=is_ref, count_text=cnt_str)

            target_paths = {focus_path} if focus_path else selected_paths
            for row, (_, p_str, _) in enumerate(sorted_data):
                if p_str in target_paths:
                    self.table_included.selectRow(row)
        finally:
            model.blockSignals(False)
            self.table_included.blockSignals(False)

        self._update_buttons_state()

    def reset_folder_counts(self):
        """Reset displayed file counts to placeholder before a new scan or mode change."""
        for row in range(self.table_included.rowCount()):
            item = self.table_included.item(row, 2)
            if item:
                item.setText("—")

    def set_folder_counts(self, counts: Dict[str, int]):
        """Populate the Files column with exact per-folder counts from Stage 1 discovery."""
        norm_counts = {
            os.path.normcase(os.path.normpath(k)): v
            for k, v in counts.items()
        }
        for row in range(self.table_included.rowCount()):
            path_item = self.table_included.item(row, 1)
            count_item = self.table_included.item(row, 2)
            if not path_item or not count_item:
                continue
            key = os.path.normcase(os.path.normpath(path_item.text()))
            if key in norm_counts:
                count_item.setText(f"{norm_counts[key]:,}")

    def _update_buttons_state(self, *args):
        has_inc = self.table_included.rowCount() > 0
        has_inc_sel = bool(self.table_included.selectedIndexes())
        has_exc = self.list_excluded.count() > 0
        has_exc_sel = len(self.list_excluded.selectedItems()) > 0
        self.btn_remove_inc.setEnabled(has_inc_sel)
        self.btn_clear_inc.setEnabled(has_inc)
        self.btn_remove_exc.setEnabled(has_exc_sel)
        self.btn_clear_exc.setEnabled(has_exc)

    def _on_included_rows_inserted(self, *args):
        if self._batch:
            return
        self._update_buttons_state()
        self.folders_changed.emit(self.table_included.rowCount())

    def _on_included_rows_removed(self, *args):
        if self._batch:
            return
        self._update_buttons_state()
        count = self.table_included.rowCount()
        self.folders_changed.emit(count)
        if count == 0:
            self.folders_cleared.emit()

    def _remove_selected_included(self):
        selected_rows = set(index.row() for index in self.table_included.selectedIndexes())
        for row in sorted(selected_rows, reverse=True):
            self.table_included.removeRow(row)

    def _clear_all_included(self):
        if self.table_included.rowCount() == 0:
            self.folders_cleared.emit()
        else:
            self.table_included.setRowCount(0)

    def _browse_excluded_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder to Exclude")
        if folder:
            self.add_excluded_path(Path(folder))

    def add_excluded_path(self, path: Path):
        path_str = os.path.normpath(str(path))
        # Skip folders already in the list
        for idx in range(self.list_excluded.count()):
            if self.list_excluded.item(idx).text().lower() == path_str.lower():
                return
        self.list_excluded.addItem(QListWidgetItem(path_str))

    def _remove_selected_excluded(self):
        for item in self.list_excluded.selectedItems():
            self.list_excluded.takeItem(self.list_excluded.row(item))

    def _clear_all_excluded(self):
        self.list_excluded.clear()

    def get_scan_paths(self) -> List[ScanPath]:
        """Extract the configured ScanPath list with the reference flag."""
        scan_paths: List[ScanPath] = []
        for row in range(self.table_included.rowCount()):
            path_item = self.table_included.item(row, 1)
            cell_widget = self.table_included.cellWidget(row, 0)
            btn = cell_widget.findChild(QPushButton) if cell_widget else None
            if path_item:
                is_ref = btn.isChecked() if btn else False
                scan_paths.append(ScanPath(
                    path=Path(path_item.text()),
                    is_reference=is_ref
                ))
        return scan_paths

    def get_excluded_paths(self) -> List[Path]:
        """Extract the excluded folders list."""
        excluded: List[Path] = []
        for idx in range(self.list_excluded.count()):
            excluded.append(Path(self.list_excluded.item(idx).text()))
        return excluded

    def export_state(self) -> dict:
        """Export current folder state for persistence."""
        return {
            "included": [
                {"path": str(sp.path), "is_reference": sp.is_reference}
                for sp in self.get_scan_paths()
            ],
            "excluded": [str(p) for p in self.get_excluded_paths()]
        }

    def import_state(self, state: dict):
        """Restore saved folders into the UI, preserving reference flags without blocking I/O on remote drives."""
        if not isinstance(state, dict):
            return

        self.table_included.setRowCount(0)
        for item in state.get("included", []):
            if isinstance(item, dict):
                p_str = item.get("path", "")
                is_ref = bool(item.get("is_reference", False))
            else:
                p_str = str(item)
                is_ref = False

            if p_str and p_str.strip():
                self.add_included_path(Path(p_str.strip()), is_reference=is_ref)

        self.list_excluded.clear()
        for item in state.get("excluded", []):
            p_str = str(item)
            if p_str and p_str.strip():
                self.add_excluded_path(Path(p_str.strip()))
