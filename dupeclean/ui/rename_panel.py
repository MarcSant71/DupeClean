"""
Rename tool panel: the rules on top and, below them, the preview grid of current name -> new name.

The plan is computed off the UI thread (dupeclean.core.renamer.build_plan) a moment after the last edit,
so typing in a large folder never freezes the window. Nothing is renamed here: the Rename and Undo
buttons ask the main window, which confirms and renames in a worker.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QPushButton, QSpinBox, QTableView, QVBoxLayout, QWidget,
)

from dupeclean.core.renamer import (
    CASE_KEEP, CASE_LOWER, CASE_TITLE, CASE_UPPER, CONFLICT, INVALID, KIND_ALL, KIND_IMAGES, KIND_MEDIA,
    KIND_VIDEOS, RENAME, SORT_MODIFIED, SORT_NAME, UNCHANGED, FolderListing, PlanEntry, RenameRules,
    _kind_matches, build_plan, summarize,
)

_COLUMNS = ("Current Name", "New Name", "Folder", "Status")
# Shown only after a rename, until a rule changes: the files as they are now on disk
RENAMED = "renamed"
_STATUS_TEXT = {
    UNCHANGED: "No change", RENAME: "Rename", CONFLICT: "Conflict", INVALID: "Invalid name", RENAMED: "Renamed",
}
_COLOR_NEW = QColor("#38bdf8")
_COLOR_MUTED = QColor("#71717a")
_COLOR_TEXT = QColor("#e4e4e7")
_COLOR_BAD = QColor("#f87171")

PATTERN_TOOLTIP = (
    "Pattern of the new names:\n"
    "  {base}   the name without its number and copy marks (Holiday12 -> Holiday,\n"
    "           IMG_0042 - Copy -> IMG_)\n"
    "  {name}   the whole current name\n"
    "  {n}      the new number\n"
    "  {folder} the name of the file's folder\n"
    "Examples: {base}{n} renumbers Holiday2, Holiday5, Holiday9 as Holiday1, Holiday2, Holiday3.\n"
    "          Photo{n} names every file Photo1, Photo2, Photo3...\n"
    "          {name}_{n} keeps each name and adds one running number: beach_1, city_2, sunset_3...\n"
    "Files with the same name and different extensions (photo.jpg + photo.xmp) keep the same number."
)


class RenamePreviewModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: List[PlanEntry] = []

    def set_rows(self, rows: List[PlanEntry]) -> None:
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def entry(self, row: int) -> Optional[PlanEntry]:
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(_COLUMNS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return _COLUMNS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        e = self.entry(index.row())
        if e is None:
            return None
        col = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            if col == 0:
                return e.name
            if col == 1:
                return e.new_name
            if col == 2:
                return e.folder
            return _STATUS_TEXT.get(e.status, e.status)
        if role == Qt.ItemDataRole.ForegroundRole:
            if e.status in (CONFLICT, INVALID) and col in (1, 3):
                return _COLOR_BAD
            if e.status == UNCHANGED:
                return _COLOR_MUTED
            if e.status == RENAMED:
                return _COLOR_NEW if col == 0 else _COLOR_MUTED  # the file's name now
            if col == 1:
                return _COLOR_NEW
            return _COLOR_TEXT if col == 0 else _COLOR_MUTED
        if role == Qt.ItemDataRole.ToolTipRole:
            if e.note:
                return e.note
            if col == 2:
                return e.folder
        return None


class _PlanWorker(QThread):
    """Builds one plan off the UI thread; the panel keeps only the result of the newest request."""
    done = Signal(int, object)

    def __init__(self, generation: int, files, rules: RenameRules, taken, parent=None):
        super().__init__(parent)
        self.generation = generation
        self.files = files
        self.rules = rules
        self.taken = taken

    def run(self):
        try:
            plan = build_plan(self.files, self.rules, self.taken)
        except Exception:
            plan = []
        self.done.emit(self.generation, plan)


def _small_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("renameFieldLabel")
    return lbl


class RenamePanel(QWidget):
    """Rules card + summary line + preview grid."""

    status_message = Signal(str)
    rename_requested = Signal()
    undo_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("renamePanel")
        self._listing: Optional[FolderListing] = None
        self._plan: List[PlanEntry] = []
        # After a rename: {normcase(new path): old name} and the summary to show, until a rule changes
        self._result: Optional[Dict[str, str]] = None
        self._result_text = ""
        self._plan_current = False  # the plan matches the rules shown
        self._generation = 0
        self._workers: List[_PlanWorker] = []
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(250)
        self._debounce.timeout.connect(self._rebuild_plan)
        self._init_ui()

    # ------------------------------------------------------------------ UI
    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        card = QFrame()
        card.setObjectName("renameRules")
        grid = QGridLayout(card)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        # Row 0: which files, normalize
        self.cmb_kind = QComboBox()
        for text, kind in (("All files", KIND_ALL), ("Images", KIND_IMAGES), ("Videos", KIND_VIDEOS),
                           ("Images and videos", KIND_MEDIA)):
            self.cmb_kind.addItem(text, kind)
        self.chk_normalize = QCheckBox("Normalize names")
        self.chk_normalize.setToolTip(
            "Repairs names damaged by copies between systems: text with broken accents (CafÃ© -> Café),\n"
            "invisible characters and extra spaces. Characters that cannot be recovered (shown as ?) become _."
        )
        self.chk_ascii = QCheckBox("Remove accents")
        self.chk_ascii.setToolTip("With Normalize names: Café -> Cafe (letters without accents only).")
        self.chk_ascii.setEnabled(False)
        self.txt_filter = QLineEdit()
        self.txt_filter.setPlaceholderText("All names")
        self.txt_filter.setToolTip(
            "Only files whose name contains this text (upper or lower case) are listed and renamed,\n"
            "for example DSC. Leave it empty to rename every file."
        )
        self.txt_filter.setClearButtonEnabled(True)
        row0 = QHBoxLayout()
        row0.setSpacing(8)
        row0.addWidget(_small_label("Files:"))
        row0.addWidget(self.cmb_kind)
        row0.addWidget(_small_label("Only names containing:"))
        row0.addWidget(self.txt_filter, 1)
        row0.addSpacing(12)
        row0.addWidget(self.chk_normalize)
        row0.addWidget(self.chk_ascii)
        grid.addLayout(row0, 0, 0, 1, 2)

        # Row 1: find / replace / case
        self.txt_find = QLineEdit()
        self.txt_find.setPlaceholderText("Text in the names (e.g. old_)")
        self.txt_find.setToolTip("Changes this text inside every name. It does not filter the list: use Only names containing for that.")
        self.txt_replace = QLineEdit()
        self.txt_replace.setPlaceholderText("New text (empty removes it)")
        self.chk_match_case = QCheckBox("Match case")
        self.cmb_case = QComboBox()
        for text, case in (("Keep case", CASE_KEEP), ("lower case", CASE_LOWER), ("UPPER CASE", CASE_UPPER),
                           ("Title Case", CASE_TITLE)):
            self.cmb_case.addItem(text, case)
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(_small_label("Replace text:"))
        row1.addWidget(self.txt_find, 1)
        row1.addWidget(_small_label("with:"))
        row1.addWidget(self.txt_replace, 1)
        row1.addWidget(self.chk_match_case)
        row1.addWidget(self.cmb_case)
        grid.addLayout(row1, 1, 0, 1, 2)

        # Row 2: numbering
        self.chk_numbering = QCheckBox("Numbering")
        self.chk_numbering.setToolTip(PATTERN_TOOLTIP)
        self.txt_pattern = QLineEdit("{base}{n}")
        self.txt_pattern.setToolTip(PATTERN_TOOLTIP)
        self.spin_start = QSpinBox()
        self.spin_start.setRange(0, 999_999)
        self.spin_start.setValue(1)
        self.spin_digits = QSpinBox()
        self.spin_digits.setRange(1, 6)  # 1 = no leading zeros
        self.spin_digits.setValue(1)
        self.spin_digits.setToolTip(
            "Minimum digits of the number: 1 → 1, 2, 3...  2 → 01, 02...  3 → 001, 002...\n"
            "With zeros in front the files stay in order in Windows Explorer;\n"
            "a number longer than the digits allow simply grows (99, 100)."
        )
        self.cmb_sort = QComboBox()
        self.cmb_sort.addItem("By name", SORT_NAME)
        self.cmb_sort.addItem("By date modified", SORT_MODIFIED)
        self.chk_per_folder = QCheckBox("Restart in each folder")
        self.chk_per_folder.setChecked(True)
        self._numbering_widgets = (self.txt_pattern, self.spin_start, self.spin_digits, self.cmb_sort, self.chk_per_folder)
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(self.chk_numbering)
        row2.addWidget(_small_label("Pattern:"))
        row2.addWidget(self.txt_pattern, 1)
        row2.addWidget(_small_label("Start:"))
        row2.addWidget(self.spin_start)
        row2.addWidget(_small_label("Digits:"))
        row2.addWidget(self.spin_digits)
        row2.addWidget(self.cmb_sort)
        row2.addWidget(self.chk_per_folder)
        grid.addLayout(row2, 2, 0, 1, 2)
        for w in self._numbering_widgets:
            w.setEnabled(False)

        layout.addWidget(card)

        # Summary + filter + rename button
        summary_row = QHBoxLayout()
        summary_row.setSpacing(8)
        self.lbl_summary = QLabel("Press Scan to list the files of the Folders to Scan.")
        self.lbl_summary.setObjectName("renameSummary")
        self.chk_only_changes = QCheckBox("Show only changes")
        self.chk_only_changes.setChecked(True)
        self.btn_undo = QPushButton("↩️ Undo Last Rename")
        self.btn_undo.setEnabled(False)
        self.btn_undo.setToolTip("Gives the files of the last rename their old names back.")
        self.btn_undo.clicked.connect(self.undo_requested)
        self.btn_rename = QPushButton("✏️ Rename")
        self.btn_rename.setObjectName("primaryButton")
        self.btn_rename.setEnabled(False)
        self.btn_rename.setToolTip(
            "Renames the files marked Rename. Conflicts and invalid names are skipped,\n"
            "and the last rename can be undone."
        )
        self.btn_rename.clicked.connect(self.rename_requested)
        summary_row.addWidget(self.lbl_summary, 1)
        summary_row.addWidget(self.chk_only_changes)
        summary_row.addWidget(self.btn_undo)
        summary_row.addWidget(self.btn_rename)
        layout.addLayout(summary_row)

        # Preview grid
        self.model = RenamePreviewModel(self)
        self.table = QTableView()
        self.table.setObjectName("renamePreview")
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        header = self.table.horizontalHeader()
        header.setHighlightSections(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(0, 240)
        header.resizeSection(1, 240)
        header.resizeSection(3, 100)
        layout.addWidget(self.table, 1)

        # Any rule edit refreshes the preview a moment later
        for sig in (
            self.cmb_kind.currentIndexChanged, self.cmb_case.currentIndexChanged, self.cmb_sort.currentIndexChanged,
            self.chk_normalize.toggled, self.chk_ascii.toggled, self.chk_match_case.toggled,
            self.chk_numbering.toggled, self.chk_per_folder.toggled, self.chk_only_changes.toggled,
            self.txt_find.textChanged, self.txt_replace.textChanged, self.txt_pattern.textChanged,
            self.txt_filter.textChanged,
            self.spin_start.valueChanged, self.spin_digits.valueChanged,
        ):
            sig.connect(self._schedule_rebuild)
        self.chk_normalize.toggled.connect(self.chk_ascii.setEnabled)
        self.chk_numbering.toggled.connect(lambda on: [w.setEnabled(on) for w in self._numbering_widgets])

    # ------------------------------------------------------------------ API
    def rules(self) -> RenameRules:
        return RenameRules(
            only_containing=self.txt_filter.text().strip(),
            normalize=self.chk_normalize.isChecked(),
            ascii_only=self.chk_normalize.isChecked() and self.chk_ascii.isChecked(),
            find=self.txt_find.text(),
            replace=self.txt_replace.text(),
            match_case=self.chk_match_case.isChecked(),
            numbering=self.chk_numbering.isChecked(),
            pattern=self.txt_pattern.text(),
            start=self.spin_start.value(),
            padding=self.spin_digits.value(),
            per_folder=self.chk_per_folder.isChecked(),
            sort_by=self.cmb_sort.currentData(),
            case=self.cmb_case.currentData(),
        )

    def kind(self) -> str:
        return self.cmb_kind.currentData()

    def set_listing(
        self,
        listing: Optional[FolderListing],
        renamed: Optional[Sequence[Tuple[str, str]]] = None,
        result_text: str = "",
    ) -> None:
        """New file listing. With renamed (old path, new path) pairs, the grid shows that result instead
        of a new plan, until a rule changes."""
        self._listing = listing
        if renamed is not None:
            self._result = {os.path.normcase(new): os.path.basename(old) for old, new in renamed}
            self._result_text = result_text
        else:
            self._result = None
        self._rebuild_plan()

    def has_listing(self) -> bool:
        return self._listing is not None

    def clear(self) -> None:
        self._listing = None
        self._result = None
        self._generation += 1
        self._plan = []
        self.model.set_rows([])
        self.btn_rename.setEnabled(False)
        self.lbl_summary.setText("Press Scan to list the files of the Folders to Scan.")

    def plan(self) -> List[PlanEntry]:
        """The plan shown in the grid; empty while a rule edit is still being applied."""
        return self._plan if self._plan_current else []

    def set_undo_available(self, count: int) -> None:
        self.btn_undo.setEnabled(count > 0)
        self.btn_undo.setToolTip(
            f"Gives the {count:,} files of the last rename their old names back." if count
            else "Nothing to undo."
        )

    # ------------------------------------------------------------------ plan
    def _schedule_rebuild(self, *_args) -> None:
        if self._listing is not None:
            self.btn_rename.setEnabled(False)  # the grid no longer matches the rules
            self._plan_current = False
            if self.sender() is not self.chk_only_changes:
                self._result = None  # a rule changed: plan again from the names on disk
            self._debounce.start()

    def _rebuild_plan(self) -> None:
        self._debounce.stop()
        self.btn_rename.setEnabled(False)
        self._plan_current = False
        if self._listing is None:
            return
        kind = self.kind()
        files = self._listing.files if kind == KIND_ALL else [
            f for f in self._listing.files if _kind_matches(_ext_of(f.name), kind)
        ]
        if self._result is not None:
            self._show_result(files)
            return
        self._generation += 1
        worker = _PlanWorker(self._generation, files, self.rules(), self._listing.taken_names, parent=self)
        worker.done.connect(self._on_plan_ready)
        worker.finished.connect(lambda w=worker: self._forget_worker(w))
        self._workers.append(worker)
        self.lbl_summary.setText("Updating preview...")
        worker.start()

    def _show_result(self, files) -> None:
        """The files as they are now on disk: renamed ones first, under their new name (the name they had
        before is in the tooltip). No new name is planned until a rule changes."""
        self._generation += 1  # drop any plan still being built
        self._plan = []
        result = self._result or {}
        renamed: List[PlanEntry] = []
        others: List[PlanEntry] = []
        for f in files:
            fk = os.path.normcase(f.folder)
            old = result.get(os.path.normcase(os.path.join(f.folder, f.name)))
            if old is not None:
                renamed.append(PlanEntry(f.folder, fk, f.name, "", RENAMED, f"Was {old}"))
            elif not self.chk_only_changes.isChecked():
                others.append(PlanEntry(f.folder, fk, f.name, "", UNCHANGED))
        self.model.set_rows(renamed + others)
        self.lbl_summary.setText(f"{self._result_text}  ·  Change any rule to plan a new rename.")

    def _forget_worker(self, worker: _PlanWorker) -> None:
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()

    def _on_plan_ready(self, generation: int, plan: List[PlanEntry]) -> None:
        if generation != self._generation:
            return  # a newer edit already asked for another plan
        self._plan = plan
        rows = [e for e in plan if e.status != UNCHANGED] if self.chk_only_changes.isChecked() else plan
        self.model.set_rows(rows)
        self.lbl_summary.setText(self._summary_text(plan))
        self._plan_current = True
        self.btn_rename.setEnabled(any(e.status == RENAME for e in plan))

    def _summary_text(self, plan: List[PlanEntry]) -> str:
        c = summarize(plan)
        total = len(plan)
        if total == 0:
            if self.txt_filter.text().strip():
                return "No file name contains this text."
            return "No files to rename in the Folders to Scan."
        parts = [f"{total:,} files", f"{c[RENAME]:,} to rename"]
        if c[CONFLICT]:
            parts.append(f"{c[CONFLICT]:,} conflicts")
        if c[INVALID]:
            parts.append(f"{c[INVALID]:,} invalid")
        text = "  ·  ".join(parts)
        skipped = self._listing.skipped_reference if self._listing else 0
        if skipped:
            text += f"  ·  {skipped:,} in Reference folders left as they are"
        return text

    def wait_idle(self, timeout_ms: int = 5000) -> None:
        """Tests and shutdown: wait for pending plan workers."""
        for w in list(self._workers):
            w.wait(timeout_ms)


def _ext_of(name: str) -> str:
    dot = name.rfind(".")
    return name[dot:].lower() if dot > 0 else ""
