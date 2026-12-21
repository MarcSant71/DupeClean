"""
DupeClean Main Window (PySide6).
Combines tool sidebar, results tree, action controls,
similarity slider, and folder panel with Reference protection and Drag & Drop.
"""

from collections import deque
import html
import os
import time
from pathlib import Path
from typing import Deque, Dict, Any, List, Optional, Tuple

from PySide6.QtCore import Qt, Slot, QTimer, QSize, QRectF, QPoint
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor, QBrush
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QListWidget,
    QListWidgetItem, QPushButton, QLabel, QSlider,
    QMessageBox, QFileDialog, QSplitter, QFrame, QSizePolicy, QMenu,
    QApplication, QStyledItemDelegate, QStyle, QStyleOptionViewItem, QAbstractItemView, QStackedWidget,
)

from dupeclean import __version__
from dupeclean.core.error_logger import get_scan_error_count, reset_scan_error_count
from dupeclean.core.io_stats import ProcessReadMeter
from dupeclean.core.models import ScanMode, DuplicateGroup, FileRecord, format_count
from dupeclean.core.scanner import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from dupeclean.core.cache import CacheManager
from dupeclean.ui.folder_panel import FolderPanel
from dupeclean.ui.results_table import ResultsWidget, format_size
from dupeclean.ui.preview_panel import PreviewPanel
from dupeclean.ui.rename_panel import RenamePanel
from dupeclean.ui.progress_bar import SmoothProgressBar
from dupeclean.ui.help_dialog import HelpDialog
from dupeclean.ui.confirm_dialog import build_confirm_dialog
from dupeclean.ui.update_controller import UpdateController
from dupeclean.worker import (
    ScanWorker, FullScanWorker, FileActionWorker, CacheClearWorker, CacheMaintenanceWorker, EmptyFolderWorker,
    RenameListWorker, RenameApplyWorker, BestVersionWorker,
)
from dupeclean.core.cache import get_default_cache_db_path
from dupeclean.core.renamer import (
    CONFLICT, INVALID, RENAME, UNDO_FILE_NAME, load_undo_log, moves_from_plan, undo_moves,
)


class ModeItemDelegate(QStyledItemDelegate):
    """Render the subtle gray vertical active-selection pill on the left edge."""

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        # Suppress the native Windows 11 indicator to draw the clean pill
        opt.state &= ~QStyle.StateFlag.State_HasFocus
        super().paint(painter, opt, index)

        # If the item is selected, draw a subtle gray vertical pill on the left edge
        if option.state & QStyle.StateFlag.State_Selected:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            indicator_color = QColor("#71717a") if (option.widget and option.widget.isEnabled()) else QColor("#3f3f46")
            painter.setBrush(QBrush(indicator_color))
            pill_width = 3.0
            pill_height = max(14.0, float(option.rect.height() - 14.0))
            pill_x = float(option.rect.left() + 2)
            pill_y = float(option.rect.top() + (option.rect.height() - pill_height) / 2.0)
            painter.drawRoundedRect(QRectF(pill_x, pill_y, pill_width, pill_height), 1.5, 1.5)
            painter.restore()


class StageRateTracker:
    """
    Sliding-window items/sec AND read MB/s tracker for scan stages (O(1) per UI tick, zero scan overhead).
    Bytes come from OS I/O accounting of the scan process and its decoder children (core.io_stats), so the
    MB/s figure is the real read rate for every mode and stage, e.g. a saturated NAS shows ~97 MB/s even
    while large photos keep items/s low.
    """

    # Progress messages after Stage 3 whose counter is files read from disk, so items/s and MB/s apply
    FILE_PHASES_AFTER_STAGE_3 = ("Reading images to verify",)
    # In-memory phases whose counter is work done on the GPU/CPU: rate shown in their own unit, no MB/s
    WORK_PHASES = {"Analyzing similarities": "comparisons/s"}

    def __init__(self, window_seconds: float = 4.0, min_elapsed: float = 0.5):
        self.window_seconds = window_seconds
        self.min_elapsed = min_elapsed
        self._stage_key: Optional[Tuple[int, str]] = None
        self._samples: Deque[Tuple[float, int, Optional[int]]] = deque()
        self.last_bytes_rate: Optional[float] = None
        self.unit: Optional[str] = None  # None = files (items/s); else e.g. "comparisons/s"

    def reset(self) -> None:
        self._stage_key = None
        self._samples.clear()
        self.last_bytes_rate = None
        self.unit = None

    @staticmethod
    def _phase_key(msg: str) -> str:
        parts = msg.strip().lower().split()
        return " ".join(parts[:2]) if parts else ""

    def update(
        self,
        stage_num: int,
        msg: str,
        current: int,
        now: Optional[float] = None,
        read_bytes: Optional[int] = None,
    ) -> Optional[float]:
        """
        Record a progress tick and return sliding-window items/sec, or None during warmup/Stage 4.
        When `read_bytes` (monotonic total bytes read) is given, `last_bytes_rate` holds bytes/sec.
        """
        self.last_bytes_rate = None
        # Stage 4 (matrix similarity clustering) tracks block comparisons rather than individual files,
        # except the phases that count files read from disk (e.g. reading images to verify)
        text = msg.lstrip()
        file_phase = text.startswith(self.FILE_PHASES_AFTER_STAGE_3)
        work_unit = next((u for prefix, u in self.WORK_PHASES.items() if text.startswith(prefix)), None)
        if work_unit is not None:
            read_bytes = None  # comparing embeddings reads nothing from disk
        if stage_num <= 0 or (stage_num > 3 and not file_phase and work_unit is None) or current < 0:
            self.reset()
            return None

        self.unit = work_unit
        t = time.perf_counter() if now is None else float(now)
        key = (stage_num, self._phase_key(msg))

        if key != self._stage_key or not self._samples or current < self._samples[-1][1]:
            self._stage_key = key
            self._samples.clear()
            self._samples.append((t, current, read_bytes))
            return None

        if t > self._samples[-1][0] or current > self._samples[-1][1]:
            self._samples.append((t, current, read_bytes))

        # Keep the newest sample at or before (t - window_seconds) so the window never collapses on brief pauses
        cutoff = t - self.window_seconds
        while len(self._samples) > 2 and self._samples[1][0] <= cutoff:
            self._samples.popleft()

        oldest_t, oldest_c, oldest_b = self._samples[0]
        dt = t - oldest_t
        if dt < self.min_elapsed:
            return None
        if read_bytes is not None and oldest_b is not None and read_bytes >= oldest_b:
            self.last_bytes_rate = (read_bytes - oldest_b) / dt
        dc = current - oldest_c
        if dc <= 0:
            return None
        return dc / dt

    @staticmethod
    def format_rate(rate: float) -> str:
        if rate >= 10.0:
            return f"{int(round(rate)):,} items/s"
        if rate >= 0.1:
            return f"{rate:.1f} items/s"
        return f"{rate:.2f} items/s"

    @staticmethod
    def format_bytes_rate(bps: float) -> str:
        """Same binary units as format_size (1 MB = 1024 KB), matching the sizes shown in the stage message."""
        mb = bps / (1024.0 * 1024.0)
        if mb >= 1024.0:
            return f"{mb / 1024.0:.2f} GB/s"
        if mb >= 100.0:
            return f"{int(round(mb)):,} MB/s"
        if mb >= 1.0:
            return f"{mb:.1f} MB/s"
        return f"{bps / 1024.0:.0f} KB/s"

    def suffix(self, rate: Optional[float]) -> str:
        """Status-line suffix: ' ~ 10 items/s · 97 MB/s' (either part may be missing during warmup)."""
        parts = []
        if rate is not None:
            parts.append(f"{format_count(rate)} {self.unit}" if self.unit else self.format_rate(rate))
        if self.last_bytes_rate is not None:
            parts.append(self.format_bytes_rate(self.last_bytes_rate))
        return (" ~ " + " · ".join(parts)) if parts else ""


class MainWindow(QMainWindow):
    """DupeClean main window."""

    @staticmethod
    def _create_app_icon() -> QIcon:
        """Return the official application icon for the title bar and taskbar."""
        from dupeclean.ui.theme import create_app_icon
        return create_app_icon()

    def __init__(self, gpu_info: Dict[str, Any]):
        super().__init__()
        self.gpu_info = gpu_info
        self.worker: ScanWorker = None
        self.file_worker: Optional[FileActionWorker] = None
        self._maintenance_worker: Optional[CacheMaintenanceWorker] = None
        self.empty_dir_worker: Optional[EmptyFolderWorker] = None
        self.current_mode = ScanMode.EXACT
        self._was_cancelled: bool = False
        self._is_busy: bool = False
        self._sidebar_collapsed: bool = False
        self._full_scan_running: bool = False  # Full Scan in progress (no results to load at the end)
        self._full_scan_started: float = 0.0
        self._stage_rate_tracker = StageRateTracker()
        self._read_meter = ProcessReadMeter()  # real bytes read by the scan (+ video decoder children)

        self.setWindowIcon(self._create_app_icon())
        self.setWindowTitle("DupeClean - GPU-Powered Duplicate File Finder")
        self.resize(1280, 820)
        self.setMinimumSize(900, 560)
        self._init_ui()
        self._updates = UpdateController(
            self,
            self.btn_update,
            set_status=self.lbl_status.setText,
            set_progress=self._on_operation_progress,
            set_busy=lambda busy: self._sync_controls_state(busy=busy),
        )
        self._restore_app_state()
        self._sync_controls_state(busy=False)
        self._updates.schedule_startup_check()

    def _restore_app_state(self):
        """Restore saved folders and previous preferences from database.sqlite."""
        try:
            cache = CacheManager()
            saved_folders = cache.get_setting("saved_folders")
            if saved_folders:
                self.folder_panel.import_state(saved_folders)
            collapsed = bool(cache.get_setting("sidebar_collapsed", False))
            self._set_sidebar_collapsed(collapsed, persist=False)
        except Exception as e:
            print(f"[WARN] Could not restore saved folders: {e}")
        finally:
            self._sync_controls_state(busy=False)

    def _init_ui(self):
        central_widget = QWidget()
        self._central_widget = central_widget
        self.setCentralWidget(central_widget)
        main_h_layout = QHBoxLayout(central_widget)
        main_h_layout.setContentsMargins(0, 0, 0, 0)
        main_h_layout.setSpacing(0)

        # -------------------------------------------------------------
        # 1. Sidebar - Scan Modes & Tools
        # -------------------------------------------------------------
        sidebar_widget = QWidget()
        sidebar_widget.setObjectName("sidebarContainer")
        sidebar_widget.setFixedWidth(220)
        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.setContentsMargins(10, 15, 10, 15)
        sidebar_layout.setSpacing(10)

        # Logo / Title
        title_layout = QHBoxLayout()
        title_layout.setSpacing(8)
        title_layout.setContentsMargins(0, 0, 0, 0)

        lbl_icon = QLabel("⚡")
        lbl_icon.setStyleSheet("font-size: 22px;")

        lbl_title = QLabel("DupeClean")
        lbl_title.setStyleSheet("font-size: 20px; font-weight: bold; color: #38bdf8; letter-spacing: 0.5px;")

        title_layout.addStretch()
        title_layout.addWidget(lbl_icon)
        title_layout.addWidget(lbl_title)
        title_layout.addStretch()

        sidebar_layout.addLayout(title_layout)

        # GPU Badge (KISS: Minimalist, single outer frame, unified centered layout)
        gpu_box = QFrame()
        gpu_box.setObjectName("gpuBox")
        gpu_box.setStyleSheet(
            "QFrame#gpuBox { background-color: #202024; border: 1px solid #2e2e33; border-radius: 6px; padding: 4px 6px; } "
            "QLabel { border: none; background: transparent; padding: 0px; }"
        )
        has_gpu = bool(self.gpu_info.get("has_cuda", False))
        if has_gpu:
            badge_color = "#4ade80"
            badge_text = self.gpu_info.get("name", "NVIDIA GPU")
            badge_tooltip = f"{self.gpu_info.get('arch', 'RTX')} • {self.gpu_info.get('vram_gb', 0)} GB VRAM"
        else:
            badge_color = "#a1a1aa"
            badge_text = "NO GPU"
            badge_tooltip = (
                "Running in CPU Mode (no compatible NVIDIA RTX GPU detected). "
                "An NVIDIA RTX GPU is recommended for superior performance."
            )

        gpu_box.setToolTip(badge_tooltip)
        gpu_layout = QHBoxLayout(gpu_box)
        gpu_layout.setContentsMargins(4, 4, 4, 4)
        gpu_layout.setSpacing(6)

        lbl_dot = QLabel()
        lbl_dot.setFixedSize(12, 12)
        lbl_dot.setPixmap(self._create_status_dot_pixmap(badge_color, size=12))
        lbl_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lbl_gpu_name = QLabel(badge_text)
        lbl_gpu_name.setStyleSheet(f"font-weight: 600; font-size: 11px; color: {badge_color};")

        gpu_layout.addStretch()
        gpu_layout.addWidget(lbl_dot)
        gpu_layout.addWidget(lbl_gpu_name)
        gpu_layout.addStretch()

        self.gpu_box = gpu_box
        self.gpu_dot_label = lbl_dot
        self.gpu_badge_label = lbl_gpu_name
        sidebar_layout.addWidget(gpu_box)

        sidebar_layout.addSpacing(10)

        def _add_sidebar_section(title: str, box: QListWidget) -> None:
            """A small muted title right above its box."""
            section = QVBoxLayout()
            section.setContentsMargins(0, 0, 0, 0)
            section.setSpacing(4)
            lbl = QLabel(title)
            lbl.setObjectName("sidebarSectionLabel")
            section.addWidget(lbl)
            section.addWidget(box)
            sidebar_layout.addLayout(section)

        def _sidebar_list(object_name: str) -> QListWidget:
            lst = QListWidget()
            lst.setObjectName(object_name)
            lst.setItemDelegate(ModeItemDelegate(lst))
            lst.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            lst.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            lst.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            lst.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            return lst

        # Search: the scan modes (one is always the selected mode)
        self.sidebar_modes = _sidebar_list("sidebarModes")

        item_exact = QListWidgetItem("📁 Duplicate Files")
        item_exact.setData(Qt.ItemDataRole.UserRole, ScanMode.EXACT)
        item_exact.setToolTip("Finds 100% identical files using accelerated xxHash.")
        item_exact.setSizeHint(QSize(230, 40))

        item_images = QListWidgetItem("🖼️ Similar Images")
        item_images.setData(Qt.ItemDataRole.UserRole, ScanMode.IMAGES)
        item_images.setToolTip("Finds identical or similar images using GPU Tensor Cores.")
        item_images.setSizeHint(QSize(230, 40))

        item_videos = QListWidgetItem("🎬 Similar Videos")
        item_videos.setData(Qt.ItemDataRole.UserRole, ScanMode.VIDEOS)
        item_videos.setToolTip("Finds similar videos using GPU-accelerated decoding and temporal matching.")
        item_videos.setSizeHint(QSize(230, 40))

        # Full Scan (in Search) and Delete Empty Folders act on click and are never selected: the mode stays
        # highlighted. Rename opens its own view in place of the results, so it stays highlighted while open.
        self.sidebar_tools = _sidebar_list("sidebarTools")

        self.item_full_scan = QListWidgetItem("🔄 Full Scan")
        self.item_full_scan.setToolTip(
            "Runs Duplicate Files, Similar Images and Similar Videos one after another on the\n"
            "Folders to Scan, so every file is analyzed once and saved in the cache.\n"
            "It can take hours on large folders: afterwards, a scan in any mode only reads what changed.\n"
            "Your PC won't go to sleep while it runs."
        )
        self.item_full_scan.setSizeHint(QSize(230, 40))

        self.item_empty_dirs = QListWidgetItem("🧹 Delete Empty Folders")
        self.item_empty_dirs.setToolTip(
            "Finds and deletes empty folders inside the Folders to Scan.\n"
            "Excluded Folders and the folders you added are never touched."
        )
        self.item_empty_dirs.setSizeHint(QSize(230, 40))

        self.sidebar_modes.addItem(item_exact)
        self.sidebar_modes.addItem(item_images)
        self.sidebar_modes.addItem(item_videos)
        self.sidebar_modes.addItem(self.item_full_scan)
        self.sidebar_modes.setCurrentRow(0)
        self.sidebar_modes.currentRowChanged.connect(self._on_mode_changed)
        self.sidebar_modes.itemClicked.connect(self._on_tool_clicked)

        self.item_rename = QListWidgetItem("✏️ Rename")
        self.item_rename.setToolTip(
            "Renames the files in the Folders to Scan: renumbers series without holes, removes text such as\n"
            "old_ and repairs broken names. The grid shows every new name before anything changes."
        )
        self.item_rename.setSizeHint(QSize(230, 40))

        self.sidebar_tools.addItem(self.item_rename)
        self.sidebar_tools.addItem(self.item_empty_dirs)
        self.sidebar_tools.itemClicked.connect(self._on_tool_clicked)

        for lst in (self.sidebar_modes, self.sidebar_tools):
            # 40 px per item + 8 px of frame and padding
            lst.setFixedHeight(40 * lst.count() + 8)

        _add_sidebar_section("Search", self.sidebar_modes)

        # Similarity Parameter Box (for Images & Videos)
        self.container_slider = QFrame()
        self.container_slider.setObjectName("sliderContainer")
        self.container_slider.setStyleSheet(
            "QFrame#sliderContainer { background-color: #202024; border: 1px solid #2e2e33; border-radius: 6px; padding: 6px; }"
            "QFrame#sliderContainer:disabled { background-color: #18181b; border: 1px solid #222226; }"
        )
        slider_box_layout = QVBoxLayout(self.container_slider)
        slider_box_layout.setContentsMargins(6, 6, 6, 6)
        slider_box_layout.setSpacing(6)

        slider_header = QHBoxLayout()
        lbl_sim = QLabel("Similarity Threshold:")
        lbl_sim.setStyleSheet(
            "QLabel { font-size: 11px; color: #a1a1aa; font-weight: 500; border: none; background: transparent; padding: 0; }"
            "QLabel:disabled { color: #52525b; }"
        )
        self.lbl_sim_val = QLabel("85%")
        self.lbl_sim_val.setStyleSheet(
            "QLabel { font-size: 12px; font-weight: bold; color: #38bdf8; border: none; background: transparent; padding: 0; }"
            "QLabel:disabled { color: #52525b; }"
        )
        slider_header.addWidget(lbl_sim)
        slider_header.addStretch()
        slider_header.addWidget(self.lbl_sim_val)
        slider_box_layout.addLayout(slider_header)

        self.slider_sim = QSlider(Qt.Orientation.Horizontal)
        self.slider_sim.setStyleSheet("QSlider { background: transparent; }")
        self.slider_sim.setRange(70, 100)
        self.slider_sim.setValue(85)
        self.slider_sim.valueChanged.connect(lambda v: self.lbl_sim_val.setText(f"{v}%"))
        slider_box_layout.addWidget(self.slider_sim)

        self.container_slider.setVisible(False)
        sidebar_layout.addWidget(self.container_slider)

        sidebar_layout.addSpacing(6)
        _add_sidebar_section("Tools", self.sidebar_tools)

        sidebar_layout.addStretch()

        # Current version: small and muted at the foot of the sidebar (also shown in Help)
        self.lbl_version = QLabel(f"v{__version__}")
        self.lbl_version.setObjectName("sidebarVersion")
        self.lbl_version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_version.setStyleSheet("color: #71717a; font-size: 11px; background: transparent;")
        self.lbl_version.setToolTip(f"DupeClean {__version__}")
        sidebar_layout.addWidget(self.lbl_version)

        self.sidebar_widget = sidebar_widget
        main_h_layout.addWidget(self.sidebar_widget)

        # -------------------------------------------------------------
        # 2. Main Panel (Controls, Results Table and Folders)
        # -------------------------------------------------------------
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(15, 15, 15, 15)
        right_layout.setSpacing(10)

        # 2.1 Action bar (compact and responsive)
        top_bar_layout = QHBoxLayout()
        top_bar_layout.setContentsMargins(0, 0, 0, 0)
        top_bar_layout.setSpacing(8)

        # Unified Action Container (Segmented Card style matching Side Menu)
        actions_container = QFrame()
        actions_container.setObjectName("topActionBarContainer")
        actions_layout = QHBoxLayout(actions_container)
        actions_layout.setContentsMargins(3, 3, 3, 3)
        actions_layout.setSpacing(2)

        self.btn_scan = QPushButton("🔍 Scan")
        self.btn_scan.clicked.connect(self._start_scan)

        self.btn_stop = QPushButton("🛑 Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_scan)

        actions_layout.addWidget(self.btn_scan)
        actions_layout.addWidget(self.btn_stop)

        # Selection Dropdown Menu
        self.btn_select_menu = QPushButton("📋 Select")
        menu_select = QMenu(self)
        menu_select.addAction("Select Duplicates (Smart)", lambda: self.results_widget.select_smart_duplicates())
        menu_select.addSeparator()
        menu_select.addAction("Select Smaller Files", lambda: self.results_widget.select_custom("except_biggest_size"))
        menu_select.addAction("Select Larger Files", lambda: self.results_widget.select_custom("except_smallest_size"))
        menu_select.addSeparator()
        menu_select.addAction("Select Oldest", lambda: self.results_widget.select_custom("except_newest"))
        menu_select.addAction("Select Newest", lambda: self.results_widget.select_custom("except_oldest"))
        menu_select.addSeparator()
        menu_select.addAction("Select Longest Path", lambda: self.results_widget.select_custom("except_shortest_path"))
        menu_select.addAction("Select Shortest Path", lambda: self.results_widget.select_custom("except_longest_path"))
        menu_select.addSeparator()
        self.act_select_worse = menu_select.addAction("Select Worse Versions", self._select_worse_versions)
        self.act_select_worse.setToolTip(
            "Similar Images: selects every copy that has a better version of the same photo in its group\n"
            "(more pixels or, at the same size, a larger file). Use Replace to copy the better version over it."
        )
        menu_select.setToolTipsVisible(True)
        menu_select.addSeparator()
        menu_select.addAction("Invert Selection in Group", lambda: self.results_widget.select_custom("invert_in_group"))
        menu_select.addAction("Invert All", lambda: self.results_widget.invert_all())
        menu_select.addSeparator()
        menu_select.addAction("Unselect All", lambda: self.results_widget.unselect_all())
        menu_select.addAction("Select All", lambda: self.results_widget.select_all())
        menu_select.addSeparator()
        menu_select.addAction("Expand All Groups", lambda: self.results_widget.expand_all())
        menu_select.addAction("Collapse All Groups", lambda: self.results_widget.collapse_all())
        self.btn_select_menu.setMenu(menu_select)

        # Action Buttons (Start disabled until the user checks at least 1 file)
        self.btn_move = QPushButton("📁 Move")
        self.btn_move.setToolTip("Moves selected files to another folder.")
        self.btn_move.setEnabled(False)
        self.btn_move.clicked.connect(self._move_selected_files)

        self.btn_replace = QPushButton("⬆️ Replace")
        self.btn_replace.setToolTip(
            "Similar Images: replaces each selected file with the best version of the same photo in its group.\n"
            "It keeps its name, folder and dates; the replaced file goes to the Recycle Bin."
        )
        self.btn_replace.setEnabled(False)
        self.btn_replace.clicked.connect(self._replace_with_best)

        self.btn_delete_trash = QPushButton("🗑️ Trash")
        self.btn_delete_trash.setToolTip("Sends selected files to the Windows Recycle Bin.")
        self.btn_delete_trash.setEnabled(False)
        self.btn_delete_trash.clicked.connect(self._delete_selected_to_trash)

        self.btn_delete_perm = QPushButton("❌ Delete")
        self.btn_delete_perm.setToolTip("Permanently deletes selected files from disk.")
        self.btn_delete_perm.setEnabled(False)
        self.btn_delete_perm.clicked.connect(self._delete_selected_permanently)

        self.btn_save = QPushButton("💾 Save")
        self.btn_save.setToolTip("Exports duplicate list to a text file.")
        self.btn_save.clicked.connect(self._export_results)

        actions_layout.addWidget(self.btn_select_menu)
        actions_layout.addWidget(self.btn_move)
        actions_layout.addWidget(self.btn_replace)
        actions_layout.addWidget(self.btn_delete_trash)
        actions_layout.addWidget(self.btn_delete_perm)
        actions_layout.addWidget(self.btn_save)

        # Circular "More" (⋯) menu and Help (?) buttons at the far right INSIDE the same action bar card.
        # Rarely used maintenance actions live in the ⋯ menu, away from the everyday controls.
        actions_layout.addStretch()
        # "Update to X" pill: hidden until a newer release is found (see ui.update_controller)
        self.btn_update = QPushButton()
        actions_layout.addWidget(self.btn_update, 0, Qt.AlignmentFlag.AlignVCenter)
        actions_layout.addSpacing(6)
        self.btn_more = QPushButton("•••")
        self.btn_more.setObjectName("helpButton")
        self.btn_more.setProperty("moreMenu", True)
        self.btn_more.setFixedSize(28, 28)
        self.btn_more.setToolTip("More options")
        self.btn_more.setCursor(Qt.CursorShape.PointingHandCursor)
        menu_more = QMenu(self)
        self.act_check_updates = menu_more.addAction("Check for Updates", lambda: self._updates.check(manual=True))
        self.act_check_updates_startup = menu_more.addAction("Check for Updates at Startup")
        self.act_check_updates_startup.setCheckable(True)
        self.act_check_updates_startup.setChecked(UpdateController.check_on_startup_enabled())
        self.act_check_updates_startup.toggled.connect(UpdateController.set_check_on_startup)
        menu_more.addSeparator()
        self.act_clear_cache = menu_more.addAction("Clear Cache…", self._clear_cache_prompt)
        self.act_clear_cache.setToolTip("Deletes all saved hashes and embeddings; the next scan recomputes everything.")
        self._menu_more = menu_more
        self.btn_more.clicked.connect(self._show_more_menu)
        actions_layout.addWidget(self.btn_more, 0, Qt.AlignmentFlag.AlignVCenter)
        actions_layout.addSpacing(4)

        self.btn_help = QPushButton("?")
        self.btn_help.setObjectName("helpButton")
        self.btn_help.setFixedSize(28, 28)
        self.btn_help.setToolTip("Help & Technical Documentation")
        self.btn_help.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_help.clicked.connect(self._open_help_dialog)
        actions_layout.addWidget(self.btn_help, 0, Qt.AlignmentFlag.AlignVCenter)
        actions_layout.addSpacing(6)

        top_bar_layout.addWidget(actions_container, 1)

        right_layout.addLayout(top_bar_layout)

        # 2.2 Vertical splitter: results + preview (top) and folders (bottom)
        self.v_splitter = QSplitter(Qt.Orientation.Vertical)

        # Horizontal splitter on top: results table (left) and preview (right)
        self.h_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.h_splitter.setChildrenCollapsible(True)

        # Results table, or the Rename tool in its place
        self.center_stack = QStackedWidget()
        self.results_widget = ResultsWidget()
        self.results_widget.selection_changed.connect(self._on_selection_changed)
        self.results_widget.selection_progress.connect(self._on_operation_progress)
        self.results_widget.status_message.connect(self._on_status_message)
        self.results_widget.file_selected.connect(self._on_file_selected)
        self.rename_panel = RenamePanel()
        self.center_stack.addWidget(self.results_widget)
        self.center_stack.addWidget(self.rename_panel)
        self.h_splitter.addWidget(self.center_stack)
        self.rename_list_worker: Optional[RenameListWorker] = None
        self.rename_apply_worker: Optional[RenameApplyWorker] = None
        self.best_worker: Optional[BestVersionWorker] = None
        self.rename_panel.rename_requested.connect(self._rename_files)
        self.rename_panel.undo_requested.connect(self._undo_last_rename)

        # Side Preview Panel (Starts hidden until a photo/video file is clicked)
        self.preview_panel = PreviewPanel()
        self.preview_panel.setVisible(False)
        self.h_splitter.addWidget(self.preview_panel)
        self.h_splitter.setSizes([750, 320])

        self.v_splitter.addWidget(self.h_splitter)

        # Folders Panel (Included with Ref and Excluded) - BOTTOM
        self.folder_panel = FolderPanel()
        self.folder_panel.folders_cleared.connect(self._on_folders_cleared)
        self.folder_panel.folders_changed.connect(self._on_folders_changed)
        self.v_splitter.addWidget(self.folder_panel)

        self.v_splitter.setSizes([520, 240])
        right_layout.addWidget(self.v_splitter)

        # 2.3 Status Bar, Telemetry and Progress (Two Stages)
        status_container = QVBoxLayout()
        status_container.setSpacing(6)
        status_container.setContentsMargins(0, 4, 0, 0)

        # Stages widget with 2-row grid (Current Stage and All Stages)
        self.stage_widget = QWidget()
        stage_layout = QGridLayout(self.stage_widget)
        stage_layout.setContentsMargins(0, 0, 0, 0)
        stage_layout.setSpacing(6)

        # Row 1: current stage
        self.lbl_stage_current = QLabel("Current Stage:")
        self.lbl_stage_current.setStyleSheet("color: #a1a1aa; font-size: 11px; font-weight: 500;")
        self.lbl_stage_current.setMinimumWidth(84)

        self.progress_current = SmoothProgressBar()
        self.progress_current.setObjectName("progCurrent")
        self.progress_current.setFixedHeight(8)
        self.progress_current.setTextVisible(False)
        self.progress_current.setRange(0, 100)
        self.progress_current.setValue(0)

        self.lbl_pct_current = QLabel("0%")
        self.lbl_pct_current.setStyleSheet("color: #38bdf8; font-size: 11px; font-family: 'Consolas', monospace;")
        self.lbl_pct_current.setFixedWidth(40)
        self.lbl_pct_current.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        stage_layout.addWidget(self.lbl_stage_current, 0, 0)
        stage_layout.addWidget(self.progress_current, 0, 1)
        stage_layout.addWidget(self.lbl_pct_current, 0, 2)

        # Row 2: all stages
        self.lbl_stage_all = QLabel("All Stages:")
        self.lbl_stage_all.setStyleSheet("color: #a1a1aa; font-size: 11px; font-weight: 500;")
        self.lbl_stage_all.setMinimumWidth(84)

        self.progress_all = SmoothProgressBar()
        self.progress_all.setObjectName("progAll")
        self.progress_all.setFixedHeight(8)
        self.progress_all.setTextVisible(False)
        self.progress_all.setRange(0, 100)
        self.progress_all.setValue(0)

        self.lbl_pct_all = QLabel("0%")
        self.lbl_pct_all.setStyleSheet("color: #38bdf8; font-size: 11px; font-family: 'Consolas', monospace;")
        self.lbl_pct_all.setFixedWidth(40)
        self.lbl_pct_all.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        stage_layout.addWidget(self.lbl_stage_all, 1, 0)
        stage_layout.addWidget(self.progress_all, 1, 1)
        stage_layout.addWidget(self.lbl_pct_all, 1, 2)

        # progress_bar is an alias of progress_all, kept for backward compatibility
        self.progress_bar = self.progress_all

        # Retain 2-row height across hidden/single-stage states so the bottom splitter never jumps
        for widget in (self.stage_widget, self.lbl_stage_all, self.progress_all, self.lbl_pct_all):
            sp = widget.sizePolicy()
            sp.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(sp)
        self.stage_widget.setFixedHeight(self.stage_widget.sizeHint().height())
        self.stage_widget.setVisible(False)

        # Row 3: Status info
        self.lbl_status = QLabel("Ready to scan. Add folders above.")
        self.lbl_status.setStyleSheet("color: #a1a1aa;")
        self.lbl_status.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.lbl_status.setMinimumWidth(0)

        status_container.addWidget(self.stage_widget)
        status_container.addWidget(self.lbl_status)

        right_layout.addLayout(status_container)

        main_h_layout.addWidget(right_panel)

        # Floating arrow toggle embedded directly on the vertical divider line (no pill box)
        self.btn_toggle_sidebar = QPushButton("‹", central_widget)
        self.btn_toggle_sidebar.setObjectName("btnToggleSidebar")
        self.btn_toggle_sidebar.setFixedSize(18, 40)
        self.btn_toggle_sidebar.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_toggle_sidebar.setToolTip("Collapse sidebar")
        self.btn_toggle_sidebar.setStyleSheet(
            "QPushButton#btnToggleSidebar { background-color: transparent; border: none; "
            "color: #71717a; font-size: 22px; font-weight: bold; padding: 0px 0px 3px 0px; text-align: center; }"
            "QPushButton#btnToggleSidebar:hover { background-color: transparent; border: none; color: #38bdf8; }"
            "QPushButton#btnToggleSidebar:pressed { background-color: transparent; border: none; color: #0284c7; }"
        )
        self.btn_toggle_sidebar.clicked.connect(self._toggle_sidebar)
        self.btn_toggle_sidebar.raise_()
        self._position_sidebar_toggle()

    def _position_sidebar_toggle(self):
        """Keep the sidebar toggle pill vertically centered on the panel divider (or left edge when collapsed)."""
        if not hasattr(self, "btn_toggle_sidebar") or not hasattr(self, "_central_widget"):
            return
        w = self.btn_toggle_sidebar.width()
        h = self.btn_toggle_sidebar.height()
        ch = self._central_widget.height()
        y = max(0, (ch - h) // 2)
        if self._sidebar_collapsed:
            x = 0
        else:
            x = max(0, self.sidebar_widget.width() - (w // 2))
        self.btn_toggle_sidebar.move(x, y)
        self.btn_toggle_sidebar.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_sidebar_toggle()

    def showEvent(self, event):
        super().showEvent(event)
        self._position_sidebar_toggle()

    def _toggle_sidebar(self):
        """Toggle visibility of the left sidebar and persist preference."""
        self._set_sidebar_collapsed(not self._sidebar_collapsed, persist=True)

    def _set_sidebar_collapsed(self, collapsed: bool, persist: bool = True):
        """Collapse or expand the left sidebar, updating handle icon and minimum window width."""
        self._sidebar_collapsed = bool(collapsed)
        self.sidebar_widget.setVisible(not self._sidebar_collapsed)
        if self._sidebar_collapsed:
            self.btn_toggle_sidebar.setText("›")
            self.btn_toggle_sidebar.setToolTip("Expand sidebar")
            self.setMinimumSize(680, 560)
        else:
            self.btn_toggle_sidebar.setText("‹")
            self.btn_toggle_sidebar.setToolTip("Collapse sidebar")
            self.setMinimumSize(900, 560)
        self._position_sidebar_toggle()
        if persist:
            try:
                CacheManager().save_setting("sidebar_collapsed", self._sidebar_collapsed)
            except Exception:
                pass

    @Slot(int)
    def _on_mode_changed(self, row: int):
        item = self.sidebar_modes.item(row)
        if not item:
            return
        if self.is_rename_view() and isinstance(item.data(Qt.ItemDataRole.UserRole), ScanMode):
            self._exit_rename_view()

        new_mode = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(new_mode, ScanMode):
            # Full Scan: keep the current mode highlighted
            self._select_mode_row(self.current_mode)
            return
        if new_mode == self.current_mode:
            return

        self.current_mode = new_mode
        self.folder_panel.reset_folder_counts()

        # Show the sensitivity slider only in the visual modes
        self.container_slider.setVisible(self.current_mode in (ScanMode.IMAGES, ScanMode.VIDEOS))
        # Keeps the grid and status bar 100% intact, with zero response time (0 ms).

    def _select_mode_row(self, mode: ScanMode):
        for row in range(self.sidebar_modes.count()):
            if self.sidebar_modes.item(row).data(Qt.ItemDataRole.UserRole) == mode:
                self.sidebar_modes.blockSignals(True)
                self.sidebar_modes.setCurrentRow(row)
                self.sidebar_modes.blockSignals(False)
                return

    @Slot(object)
    def _on_file_selected(self, file_rec: Optional[FileRecord]):
        """Update the preview panel when the user single-clicks a photo or video file."""
        if file_rec is not None and file_rec.path.exists():
            ext = file_rec.ext.lower()
            if ext in IMAGE_EXTENSIONS or ext in VIDEO_EXTENSIONS:
                if not self.preview_panel.isVisible():
                    self.preview_panel.setVisible(True)
                    sizes = self.h_splitter.sizes()
                    if len(sizes) == 2 and sizes[1] < 120:
                        total_w = sum(sizes) if sum(sizes) > 0 else 1000
                        self.h_splitter.setSizes([int(total_w * 0.68), int(total_w * 0.32)])
                self.preview_panel.load_file(file_rec)
                return

        # If a header or non-multimedia file was clicked, collapse the panel
        self.preview_panel.clear()
        self.preview_panel.setVisible(False)

    def _sync_controls_state(self, busy: Optional[bool] = None):
        """Synchronize all button enabled states with execution, folders, and results state (KISS)."""
        if busy is not None:
            self._is_busy = busy
        is_busy = bool(
            getattr(self, "_is_busy", False)
            or (self.worker and self.worker.isRunning())
            or (getattr(self, "file_worker", None) and self.file_worker.isRunning())
            or (getattr(self, "cache_worker", None) and self.cache_worker.isRunning())
            or (getattr(self, "empty_dir_worker", None) and self.empty_dir_worker.isRunning())
            or (getattr(self, "rename_list_worker", None) and self.rename_list_worker.isRunning())
            or (getattr(self, "rename_apply_worker", None) and self.rename_apply_worker.isRunning())
            or (getattr(self, "best_worker", None) and self.best_worker.isRunning())
        )
        has_folders = self.folder_panel.table_included.rowCount() > 0
        has_results = bool(getattr(self.results_widget, "groups", None))
        has_sel = self.results_widget.has_selected_files()

        self.btn_scan.setEnabled(has_folders and not is_busy)
        self.btn_stop.setEnabled(is_busy)
        self.act_clear_cache.setEnabled(not is_busy)
        self.act_check_updates.setEnabled(not is_busy)
        self.btn_update.setEnabled(not is_busy)
        self.sidebar_modes.setEnabled(not is_busy)
        self.sidebar_tools.setEnabled(not is_busy)
        # Tools need folders to work on; non-selectable, they act on click
        tool_flags = Qt.ItemFlag.ItemIsEnabled if has_folders else Qt.ItemFlag.NoItemFlags
        for tool_item in (self.item_full_scan, self.item_empty_dirs):
            if tool_item.flags() != tool_flags:
                tool_item.setFlags(tool_flags)
        # Rename can be opened without folders (it then asks for some); selectable to show it is open
        rename_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if self.item_rename.flags() != rename_flags:
            self.item_rename.setFlags(rename_flags)
        self.rename_panel.setEnabled(not is_busy)
        self.slider_sim.setEnabled(not is_busy)
        self.folder_panel.setEnabled(not is_busy)
        self.btn_select_menu.setEnabled(has_results and not is_busy)
        self.btn_save.setEnabled(has_results and not is_busy)
        self.btn_move.setEnabled(has_sel and not is_busy)
        self.btn_replace.setEnabled(has_sel and not is_busy and self._results_are_images())
        self.btn_delete_trash.setEnabled(has_sel and not is_busy)
        self.btn_delete_perm.setEnabled(has_sel and not is_busy)

    def _set_scanning_state(self, scanning: bool):
        """Enables/disables UI controls based on scan execution state (KISS)."""
        self._sync_controls_state(busy=scanning)

    def _set_action_busy_state(self, busy: bool):
        """Enables/disables UI controls while a background file action (trash/delete/move) is running."""
        self._sync_controls_state(busy=busy)

    @Slot(str, int, int)
    def _on_operation_progress(self, title: str, current: int, total: int):
        """Update stage bars and percentage for batch operations while preserving visual consistency."""
        if total > 0 and current <= total:
            self.stage_widget.setVisible(True)
            fraction = min(1.0, max(0.0, current / total))
            pct = 100 if current >= total else min(99, int(fraction * 100))

            is_scan_mount = title == "Loading results" and getattr(self, "_is_scan_mounting", False)
            display_title = title
            display_total_stages = getattr(self, "total_stages", 3) + 1
            if is_scan_mount:
                # Preserve strict scan visual consistency:
                # Top bar: 'Current Stage:' advances from 0% to 100% of assembly
                # Bottom bar: 'All Stages:' advances proportionally from previous stages to 100%
                # Bottom row: 'Stage N/N: Loading results (X/Y)...'
                display_title = "Loading results"
                self.lbl_stage_current.setText("Current Stage:")
                self.lbl_stage_all.setVisible(True)
                self.progress_all.setVisible(True)
                self.lbl_pct_all.setVisible(True)

                total_stages = getattr(self, "total_stages", 3)
                base_pct = (total_stages / display_total_stages) * 100.0
                stage_weight = (1.0 / display_total_stages) * 100.0
                if current >= total:
                    overall_pct = 100
                else:
                    overall_pct = min(99, int(base_pct + fraction * stage_weight))

                if self.progress_all.maximum() != 100 or self.progress_all.minimum() != 0:
                    self.progress_all.setRange(0, 100)
                self.progress_all.setValue(overall_pct)
                self.lbl_pct_all.setText(f"{overall_pct}%")
            else:
                self.lbl_stage_all.setVisible(False)
                self.progress_all.setVisible(False)
                self.lbl_pct_all.setVisible(False)

                # Map to concise titles that never truncate in the top bar
                stage_label_map = {
                    "delete": "Deleting... ",
                    "Permanently deleting": "Deleting... ",
                    "Deleting": "Deleting... ",
                    "trash": "Recycling... ",
                    "Moving to Recycle Bin": "Recycling... ",
                    "Recycling": "Recycling... ",
                    "move": "Moving... ",
                    "Moving files": "Moving... ",
                    "Moving": "Moving... ",
                    "Selecting smart duplicates": "Selecting... ",
                    "Applying selection rule": "Selecting... ",
                    "Inverting selection": "Inverting... ",
                    "Selecting all duplicates": "Selecting... ",
                    "Unselecting all": "Unselecting... ",
                }
                display_title = stage_label_map.get(title, title)
                if not (display_title.endswith("...") or display_title.endswith("... ") or display_title.endswith(":")):
                    display_title = f"{display_title}:"
                self.lbl_stage_current.setText(display_title)

            if self.progress_current.maximum() != 100 or self.progress_current.minimum() != 0:
                self.progress_current.setRange(0, 100)
            self.progress_current.setValue(pct)
            self.lbl_pct_current.setText(f"{pct}%")
            if is_scan_mount:
                self.lbl_status.setText(
                    f"Stage {display_total_stages}/{display_total_stages}: Loading results ({current:,}/{total:,})..."
                )
            else:
                clean_title = display_title.rstrip(". :")
                self.lbl_status.setText(f"{clean_title} ({current:,}/{total:,})...")
        else:
            self.lbl_stage_all.setVisible(True)
            self.progress_all.setVisible(True)
            self.lbl_pct_all.setVisible(True)
            self.stage_widget.setVisible(False)
            self.lbl_stage_current.setText("Current Stage:")
            self.lbl_pct_current.setText("0%")
            self.progress_current.setRange(0, 100)
            self.progress_current.setValue(0)
            self.lbl_pct_all.setText("0%")
            self.progress_all.setRange(0, 100)
            self.progress_all.setValue(0)

    @Slot(int, "qint64")
    def _on_selection_changed(self, count: int, total_bytes: int):
        """Dynamically update action buttons and status as files are checked/unchecked."""
        is_busy = bool((self.worker and self.worker.isRunning()) or (getattr(self, 'file_worker', None) and self.file_worker.isRunning()))
        has_sel = (count > 0) and not is_busy
        self.btn_move.setEnabled(has_sel)
        self.btn_replace.setEnabled(has_sel and self._results_are_images())
        self.btn_delete_trash.setEnabled(has_sel)
        self.btn_delete_perm.setEnabled(has_sel)

        if count > 0:
            size_str = format_size(total_bytes)
            self.btn_move.setText(f"📁 Move ({count})")
            self.btn_replace.setText(f"⬆️ Replace ({count})")
            self.btn_delete_trash.setText(f"🗑️ Trash ({count})")
            self.btn_delete_perm.setText(f"❌ Delete ({count})")
            self.lbl_status.setText(f"Selected: {count} duplicate file(s) ({size_str}) ready for action.")
        else:
            self.btn_move.setText("📁 Move")
            self.btn_replace.setText("⬆️ Replace")
            self.btn_delete_trash.setText("🗑️ Trash")
            self.btn_delete_perm.setText("❌ Delete")
            if not getattr(self, "_is_scan_mounting", False) and self.results_widget.groups and not is_busy:
                self.lbl_status.setText("0 duplicate file(s) selected.")

    @Slot(str)
    def _on_status_message(self, msg: str):
        """Show temporary messages in the status bar during synchronous operations (e.g., column sorting)."""
        if msg:
            if not getattr(self, "_saved_status_text", None):
                self._saved_status_text = self.lbl_status.text()
            self.lbl_status.setText(msg)
        else:
            if getattr(self, "_saved_status_text", None):
                self.lbl_status.setText(self._saved_status_text)
                self._saved_status_text = ""

    @Slot()
    def _on_folders_cleared(self):
        """When all scan sources are removed, clear the duplicate grid, close preview, and reset status."""
        if self.worker and self.worker.isRunning():
            return
        self._stop_maintenance_worker()

        self.results_widget.clear()
        self.rename_panel.clear()
        if hasattr(self, "preview_panel"):
            self.preview_panel.clear()
            self.preview_panel.setVisible(False)
        self._sync_controls_state()

        self.lbl_status.setText("Ready to scan. Add folders above.")

        # Save the cleared folder list to the local database
        try:
            cache = CacheManager()
            cache.save_setting("saved_folders", self.folder_panel.export_state())
        except Exception:
            pass

    def _show_more_menu(self):
        """Open the ⋯ menu below its button, right-aligned so it opens inward instead of past the window edge."""
        menu, btn = self._menu_more, self.btn_more
        width = menu.sizeHint().width()
        pos = btn.mapToGlobal(QPoint(btn.width() - width, btn.height() + 4))
        menu.popup(pos)

    def _clear_cache_prompt(self):
        if (
            (self.worker and self.worker.isRunning())
            or (getattr(self, "file_worker", None) and self.file_worker.isRunning())
            or (getattr(self, "cache_worker", None) and self.cache_worker.isRunning())
        ):
            return

        try:
            cache = CacheManager()
            stats = cache.get_stats()
            db_bytes = sum(
                os.path.getsize(f) for f in (str(cache.db_path), str(cache.db_path) + "-wal") if os.path.exists(f)
            )
        except Exception:
            stats, db_bytes = None, 0

        if stats is not None:
            counts = [
                (stats.get("exact_count", 0), "File hashes"),
                (stats.get("images_count", 0), "Image signatures"),
                (stats.get("videos_count", 0), "Video signatures"),
            ]
            if not any(n for n, _ in counts):
                QMessageBox.information(self, "Clear Cache", "The cache is already empty.")
                return
            lines = [f"{label}: <b>{n:,}</b>" for n, label in counts if n]
            lines.append(f"Database size: <b>{format_size(db_bytes)}</b>")
            details = "<p>" + "<br>".join(lines) + "</p>"
        else:
            details = ""

        box = self._build_confirm_dialog(
            title="Clear Cache",
            message=(
                "<b>Delete all saved hashes and embeddings?</b>"
                f"{details}"
                "<p>The cache is what makes rescans fast: the next scan of each folder will read and "
                "recompute every file again, which can take hours on large libraries or network drives.</p>"
                "<p>There's usually no need to do this. DupeClean cleans up deleted and moved files on its own. "
                "Your folder lists and preferences won't be affected.</p>"
            ),
        )
        if box.exec() == QMessageBox.StandardButton.Yes:
            self._execute_cache_clear()

    def _stop_maintenance_worker(self):
        """Abort any background post-scan cache pruning before starting a new scan, clear, or closing."""
        mw = getattr(self, "_maintenance_worker", None)
        if mw and mw.isRunning():
            mw.requestInterruption()
            mw.wait(2000)
        self._maintenance_worker = None

    def _start_maintenance_worker(self, worker: Optional[ScanWorker]):
        """Start post-scan orphan pruning and WAL checkpoint in background without locking UI controls."""
        if not worker:
            return
        if isinstance(worker, FullScanWorker):
            records_by_mode = worker.records_by_mode
        else:
            records = getattr(worker, "last_scanned_records", None)
            if records is None:
                return
            records_by_mode = [(worker.mode, records)]
        if not records_by_mode:
            return
        self._stop_maintenance_worker()
        mw = CacheMaintenanceWorker(
            scan_paths=worker.scan_paths,
            excluded_paths=worker.excluded_paths,
            records_by_mode=records_by_mode,
            parent=self,
        )
        mw.finished.connect(lambda: setattr(self, "_maintenance_worker", None) if self._maintenance_worker is mw else None)
        self._maintenance_worker = mw
        mw.start()

    def _execute_cache_clear(self):
        if getattr(self, "cache_worker", None) and self.cache_worker.isRunning():
            return
        self._stop_maintenance_worker()
        self.act_clear_cache.setEnabled(False)
        self.lbl_status.setText("Clearing cache...")

        self.cache_worker = CacheClearWorker(parent=self)

        def _on_finished(success: bool, error_msg: str):
            self.cache_worker = None
            self._sync_controls_state()
            if success:
                self.lbl_status.setText("Cache cleared. The next scan will recompute all files.")
            else:
                self.lbl_status.setText("Could not clear cache.")
                QMessageBox.critical(self, "Error Clearing Cache", f"Could not clear cache:\n{error_msg}")

        self.cache_worker.finished_clear.connect(_on_finished)
        self.cache_worker.start()
        self._sync_controls_state()

    # ------------------------------------------------------------------
    # Tools: Delete Empty Folders
    # ------------------------------------------------------------------
    def _on_tool_clicked(self, item: QListWidgetItem):
        if not item.flags() & Qt.ItemFlag.ItemIsEnabled:
            return
        if item is self.item_rename:
            self._enter_rename_view()
            return
        if isinstance(item.data(Qt.ItemDataRole.UserRole), ScanMode):
            # Clicking the current mode (no row change) also leaves the Rename view
            if self.is_rename_view():
                self._exit_rename_view()
            return
        if item is self.item_empty_dirs:
            self._find_empty_folders()
        elif item is self.item_full_scan:
            if self.is_rename_view():
                self._exit_rename_view()
            self._select_mode_row(self.current_mode)
            self._start_full_scan()

    def _show_indeterminate_progress(self, title: str):
        self.stage_widget.setVisible(True)
        self.lbl_stage_current.setText(title)
        self.lbl_stage_all.setVisible(False)
        self.progress_all.setVisible(False)
        self.lbl_pct_all.setVisible(False)
        self.progress_current.setRange(0, 0)
        self.lbl_pct_current.setText("...")

    def _find_empty_folders(self):
        if self._has_running_operation() or self._is_busy:
            return
        roots = [sp.path for sp in self.folder_panel.get_scan_paths()]
        if not roots:
            return
        excluded = self.folder_panel.get_excluded_paths()
        self._sync_controls_state(busy=True)
        self._show_indeterminate_progress("Searching... ")
        self.lbl_status.setText("Looking for empty folders...")

        worker = EmptyFolderWorker(roots, excluded, parent=self)
        worker.progress.connect(self._on_empty_folder_progress)
        worker.found.connect(self._on_empty_folders_found)
        worker.finished.connect(self._on_empty_folder_worker_done)
        self.empty_dir_worker = worker
        worker.start()

    @Slot(str, "qint64", "qint64")
    def _on_empty_folder_progress(self, msg: str, current: int, total: int):
        if total > 0:
            self._on_operation_progress("Deleting... ", current, total)
        self.lbl_status.setText(msg)

    @Slot()
    def _on_empty_folder_worker_done(self):
        """Runs after every EmptyFolderWorker; only a search stopped before reporting is still current here."""
        worker = self.sender()
        if worker is not None and worker is self.empty_dir_worker:
            self.empty_dir_worker = None
            self._on_operation_progress("", 0, 0)
            self.lbl_status.setText("Search for empty folders stopped.")
        self._sync_controls_state(busy=False)

    @Slot(list)
    def _on_empty_folders_found(self, paths: List[str]):
        self.empty_dir_worker = None
        self._on_operation_progress("", 0, 0)
        self._sync_controls_state(busy=False)
        if not paths:
            self.lbl_status.setText("No empty folders found.")
            return
        if getattr(self, "_close_pending", False):
            return

        count = len(paths)
        folder_word = "folder" if count == 1 else "folders"
        message = (
            f"Found <b>{count:,}</b> empty {folder_word} in the Folders to Scan."
            f"<br><br>Confirm Deletion? Folders in the Excluded Folders list are never touched."
            f"<br><br>This action cannot be undone!"
        )
        msg_box = self._build_confirm_dialog(title="Delete Empty Folders?", message=message)
        if msg_box.exec() != QMessageBox.StandardButton.Yes:
            self.lbl_status.setText(f"{count:,} empty {folder_word} found. Nothing was deleted.")
            return

        self._sync_controls_state(busy=True)
        self._on_operation_progress("Deleting... ", 0, count)
        worker = EmptyFolderWorker([], [], to_remove=paths, parent=self)
        worker.progress.connect(self._on_empty_folder_progress)
        worker.removed.connect(self._on_empty_folders_removed)
        worker.finished.connect(self._on_empty_folder_worker_done)
        self.empty_dir_worker = worker
        worker.start()

    @Slot(list, list)
    def _on_empty_folders_removed(self, removed: List[str], errors: List[str]):
        self.empty_dir_worker = None
        self._on_operation_progress("", 0, 0)
        self._sync_controls_state(busy=False)
        folder_word = "folder" if len(removed) == 1 else "folders"
        status = f"{len(removed):,} empty {folder_word} deleted."
        if removed and self.is_rename_view():
            QTimer.singleShot(0, self._list_files_for_rename)  # the folder names they held are free now
        if errors:
            status += f" {len(errors):,} could not be deleted."
        self.lbl_status.setText(status)
        if errors and not getattr(self, "_close_pending", False):
            QMessageBox.warning(
                self,
                "Completed with Warnings",
                f"{status}\n\n" + "\n".join(errors[:5]),
            )

    # ------------------------------------------------------------------
    # Tools: Rename
    # ------------------------------------------------------------------
    def is_rename_view(self) -> bool:
        return self.center_stack.currentWidget() is self.rename_panel

    def _set_duplicate_actions_visible(self, visible: bool) -> None:
        for btn in (self.btn_select_menu, self.btn_move, self.btn_replace, self.btn_delete_trash, self.btn_delete_perm,
                    self.btn_save):
            btn.setVisible(visible)

    def _enter_rename_view(self) -> None:
        self.sidebar_modes.clearSelection()
        self.sidebar_tools.setCurrentItem(self.item_rename)
        if self.is_rename_view():
            return
        self.center_stack.setCurrentWidget(self.rename_panel)
        self.container_slider.setVisible(False)
        self._set_duplicate_actions_visible(False)
        self.btn_scan.setToolTip("Lists the files of the Folders to Scan to preview their new names.")
        self.preview_panel.clear()
        self.preview_panel.setVisible(False)
        self._refresh_undo_rename()
        if not self.rename_panel.has_listing() and self.folder_panel.get_scan_paths():
            self._list_files_for_rename()
        elif not self.folder_panel.get_scan_paths():
            self.lbl_status.setText("Add the folders whose files you want to rename.")

    def _exit_rename_view(self) -> None:
        self.sidebar_tools.clearSelection()
        self.sidebar_tools.setCurrentItem(None)
        self.center_stack.setCurrentWidget(self.results_widget)
        self._set_duplicate_actions_visible(True)
        self.btn_scan.setToolTip("")
        self.container_slider.setVisible(self.current_mode in (ScanMode.IMAGES, ScanMode.VIDEOS))
        self._select_mode_row(self.current_mode)
        self._sync_controls_state()

    def _on_folders_changed(self, _count: int = 0) -> None:
        self._sync_controls_state()
        if self.is_rename_view() and not self._has_running_operation():
            if self.folder_panel.get_scan_paths():
                self._list_files_for_rename()
            else:
                self.rename_panel.clear()

    def _list_files_for_rename(self) -> None:
        if self._has_running_operation() or self._is_busy:
            return
        scan_paths = self.folder_panel.get_scan_paths()
        if not scan_paths:
            return
        self._sync_controls_state(busy=True)
        self._show_indeterminate_progress("Listing... ")
        self.lbl_status.setText("Listing files...")
        worker = RenameListWorker(scan_paths, self.folder_panel.get_excluded_paths(), parent=self)
        worker.progress.connect(self.lbl_status.setText)
        worker.listed.connect(self._on_rename_listed)
        worker.finished.connect(self._on_rename_list_worker_done)
        self.rename_list_worker = worker
        worker.start()

    @Slot(object)
    def _on_rename_listed(self, listing) -> None:
        self.rename_list_worker = None
        self._on_operation_progress("", 0, 0)
        self._sync_controls_state(busy=False)
        if listing is None:
            self.lbl_status.setText("Listing stopped.")
            return
        rename_done = getattr(self, "_rename_done", None)
        self._rename_done = None
        if rename_done and rename_done[0]:
            done, status = rename_done
            self.rename_panel.set_listing(listing, renamed=done, result_text=status)
            self.lbl_status.setText(status)
            return
        self.rename_panel.set_listing(listing)
        self.lbl_status.setText(
            rename_done[1] if rename_done
            else f"{len(listing.files):,} files listed. Set the rules and check the new names."
        )

    @Slot()
    def _on_rename_list_worker_done(self) -> None:
        worker = self.sender()
        if worker is not None and worker is self.rename_list_worker:
            self.rename_list_worker = None
            self._on_operation_progress("", 0, 0)
        self._sync_controls_state(busy=False)

    @staticmethod
    def _undo_rename_log_path() -> Path:
        return get_default_cache_db_path().parent / UNDO_FILE_NAME

    def _refresh_undo_rename(self) -> None:
        log = load_undo_log(self._undo_rename_log_path())
        self.rename_panel.set_undo_available(len(log["renamed"]) if log else 0)

    def _rename_files(self) -> None:
        if self._has_running_operation() or self._is_busy:
            return
        plan = self.rename_panel.plan()
        moves = moves_from_plan(plan)
        if not moves:
            return
        skipped = sum(1 for e in plan if e.status in (CONFLICT, INVALID))
        count = len(moves)
        file_word = "file" if count == 1 else "files"
        message = f"Rename <b>{count:,}</b> {file_word} as shown in the list?"
        if skipped:
            message += f"<br><br>{skipped:,} with a conflict or an invalid name will keep their names."
        message += "<br><br>You can give them their old names back with <b>Undo Last Rename</b>."
        if self._build_confirm_dialog(title="Rename Files?", message=message, destructive=False).exec() \
                != QMessageBox.StandardButton.Yes:
            return
        self._start_rename_worker(moves, undo=False)

    def _undo_last_rename(self) -> None:
        if self._has_running_operation() or self._is_busy:
            return
        log = load_undo_log(self._undo_rename_log_path())
        if not log:
            self._refresh_undo_rename()
            return
        # No confirmation: undo only puts back names the files had, and its result shows in the grid
        self._start_rename_worker(undo_moves(log["renamed"]), undo=True)

    def _start_rename_worker(self, moves: list, undo: bool) -> None:
        self._sync_controls_state(busy=True)
        self._rename_stage_label = "Undoing... " if undo else "Renaming... "
        self._on_operation_progress(self._rename_stage_label, 0, len(moves))
        worker = RenameApplyWorker(moves, undo=undo, parent=self)
        worker.progress.connect(self._on_rename_apply_progress)
        self._rename_is_undo = undo
        worker.renamed.connect(self._on_files_renamed)
        worker.finished.connect(self._on_rename_apply_worker_done)
        self.rename_apply_worker = worker
        worker.start()

    @Slot(str, "qint64", "qint64")
    def _on_rename_apply_progress(self, msg: str, current: int, total: int) -> None:
        self._on_operation_progress(getattr(self, "_rename_stage_label", "Renaming... "), current, total)
        self.lbl_status.setText(msg)

    @Slot(list, list)
    def _on_files_renamed(self, done: list, errors: list) -> None:
        undo = getattr(self, "_rename_is_undo", False)
        self._on_operation_progress("", 0, 0)
        self.results_widget.rename_files(done)
        self._refresh_undo_rename()
        file_word = "file" if len(done) == 1 else "files"
        status = f"{len(done):,} {file_word} " + ("got their old names back." if undo else "renamed.")
        if errors:
            status += f" {len(errors):,} could not be renamed."
        self.lbl_status.setText(status)
        # Kept for the new listing: after a rename the grid shows the files under their new names; after an
        # undo it shows the preview again, so the same rules can be applied once more without editing them
        self._rename_done = ([] if undo else done, status)
        if errors and not getattr(self, "_close_pending", False):
            QMessageBox.warning(self, "Completed with Warnings", f"{status}\n\n" + "\n".join(errors[:5]))

    @Slot()
    def _on_rename_apply_worker_done(self) -> None:
        worker = self.sender()
        if worker is not None and worker is self.rename_apply_worker:
            self.rename_apply_worker = None
        self._sync_controls_state(busy=False)
        # The names on disk changed: list again so the preview starts from them
        if self.is_rename_view() and not getattr(self, "_close_pending", False):
            QTimer.singleShot(0, self._list_files_for_rename)
        else:
            self._rename_done = None

    def _start_scan(self):
        if self.is_rename_view():
            self._list_files_for_rename()
            return
        scan_paths = self.folder_panel.get_scan_paths()
        if not scan_paths:
            QMessageBox.warning(
                self,
                "No Folders Selected",
                "Please add at least one folder to the scan list before starting."
            )
            return

        self._full_scan_running = False
        total_stages = 3 if self.current_mode == ScanMode.EXACT else 4
        self._prepare_scan_ui(total_stages, display_total_stages=total_stages + 1)

        self.worker = ScanWorker(
            scan_paths=scan_paths,
            excluded_paths=self.folder_panel.get_excluded_paths(),
            mode=self.current_mode,
            similarity_threshold=self._similarity_threshold()
        )
        self.worker.progress_stage.connect(self._on_stage_progress)
        self.worker.folder_counts_ready.connect(self.folder_panel.set_folder_counts)
        self.worker.scan_finished.connect(self._on_scan_finished)
        self.worker.scan_error.connect(self._on_scan_error)
        self.worker.finished.connect(self._finalize_scan_ui)
        self.worker.start()

    def _similarity_threshold(self) -> float:
        # The slider works in whole percents: a pair counts as "X%" when its similarity rounds to X.
        # Without this half-step, 100% demanded a bit-exact 1.0 and missed visually identical
        # re-encodes (JPG vs PNG of the same photo score 99.5-99.95%, shown as "100.0%").
        return (self.slider_sim.value() - 0.5) / 100.0

    def _prepare_scan_ui(self, total_stages: int, display_total_stages: int):
        """Lock the controls, clear old results and show an empty progress area for a new scan."""
        self._set_scanning_state(True)
        self.folder_panel.reset_folder_counts()
        self.results_widget.clear()
        self.preview_panel.clear()
        self.preview_panel.setVisible(False)
        self._was_cancelled = False
        self._is_scan_mounting = False
        reset_scan_error_count()
        self._stage_rate_tracker.reset()
        self.total_stages = total_stages
        self.stage_widget.setVisible(True)
        self.progress_current.setRange(0, 0)
        self.lbl_pct_current.setText("...")
        self.progress_all.setRange(0, 100)
        self.progress_all.setValue(0)
        self.lbl_pct_all.setText("0%")
        self.lbl_status.setText(f"Stage 1/{display_total_stages}: Scanning folders...")

    # ------------------------------------------------------------------
    # Tools: Full Scan (fills the cache of all three modes in one run)
    # ------------------------------------------------------------------
    def _start_full_scan(self):
        if self._has_running_operation() or self._is_busy:
            return
        scan_paths = self.folder_panel.get_scan_paths()
        if not scan_paths:
            return
        self._full_scan_running = True
        self._full_scan_started = time.monotonic()
        # No "Loading results" stage: the run ends with a summary, not a results list
        total = FullScanWorker.TOTAL_STAGES
        self._prepare_scan_ui(total, display_total_stages=total)

        self.worker = FullScanWorker(
            scan_paths=scan_paths,
            excluded_paths=self.folder_panel.get_excluded_paths(),
            similarity_threshold=self._similarity_threshold(),
        )
        self.worker.progress_stage.connect(self._on_stage_progress)
        self.worker.folder_counts_ready.connect(self.folder_panel.set_folder_counts)
        self.worker.full_scan_finished.connect(self._on_full_scan_finished)
        self.worker.scan_error.connect(self._on_scan_error)
        self.worker.finished.connect(self._finalize_scan_ui)
        self.worker.start()

    @staticmethod
    def _format_duration(seconds: float) -> str:
        minutes = int(round(seconds / 60.0))
        if minutes < 1:
            return "less than a minute"
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes:02d}min" if hours else f"{minutes} min"

    @Slot(object)
    def _on_full_scan_finished(self, summary: dict):
        self._was_cancelled = False
        scan_worker = self.worker
        self._set_scanning_state(False)
        self._start_maintenance_worker(scan_worker)

        self.progress_current.setRange(0, 100)
        self.progress_current.setValue(100)
        self.lbl_pct_current.setText("100%")
        self.progress_all.setRange(0, 100)
        self.progress_all.setValue(100)
        self.lbl_pct_all.setText("100%")
        self.stage_widget.setVisible(True)

        def _count(mode: ScanMode, noun: str) -> str:
            n = summary.get(mode, {}).get("files", 0)
            return f"{n:,} {noun}{'' if n == 1 else 's'}"

        elapsed = self._format_duration(time.monotonic() - self._full_scan_started)
        self.lbl_status.setText(
            f"Full Scan completed in {elapsed}: {_count(ScanMode.EXACT, 'file')}, "
            f"{_count(ScanMode.IMAGES, 'image')} and {_count(ScanMode.VIDEOS, 'video')} are in the cache. "
            f"Pick a mode and press Scan to see the duplicates.{self._format_scan_error_suffix()}"
        )

    def _stop_scan(self):
        if self.worker and self.worker.isRunning():
            self._was_cancelled = True
            self.lbl_status.setText("Stopping scan...")
            self.btn_stop.setEnabled(False)
            self.worker.requestInterruption()
        elif getattr(self, "file_worker", None) and self.file_worker.isRunning():
            self.lbl_status.setText("Stopping file action...")
            self.btn_stop.setEnabled(False)
            self.file_worker.requestInterruption()
        elif getattr(self, "empty_dir_worker", None) and self.empty_dir_worker.isRunning():
            self.lbl_status.setText("Stopping...")
            self.btn_stop.setEnabled(False)
            self.empty_dir_worker.requestInterruption()
        elif getattr(self, "rename_list_worker", None) and self.rename_list_worker.isRunning():
            self.lbl_status.setText("Stopping...")
            self.btn_stop.setEnabled(False)
            self.rename_list_worker.requestInterruption()
        elif getattr(self, "best_worker", None) and self.best_worker.isRunning():
            self.lbl_status.setText("Stopping...")
            self.btn_stop.setEnabled(False)
            self.best_worker.requestInterruption()
        elif getattr(self, "rename_apply_worker", None) and self.rename_apply_worker.isRunning():
            self.lbl_status.setText("Stopping rename...")
            self.btn_stop.setEnabled(False)
            self.rename_apply_worker.requestInterruption()
        elif self._updates.is_busy():
            self.lbl_status.setText("Cancelling update...")
            self.btn_stop.setEnabled(False)
            self._updates.cancel()

    def _has_running_operation(self) -> bool:
        """True while a scan, file action or cache clear is still running in its worker thread."""
        return any(
            w is not None and w.isRunning()
            for w in (
                self.worker,
                getattr(self, "file_worker", None),
                getattr(self, "cache_worker", None),
                getattr(self, "empty_dir_worker", None),
                getattr(self, "rename_list_worker", None),
                getattr(self, "rename_apply_worker", None),
                getattr(self, "best_worker", None),
            )
        )

    def _close_when_idle(self):
        """Poll until the stopped operation has wound down, then close the window for real."""
        if self._has_running_operation():
            return
        self._close_poll_timer.stop()
        self.close()

    def closeEvent(self, event):
        """Closing mid-operation behaves like the Stop button: stop gracefully, then close once the worker exits."""
        if self._has_running_operation():
            event.ignore()
            if not getattr(self, "_close_pending", False):
                self._close_pending = True
                self._stop_scan()
                self.lbl_status.setText(f"{self.lbl_status.text()} DupeClean will close when it's done.")
                self._close_poll_timer = QTimer(self)
                self._close_poll_timer.setInterval(100)
                self._close_poll_timer.timeout.connect(self._close_when_idle)
                self._close_poll_timer.start()
            return

        if hasattr(self, "preview_panel"):
            self.preview_panel._worker.stop()

        self._stop_maintenance_worker()
        if hasattr(self, "_updates"):
            self._updates.shutdown()

        # Persist included and excluded folders in database.sqlite before closing
        try:
            cache = CacheManager()
            state = self.folder_panel.export_state()
            cache.save_setting("saved_folders", state)
        except Exception as e:
            print(f"[WARN] Failed to persist folders on close: {e}")

        event.accept()
        app = QApplication.instance()
        if app:
            app.quit()

    @Slot(str, "qint64", "qint64", int, int)
    def _on_stage_progress(self, msg: str, current: int, total: int, stage_num: int, total_stages: int):
        self.total_stages = total_stages

        # Include the final results assembly stage for full consistency with the All Stages bar
        # (the Full Scan has none: it ends with a summary)
        display_total_stages = total_stages + 1 if total_stages > 0 and not self._full_scan_running else total_stages
        if self._full_scan_running:
            # The sidebar highlight follows the mode the Full Scan is running
            self._select_mode_row(FullScanWorker.mode_for_stage(stage_num))
        rate = self._stage_rate_tracker.update(
            stage_num, msg, current, read_bytes=self._read_meter.total_read_bytes()
        )
        rate_suffix = self._stage_rate_tracker.suffix(rate)
        self.lbl_status.setText(f"Stage {stage_num}/{display_total_stages}: {msg}{rate_suffix}")

        # 1. Current Stage Progress
        if total > 0:
            pct_curr = int(min(1.0, current / total) * 100)
            if self.progress_current.maximum() != 100 or self.progress_current.minimum() != 0:
                self.progress_current.setRange(0, 100)
            self.progress_current.setValue(pct_curr)
            self.lbl_pct_current.setText(f"{pct_curr}%")
        else:
            # Smooth indeterminate animation in Stage 1 (no resets or jumps)
            if self.progress_current.maximum() != 0 or self.progress_current.minimum() != 0:
                self.progress_current.setRange(0, 0)
            self.lbl_pct_current.setText("...")

        # 2. Overall progress (all stages)
        if total_stages > 0:
            fraction = min(1.0, max(0.0, current / total)) if total > 0 else 0.0
            overall_pct = int(min(99, max(0, ((stage_num - 1 + fraction) / display_total_stages) * 100)))
            if self.progress_all.maximum() != 100 or self.progress_all.minimum() != 0:
                self.progress_all.setRange(0, 100)
            self.progress_all.setValue(overall_pct)
            self.lbl_pct_all.setText(f"{overall_pct}%")

    @Slot(list)
    def _on_scan_finished(self, groups: List[DuplicateGroup]):
        self._was_cancelled = False

        if groups:
            display_total_stages = getattr(self, "total_stages", 3) + 1
            self.lbl_status.setText(
                f"Stage {display_total_stages}/{display_total_stages}: Loading results ({len(groups):,} duplicate groups)..."
            )
            app = QApplication.instance()
            if app:
                app.processEvents()

        self._is_scan_mounting = bool(groups)
        try:
            self.results_widget.set_results(groups)
        finally:
            self._is_scan_mounting = False

        # Finish scan state only after data is fully assembled
        scan_worker = self.worker
        self._set_scanning_state(False)
        self._start_maintenance_worker(scan_worker)

        # Ensure 100% on both bars upon scan completion for clean visual closure
        self.progress_current.setRange(0, 100)
        self.progress_current.setValue(100)
        self.lbl_pct_current.setText("100%")
        self.progress_all.setRange(0, 100)
        self.progress_all.setValue(100)
        self.lbl_pct_all.setText("100%")
        self.stage_widget.setVisible(True)

        total_files = sum(len(g.files) for g in groups)
        total_reclaim = sum(g.reclaimable_bytes for g in groups)
        reclaim_str = format_size(total_reclaim)
        err_suffix = self._format_scan_error_suffix()

        if groups:
            group_word = "group" if len(groups) == 1 else "groups"
            file_word = "file" if total_files == 1 else "files"
            self.lbl_status.setText(
                f"Scan completed! Found {len(groups)} duplicate {group_word} "
                f"({total_files} {file_word}). Estimated space to free: {reclaim_str}.{err_suffix}"
            )
        else:
            self.lbl_status.setText(f"Scan completed. No duplicates found with current filters.{err_suffix}")

    def _format_scan_error_suffix(self) -> str:
        """Build a concise status-bar notice only when unrecoverable file/image/video errors occurred."""
        err_count = get_scan_error_count()
        if err_count <= 0:
            return ""
        noun = {
            ScanMode.EXACT: "file",
            ScanMode.IMAGES: "image",
            ScanMode.VIDEOS: "video",
        }.get(self.current_mode, "file")
        if self._full_scan_running:
            noun = "file"
        err_word = "error" if err_count == 1 else "errors"
        return f" ({err_count:,} {noun} {err_word} — check logs/error.log)"

    @Slot(str)
    def _on_scan_error(self, err_msg: str):
        self._finalize_scan_ui()
        self.lbl_status.setText("Scan error.")
        from dupeclean.core.crash_logger import sanitize_text
        sanitized_err = sanitize_text(err_msg)
        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Icon.Critical)
        msg_box.setWindowTitle("Execution Error - DupeClean")
        msg_box.setText(
            f"A critical error occurred during the scan:\n\n"
            f"{sanitized_err}\n\n"
            f"An error report has been saved in logs."
        )
        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
        msg_box.exec()

    def _finalize_scan_ui(self):
        if getattr(self, "_is_scan_mounting", False):
            return
        self._set_scanning_state(False)
        if getattr(self, "_was_cancelled", False):
            self.stage_widget.setVisible(False)
            what = "Full Scan" if self._full_scan_running else "Scan"
            self.lbl_status.setText(f"{what} cancelled by user.{self._format_scan_error_suffix()}")
            self._was_cancelled = False
        if self._full_scan_running:
            self._select_mode_row(self.current_mode)  # back to the mode the user had picked
        self._full_scan_running = False

    @staticmethod
    def _safe_total_size(paths: List[Path]) -> int:
        """Sum file sizes without failing on long Windows paths or files removed concurrently."""
        total = 0
        for p in paths:
            try:
                total += os.path.getsize(str(p))
            except OSError:
                pass
        return total

    def _build_confirm_dialog(self, title: str, message: str, destructive: bool = True) -> QMessageBox:
        """Standard Yes/No confirmation (layout, colors, shortcuts and sound live in ui.confirm_dialog)."""
        return build_confirm_dialog(self, title, message, destructive=destructive)

    def _confirm_file_action(
        self,
        selected: List[Path],
        title: str,
        prompt_template: str,
        full_group_warning: str,
        is_permanent: bool = False,
        destructive: bool = True,
    ) -> bool:
        """Prompt confirmation for file actions, escalating warning if any group has 100% of files selected."""
        size_str = format_size(self._safe_total_size(selected))
        message = prompt_template.format(count=len(selected), size=size_str)

        full_groups = self.results_widget.get_fully_selected_group_count()
        if full_groups > 0:
            group_word = "group" if full_groups == 1 else "groups"
            message += "<br><br>" + full_group_warning.format(
                groups=full_groups, group_word=group_word
            )

        if is_permanent:
            message += "<br><br>This action cannot be undone!"

        msg_box = self._build_confirm_dialog(title=title, message=message, destructive=destructive)
        return msg_box.exec() == QMessageBox.StandardButton.Yes

    def _delete_selected_to_trash(self):
        selected = self.results_widget.get_selected_files()
        if not selected:
            QMessageBox.information(
                self,
                "No Files Selected",
                "Please check at least one file in the list to move to the Recycle Bin."
            )
            return

        if self._confirm_file_action(
            selected,
            "Confirm Move to Recycle Bin?",
            "Delete {count:,} selected file(s) ({size})?",
            "<b>ATTENTION:</b> You are about to delete <b>ALL</b> copies in {groups:,} {group_word}!",
            is_permanent=False,
        ):
            self._start_file_action(selected, "trash")

    def _move_selected_files(self):
        """Moves selected files to another destination folder chosen by the user."""
        selected = self.results_widget.get_selected_files()
        if not selected:
            QMessageBox.information(
                self,
                "No Files Selected",
                "Please check at least one file in the list to move."
            )
            return

        dest_dir = QFileDialog.getExistingDirectory(self, "Select Destination Folder to Move Files")
        if not dest_dir:
            return

        dest_path = Path(dest_dir)
        dest_safe = html.escape(str(dest_path)).replace("{", "{{").replace("}", "}}")
        if self._confirm_file_action(
            selected,
            "Confirm Move Files?",
            f"Move {{count:,}} selected file(s) ({{size}}) to:<br>{dest_safe}?",
            "<b>ATTENTION:</b> You are about to move <b>ALL</b> copies in {groups:,} {group_word}!",
            is_permanent=False,
            destructive=False,
        ):
            self._start_file_action(selected, "move", dest_dir=dest_path)

    def _delete_selected_permanently(self):
        """Permanently deletes selected files from disk with strict user confirmation."""
        selected = self.results_widget.get_selected_files()
        if not selected:
            QMessageBox.information(
                self,
                "No Files Selected",
                "Please check at least one file in the list to delete."
            )
            return

        if self._confirm_file_action(
            selected,
            "Confirm Permanent Deletion?",
            "Permanently delete {count:,} selected file(s) ({size})?",
            "<b>ATTENTION:</b> You are about to delete <b>ALL</b> copies in {groups:,} {group_word}!",
            is_permanent=True,
        ):
            self._start_file_action(selected, "delete")

    def _start_file_action(self, paths: List[Path], action: str, dest_dir: Optional[Path] = None):
        """Start executing the file action in the background with non-blocking visual feedback."""
        self._action_type = action
        self._action_dest_dir = dest_dir
        self._set_action_busy_state(True)

        stage_verb_map = {
            "trash": "Recycling... ",
            "delete": "Deleting... ",
            "move": "Moving... ",
        }
        self._action_stage_label = stage_verb_map.get(action, "Processing... ")
        self._on_operation_progress(self._action_stage_label, 0, len(paths))

        self.file_worker = FileActionWorker(paths, action, dest_dir=dest_dir, parent=self)
        self.file_worker.progress.connect(self._on_file_action_progress)
        self.file_worker.finished_action.connect(self._on_file_action_finished)
        self.file_worker.start()

    @Slot(str, "qint64", "qint64")
    def _on_file_action_progress(self, msg: str, current: int, total: int):
        stage_label = getattr(self, "_action_stage_label", "Processing... ")
        self._on_operation_progress(stage_label, current, total)
        self.lbl_status.setText(msg)

    @Slot(set, list)
    def _on_file_action_finished(self, deleted_set: set, errors: list):
        self._on_operation_progress("", 0, 0)

        action = getattr(self, "_action_type", "delete")
        dest_dir = getattr(self, "_action_dest_dir", None)
        self.file_worker = None

        self.results_widget.remove_deleted_files(deleted_set)
        self._set_action_busy_state(False)

        if action == "trash":
            status_msg = f"{len(deleted_set):,} file(s) moved to the Recycle Bin."
        elif action == "delete":
            status_msg = f"{len(deleted_set):,} file(s) permanently deleted."
        elif action == "move":
            dest_name = dest_dir.name if dest_dir else "destination"
            status_msg = f"{len(deleted_set):,} file(s) moved to '{dest_name}'."
        else:
            status_msg = f"{len(deleted_set):,} file(s) processed."

        self.lbl_status.setText(status_msg)
        if errors and not getattr(self, "_close_pending", False):
            QMessageBox.warning(
                self,
                "Completed with Warnings",
                f"{status_msg}\n{len(errors):,} error(s):\n" + "\n".join(errors[:5])
            )

    # ------------------------------------------------------------------
    # Replace with Best Version (Similar Images results)
    # ------------------------------------------------------------------
    def _results_are_images(self) -> bool:
        groups = getattr(self.results_widget, "groups", None)
        return bool(groups) and groups[0].kind == ScanMode.IMAGES

    def _start_best_version_plan(self, intent: str) -> None:
        """Plan the upgrades off the UI thread (reads only image headers the cache lacks), then act."""
        if self._has_running_operation() or self._is_busy or not self.results_widget.groups:
            return
        if not self._results_are_images():
            QMessageBox.information(
                self, "Similar Images Only",
                "Finding the best version of a photo works on Similar Images results.",
            )
            return
        self._best_intent = intent
        self._best_selected = (
            {os.path.normcase(str(r.path)) for r in self.results_widget.get_selected_records()}
            if intent == "replace" else set()
        )
        self._sync_controls_state(busy=True)
        self._show_indeterminate_progress("Comparing... ")
        self.lbl_status.setText("Comparing the copies of each photo...")
        worker = BestVersionWorker(groups=list(self.results_widget.groups), parent=self)
        worker.progress.connect(self._on_best_progress)
        worker.planned.connect(self._on_best_planned)
        worker.finished.connect(self._on_best_worker_done)
        self.best_worker = worker
        worker.start()

    def _select_worse_versions(self) -> None:
        self._start_best_version_plan("select")

    def _replace_with_best(self) -> None:
        if self.results_widget.has_selected_files():
            self._start_best_version_plan("replace")

    @Slot(str, "qint64", "qint64")
    def _on_best_progress(self, msg: str, current: int, total: int) -> None:
        self._on_operation_progress("Reading... ", current, total)
        self.lbl_status.setText(msg)

    @Slot(object)
    def _on_best_planned(self, plan) -> None:
        self.best_worker = None
        self._on_operation_progress("", 0, 0)
        self._sync_controls_state(busy=False)
        if plan is None:
            self.lbl_status.setText("Stopped.")
            return
        if getattr(self, "_close_pending", False):
            return
        if self._best_intent == "select":
            self._apply_worse_selection(plan)
        else:
            self._confirm_replace(plan)

    def _apply_worse_selection(self, plan) -> None:
        if not plan:
            self.results_widget.unselect_all()
            QMessageBox.information(
                self, "No Better Versions",
                "No file has a clearly better version in its group.\n\n"
                "A better version is the same photo (100% identical pixels) with more pixels or, at the "
                "same size, a file at least 5% larger. Crops, edits and files in Reference folders are "
                "never selected.",
            )
            return
        keep_date = [u for u in plan if u.loses_date]
        targets = [u for u in plan if not u.loses_date]
        self.results_widget.select_paths({os.path.normcase(str(u.target.path)) for u in targets})
        size = format_size(sum(u.target.size for u in targets))
        status = f"{len(targets):,} worse version(s) selected ({size}). Press Replace to copy the better version over them."
        if keep_date:
            status += (
                f" {len(keep_date):,} left unselected: their better version has no date taken (EXIF); "
                "select them yourself to replace them anyway."
            )
        self.lbl_status.setText(status)

    def _confirm_replace(self, plan) -> None:
        by_target = {os.path.normcase(str(u.target.path)): u for u in plan}
        selected = getattr(self, "_best_selected", set())
        upgrades = [by_target[k] for k in selected if k in by_target]
        skipped = len(selected) - len(upgrades)
        if not upgrades:
            QMessageBox.information(
                self, "No Better Versions",
                "None of the selected files has a clearly better version in its group.\n\n"
                "Use Select > Select Worse Versions to select the files that do.",
            )
            return
        count = len(upgrades)
        file_word = "file" if count == 1 else "files"
        message = (
            f"Replace <b>{count:,}</b> {file_word} with the best version of the same photo?"
            "<br><br>Each one keeps its name, folder and dates; the replaced file goes to the Recycle Bin."
        )
        if skipped:
            message += f"<br><br>{skipped:,} selected file(s) have no better version and stay as they are."
        lose = sum(1 for u in upgrades if u.loses_date)
        if lose:
            message += (
                f"<br><br><b>ATTENTION:</b> {lose:,} of them have a date taken (EXIF) that the better "
                "version does not have; that date will be lost."
            )
        if self._build_confirm_dialog(title="Replace with Best Version?", message=message, destructive=False).exec() \
                != QMessageBox.StandardButton.Yes:
            return
        self._sync_controls_state(busy=True)
        self._on_operation_progress("Replacing... ", 0, count)
        worker = BestVersionWorker(upgrades=upgrades, parent=self)
        worker.progress.connect(self._on_replace_progress)
        worker.replaced.connect(self._on_best_replaced)
        worker.finished.connect(self._on_best_worker_done)
        self.best_worker = worker
        worker.start()

    @Slot(str, "qint64", "qint64")
    def _on_replace_progress(self, msg: str, current: int, total: int) -> None:
        self._on_operation_progress("Replacing... ", current, total)
        self.lbl_status.setText(msg)

    @Slot(list, list)
    def _on_best_replaced(self, done: list, errors: list) -> None:
        self.best_worker = None
        self._on_operation_progress("", 0, 0)
        self._sync_controls_state(busy=False)
        self.results_widget.replace_files(done)
        file_word = "file" if len(done) == 1 else "files"
        status = (
            f"{len(done):,} {file_word} replaced with the best version. "
            "The replaced files are in the Recycle Bin."
        )
        if errors:
            status += f" {len(errors):,} could not be replaced."
        self.lbl_status.setText(status)
        if errors and not getattr(self, "_close_pending", False):
            QMessageBox.warning(self, "Completed with Warnings", f"{status}\n\n" + "\n".join(errors[:5]))

    @Slot()
    def _on_best_worker_done(self) -> None:
        worker = self.sender()
        if worker is not None and worker is getattr(self, "best_worker", None):
            self.best_worker = None
            self._on_operation_progress("", 0, 0)
        self._sync_controls_state(busy=False)

    def _export_results(self):
        """Exports duplicate results to a text report file."""
        if not self.results_widget.groups:
            QMessageBox.information(
                self,
                "No Results",
                "There are no scan results to save."
            )
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Duplicate List",
            str(Path.home() / "Desktop" / "dupeclean_duplicates.txt"),
            "Text Files (*.txt);;All Files (*.*)"
        )
        if not file_path:
            return

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write("=== DUPECLEAN - DUPLICATE REPORT ===\n")
                f.write(f"Generated on: {time.strftime('%m/%d/%Y %H:%M:%S')}\n")
                f.write(f"Mode: {self.current_mode.value.upper()}\n")
                f.write(f"Total Groups: {len(self.results_widget.groups)}\n\n")

                for grp in self.results_widget.groups:
                    f.write("--------------------------------------------------\n")
                    f.write(f"Group #{grp.group_id} | Similarity: {grp.similarity * 100:.1f}%\n")
                    for fl in grp.files:
                        ref_tag = " [REFERENCE]" if fl.is_reference else ""
                        size_mb = fl.size / (1024 * 1024)
                        f.write(f"  • {fl.name} ({size_mb:.2f} MB){ref_tag}\n    {fl.path}\n")
                    f.write("\n")

            QMessageBox.information(
                self,
                "Success",
                f"Report successfully exported to:\n{file_path}"
            )
            self.lbl_status.setText(f"Report saved to: {Path(file_path).name}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Could not save file:\n{str(e)}")

    def _open_help_dialog(self):
        """Open the Help and Technical Documentation window directly with its tabs."""
        dlg = HelpDialog(self.gpu_info, parent=self)
        dlg.exec()


    @staticmethod
    def _create_status_dot_pixmap(color_hex: str, size: int = 12) -> QPixmap:
        """Generate a crisp circular icon with antialiasing and DPR for the hardware badge."""
        dpr = 2
        pixmap = QPixmap(size * dpr, size * dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        pixmap.setDevicePixelRatio(dpr)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color_hex))
        painter.drawEllipse(QRectF(0.5, 0.5, size - 1.0, size - 1.0))
        painter.end()
        return pixmap

    def keyPressEvent(self, event) -> None:
        """Route the global zoom shortcuts (Ctrl +/-/0) to the grid when another widget has focus."""
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                self.results_widget.tree.zoom_in()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Minus:
                self.results_widget.tree.zoom_out()
                event.accept()
                return
            if event.key() == Qt.Key.Key_0:
                self.results_widget.tree.reset_zoom()
                event.accept()
                return
        super().keyPressEvent(event)
