"""
DupeClean - Help, Technical Architecture and Documentation Dialog.
Displays comprehensive product overview, multi-stage engineering pipeline,
hardware allocation details, and keyboard shortcuts without developer/installation fluff.
"""

from typing import Dict, Any, Optional
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QWidget,
    QFrame,
    QTextBrowser,
)

import dupeclean


class ZoomableBrowser(QTextBrowser):
    """Rich-text viewer with proportional zoom via Ctrl + scroll and Ctrl +/-."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._zoom_level = 0
        self._body_html = ""
        self.setOpenExternalLinks(True)
        self.setFrameShape(QFrame.Shape.NoFrame)

    def set_styled_html(self, body_html: str) -> None:
        """Set the base HTML and apply the current zoom scale to all CSS styles."""
        self._body_html = body_html
        self._apply_zoom()

    def _apply_zoom(self) -> None:
        """Re-render HTML while proportionally scaling fonts, tables, and spacing."""
        scale = 1.0 + 0.1 * self._zoom_level
        sb = self.verticalScrollBar()
        prev_max = sb.maximum()
        scroll_ratio = (sb.value() / prev_max) if prev_max > 0 else 0.0

        body_px = round(13.5 * scale, 1)
        h2_px = round(17.0 * scale, 1)
        h3_px = round(14.5 * scale, 1)
        code_px = round(12.5 * scale, 1)
        badge_px = round(11.0 * scale, 1)
        table_px = round(12.5 * scale, 1)

        base_font = self.font()
        base_font.setPointSizeF(round(9.0 * scale, 1))
        self.setFont(base_font)

        self.setHtml(f"""
        <html>
        <head>
            <style>
                body {{
                    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
                    font-size: {body_px}px;
                    line-height: 1.6;
                    color: #d4d4d8;
                    background-color: transparent;
                    margin: 14px 22px;
                }}
                h2 {{
                    color: #38bdf8;
                    font-size: {h2_px}px;
                    margin-top: 0px;
                    margin-bottom: 12px;
                    border-bottom: 1px solid #2e2e33;
                    padding-bottom: 6px;
                }}
                h3 {{
                    color: #38bdf8;
                    font-size: {h3_px}px;
                    margin-top: 18px;
                    margin-bottom: 8px;
                }}
                p {{
                    margin-top: 0px;
                    margin-bottom: 12px;
                }}
                ul, ol {{
                    margin-top: 4px;
                    margin-bottom: 14px;
                    padding-left: 22px;
                }}
                li {{
                    margin-bottom: 6px;
                }}
                code {{
                    font-family: 'Consolas', 'Cascadia Code', monospace;
                    background-color: #202024;
                    color: #38bdf8;
                    border: 1px solid #2e2e33;
                    border-radius: 3px;
                    padding: 2px 5px;
                    font-size: {code_px}px;
                }}
                .badge {{
                    display: inline-block;
                    padding: 2px 7px;
                    border-radius: 4px;
                    font-size: {badge_px}px;
                    font-weight: bold;
                }}
                .badge-cyan {{
                    background-color: #0c4a6e;
                    color: #38bdf8;
                    border: 1px solid #0284c7;
                }}
                .badge-green {{
                    background-color: #14532d;
                    color: #4ade80;
                    border: 1px solid #16a34a;
                }}
                .card {{
                    background-color: transparent;
                    border: none;
                    padding: 0px;
                    margin-bottom: 18px;
                }}
                .callout {{
                    background-color: transparent;
                    border-left: 3px solid #38bdf8;
                    padding: 4px 14px;
                    margin: 14px 0px;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin-top: 10px;
                    margin-bottom: 14px;
                    font-size: {table_px}px;
                }}
                th {{
                    background-color: #202024;
                    color: #38bdf8;
                    text-align: left;
                    padding: 8px 12px;
                    border: 1px solid #2e2e33;
                }}
                td {{
                    padding: 7px 12px;
                    border: 1px solid #27272a;
                    color: #d4d4d8;
                }}
                tr:nth-child(even) {{
                    background-color: #1b1b1e;
                }}
            </style>
        </head>
        <body>
            {self._body_html}
        </body>
        </html>
        """)

        if scroll_ratio > 0 and sb.maximum() > 0:
            sb.setValue(int(scroll_ratio * sb.maximum()))

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_in()
            elif delta < 0:
                self.zoom_out()
            event.accept()
        else:
            super().wheelEvent(event)

    def keyPressEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                self.zoom_in()
                event.accept()
                return
            elif event.key() == Qt.Key.Key_Minus:
                self.zoom_out()
                event.accept()
                return
            elif event.key() == Qt.Key.Key_0:
                self.reset_zoom()
                event.accept()
                return
        super().keyPressEvent(event)

    def zoom_in(self):
        if self._zoom_level < 8:
            self._zoom_level += 1
            if self._body_html:
                self._apply_zoom()
            else:
                self.zoomIn(1)

    def zoom_out(self):
        if self._zoom_level > -4:
            self._zoom_level -= 1
            if self._body_html:
                self._apply_zoom()
            else:
                self.zoomOut(1)

    def reset_zoom(self):
        if self._zoom_level != 0:
            prev = self._zoom_level
            self._zoom_level = 0
            if self._body_html:
                self._apply_zoom()
            elif prev > 0:
                self.zoomOut(prev)
            else:
                self.zoomIn(-prev)


class HelpDialog(QDialog):
    """Complete help, technical architecture, and shortcuts dialog for DupeClean."""

    def __init__(self, gpu_info: Optional[Dict[str, Any]] = None, parent=None):
        super().__init__(parent)
        self.gpu_info = gpu_info or {}
        self.setWindowTitle(f"DupeClean v{dupeclean.__version__} - Help & Technical Guide")

        # Enable native Windows Maximize, Minimize, and Restore buttons
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowMinimizeButtonHint
        )

        # Dynamic proportional sizing (~82% width and ~86% height)
        if parent:
            pw = parent.width()
            ph = parent.height()
        else:
            screen = QApplication.primaryScreen()
            s_geo = screen.availableGeometry() if screen else None
            pw = s_geo.width() if s_geo else 1280
            ph = s_geo.height() if s_geo else 800

        w = max(880, int(pw * 0.82))
        h = max(620, int(ph * 0.86))
        self.resize(w, h)
        self.setMinimumSize(780, 520)

        self._init_ui()

    def _init_ui(self):
        self.setStyleSheet("""
            QDialog {
                background-color: #151518;
                color: #f4f4f5;
            }
            QTabWidget::pane {
                border: 1px solid #3f3f46;
                border-radius: 6px;
                border-top-left-radius: 0px;
                background-color: #18181b;
                padding: 2px;
                top: -1px;
            }
            QTabBar::tab {
                background-color: #202024;
                color: #a1a1aa;
                border: 1px solid #3f3f46;
                border-bottom: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                padding: 8px 16px;
                margin-right: 3px;
                font-weight: 500;
                font-size: 13px;
            }
            QTabBar::tab:selected {
                background-color: #18181b;
                color: #38bdf8;
                border-color: #3f3f46;
                border-bottom: 2px solid #38bdf8;
                font-weight: bold;
            }
            QTabBar::tab:hover:!selected {
                background-color: #27272a;
                color: #f4f4f5;
                border-color: #52525b;
            }
            QTextBrowser {
                border: none;
                background-color: transparent;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
            QScrollBar:vertical {
                border: none;
                background: transparent;
                width: 8px;
                margin: 8px 6px 8px 0px;
            }
            QScrollBar::handle:vertical {
                background-color: #3f3f46;
                min-height: 25px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #52525b;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
                height: 0px;
                width: 0px;
            }
            QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical {
                border: none;
                background: none;
                width: 0px;
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                border: none;
                background: none;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        # -------------------------------------------------------------
        # 1. Header (Logo, Version & GPU Badge)
        # -------------------------------------------------------------
        header = QHBoxLayout()
        header.setSpacing(10)

        lbl_logo = QLabel("⚡")
        lbl_logo.setStyleSheet("font-size: 28px;")
        header.addWidget(lbl_logo)

        title_vbox = QVBoxLayout()
        title_vbox.setSpacing(2)

        lbl_title = QLabel("DupeClean")
        lbl_title.setStyleSheet("font-size: 22px; font-weight: bold; color: #38bdf8; letter-spacing: 0.5px;")

        lbl_desc = QLabel("GPU-Powered Duplicate Finder & File Toolkit")
        lbl_desc.setStyleSheet("font-size: 12px; color: #a1a1aa;")

        title_vbox.addWidget(lbl_title)
        title_vbox.addWidget(lbl_desc)
        header.addLayout(title_vbox)

        header.addStretch()

        # Version Badge
        lbl_ver = QLabel(f"v{dupeclean.__version__}")
        lbl_ver.setStyleSheet(
            "background-color: #202024; color: #38bdf8; border: 1px solid #3f3f46; "
            "border-radius: 12px; padding: 4px 12px; font-weight: bold; font-size: 12px;"
        )
        header.addWidget(lbl_ver)

        layout.addLayout(header)

        # -------------------------------------------------------------
        # 2. Main Tabs
        # -------------------------------------------------------------
        self.tabs = QTabWidget(self)
        self.tabs.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tabs.addTab(self._create_overview_tab(), "📘 Product Overview")
        self.tabs.addTab(self._create_pipeline_tab(), "🔬 Technical Pipeline && Stages")
        self.tabs.addTab(self._create_modes_tab(), "🎯 Scan Modes")
        self.tabs.addTab(self._create_shortcuts_tab(), "⌨️ Shortcuts && Tips")
        self.tabs.addTab(self._create_contact_tab(), "📬 Contact Information")

        layout.addWidget(self.tabs)

        # -------------------------------------------------------------
        # 3. Footer (GitHub link, Close button)
        # -------------------------------------------------------------
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)

        btn_repo = QPushButton("🌐 View on GitHub")
        btn_repo.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_repo.setStyleSheet(
            "QPushButton { background-color: #202024; border: 1px solid #3f3f46; border-radius: 5px; "
            "color: #e4e4e7; padding: 7px 16px; font-size: 12px; font-weight: 500; } "
            "QPushButton:hover { background-color: #27272a; border-color: #38bdf8; color: #38bdf8; }"
        )
        btn_repo.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://github.com/MarcSant71/DupeClean")))
        footer.addWidget(btn_repo)

        footer.addStretch()

        btn_close = QPushButton("Close")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.setStyleSheet(
            "QPushButton { background-color: #0284c7; border: 1px solid #0284c7; border-radius: 5px; "
            "color: #ffffff; padding: 7px 22px; font-weight: 600; font-size: 12px; } "
            "QPushButton:hover { background-color: #0369a1; border-color: #0369a1; }"
        )
        btn_close.clicked.connect(self.accept)
        footer.addWidget(btn_close)

        layout.addLayout(footer)

        # Global dialog shortcuts so zoom works regardless of which widget has focus (tabs, buttons, or text)
        for seq in ("Ctrl++", "Ctrl+="):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda: self._apply_shortcut_zoom(1))

        sc_out = QShortcut(QKeySequence("Ctrl+-"), self)
        sc_out.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc_out.activated.connect(lambda: self._apply_shortcut_zoom(-1))

        sc_reset = QShortcut(QKeySequence("Ctrl+0"), self)
        sc_reset.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc_reset.activated.connect(lambda: self._apply_shortcut_zoom(0))

    def _apply_shortcut_zoom(self, direction: int) -> None:
        """Apply zoom (+1/-1/0) to the active reader tab regardless of current focus."""
        browser = self.tabs.currentWidget()
        if not isinstance(browser, ZoomableBrowser):
            return
        if direction > 0:
            browser.zoom_in()
        elif direction < 0:
            browser.zoom_out()
        else:
            browser.reset_zoom()

    # -----------------------------------------------------------------
    # Tab Builders with Rich Text HTML
    # -----------------------------------------------------------------
    def _create_browser(self, html: str) -> QWidget:
        """Create a rich-text viewer with smooth scrolling and zoom."""
        browser = ZoomableBrowser()
        browser.setFrameShape(QFrame.Shape.NoFrame)
        browser.viewport().setAutoFillBackground(False)
        browser.setStyleSheet("QTextBrowser { border: none; background-color: transparent; }")
        browser.set_styled_html(html)
        return browser

    def _create_overview_tab(self) -> QWidget:
        html = """
        <h2>⚡ Why DupeClean? (Superior Perceptual Quality + GPU/CPU Flexibility)</h2>
        <p>
            Most traditional file deduplicators (such as <i>Czkawka</i>, <i>dupeGuru</i>, or <i>Duplicate Cleaner</i>)
            compress images into coarse binary perceptual hashes compared via bit-level Hamming distance &mdash; trading away 
            visual nuance and missing resized, cropped, or re-compressed duplicates.
        </p>
        <p>
            <b>DupeClean compares hybrid visual embeddings &mdash; DINOv2-ViT-S/14 neural features plus YCbCr 2D DCT
            structure (768-D for images / 3,840-D for videos) &mdash; via dense all-against-all (<i>N &times; N</i>) matrix
            multiplication, delivering superior visual matching quality.</b> 
            It runs out of the box on standard CPUs (universal FP32 fallback) so every machine can use all scan modes, 
            while <b>an NVIDIA RTX GPU is recommended for superior performance</b> on massive photo and video collections.
        </p>
        
        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Engineering Comparison</h3>
            <table>
                <tr>
                    <th>Feature</th>
                    <th>🐢 Legacy Tools (Binary pHash)</th>
                    <th>⚡ DupeClean (Dense Embedding Engine)</th>
                </tr>
                <tr>
                    <td><b>Compute Engine</b></td>
                    <td>CPU software loops only</td>
                    <td><b>NVIDIA RTX Tensor Cores (CUDA FP16)</b> + <b>Universal CPU Fallback (FP32)</b></td>
                </tr>
                <tr>
                    <td><b>Similarity Intelligence</b></td>
                    <td>Coarse binary pHash / low-res pixel gradients</td>
                    <td><b>Hybrid DINOv2 + YCbCr DCT Embeddings (768-D / 3,840-D)</b>, robust to resizes, crops, re-encodes and rotation</td>
                </tr>
                <tr>
                    <td><b>Throughput & Speed</b></td>
                    <td>~20&ndash;50 items/second</td>
                    <td><b>~350+ images/s</b> &amp; <b>~8&ndash;10 videos/s</b> on a first (uncached) scan with an RTX GPU; rescans are served from the SQLite cache in seconds</td>
                </tr>
                <tr>
                    <td><b>Duplicate Grouping</b></td>
                    <td>Pairwise Hamming heuristics / bucketed hashing</td>
                    <td><b>Dense All-Against-All (<i>N &times; N</i>) Cosine Matrix Multiplication</b></td>
                </tr>
                <tr>
                    <td><b>False-Positive Defense</b></td>
                    <td>Vulnerable to transitive similarity chaining</td>
                    <td><b>Strict Pairwise Mutual Similarity</b> (100% coherence)</td>
                </tr>
                <tr>
                    <td><b>Storage Engine</b></td>
                    <td>Fragile in-memory caches</td>
                    <td><b>SQLite WAL Database</b> (Crash-safe, instant rescans across CPU &amp; GPU)</td>
                </tr>
            </table>
        </div>

        <h2>🛡️ Safety First & Reference Folder Protection</h2>
        <ul>
            <li>
                <b>Non-Destructive Operations:</b> File deletion defaults to the <b>Windows Recycle Bin</b> 
                (<code>Send2Trash</code>), allowing instant recovery of accidentally removed files.
            </li>
            <li>
                <b>Protected Reference Folders (<code>Ref</code>):</b> Designate any master backup folder as 
                <b>Reference</b>. DupeClean compares duplicate files against it, while ensuring files inside 
                reference folders are strictly protected and <b>never marked for deletion</b>. Duplicates that exist
                only <i>inside</i> a reference folder are not listed &mdash; uncheck <code>Ref</code> to review them.
                Directory links (junctions and symlinks) are not followed, so a file is never counted or listed twice.
            </li>
            <li>
                <b>Zero-Churn Hash Cache &amp; Error Logging:</b> Damaged or unreadable files are automatically skipped,
                recorded in <code>logs/error.log</code>, and cached so subsequent scans never freeze or waste time on known unreadable media.
            </li>
        </ul>
        """
        return self._create_browser(html)

    def _create_pipeline_tab(self) -> QWidget:
        html = """
        <h2>🔬 Multi-Stage Pipeline Architecture</h2>
        <p>
            DupeClean achieves superior accuracy and throughput by strictly assigning each task to the processor 
            architecture best equipped for it: <b>CPU for parallel micro-sampling and sequential I/O; NVIDIA RTX Tensor Cores 
            (with automatic FP32 CPU fallback when no RTX GPU is present) for mass dense <i>N &times; N</i> matrix matching.</b>
        </p>

        <div class="card">
            <h3>Stage 1/4: Scanning Folders (Discovery & Metadata Enumeration)</h3>
            <p>
                <b>What happens:</b> Recursively crawls target folders, indexes paths, isolates user-defined 
                <b>Reference Folders</b> (<code>Ref</code>), and extracts metadata (file size, timestamps, container extensions).
            </p>
            <p>
                <b>Optimization:</b> Discards zero-byte files, filters out excluded paths, and indexes hundreds of thousands 
                of files in seconds using low-overhead OS system calls. Files with unique sizes are instantly eliminated.
            </p>
        </div>

        <div class="card">
            <h3>Stage 2/4: Calculating Partial Hashes (Fast Sieve)</h3>
            <p>
                <b>What happens:</b> Small/medium files (<b>&le; 256 KB</b>) are hashed in a single read pass without ever needing Stage 3. 
                Larger files sharing identical sizes read only <b>8 KB (4 KB head + 4 KB tail)</b>, consulting the persistent local SQLite WAL cache.
            </p>
            <p>
                <b>Optimization:</b> Eliminates double file-open overhead on hundreds of thousands of small photos/documents while disqualifying 
                mismatched multi-gigabyte files in 1 millisecond (filtering over <b>90% of non-duplicate candidates</b> before full reads).
            </p>
        </div>

        <div class="card">
            <h3>Stage 3/4: Calculating Full Hashes (Deep Verification)</h3>
            <p>
                <b>What happens:</b> For larger candidates (&gt; 256 KB) passing the 8 KB sieve, DupeClean reads file data in 
                <b>2 MB parallel streaming blocks</b> and computes high-speed <code>xxHash64</code> digests.
            </p>
            <p>
                <b>Hardware Scaling:</b> Maximizes sequential storage read throughput (up to NVMe limits) using pre-allocated 
                <code>2 MB</code> streaming buffers (<code>buffering=0</code> with <code>readinto</code>, avoiding Python buffer overhead and chunk allocations), with concurrency tuned <b>per physical device and storage type</b> (all devices are read at the same time): up to 16 threads (partial hashes) / 8 threads (full hashes) on SSD/NVMe, up to 12 / 6 on iSCSI/network storage, and 4 / 2 on mechanical HDDs.
            </p>
        </div>

        <div class="card">
            <h3>Stage 4/4: Loading Results & Group Mounting</h3>
            <p>
                <b>What happens:</b> Instantaneous $O(1)$ in-memory hash table grouping. Matching hashes are bundled into 
                duplicate clusters and mounted into the interactive results grid with zero UI freezes.
            </p>
        </div>

        <h2>💡 Hardware Telemetry FAQ</h2>
        <div class="callout">
            <b>Why does Duplicate Files have two hashing stages (<i>Partial Hashes</i> vs. <i>Full Hashes</i>)?</b><br>
            Guaranteeing two files are 100% bit-for-bit identical mathematically requires reading every byte—if a single byte differs in the middle of a 2 GB file, only a full-file hash can catch it.<br>
            &bull; <b>Partial Hashes (Stage 2):</b> Files <b>&le; 256 KB</b> are hashed completely in a single read pass (avoiding double file-open overhead). Larger files (<b>&gt; 256 KB</b>) read only <b>8 KB (4 KB head + 4 KB tail)</b> to eliminate 90%+ of size-colliding non-duplicates without touching full file bodies.<br>
            &bull; <b>Full Hashes (Stage 3):</b> Only larger files (&gt; 256 KB) whose 8 KB partial hashes match are streamed in full via <code>xxHash64</code> for absolute verification.
        </div>
        <div class="callout">
            <b>What do the live <code>items/s</code> and <code>MB/s</code> rates on the Stage status line indicate?</b><br>
            During file discovery, cache checks, and signature extraction (Stages 1&ndash;3), DupeClean displays a live
            <b>4-second sliding-window throughput</b> directly on the status line, for example
            <code>~ 10 items/s &middot; 97 MB/s</code>. <code>MB/s</code> is the data DupeClean actually reads, including its
            video decoder processes (the same figure Task Manager shows per process; reads served from the Windows file
            cache count too, while folder-listing metadata read by Windows itself does not). When <code>MB/s</code> stays
            near your drive's or network's maximum, a low <code>items/s</code> just means larger files, not a slowdown. Because
            cold scans are primarily bound by storage I/O and media decoding, this rate naturally reflects the underlying
            storage hardware and file characteristics:<br>
            &bull; <b>Local NVMe / SSD:</b> Highest throughput &mdash; typically hundreds to thousands of items/s (photos and small files).<br>
            &bull; <b>Mechanical HDD / External USB:</b> Moderate throughput &mdash; limited by disk seek latency and sequential bandwidth.<br>
            &bull; <b>NAS / iSCSI / Network Shares (SMB):</b> Lower throughput &mdash; affected by network round-trip latency (~5&ndash;15 ms per file open) and link speed.<br>
            &bull; <b>Media &amp; File Size:</b> Large multi-gigabyte videos or archives naturally show lower <code>items/s</code> even while saturating your storage bandwidth. In multi-device scans, every physical device (SSD, USB disk, NAS, network share) is read at the same time under its own thread limit, so a slow device never holds the others back and the rate reflects their combined speed.
        </div>
        <div class="callout">
            <b>Why is my Disk read speed at 100% (~1–3+ GB/s) during Duplicate Files Stage 3?</b><br>
            To guarantee with 100% mathematical certainty that two files are identical bit-for-bit, their raw bytes must be streamed from physical storage into memory. DupeClean uses multi-threaded 2 MB streaming buffers (<code>buffering=0</code> + <code>readinto</code>) to keep your drive reading at full sequential speed so this phase finishes as fast as possible.
        </div>
        <div class="callout">
            <b>Why does my RTX GPU stay near 0% in Task Manager during Stage 2 & 3 of Image/Video scans?</b><br>
            During signature extraction (Stage 3 of 5), CPU workers decode images and video frames from disk. Once a batch is ready (<b>64&ndash;256 images</b> or <b>12&ndash;51 videos</b> depending on VRAM), the RTX GPU computes its embeddings in milliseconds and immediately waits for the next disk/CPU batch. Because the GPU compute finishes so quickly, Windows Task Manager's 1-second average sampler shows low usage until the all-to-all matrix matching in Stage 4 begins. (Video decoding itself uses the GPU's separate NVDEC video engine, shown as "Video Decode" in Task Manager.)
        </div>
        <div class="callout">
            <b>How does DupeClean adapt to different CPUs (e.g., 4-core laptops vs. Core i9 / Ryzen 9)?</b><br>
            Worker allocation scales with <code>os.cpu_count()</code> and each physical device's storage type, asked from Windows at the start of every scan (external USB disks that do not report it count as mechanical HDDs). Simultaneous reads per device: <b>up to 16 on SSD/NVMe</b>, <b>4</b> on iSCSI and network drives (adjusted during the scan from each drive's measured speed, between 1 and 16), and <b>one</b> on mechanical HDDs for photos and full hashes, because a HDD reads whole files fastest one at a time (partial hashes: 4 per HDD; videos: 2 per HDD). Photo decoding runs outside that limit on every CPU core, and Video Decoding runs in isolated worker processes &mdash; <b>6, 8 or 12</b> on RTX GPUs (by VRAM tier) or <b>2 to 12</b> (about half of the logical cores) on CPU &mdash; so Windows and the UI remain responsive.
        </div>
        <div class="callout">
            <b>Can DupeClean scan photos and videos without an NVIDIA RTX GPU?</b><br>
            Yes! DupeClean automatically runs in universal <b>CPU Mode (NO GPU)</b> using AVX-accelerated FP32 PyTorch tensors, preserving the same hybrid 768-D / 3,840-D embeddings and SQLite cache format (video signatures are identical on CPU and GPU; image signatures differ only by negligible FP16/FP32 rounding). However, <b>an NVIDIA RTX GPU (Compute Capability 8.6+) is strongly recommended for superior performance</b> on large libraries.
        </div>
        <div class="callout">
            <b>Does it automatically optimize for different RTX GPUs (RTX 3070 vs. 3090 vs. 5090)?</b><br>
            Yes. When an RTX GPU is active, the engine inspects VRAM capacity and free headroom in real time via <code>torch.cuda.mem_get_info()</code>: on 8 GB cards (e.g., RTX 3070/4060), calculation blocks are capped at <b>256 MB</b> to prevent Windows WDDM paging overhead; on 24 GB / 32 GB GPUs (e.g., RTX 3090/4090/5090), it automatically scales up to <b>2.0 GB blocks</b> and 1,024-item batches to fully saturate memory bandwidth and Tensor Cores.
        </div>
        """
        return self._create_browser(html)

    def _create_modes_tab(self) -> QWidget:
        html = """
        <h2>🎯 Scan Modes & Algorithms</h2>
        <p>
            DupeClean provides three specialized scanning modes tailored to different types of media and deduplication requirements:
        </p>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">📁 Duplicate Files (Exact Matching)</h3>
            <ul>
                <li><b>Target:</b> Documents, archives, binaries, installers, backups, and identical media files.</li>
                <li><b>Algorithm:</b> Multi-stage architecture combining a 256 KB single-pass fast-path and 8 KB (head + tail) partial hashes with full <code>xxHash64</code> streaming digests.</li>
                <li><b>Guarantee:</b> 100% bit-for-bit identical duplicate guarantee. Zero false positives.</li>
                <li><b>Speed:</b> Millions of files evaluated in minutes with persistent SQLite caching.</li>
            </ul>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">🖼️ Similar Images (Visual Perceptual Matching)</h3>
            <ul>
                <li><b>Target:</b> Photos, burst shots, resized images, recompressed JPEGs, wallpapers, and converted graphic formats.</li>
                <li><b>Algorithm:</b> Hybrid <b>768-D embeddings</b> (DINOv2-ViT-S/14 neural features + YCbCr 2D DCT structure) compared via dense all-against-all (<i>N &times; N</i>) matrix multiplication (PyTorch CUDA FP16 or CPU FP32 fallback) for superior visual precision.</li>
                <li><b>Similarity Slider:</b> Configurable threshold from <b>70% to 100%</b>. Detects identical photos even if resized, color-graded, or re-saved as PNG, JPEG, WEBP or HEIC (HEIC photos are decoded from their embedded thumbnail whenever it is large enough).</li>
                <li><b>Colors as you see them:</b> photos with a color profile (Adobe RGB, iPhone Display P3, ProPhoto) are converted to sRGB before comparing, so a photo and its sRGB copy (e.g. downloaded from the web) count as identical. Images cached by older versions are not all read again: their header is checked once, and only those with such a profile are recomputed.</li>
                <li><b>Hardware Note:</b> Runs on CPU as a universal fallback; an <b>NVIDIA RTX GPU is recommended for superior performance</b> (~350+ photos/second on a first scan; cached rescans are near-instant).</li>
            </ul>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">🎬 Similar Videos (Temporal Keyframe Matching)</h3>
            <ul>
                <li><b>Target:</b> Duplicate video clips, re-encoded movies, surveillance footage, and alternative resolutions (4K vs 1080p).</li>
                <li><b>Algorithm:</b> Five timestamp-accurate samples per video (10%&ndash;90% of the video track, counted from its first displayed frame), reached by seeking instead of decoding the whole file (seeking again earlier when a container's seek lands late, so copies in other codecs or containers sample the same frames), decoded on the GPU (NVDEC) or CPU and turned upright using phone rotation metadata, producing hybrid <b>3,840-D embeddings</b> matched via dense <i>N &times; N</i> similarity matrices with an 8% duration tolerance.</li>
                <li><b>Never Freezes:</b> Each video decodes in an isolated worker with a per-video watchdog; a file whose decoder stops responding is skipped and logged to <code>logs/error.log</code>.</li>
                <li><b>Mutual Similarity Protection:</b> Guarantees that every video within a cluster directly matches all other videos in that cluster (eliminates false-positive chaining).</li>
                <li><b>Surveillance & CCTV Ready:</b> Fully supports raw DVR containers (such as Dahua/Hikvision <code>.dav</code> clips) and normalized infrared night-vision footage.</li>
            </ul>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">🔄 Full Scan (Tool)</h3>
            <ul>
                <li><b>What it does:</b> With one click, runs <b>Duplicate Files</b>, <b>Similar Images</b> and <b>Similar Videos</b> one after another on the <b>Folders to Scan</b>, saving every result in the cache. It can take hours on large folders, so it's a good thing to leave running (overnight, for example): afterwards, a scan in any mode reads only the files that are new or changed.</li>
                <li><b>Fewer disk reads:</b> The folders are listed once for all three modes. Similar Images also checks identical photos at the current <b>Similarity Threshold</b>, so a later Similar Images scan at that value reads nothing from disk.</li>
                <li><b>Unattended:</b> Your PC won't go to sleep while it runs (the screen can still turn off). It ends with a summary and the time it took; pick a mode and press <b>Scan</b> to see the duplicates. <b>Stop</b> keeps everything analyzed so far in the cache.</li>
            </ul>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">⬆️ Replace with Best Version (Similar Images)</h3>
            <ul>
                <li><b>What it's for:</b> You have the same photos twice, for example an old folder and a better copy downloaded again or found on a backup disc, with different names. Instead of deleting the old folder (and losing the few files only it has), each old copy gets the better copy's content and keeps its own name, folder and dates.</li>
                <li><b>How:</b> Scan in <b>Similar Images</b> (mark the better folder as <b>Reference</b> to keep it untouched), use <b>Select &rarr; Select Worse Versions</b>, check the list, then press <b>Replace</b>. The replaced files go to the Recycle Bin.</li>
                <li><b>Which copy is better:</b> the one with more pixels (width &times; height). With the same pixels and the same format, the file at least 5% larger (less compression). With the same pixels in different formats (HEIC and JPG, for example), nothing is selected: a converted copy can be larger than the original without being better.</li>
                <li><b>Check before replacing:</b> A larger file is a good sign, not a guarantee. A photo that was enlarged, or a poor JPG saved again at a higher quality, looks better by these numbers but has no more detail.</li>
                <li><b>Never replaced:</b> files in Reference folders; groups that aren't 100% identical (crops, edits, watermarks); copies with another shape (aspect ratio). If the worse copy has a date taken (EXIF) and the better one doesn't, it isn't selected on its own, so the date isn't lost by accident.</li>
                <li><b>Few disk reads:</b> the image sizes come from the file header (a few KB) and are kept in the cache; the new file's cache entries are copied from the better copy, so the next scan reads nothing again. If the better copy is another format (PNG over JPG), the file keeps its name with the new extension.</li>
            </ul>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">✏️ Rename (Tool)</h3>
            <ul>
                <li><b>What it does:</b> Renames the files in the <b>Folders to Scan</b>. Set the rules on top and the list shows every <b>Current Name &rarr; New Name</b> before anything changes; press <b>Rename</b> to apply them. The extension is always kept, and files in <b>Reference</b> folders are left as they are.</li>
                <li><b>Order of the rules:</b> <b>Normalize names</b> (repairs broken accents and invisible characters; what can't be recovered becomes <code>_</code>), then <b>Replace text</b>, then <b>Numbering</b>, then upper/lower case.</li>
                <li><b>Pattern words:</b> <code>{n}</code> is the new number (<b>Start</b> and <b>Digits</b> set how it is written: Digits 3 gives <code>001</code>, <code>002</code>...). <code>{folder}</code> is the folder's name. <code>{name}</code> is the whole current name. <code>{base}</code> is the name without its number at the end and without copy marks such as <code>- Copy</code>, <code>- Cópia</code> or <code>(2)</code>; numbers in the middle stay (<code>2024 Trip 05</code> &rarr; <code>2024 Trip </code>).</li>
                <li><b>Examples:</b>
                    <ul>
                        <li><code>{base}{n}</code> closes the holes of each series: <code>Holiday2</code>, <code>Holiday5</code>, <code>Holiday9</code> &rarr; <code>Holiday1</code>, <code>Holiday2</code>, <code>Holiday3</code>. Copies join their series: <code>Holiday5 - Copy</code> becomes the next <code>Holiday</code>. Each different base has its own count.</li>
                        <li><code>Wedding_{n}</code> gives every file the same name with one running number: <code>Wedding_1</code>, <code>Wedding_2</code>, <code>Wedding_3</code>...</li>
                        <li><code>{name}_{n}</code> keeps each name, numbers included, and adds one running number: <code>beach_1</code>, <code>Holiday2_2</code>, <code>sunset_3</code>...</li>
                        <li><code>{folder} {n}</code> names the files after their folder: in <i>Trip Rome</i>, <code>Trip Rome 1</code>, <code>Trip Rome 2</code>...</li>
                        <li><code>{folder} - {name}</code> (without <code>{n}</code>) only puts the folder's name in front; nothing is numbered.</li>
                        <li>To remove a word and keep the rest, use <b>Replace text</b> with the word (e.g. <code> - Copy</code>) and leave <b>with</b> empty; it works without Numbering.</li>
                    </ul>
                </li>
                <li><b>Order of the numbers:</b> by name (natural order: 2 before 10) or by date modified, restarting in each folder or running across all of them. Files with the same name and different extensions (<code>photo.jpg</code> + <code>photo.xmp</code>, RAW + JPG) keep the same number.</li>
                <li><b>Safe by design:</b> A name already used by another file or folder, or that two files would get, is marked <b>Conflict</b> and that file is skipped; nothing is ever overwritten. Swaps such as <code>1 &harr; 2</code> go through a temporary name. Only folder listings change, no file is read, and the cache follows the new names, so the next scan reads nothing again.</li>
                <li><b>Undo:</b> <b>Undo Last Rename</b> gives the files of the last rename their old names back, even after DupeClean is closed.</li>
            </ul>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">🧹 Delete Empty Folders (Tool)</h3>
            <ul>
                <li><b>What it does:</b> Finds every folder inside the <b>Folders to Scan</b> that holds no files (only, at most, other empty folders) and deletes them right away, without asking. The status bar shows how many were deleted.</li>
                <li><b>Never touched:</b> <b>Excluded Folders</b> and everything inside them, the folders you added themselves, folder links (junctions/symlinks), Windows system folders and folders that can't be read.</li>
                <li><b>Safe by design:</b> Folders are removed one by one, deepest first, with a call Windows refuses for any folder that isn't empty, so a file that appears after the search is never lost. Only folder listings are read, never file contents.</li>
            </ul>
        </div>
        """
        return self._create_browser(html)

    def _create_shortcuts_tab(self) -> QWidget:
        html = """
        <h2>⌨️ Shortcuts & Interactive Ergonomics</h2>
        <p>
            DupeClean is designed with the <b>KISS principle</b> (Keep It Simple, Stupid): clean, distraction-free visual design 
            with powerful hidden shortcuts.
        </p>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Interactive Column Sorting (3-State Cycle)</h3>
            <p>
                Double-click any column header (<b>Size, Name, Similarity, Date, Full Path</b>) to cycle through 3 sorting states:
            </p>
            <ol>
                <li><b>First Double-Click:</b> <b>Ascending</b> order (displays ▲).</li>
                <li><b>Second Double-Click:</b> <b>Descending</b> order (displays ▼).</li>
                <li><b>Third Double-Click:</b> <b>Normal / Unsorted</b> (restores original scan order and clears the symbol).</li>
            </ol>
            <p>
                <i>Note: Checked files and selection metrics are 100% preserved during all sorting operations.</i>
            </p>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Keyboard Shortcuts</h3>
            <table>
                <tr>
                    <th>Key</th>
                    <th>Action</th>
                </tr>
                <tr>
                    <td><code>Space</code></td>
                    <td>Toggle media preview panel (instant photo preview or video details).</td>
                </tr>
                <tr>
                    <td><code>Up / Down</code></td>
                    <td>Navigate between duplicate groups and files in the results tree.</td>
                </tr>
                <tr>
                    <td><code>Ctrl + Scroll</code> / <code>Ctrl + / -</code></td>
                    <td>Dynamic zoom in / out on the <b>Results Grid</b>, <b>Media Preview</b> (drag to pan), and <b>Help Reader</b> (<code>Ctrl 0</code> to reset).</td>
                </tr>
                <tr>
                    <td><code>Esc</code></td>
                    <td>Close open dialogs (Help, Confirmation dialogs, Previews).</td>
                </tr>
            </table>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Smart Selection Tools (<code>Select</code>)</h3>
            <p>
                Quickly select duplicates across thousands of groups with one click:
            </p>
            <ul>
                <li><b>Select Duplicates (Smart):</b> Automatically selects all duplicates while keeping the primary master file safe.</li>
                <li><b>Select Older / Newer:</b> Retains the newest or oldest version across all clusters.</li>
                <li><b>Select Smaller / Larger:</b> Useful for keeping the highest-resolution version.</li>
                <li><b>Select Longest / Shortest Path:</b> Cleans up deeply nested duplicate folders.</li>
                <li><b>Invert Selection:</b> Inverts checkboxes within each group or across the entire dataset.</li>
            </ul>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Drag & Drop Support</h3>
            <p>
                Drag folders directly from <b>Windows File Explorer</b> into the <b>Folders to Scan</b> or <b>Excluded Folders</b> tables.
            </p>
            <p>
                Folders can also be dragged <b>from one table to the other</b>: for example, drop a scan folder on <b>Excluded Folders</b> to
                leave it out, and drag it back later. Hold <b>Ctrl</b> or <b>Shift</b> while clicking to select and drag several.
                Only the lists change; the folders on disk are never moved.
            </p>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Persistent Cache (<code>Clear Cache</code>)</h3>
            <p>
                DupeClean saves computed file hashes and image/video embeddings in a local SQLite database (<code>database.sqlite</code>)
                so repeated scans run much faster.
            </p>
            <p>
                The cache cleans itself: files deleted or moved through DupeClean are dropped immediately, and after each
                completed scan the entries of files (or whole scanned folders) that no longer exist are removed and the
                database file is compacted when enough space was freed. Folders on a disconnected USB drive or an offline
                NAS are kept, so their signatures are still there when the drive comes back.
            </p>
            <p>
                You normally never need to clear it. For troubleshooting (for example, a database damaged by a power loss),
                to forget a drive you will never reconnect, or to force a full recomputation, use
                <b>⋯ &rarr; Clear Cache&hellip;</b> at the right end of the top action bar; it shows how many signatures will
                be lost before asking for confirmation. Your saved folder lists and preferences are always preserved.
            </p>
            <p>
                <b>One DupeClean per database:</b> opening DupeClean again while it is running brings the open window to the
                front, so two copies never write to the same database. Copies of DupeClean in different folders have their own
                database and can run at the same time.
            </p>
            <p>
                <i>Note: Clearing the cache removes all saved signatures, so the next scan on existing files will be slower
                until the cache is rebuilt.</i>
            </p>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Updates (<code>Update to&hellip;</code>)</h3>
            <p>
                A few seconds after it opens, DupeClean checks GitHub for a newer release in the background. When one
                exists, an <b>Update to X</b> button appears at the right end of the top action bar; nothing pops up
                by itself, and nothing happens when you are offline.
            </p>
            <p>
                Clicking it shows what's new and the download size. Most updates replace only <code>DupeClean.exe</code>
                (about 12 MB instead of the full package): DupeClean downloads it, verifies its checksum, swaps it in and
                restarts. Your folder lists, preferences and cache in <code>data/</code> are kept. When a release also
                changes the bundled libraries, or the folder isn't writable, the button opens the download page instead.
            </p>
            <p>
                Use <b>⋯ &rarr; Check for Updates</b> to check at any time, and <b>⋯ &rarr; Check for Updates at Startup</b>
                to turn the automatic check on or off. While an update downloads, <b>Stop</b> cancels it.
            </p>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Diagnostic Logs (<code>logs/</code>)</h3>
            <ul>
                <li>
                    <b><code>logs/error.log</code>:</b> Lazy-created only when a file genuinely fails to read, hash,
                    or decode after automatic recovery/CPU fallbacks, recording exact paths in
                    <code>YYYY-MM-DD HH:MM:SS - &lt;path&gt; - &lt;error&gt;</code> format (5 MB rotation). Whenever
                    new errors occur during a scan, the final status line notifies you (<i>check logs/error.log</i>).
                </li>
                <li>
                    <b><code>logs/crash.log</code>:</b> Written only on unexpected critical application errors with
                    automatic username and personal path redaction.
                </li>
            </ul>
        </div>
        """
        return self._create_browser(html)

    def _create_contact_tab(self) -> QWidget:
        html = f"""
        <h2>📬 Contact & Developer Information</h2>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Dominio Digital</h3>
            <p style="margin-bottom: 6px;">
                <b>Developer:</b> Marcelo Santos &bull; Dominio Digital<br>
                <b>Email:</b> <a style="color: #38bdf8;" href="mailto:contato@dominiodigital.dev.br">contato@dominiodigital.dev.br</a><br>
                <b>Repository:</b> <a style="color: #38bdf8;" href="https://github.com/MarcSant71/DupeClean">https://github.com/MarcSant71/DupeClean</a>
            </p>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Application Details</h3>
            <p style="margin-bottom: 6px;">
                <b>Product:</b> DupeClean v{dupeclean.__version__}<br>
                <b>Platform:</b> Windows 10 / 11 x64 (Standalone Portable)<br>
                <b>License:</b> GNU General Public License v3.0 (GPLv3, Free Software)<br>
                <b>Compute Engine:</b> NVIDIA RTX (CUDA FP16, recommended) &amp; Universal CPU Fallback (FP32)
            </p>
        </div>

        <div class="card">
            <h3 style="margin-top:0px; color:#38bdf8;">Feedback & Inquiries</h3>
            <p>
                Have questions, bug reports, feature requests, or commercial inquiries?
            </p>
            <ul>
                <li>Submit an issue on the official <b><a style="color: #38bdf8;" href="https://github.com/MarcSant71/DupeClean/issues">GitHub Issues</a></b> tracker.</li>
                <li>Reach out directly via email at <b><a style="color: #38bdf8;" href="mailto:contato@dominiodigital.dev.br">contato@dominiodigital.dev.br</a></b>.</li>
            </ul>
        </div>
        """
        return self._create_browser(html)
