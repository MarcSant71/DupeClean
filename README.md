# DupeClean ⚡

**GPU-Powered Duplicate Finder & File Toolkit**

[![GitHub Release](https://img.shields.io/github/v/release/MarcSant71/DupeClean?color=007acc&logo=github&v=2.4.0)](https://github.com/MarcSant71/DupeClean/releases/latest)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011%20x64-blue?logo=windows)](https://github.com/MarcSant71/DupeClean/releases/latest)
[![Compute](https://img.shields.io/badge/NVIDIA-RTX%20Accelerated%20%2B%20CPU%20Fallback-76b900?logo=nvidia)](https://github.com/MarcSant71/DupeClean/releases/latest)

High-precision duplicate file, image, and video finder featuring **universal CPU fallback** and full hardware acceleration on **NVIDIA GeForce RTX (30, 40, and 50 Series)** GPUs. DupeClean compares hybrid visual embeddings — **DINOv2-ViT-S/14** neural features plus **YCbCr 2D DCT** structure (**768-D** for images / **3,840-D** for videos) — via dense all-against-all (**N × N**) matrix multiplication for superior matching quality — and while all scan modes run on any CPU, **an NVIDIA RTX GPU is recommended for superior performance**.

> 📦 **Portable Release (No Python Installation Required):**  
> From the [latest release](https://github.com/MarcSant71/DupeClean/releases/latest), download **`DupeClean-v2.4.0-windows-lite.zip`** (~144 MB, recommended: on first start it downloads only the AI components your PC needs) or **`DupeClean-v2.4.0-windows-full.7z`** (~1.55 GB, everything included, works offline). Extract it and run `DupeClean.exe`.

<p align="center">
  <img src="assets/dupeclean_main_screenshot.png" alt="DupeClean GPU Duplicate Finder Interface" width="100%">
</p>

---

## ⚡ Why DupeClean? (DupeClean vs. Traditional Tools)

Most popular deduplicators (Czkawka, dupeGuru, Duplicate Cleaner, etc.) rely on coarse binary perceptual hashes (`pHash` / blockhash) compared with fast bit-level Hamming heuristics — trading away visual nuance on resized, cropped, or re-encoded media, and executing strictly on CPU loops.

**DupeClean compares hybrid visual embeddings (DINOv2-ViT-S/14 neural features + YCbCr 2D DCT structure; 768-D for images / 3,840-D for videos) via dense all-against-all (N × N) matrix multiplication, delivering superior visual matching quality:** it runs universally out of the box via automatic **CPU fallback (FP32)** so any PC can run all three modes cleanly, while **an NVIDIA RTX GPU (CUDA FP16 Tensor Cores) is strongly recommended for superior performance** on large media libraries.

| Feature | 🐢 Traditional Tools (Czkawka, dupeGuru, etc.) | ⚡ DupeClean (Dense Embedding Engine) |
| :--- | :--- | :--- |
| **Compute Engine** | CPU-only software loops | **NVIDIA RTX Tensor Cores (CUDA FP16)** + **Universal CPU Fallback (FP32)** |
| **Similarity Intelligence** | Coarse binary pixel hashes (Gradient / Blockhash) | **Hybrid DINOv2 + YCbCr DCT Embeddings (768-D / 3,840-D)**, robust to resizes, crops, re-encodes and rotation |
| **Duplicate Grouping** | Hamming distance / hash bucket heuristics | **Dense All-Against-All (N × N) Cosine Matrix Multiplication** |
| **Throughput & Speed** | ~20–50 images/second | **~350+ images/s** & **~8–10 videos/s** on a first (uncached) scan with an RTX GPU; rescans are served from cache in seconds |
| **UI Design Philosophy** | Crowded interfaces with dozens of technical options | **KISS Principle**: Clean dark mode, zero fluff, instant feedback |
| **Caching Pipeline** | In-memory or fragile cache | **SQLite WAL Engine**: Resumable, crash-safe, portable FP16 cache across CPU & GPU |

---

## 🚀 Engineering Highlights

* **Universal CPU Fallback + RTX Acceleration:** Hybrid 768-D / 3,840-D feature extraction and dense all-against-all (N × N) matrix comparisons run automatically on CPU (FP32) or accelerate onto **NVIDIA RTX Tensor Cores (FP16 CUDA)** when present — an **RTX GPU is recommended for superior performance** on tens or hundreds of thousands of files.
* **Parallel Multi-Process Extraction:** Multi-threaded image decoding feeds the GPU, while isolated video workers seek to 5 timestamp-accurate timeline samples per video (GPU NVDEC or CPU decoding) instead of decoding whole files. A per-video watchdog guarantees that one bad file can never freeze a scan.
* **Reference Folder Protection (`Ref`):** Designate any master/backup folder as a **Reference**. DupeClean matches duplicate files against it, while ensuring reference files are strictly locked and never marked for deletion. While any folder is marked `Ref`, only groups that include a reference file are listed: duplicates found only among the other folders, or only *inside* a reference folder, are not shown (uncheck `Ref` to review them). These scans also skip the reads and comparisons that could only find hidden groups, so they run faster. Directory junctions/symlinks are never followed so a file is never counted or listed twice.
* **Modern Ergonomics & Usability:**
  * Clean, native Dark Theme (KISS principle).
  * Drag & Drop folder support from Windows Explorer, and between Folders to Scan and Excluded Folders.
  * Similarity threshold slider (70% to 100%) for perceptual image and video matching.
  * Safe file deletion via the Windows Recycle Bin (`Send2Trash`).
  * **Full Scan** tool: runs Duplicate Files, Similar Images and Similar Videos one after another with one click, listing the folders only once, so every file is analyzed and cached (for example overnight) and later scans in any mode read only new or changed files. Windows is kept from sleeping while it runs.
  * **Rename** tool: renames the files of the scanned folders from a few rules (renumber a series without holes, a name pattern with `{base}`, `{name}`, `{n}` and `{folder}`, replace text, upper/lower case, repair broken names), with a preview of every new name, conflicts flagged, nothing ever overwritten, and **Undo Last Rename**. Files in Reference folders are left as they are.
  * **Replace with Best Version** (Similar Images): when the same photos exist twice, **Select Worse Versions** selects every copy that has a better version (more pixels or, with the same pixels and format, a less compressed file) and **Replace** copies the better version over it, keeping its name, folder and dates. Only 100% identical photos are used; Reference files are never replaced and the replaced files go to the Recycle Bin.
  * **Delete Empty Folders** tool: removes empty folders inside the scanned folders with one click, never touching Excluded Folders, the scanned folders themselves, folder links or Windows system folders.

---

## 🔬 Specialized Pipeline Architecture (By Scan Mode)

DupeClean achieves extreme deduplication throughput by strictly assigning each task to the processor architecture best equipped for it: **CPU for parallel micro-sampling and sequential I/O; GPU Tensor Cores for mass similarity calculations and matrix grouping.**

Every scan runs through deterministic stages shown on the status line — **4 stages** for Duplicate Files and **5 stages** for Similar Images / Similar Videos:

| Stage | 📁 Duplicate Files (Exact, 4 stages) | 🖼️ Similar Images (5 stages) | 🎬 Similar Videos (5 stages) |
| :--- | :--- | :--- | :--- |
| **Stage 1**<br>*(Discovery)* | **Scanning Folders**<br>Exact file-size bucket grouping | **Scanning Folders**<br>Image format indexing & spatial sort | **Scanning Folders**<br>Video container & DVR crawl |
| **Stage 2**<br>*(Sieve / Cache)* | **Calculating Partial Hashes**<br>Direct full hash &le; 256 KB; 8 KB Head+Tail sieve above | **Checking Cache**<br>SQLite lookup of known signatures | **Checking Cache**<br>SQLite lookup of known signatures |
| **Stage 3**<br>*(Verification / Signatures)* | **Calculating Full Hashes**<br>Parallel 2 MB streaming `xxHash64` | **Processing Images**<br>Hybrid DINOv2 + DCT embeddings (GPU FP16) | **Processing Videos**<br>5 timestamp-accurate samples (NVDEC/CPU + GPU) |
| **Stage 4** | **Loading Results**<br>$O(1)$ hash-table grouping, bit-for-bit identical clusters | **Grouping**<br>All-to-all cosine matrix, mutual similarity (70%–100% slider) | **Grouping**<br>All-to-all matrix, mutual similarity + 8% duration guard |
| **Stage 5** | — | **Loading Results** | **Loading Results** |

---

### 1. 📁 Duplicate Files Mode (1:1 Bit-for-Bit Exact Match)

* **Stage 1/4: Scanning Folders (Discovery & File-Size Grouping):**
  * Crawls selected folders, applies exclusion rules, protects **Reference Folders** (`Ref`), and isolates files by exact byte size.
  * Files with unique file sizes are immediately eliminated without touching disk storage.
* **Stage 2/4: Calculating Partial Hashes (256 KB Fast-Path, 8 KB Head + Tail Sieve & SQLite WAL Cache):**
  * Consults the persistent local SQLite WAL database (`database.sqlite`).
  * Small and medium uncached files (`<= 256 KB`) are read once in full (`xxHash64`), resolving immediately in Stage 2 without reopening in Stage 3.
  * For larger uncached candidates (`> 256 KB`) with identical sizes, reads the first 4 KB and last 4 KB to compute an instant composite `xxHash64` partial hash.
  * **Efficiency:** Eliminates double-open overhead on tiny/medium files while discarding over **90% of non-duplicate large candidates** in less than 1 millisecond per file.
* **Stage 3/4: Calculating Full Hashes (Parallel Streaming & I/O Scaling):**
  * For remaining larger candidates (`> 256 KB`) passing the 8 KB sieve, reads complete file contents using pre-allocated 2 MB streaming buffers (`buffering=0` with `readinto`) to avoid per-chunk allocations and Python buffering overhead.
  * Tunes concurrent readers **per physical drive and storage type**, re-detected on every scan: partial hashes use up to `16` readers on SSD/NVMe, `4`–`12` (by CPU count) on iSCSI and network storage and `4` on mechanical/USB HDDs; full hashes use up to `8` on SSD/NVMe, `4` on iSCSI/network (adjusted during the scan, see below) and **one** on HDDs, which read whole files fastest one at a time (about 155 MB/s vs. 85 MB/s with four readers on a USB HDD). Several drives are read at the same time, each under its own limit.
  * **Throughput (`items/s` · `MB/s`):** The stage status line shows both the items-per-second rate and the real read speed in MB/s. `items/s` varies naturally with storage type (NVMe/SSD, HDD, NAS/iSCSI/USB) and file size — small files on SSD can run at thousands of `items/s`, while large photos, videos or archives show lower `items/s` even when the `MB/s` figure shows your drive at its full read speed.
* **Stage 4/4: Loading Results:** Instantaneous $O(1)$ in-memory hash table clustering. 100% bit-for-bit identical guarantee with zero GPU load.

---

### 2. 🖼️ Similar Images Mode (Hybrid 768-D DINOv2 + DCT Embeddings)

* **Stage 1/5: Scanning Folders (Image Discovery & Spatial Sorting):**
  * Gathers photos and graphics (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`, `.gif`, `.heic`, `.heif`, `.avif` and camera RAW such as `.cr2`, `.nef`, `.arw`, `.dng`) and applies parent directory sorting for optimal NTFS seek efficiency.
* **Stage 2/5: Checking Cache:**
  * Consults the SQLite WAL cache for pre-computed 1,536-byte (FP16) visual feature vectors — portable across CPU and GPU runs — including files that were moved or renamed.
* **Stage 3/5: Processing Images (Parallel Decoding & 768-D Embeddings):**
  * Each drive is read by up to `16` simultaneous readers on SSD/NVMe, `4` on iSCSI/network storage (adjusted from `1` to `16` during the scan) and **one** on mechanical/USB HDDs; decoding runs outside that limit on every CPU core, so a HDD read one file at a time still keeps all cores busy. HEIC photos are decoded from their embedded thumbnail whenever it is large enough (about 24× faster than a full HEIC decode).
  * Photos with an embedded color profile (Adobe RGB, Display P3, ProPhoto) are converted to sRGB, so a photo and its sRGB copy compare as identical. Images cached by older versions get a one-time header check; only those with such a profile are recomputed.
  * A 64 px thumbnail of each photo is kept in the cache from this same decode, for the pixel check of Stage 4.
  * Computes normalized **768-D hybrid embeddings** (DINOv2-ViT-S/14 neural features + YCbCr 2D DCT structure) on **RTX Tensor Cores (FP16 CUDA)** or **CPU fallback (FP32)**, and streams them back to SQLite.
* **Stage 4/5: Grouping (Dense N × N Cosine Matrix Multiplication):**
  * Performs dense all-against-all (**N × N**) cosine similarity matrix multiplication in bounded memory tiles. When embeddings do not fit in VRAM (multi-million-photo libraries on 8–12 GB GPUs), tiles are streamed from system RAM to the GPU instead of falling back to CPU math.
  * **Verifying identical images:** compares the cached 64 px thumbnails of each group, without reading the photos again, and marks visually identical copies (e.g., JPG vs PNG of the same photo, or a heavily recompressed copy of a noisy photo) as 100%. A crop, a local edit or an overall brightness/color shift is never counted as identical.
* **Stage 5/5: Loading Results:** Applies **Mutual Similarity Grouping** based on the interactive similarity slider (70% to 100%). Identifies duplicates with superior visual fidelity across different resolutions, crops, color adjustments, or format conversions (e.g., RAW vs JPEG).

---

### 3. 🎬 Similar Videos Mode (Hybrid 3,840-D Temporal Embeddings)

* **Stage 1/5: Scanning Folders (Container Discovery & Metadata Crawl):**
  * Enumerates video files across all common formats (`.mp4`, `.mkv`, `.avi`, `.mov`, `.wmv`, `.webm`, `.ts`, `.m2ts`, `.mpg`, `.3gp`, and more) as well as raw surveillance DVR containers (`.dav`).
* **Stage 2/5: Checking Cache:**
  * Consults the cache for 7,680-byte (FP16) temporal embeddings, including moved/renamed files and identical copies.
* **Stage 3/5: Processing Videos (Timestamp-Accurate Sampling + 3,840-D Embeddings):**
  * Isolated worker processes (`6`, `8` or `12` on RTX GPUs by VRAM tier; `2` to `12` — about half of the logical cores — on CPU) seek to **5 timestamp-accurate samples** at 10%–90% of each video's timeline and decode forward only up to each sample, using the GPU's **NVDEC** engine (FFmpeg hwaccel) or the CPU. GPU and CPU decoding produce identical signatures.
  * Samples are turned upright using phone **rotation metadata** and static letterbox/pillarbox bars are cropped, so originals match exported, shared or re-encoded copies.
  * A **per-video watchdog** (120 s) kills any decoder that stops responding, logs the file to `logs/error.log` and keeps the scan going.
  * Samples are batched into **3,840-D hybrid embeddings** (5 × 768-D, CUDA FP16 on RTX GPUs, FP32 fallback on CPU).
* **Stage 4/5: Grouping (Dense N × N Temporal Matching):**
  * Executes dense all-against-all (**N × N**) similarity matching across all 3,840-D temporal vectors with an 8% duration tolerance guard.
* **Stage 5/5: Loading Results:** Applies strict **Mutual Similarity Grouping** to guarantee that every video in a cluster directly matches all other videos in that cluster, completely eliminating transitive false-positive chaining.

---

### 💡 Frequently Asked Questions on Hardware Usage

#### *"Why does Duplicate Files run two hashing stages (Partial Hashes vs. Full Hashes)?"*
To mathematically guarantee two files are 100% bit-for-bit identical, every byte must be evaluated—a single differing byte in the middle of a multi-gigabyte file can only be detected by a full hash:
* **Partial Hashes (Stage 2):** Small and medium files (`<= 256 KB`) are hashed in full on the first open pass (no double-open overhead). For larger files (`> 256 KB`), DupeClean reads only **8 KB (4 KB head + 4 KB tail)** to filter out 90%+ of non-duplicates in milliseconds.
* **Full Hashes (Stage 3):** Only larger files (`> 256 KB`) that match on both size and 8 KB partial hash are read end-to-end with streaming `xxHash64` for 100% verification.

#### *"What do the live `items/s` and `MB/s` rates on the Stage status line indicate?"*
During file discovery, cache checks, and signature extraction (Stages 1–3), DupeClean displays a live **4-second sliding-window throughput** on the stage status line, for example `~ 10 items/s · 97 MB/s`. `MB/s` is the data DupeClean actually reads (including its video decoder processes, the same figure Task Manager shows per process; reads served from the Windows file cache count too, folder-listing metadata read by Windows itself does not). When `MB/s` stays near your drive's or network's maximum, a low `items/s` simply means larger files, not a slowdown. Because uncached scans are primarily governed by storage I/O and media decoding, this rate directly reflects your storage device and file size:
* **Local NVMe / SSD:** Highest throughput (hundreds to thousands of `items/s` on photos and small files).
* **Mechanical HDD / External USB:** Moderate throughput bounded by mechanical seek latency and interface bandwidth.
* **NAS / iSCSI / Network Shares (SMB):** Lower throughput due to network round-trip latency per file open and link speed.
* **Multi-Device Scans & File Size:** DupeClean reads every physical device in the scan (SSD, USB disk, NAS, network share) at the same time, each with its own thread limit, so a slow device never makes the others wait and the rate reflects their combined speed. Two letters on the same physical disk share one limit. Multi-gigabyte files and videos naturally show lower `items/s` even when saturating full disk or network bandwidth.

#### *"Why can Disk read speed hit 100% during Duplicate Files Stage 3?"*
To guarantee with 100% mathematical certainty that two files are identical bit-for-bit, their raw bytes must be streamed from physical storage into memory. DupeClean uses multi-threaded 2 MB streaming buffers (`buffering=0` + `readinto`) to keep sequential storage throughput saturated so this unavoidable reading phase finishes as fast as possible.

#### *"Why does my RTX GPU stay low in Task Manager while Image/Video signatures are extracted?"*
During signature extraction (Stage 3 of 5), workers decode images and video frames from disk. Once a batch is ready (`64`–`256` images or `12`–`51` videos depending on VRAM), the RTX GPU computes its embeddings in milliseconds and immediately waits for the next disk/CPU batch, so Task Manager's 1-second average stays low until the all-to-all matrix matching in Stage 4 begins. Video decoding itself runs on the GPU's separate **NVDEC** engine (the "Video Decode" graph in Task Manager).

#### *"How does DupeClean adapt to different CPUs and drives (e.g., 4-core laptops vs. Core i9 / Ryzen 9)?"*
Worker allocation scales with `os.cpu_count()` and each drive's storage type:
* **Exact Hashing:** up to **16 readers per SSD/NVMe** for partial hashes and 8 for full hashes (4–12 / 4 on iSCSI and network storage, 4 / 1 on mechanical HDDs).
* **Image Decoding:** up to **16 readers per SSD/NVMe**, 4 per iSCSI/network drive, 1 per HDD; decoding itself uses every CPU core (up to 16 threads).
* **Video Decoding (`ProcessPoolExecutor`):** **6, 8 or 12** isolated worker processes on RTX GPUs (8 GB / 12–16 GB / 24 GB+ VRAM tiers), or **2 to 12** processes (about half of the logical cores) in CPU mode, so system responsiveness stays intact. At most 2 of them read from the same HDD at once (4 per iSCSI/network drive).
* **Drive types** are asked from Windows (seek penalty and bus type) at the start of every scan, so a disk swapped under the same letter is handled correctly; external USB disks that do not report their type count as mechanical HDDs.
* **Self-tuning iSCSI / network drives:** Windows cannot tell what backs a NAS or iSCSI LUN (a HDD RAID that serves one request at a time, or an SSD cache that keeps scaling), so each such drive measures its own throughput during the scan and moves its number of simultaneous reads up or down, keeping a change only when it reads at least 10% faster. Local HDDs and SSDs keep their measured fixed limits.

#### *"Can DupeClean scan photos and videos without an NVIDIA RTX GPU?"*
Yes! When no compatible RTX GPU (Compute Capability ≥ 8.6) is detected, DupeClean displays a `● NO GPU` badge and automatically switches to **universal CPU Mode (FP32)** using the same hybrid **768-D / 3,840-D embeddings** and dense **N × N** matching engine. SQLite caches are portable between CPU and GPU runs: video signatures are identical, and image signatures differ only by negligible FP16/FP32 rounding — however, **an NVIDIA RTX GPU is strongly recommended for superior performance** on massive photo or video libraries.

#### *"Does it automatically optimize for different RTX GPUs (RTX 3070 vs. 3090 vs. 5090)?"*
Yes. The `get_optimal_gpu_budgets()` engine inspects VRAM capacity and free headroom in real time via `torch.cuda.mem_get_info()`:
* **8 GB GPUs (e.g., RTX 3070, 4060):** Restricts GPU calculation blocks to **256 MB** to prevent Windows WDDM from swapping VRAM into system RAM (zero out-of-memory crashes).
* **24 GB / 32 GB GPUs (e.g., RTX 3090, 4090, 5090):** Automatically scales up to **2.0 GB blocks** and 1,024-item batches, saturating memory bandwidth and 3rd/4th/5th Gen Tensor Cores.

---

## 📦 Package Size & Architecture Transparency

Users often ask: **"Traditional tools like Czkawka are only ~15 MB - why does DupeClean need more?"**

Traditional deduplicators are lightweight single-binary executables because they run basic CPU-only pixel arithmetic using standard OS routines.

**DupeClean is a full-stack, GPU-powered AI vision workstation.** To deliver maximum throughput with **zero setup hassle**, it ships everything it needs:

1. **AI Components (PyTorch):**  
   On an NVIDIA RTX PC, the CUDA build of PyTorch with its NVIDIA libraries (`torch_cuda.dll`, `cublas`, `cudnn`, `cusolver`, `cufft`), with pre-compiled kernel microcode for RTX Ampere, Ada Lovelace, and Blackwell Tensor Cores. Without an RTX GPU, the much smaller CPU build. CUDA libraries DupeClean never calls (GPU random numbers, multi-GPU solvers, cuDNN RNN) are left out.
2. **GPU Vision Engine (offline DINOv2 model):**  
   Tensor pipelines that compute hybrid DINOv2-ViT-S/14 + YCbCr DCT signatures directly in GPU VRAM (or on the CPU), with the 42 MB FP16 model bundled for fully offline use.
3. **High-Performance Video Pipeline:**  
   Built-in PyAV and FFmpeg 8 libraries with NVIDIA NVDEC hardware decoding for timestamp-accurate multi-point sampling across video timelines.
4. **Self-Contained Python & PySide6 Environment:**  
   You do **not** need Python installed, no pip packages, no MSVC runtimes, and no 3+ GB NVIDIA CUDA Toolkit. Everything runs out of the box.

To keep the download small, the AI components come separately and only the ones your PC can use are downloaded:

| Package | Download | Space on disk |
|---|---|---|
| **Lite** + GPU components (NVIDIA RTX PC) | ~135 MB + ~1.4 GB, once on first start | ~3.9 GB |
| **Lite** + CPU components (no RTX GPU) | ~135 MB + ~60 MB, once on first start | ~0.6 GB |
| **Full** (GPU components included, works offline) | ~1.5 GB | ~3.9 GB |

> [!NOTE]
> Scans run 100% locally: your files and their signatures never leave your PC. DupeClean uses the internet only to download its AI components on first start (lite package) and to check for updates, which you can turn off.

---

## ⚡ Quick Start (Portable - Recommended)

For 99% of users, **no installation, no Python, and no command line setup is required**:

1. From the [latest release](https://github.com/MarcSant71/DupeClean/releases/latest), download one of the two packages:
   * **`DupeClean-v2.4.0-windows-lite.zip`** (~144 MB, recommended). Extract it with Windows itself (right-click → *Extract All*). On first start DupeClean detects your GPU and downloads its AI components once (internet needed only this time): about 1.4 GB with an NVIDIA RTX GPU, about 60 MB without one. They are saved inside the DupeClean folder. If you add an NVIDIA RTX GPU later, DupeClean notices it when it opens and offers its GPU components.
   * **`DupeClean-v2.4.0-windows-full.7z`** (~1.55 GB). Everything included, nothing downloaded later: for offline PCs. Extract it with [7-Zip](https://www.7-Zip.org/) or WinRAR.
2. Launch **`DupeClean.exe`**. No Python, CUDA Toolkit or installer is needed.

The other files on the release page (`…-update-only.zip`, `update.json`) are used by DupeClean's in-app updater; you don't need to download them.

What changed in each version: see the [version history](CHANGELOG.md).

> [!NOTE]
> **Persistent Cache (`Clear Cache`):** DupeClean stores computed file hashes and visual embeddings in `data/database.sqlite` so repeated scans run much faster. The cache cleans itself, so you normally never need to clear it: entries of files deleted or moved through DupeClean are dropped immediately, and after each completed scan the entries of files or whole scanned folders that no longer exist are removed and the database file is compacted once enough space was freed (folders on a disconnected USB drive or offline NAS are kept). For troubleshooting, to forget a drive you will never reconnect, or to force a full recomputation, use **⋯ → Clear Cache…** at the right end of the top action bar; it shows how many signatures will be lost and asks for confirmation. Saved folder lists and preferences are always preserved. Only one DupeClean can use a database at a time: opening it again brings the open window to the front. *(Note: the next scan after clearing recomputes every file, which can take hours on large libraries.)*
>
> **Updates:** From v1.9.8 on, DupeClean checks for new releases when it opens and shows an **Update to X** button in the top action bar. Most updates download only the new `DupeClean.exe` (about 18 MB), restart the app and keep your `data/` folder; updates that change the bundled libraries download the updated runtime automatically or open the download page (if updating manually, extract into a new folder and copy your `data/` folder into it). Use **⋯ → Check for Updates** to check manually or to turn off the check at startup.
>
> **Diagnostic Logs (`logs/`):** Genuine per-file read, hash, or decode failures that remain unreadable after automatic recovery/CPU fallbacks are recorded lazily in `logs/error.log` (`YYYY-MM-DD HH:MM:SS - <path> - <error>`, rotated at 5 MB) with a completion notice on the status bar, while unexpected critical application faults are logged separately in `logs/crash.log`.

---

## 💻 System Requirements

* **Operating System:** Windows 10 or Windows 11 (64-bit).
* **Processor (CPU):** Any 64-bit x86_64 multi-core CPU (universal CPU fallback supports all 3 modes out of the box).
* **Disk Space:** about 4 GB with the GPU components, about 0.6 GB without them (see [Package Size](#-package-size--architecture-transparency)).
* **Internet:** only once, for the lite package to download its AI components on first start (the full package works offline), plus the optional update check.
* **GPU (Recommended for Superior Performance):** Dedicated NVIDIA GeForce RTX (30, 40, or 50 Series) with Compute Capability ≥ 8.6 (4 GB VRAM minimum, 8 GB+ recommended) and NVIDIA Driver **570.xx or newer** (the portable package uses CUDA 12.8; RTX 50 Series cards require 570+). Without a compatible RTX GPU, DupeClean runs in CPU Mode (`NO GPU`).

*(Note: Python and PyTorch are **not** required if you use the pre-built portable package above).*

---

## 🛠️ Running from Source (Developers & Advanced Users)

> [!NOTE]
> **This section is strictly optional!**  
> For normal use, the portable **lite** package above is the smallest download (~135 MB). Running from source is for development, or if you already have Python and PyTorch with CUDA on your system (e.g., for AI/ML development, Stable Diffusion, or ComfyUI). The repository download is **~45 MB** (mostly the offline DINOv2 model).

**Prerequisites:** Windows 10/11 x64, **Python 3.10 or newer** (required by PyAV 17), Git, and — for GPU acceleration — an NVIDIA RTX GPU with a recent driver (see [System Requirements](#-system-requirements)). FFmpeg does **not** need to be installed: PyAV ships its own FFmpeg 8 libraries.

### 1. Clone the Repository
```powershell
git clone https://github.com/MarcSant71/DupeClean.git
cd DupeClean
```

### 2. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 3. Install PyTorch (RTX CUDA or CPU)
Install the PyTorch build matching your hardware:
```powershell
# RTX 30 / 40 / 50 Series - CUDA 12.8, same CUDA as the portable package (NVIDIA driver 570+):
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Alternative: newest PyTorch release with CUDA 13.0 (NVIDIA driver 580+):
pip install torch --index-url https://download.pytorch.org/whl/cu130

# CPU-only systems (no NVIDIA GPU):
pip install torch
```

### 4. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 5. Run the Application
Double-click `scripts\run.bat` or run via terminal:
```powershell
python main.py
```

### 6. Build Standalone Portable Distribution (Optional)
To freeze the application into a standalone package with PyInstaller:
```powershell
.\scripts\build.bat
```
* PyInstaller is installed into `.venv` automatically if missing.
* The build **deletes** any previous `build\` and `dist\DupeClean\` folders, then creates `dist\DupeClean\DupeClean.exe`.
* To also produce the compressed release archive `dist\DupeClean-vX.Y.Z-windows-full.7z` (plus the lite package and the components packs), install [7-Zip](https://www.7-zip.org/) in `C:\Program Files\7-Zip` (or have `7z.exe` on `PATH`); without it the build stops after the folder.
* Build with a **stable** PyTorch release (not a nightly) for distributable packages.

### 7. Validate Video Matching (Optional, Developers)
`scripts/validation/` builds a ground-truth set of real video duplicates (re-encodes, downscales, remuxes, letterbox, legacy AVI, trims) from your own folders and measures recall, false positives and speed of the engine. It requires the `ffmpeg`/`ffprobe` command-line tools on `PATH` (sources are only read):
```powershell
python scripts\validation\build_video_dataset.py --out D:\DupeCleanValidation\VALID_VIDEO --source D:\Videos
python scripts\validation\eval_videos.py D:\DupeCleanValidation\VALID_VIDEO --label my-change
```

---

## 📄 License

Distributed under the **GNU General Public License v3.0 (GPLv3)**. See [`LICENSE`](LICENSE) for more details.
Copyright &copy; 2026 Marcelo Santos &bull; Dominio Digital.

