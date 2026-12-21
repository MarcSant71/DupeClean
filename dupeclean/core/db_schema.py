"""
Validator, structural contract, and migration manager for database.sqlite.
On startup, ensures that old or restored databases match the structure expected
by the current executable version, safely migrating or resetting the cache
when incompatible/corrupted (preserving user settings).
"""

import sqlite3
import threading
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

CURRENT_SCHEMA_VERSION = 10

# Expected structural contract for the current executable: {table: (pk_column, {columns})}
EXPECTED_TABLES: Dict[str, Tuple[str, Set[str]]] = {
    "cache_exact": (
        "path",
        {"path", "size", "mtime", "prefix_hash", "full_hash", "volume_id", "file_id"},
    ),
    "cache_images": (
        "path",
        {"path", "size", "mtime", "embedding", "volume_id", "file_id", "prefix_hash", "verify_thumb", "image_info",
         "color_v"},
    ),
    "cache_videos": (
        "path",
        {"path", "size", "mtime", "duration", "embedding", "volume_id", "file_id", "prefix_hash"},
    ),
    "app_settings": (
        "key",
        {"key", "value"},
    ),
}

EXPECTED_INDEXES: Set[str] = {
    "idx_exact_size",
    "idx_exact_fileid",
    "idx_exact_prefix_h",
    "idx_images_size",
    "idx_images_fileid",
    "idx_images_prefix_h",
    "idx_videos_size",
    "idx_videos_fileid",
    "idx_videos_prefix_h",
}

LEGACY_INDEXES: Tuple[str, ...] = (
    "idx_exact_lookup",
    "idx_images_lookup",
    "idx_videos_lookup",
    "idx_exact_prefix",
    "idx_images_prefix",
    "idx_videos_prefix",
)

# Additive columns compatible with ALTER TABLE ADD COLUMN
_ADDITIVE_COLUMNS: Dict[str, List[Tuple[str, str]]] = {
    "cache_exact": [
        ("volume_id", "INTEGER DEFAULT 0"),
        ("file_id", "INTEGER DEFAULT 0"),
    ],
    "cache_images": [
        ("volume_id", "INTEGER DEFAULT 0"),
        ("file_id", "INTEGER DEFAULT 0"),
        ("prefix_hash", "TEXT"),
        ("verify_thumb", "BLOB"),
        ("image_info", "TEXT"),
        ("color_v", "INTEGER DEFAULT 0"),
    ],
    "cache_videos": [
        ("volume_id", "INTEGER DEFAULT 0"),
        ("file_id", "INTEGER DEFAULT 0"),
        ("prefix_hash", "TEXT"),
    ],
}


@dataclass
class SchemaInitResult:
    """Result of schema validation/adaptation on startup."""

    status: str  # "ok" | "created" | "migrated" | "reset"
    from_version: int
    to_version: int
    reason: Optional[str] = None
    preserved_settings: bool = False


class FutureSchemaError(Exception):
    """Raised when the .db on disk belongs to a newer version than supported."""

    def __init__(self, db_version: int, expected_version: int, db_path: Path):
        self.db_version = db_version
        self.expected_version = expected_version
        self.db_path = db_path
        super().__init__(
            f"Database schema v{db_version} is newer than supported v{expected_version}."
        )


def _apply_structural_pragmas(conn: sqlite3.Connection, is_fresh: bool = False) -> None:
    """Apply WAL and page_size pragmas (page_size only on file creation)."""
    if is_fresh:
        conn.execute("PRAGMA page_size = 8192;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA journal_size_limit = 67108864;")
    conn.execute("PRAGMA wal_autocheckpoint = 2000;")


def _create_all_tables(conn: sqlite3.Connection) -> None:
    """Create all structural contract tables if they do not exist."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS cache_exact (
            path TEXT PRIMARY KEY,
            size INTEGER NOT NULL,
            mtime REAL NOT NULL,
            prefix_hash TEXT,
            full_hash TEXT,
            volume_id INTEGER DEFAULT 0,
            file_id INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS cache_images (
            path TEXT PRIMARY KEY,
            size INTEGER NOT NULL,
            mtime REAL NOT NULL,
            volume_id INTEGER DEFAULT 0,
            file_id INTEGER DEFAULT 0,
            prefix_hash TEXT,
            image_info TEXT,
            color_v INTEGER DEFAULT 0,
            embedding BLOB NOT NULL,
            verify_thumb BLOB
        );

        CREATE TABLE IF NOT EXISTS cache_videos (
            path TEXT PRIMARY KEY,
            size INTEGER NOT NULL,
            mtime REAL NOT NULL,
            duration REAL NOT NULL,
            volume_id INTEGER DEFAULT 0,
            file_id INTEGER DEFAULT 0,
            prefix_hash TEXT,
            embedding BLOB NOT NULL
        );

        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )


def _ensure_indexes(conn: sqlite3.Connection) -> None:
    """Drop obsolete indexes and ensure all current partial indexes exist."""
    for idx in LEGACY_INDEXES:
        conn.execute(f"DROP INDEX IF EXISTS {idx};")

    conn.execute("CREATE INDEX IF NOT EXISTS idx_exact_size ON cache_exact(size);")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_exact_fileid ON cache_exact(file_id, volume_id) WHERE file_id != 0;"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_exact_prefix_h ON cache_exact(prefix_hash, size) WHERE prefix_hash IS NOT NULL;"
    )

    conn.execute("CREATE INDEX IF NOT EXISTS idx_images_size ON cache_images(size);")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_images_fileid ON cache_images(file_id, volume_id) WHERE file_id != 0;"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_images_prefix_h ON cache_images(prefix_hash, size) WHERE prefix_hash IS NOT NULL;"
    )

    conn.execute("CREATE INDEX IF NOT EXISTS idx_videos_size ON cache_videos(size);")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_videos_fileid ON cache_videos(file_id, volume_id) WHERE file_id != 0;"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_videos_prefix_h ON cache_videos(prefix_hash, size) WHERE prefix_hash IS NOT NULL;"
    )


def _inspect_schema(conn: sqlite3.Connection) -> Tuple[bool, bool, str]:
    """
    Checks tables, primary keys, required columns, and indexes.
    Returns (tables_and_cols_ok, indexes_ok, detail_reason).
    """
    existing_tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    }

    for table_name, (expected_pk, expected_cols) in EXPECTED_TABLES.items():
        if table_name not in existing_tables:
            return False, False, f"missing table '{table_name}'"

        info = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
        col_names = {row[1] for row in info}
        pk_cols = {row[1] for row in info if row[5] > 0}

        missing_cols = expected_cols - col_names
        if missing_cols:
            return False, False, f"missing columns in '{table_name}': {sorted(missing_cols)}"
        if pk_cols != {expected_pk}:
            return False, False, f"incompatible PK in '{table_name}': {sorted(pk_cols)}"

    existing_indexes = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index';").fetchall()
    }
    missing_indexes = EXPECTED_INDEXES - existing_indexes
    if missing_indexes:
        return True, False, f"missing indexes: {sorted(missing_indexes)}"

    return True, True, "ok"


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """Add expected evolutionary columns to existing tables."""
    for table_name, cols_to_add in _ADDITIVE_COLUMNS.items():
        existing_cols = {
            row[1] for row in conn.execute(f"PRAGMA table_info({table_name});").fetchall()
        }
        for col_name, col_def in cols_to_add:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};")


def _set_signature_version_v2(conn: sqlite3.Connection, invalidate_if_needed: bool) -> None:
    """Ensure v2_head_tail marking for exact Head 4KB + Tail 4KB signatures."""
    if invalidate_if_needed:
        cur = conn.execute("SELECT value FROM app_settings WHERE key = 'signature_version';")
        row = cur.fetchone()
        if not row or row[0] != "v2_head_tail":
            conn.execute("UPDATE cache_exact SET prefix_hash = NULL;")
    conn.execute(
        """
        INSERT INTO app_settings (key, value) VALUES ('signature_version', 'v2_head_tail')
        ON CONFLICT(key) DO UPDATE SET value = excluded.value;
        """
    )


def _migrate_0_to_1(conn: sqlite3.Connection) -> None:
    """Bring legacy databases without PRAGMA user_version to the v1 structure."""
    _create_all_tables(conn)
    _add_missing_columns(conn)
    _ensure_indexes(conn)

    # Purge obsolete-dimension embeddings while preserving tombstones (duration == -1.0)
    conn.execute("DELETE FROM cache_images WHERE length(embedding) != 1536 AND length(embedding) != 0;")
    conn.execute("DELETE FROM cache_videos WHERE length(embedding) != 7680 AND duration != -1.0;")
    _set_signature_version_v2(conn, invalidate_if_needed=True)


def _migrate_1_to_2(conn: sqlite3.Connection) -> None:
    """Invalidate only cache_images after image engine visual recalibration (EXIF, alpha, Hamming, ALPHA=1.2)."""
    conn.execute("DELETE FROM cache_images;")


def _migrate_2_to_3(conn: sqlite3.Connection) -> None:
    """Invalidate only cache_videos after timestamp-exact seek, letterbox crop, and VIDEO_ALPHA=1.0 update."""
    conn.execute("DELETE FROM cache_videos;")


def _migrate_3_to_4(conn: sqlite3.Connection) -> None:
    """
    Recreate cache_images and cache_videos with optimal column layout (embedding BLOB last
    so small metadata stays inline ahead of overflow pages) after upgrading visual signatures
    to Hybrid DINOv2-ViT-S/14 + YCbCr 2D DCT and native pillow-heif HEIC decoding.
    Preserves cache_exact and user app_settings completely.
    """
    conn.execute("DROP TABLE IF EXISTS cache_images;")
    conn.execute("DROP TABLE IF EXISTS cache_videos;")
    _create_all_tables(conn)
    _ensure_indexes(conn)


def _migrate_4_to_5(conn: sqlite3.Connection) -> None:
    """Invalidate only cache_videos after the letterbox crop fix (dark-but-textured borders are content)."""
    conn.execute("DELETE FROM cache_videos;")


def _migrate_5_to_6(conn: sqlite3.Connection) -> None:
    """Invalidate only cache_videos: samples now honor display rotation and NVDEC uses hwaccel (fixes HEVC-in-MKV)."""
    conn.execute("DELETE FROM cache_videos;")


def _migrate_6_to_7(conn: sqlite3.Connection) -> None:
    """
    Add cache_images.verify_thumb (64 px RGB thumbnail kept from the embedding decode) so the pixel
    verification pass never re-reads image files. Embeddings are preserved: old rows get their
    thumbnail the first time they are verified.
    """
    _add_missing_columns(conn)


def _migrate_7_to_8(conn: sqlite3.Connection) -> None:
    """
    Invalidate only cache_videos: samples are now placed on the VIDEO track duration and re-seek earlier
    when a seek resumes past the target (MP4 start_time offsets / open GOPs), so identical videos in
    other codecs or containers get the same signature. Old rows were sampled at different moments.
    """
    conn.execute("DELETE FROM cache_videos;")


def _migrate_8_to_9(conn: sqlite3.Connection) -> None:
    """
    Add cache_images.image_info ("WxH:date flag", read from the image header) for Replace with Best
    Version. Nothing is invalidated: a file's header is read the first time it is needed.
    """
    _add_missing_columns(conn)


def _migrate_9_to_10(conn: sqlite3.Connection) -> None:
    """
    Add cache_images.color_v: 1 when the row was computed from pixels converted to sRGB (embedded ICC
    profile applied). Old rows start at 0 and are not deleted: the next scan reads only their header,
    keeps rows of images without a non-sRGB profile (most of them) and recomputes only the others.
    """
    _add_missing_columns(conn)


MIGRATIONS: Dict[int, Callable[[sqlite3.Connection], None]] = {
    0: _migrate_0_to_1,
    1: _migrate_1_to_2,
    2: _migrate_2_to_3,
    3: _migrate_3_to_4,
    4: _migrate_4_to_5,
    5: _migrate_5_to_6,
    6: _migrate_6_to_7,
    7: _migrate_7_to_8,
    8: _migrate_8_to_9,
    9: _migrate_9_to_10,
}

# Tables each migration rewrites (DELETE/DROP read every page of the table): the upgrade's I/O, used to
# report its real progress. Migrations that only touch the schema (columns, indexes) read almost nothing.
MIGRATION_REWRITTEN_TABLES: Dict[int, Tuple[str, ...]] = {
    0: ("cache_images", "cache_videos"),
    1: ("cache_images",),
    2: ("cache_videos",),
    3: ("cache_images", "cache_videos"),
    4: ("cache_videos",),
    5: ("cache_videos",),
    7: ("cache_videos",),
}

_PROGRESS_POLL_S = 0.2


def _estimate_table_bytes(conn: sqlite3.Connection, table: str) -> int:
    """
    Bytes a full rewrite of `table` reads, estimated without scanning it: row count (SQLite counts through
    the smallest index) x average row size of a 64-row sample. Measured on a 500k-row cache_videos:
    3.88 GB estimated, 3.87 GB read by the DELETE.
    """
    try:
        rows = int(conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0])
        if rows <= 0:
            return 0
        sample = conn.execute(f"SELECT * FROM {table} LIMIT 64;").fetchall()
        sizes = [
            sum(len(v) if isinstance(v, (bytes, str)) else 8 for v in row) + 16 for row in sample
        ]
        return rows * (sum(sizes) // max(1, len(sizes)))
    except sqlite3.Error:
        return 0


def _estimate_upgrade_bytes(conn: sqlite3.Connection, from_version: int) -> int:
    tables: Set[str] = set()
    for ver in range(from_version, CURRENT_SCHEMA_VERSION):
        tables.update(MIGRATION_REWRITTEN_TABLES.get(ver, ()))
    existing = {
        row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table';").fetchall()
    }
    return sum(_estimate_table_bytes(conn, t) for t in sorted(tables & existing))


class _UpgradeProgress:
    """
    Reports an upgrade's real progress: bytes this process has read since it started over the estimated
    bytes of the upgrade (Windows I/O accounting, see io_stats). A thread samples it because a DELETE of a
    whole table is a single SQLite instruction: no progress handler runs while it works.
    """

    def __init__(self, callback: Callable[[float], None], expected_bytes: int):
        from dupeclean.core.io_stats import ProcessReadMeter

        self._callback = callback
        self._expected = max(1, expected_bytes)
        self._meter = ProcessReadMeter()
        self._start = self._meter.total_read_bytes()
        self._stop = threading.Event()
        self._last_pct = -1
        self._thread: Optional[threading.Thread] = None

    def _emit(self, fraction: float) -> None:
        pct = int(fraction * 100)
        if pct != self._last_pct:
            self._last_pct = pct
            with suppress(Exception):
                self._callback(fraction)

    def _run(self) -> None:
        while not self._stop.wait(_PROGRESS_POLL_S):
            now = self._meter.total_read_bytes()
            if now is None or self._start is None:
                return
            self._emit(min(0.99, (now - self._start) / self._expected))

    def __enter__(self) -> "_UpgradeProgress":
        self._emit(0.0)
        if self._start is not None:
            self._thread = threading.Thread(target=self._run, name="DbUpgradeProgress", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._emit(1.0)


def _rescue_app_settings(db_path: Path) -> List[Tuple[str, str]]:
    """Attempt to rescue user preferences in app_settings before recreating the database."""
    if not db_path.exists():
        return []
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        rows = conn.execute(
            "SELECT key, value FROM app_settings WHERE key != 'signature_version';"
        ).fetchall()
        return [(str(k), str(v)) for k, v in rows]
    except Exception:
        return []
    finally:
        if conn is not None:
            with suppress(Exception):
                conn.close()


def _unlink_db_files(db_path: Path) -> None:
    """Remove the .db and sidecar files (-wal, -shm, -journal) for a clean recreation."""
    for suffix in ("", "-wal", "-shm", "-journal"):
        target = db_path if not suffix else db_path.with_name(f"{db_path.name}{suffix}")
        if target.exists():
            target.unlink()


def _create_fresh_db(db_path: Path, rescued_settings: Optional[List[Tuple[str, str]]] = None) -> None:
    """Create a clean database at the current version and restore rescued app_settings."""
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    try:
        _apply_structural_pragmas(conn, is_fresh=True)
        _create_all_tables(conn)
        _ensure_indexes(conn)
        _set_signature_version_v2(conn, invalidate_if_needed=False)
        if rescued_settings:
            conn.executemany(
                "INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?);",
                rescued_settings,
            )
        conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};")
        conn.commit()
    finally:
        conn.close()


def _recreate_tables_in_place(db_path: Path, rescued_settings: List[Tuple[str, str]]) -> None:
    """Fallback if the file is locked against unlink: drop and recreate tables in place."""
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    try:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        ]
        for tbl in tables:
            conn.execute(f'DROP TABLE IF EXISTS "{tbl}";')
        _apply_structural_pragmas(conn, is_fresh=False)
        _create_all_tables(conn)
        _ensure_indexes(conn)
        _set_signature_version_v2(conn, invalidate_if_needed=False)
        if rescued_settings:
            conn.executemany(
                "INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?);",
                rescued_settings,
            )
        conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};")
        conn.commit()
    finally:
        conn.close()


def reset_database_preserving_settings(db_path: Path, reason: str = "reset") -> SchemaInitResult:
    """Recreate the database from scratch preserving readable app_settings without keeping an old backup."""
    rescued = _rescue_app_settings(db_path)
    try:
        _unlink_db_files(db_path)
        _create_fresh_db(db_path, rescued_settings=rescued)
    except PermissionError:
        _recreate_tables_in_place(db_path, rescued)
    return SchemaInitResult(
        status="reset",
        from_version=0,
        to_version=CURRENT_SCHEMA_VERSION,
        reason=reason,
        preserved_settings=bool(rescued),
    )


def ensure_database_schema(
    db_path: Path,
    progress_callback: Optional[Callable[[str], None]] = None,
    fraction_callback: Optional[Callable[[float], None]] = None,
) -> SchemaInitResult:
    """
    Validate at startup whether the .db file matches the current executable schema.
    - If empty/missing: create at the current version.
    - If older compatible version: notify optional progress_callback, migrate, and update user_version silently.
      fraction_callback (optional, may be called from another thread) gets the upgrade's real progress 0..1.
    - If future version (> CURRENT_SCHEMA_VERSION): raise FutureSchemaError without modifying the file.
    - If corrupted or structurally incompatible: preserve app_settings and recreate cleanly.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    known_from_version = 0
    conn: Optional[sqlite3.Connection] = None

    try:
        conn = sqlite3.connect(str(db_path), timeout=60.0)
        known_from_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])

        if known_from_version > CURRENT_SCHEMA_VERSION:
            raise FutureSchemaError(known_from_version, CURRENT_SCHEMA_VERSION, db_path)

        existing_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }

        # 1. Newly created or empty database
        if not existing_tables and known_from_version == 0:
            conn.close()
            conn = None
            _create_fresh_db(db_path)
            return SchemaInitResult(
                status="created",
                from_version=0,
                to_version=CURRENT_SCHEMA_VERSION,
            )

        _apply_structural_pragmas(conn, is_fresh=False)

        # 2. Fast-path: already marked at the current version
        if known_from_version == CURRENT_SCHEMA_VERSION:
            tables_ok, indexes_ok, detail = _inspect_schema(conn)
            if tables_ok and indexes_ok:
                conn.commit()
                return SchemaInitResult(
                    status="ok",
                    from_version=known_from_version,
                    to_version=CURRENT_SCHEMA_VERSION,
                )
            if tables_ok and not indexes_ok:
                _ensure_indexes(conn)
                conn.commit()
                return SchemaInitResult(
                    status="migrated",
                    from_version=known_from_version,
                    to_version=CURRENT_SCHEMA_VERSION,
                    reason=detail,
                )
            raise ValueError(f"Schema marked v{known_from_version} failed validation: {detail}")

        # 3. Older version (0 <= db_ver < CURRENT_SCHEMA_VERSION): migrate.
        # No whole-file integrity check first: PRAGMA quick_check read 1.2-1.6x the file (32 GB for a
        # 20 GB cache, minutes on iSCSI) to guard tables the migrations mostly rewrite anyway. A corrupted
        # page met by a migration raises sqlite3.DatabaseError -> reset below, settings preserved.
        if progress_callback is not None:
            progress_callback("Upgrading database...")
        expected = _estimate_upgrade_bytes(conn, known_from_version) if fraction_callback else 0
        tracker = _UpgradeProgress(fraction_callback, expected) if fraction_callback else nullcontext()
        with tracker:
            ver = known_from_version
            while ver < CURRENT_SCHEMA_VERSION:
                migrator = MIGRATIONS.get(ver)
                if migrator is None:
                    raise ValueError(f"No migration path from schema v{ver} to v{ver + 1}.")
                migrator(conn)
                ver += 1

        tables_ok, indexes_ok, detail = _inspect_schema(conn)
        if not (tables_ok and indexes_ok):
            raise ValueError(f"Post-migration validation failed: {detail}")

        conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION};")
        conn.commit()
        return SchemaInitResult(
            status="migrated",
            from_version=known_from_version,
            to_version=CURRENT_SCHEMA_VERSION,
        )

    except FutureSchemaError:
        raise
    except (sqlite3.DatabaseError, ValueError) as exc:
        if conn is not None:
            with suppress(Exception):
                conn.close()
            conn = None
        result = reset_database_preserving_settings(db_path, reason=str(exc))
        result.from_version = known_from_version
        return result
    finally:
        if conn is not None:
            with suppress(Exception):
                conn.close()
