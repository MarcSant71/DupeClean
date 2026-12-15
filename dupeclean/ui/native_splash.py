"""
Native splash: shows the splash image with plain Win32 calls the moment Python starts.

On a first launch Windows checks every new DLL before it loads, and Qt alone is ~38 MB of them, so
the Qt splash could take seconds to appear. This window needs only ctypes (already loaded), shows a
pixel copy of the Qt splash (pre-rendered per display scale by scripts/make_native_splash.py) at the
same place, and is closed once the Qt splash is on top of it.

Import nothing heavy here: this module runs before PySide6 is imported.
"""

import ctypes
import sys
import threading
import zlib
from ctypes import wintypes
from typing import Optional

WM_DESTROY = 0x0002
WM_CLOSE = 0x0010
WS_POPUP = 0x80000000
WS_EX_LAYERED = 0x00080000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
SW_SHOWNOACTIVATE = 4
ULW_ALPHA = 0x02
AC_SRC_OVER, AC_SRC_ALPHA = 0x00, 0x01
SPI_GETWORKAREA = 0x0030
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
MONITOR_DEFAULTTOPRIMARY = 1
MDT_EFFECTIVE_DPI = 0

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON), ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HICON)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


def _declare_handles() -> None:
    """64-bit handles overflow ctypes' default int arguments: declare the calls that take them."""
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    ctypes.windll.shcore.GetDpiForMonitor.argtypes = [wintypes.HMONITOR, ctypes.c_int,
                                                      ctypes.POINTER(wintypes.UINT), ctypes.POINTER(wintypes.UINT)]


def pick_image(images: dict, scale_pct: int):
    """The image rendered for this display scale, or the closest one."""
    return images[min(images, key=lambda pct: abs(pct - scale_pct))]


def splash_position(work: tuple, scale_pct: int, logical_size: tuple) -> tuple:
    """Top-left in physical pixels, as the Qt splash computes it: centered in the primary work area
    in logical pixels ((available - size) // 2, relative to the screen origin), times the scale."""
    left, top, right, bottom = work
    scale = scale_pct / 100
    lw, lh = logical_size
    x = (round((right - left) / scale) - lw) // 2
    y = (round((bottom - top) / scale) - lh) // 2
    return round(x * scale), round(y * scale)


class NativeSplash:
    """The window lives on its own thread with its own message loop, so it stays responsive while
    the main thread is busy importing Qt."""

    def __init__(self):
        self._hwnd = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="native-splash", daemon=True)

    def start(self, timeout: float = 2.0) -> bool:
        self._thread.start()
        self._ready.wait(timeout)
        return self._hwnd is not None

    def close(self) -> None:
        if self._hwnd:
            ctypes.windll.user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
            self._hwnd = None
        self._thread.join(1.0)

    def _run(self) -> None:
        try:
            self._show()
        except Exception:
            self._hwnd = None
            self._ready.set()
            return
        msg = wintypes.MSG()
        user32 = ctypes.windll.user32
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def _show(self) -> None:
        from dupeclean.ui.native_splash_data import IMAGES, LOGICAL_SIZE

        user32, gdi32, kernel32 = ctypes.windll.user32, ctypes.windll.gdi32, ctypes.windll.kernel32
        _declare_handles()
        user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)  # physical pixels

        user32.MonitorFromPoint.restype = wintypes.HMONITOR
        user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        monitor = user32.MonitorFromPoint(wintypes.POINT(0, 0), MONITOR_DEFAULTTOPRIMARY)
        dpi_x, dpi_y = wintypes.UINT(96), wintypes.UINT(96)
        ctypes.windll.shcore.GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
        scale_pct = round(dpi_x.value * 100 / 96)
        work = wintypes.RECT()
        user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(work), 0)

        width, height, packed = pick_image(IMAGES, scale_pct)
        pixels = zlib.decompress(packed)
        if width * height * 4 != len(pixels):
            raise ValueError("splash image size mismatch")
        x, y = splash_position((work.left, work.top, work.right, work.bottom), scale_pct, LOGICAL_SIZE)
        if (width, height) != (round(LOGICAL_SIZE[0] * scale_pct / 100), round(LOGICAL_SIZE[1] * scale_pct / 100)):
            # No image for this exact scale: center the closest one on where the Qt splash will be
            x += (round(LOGICAL_SIZE[0] * scale_pct / 100) - width) // 2
            y += (round(LOGICAL_SIZE[1] * scale_pct / 100) - height) // 2

        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        hinst = kernel32.GetModuleHandleW(None)
        user32.DefWindowProcW.restype = LRESULT
        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]

        def wndproc(hwnd, msg, wparam, lparam):
            if msg == WM_DESTROY:
                user32.PostQuitMessage(0)
                return 0
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wndproc = WNDPROC(wndproc)  # keep a reference for the window's lifetime
        wc = WNDCLASSEXW(cbSize=ctypes.sizeof(WNDCLASSEXW), lpfnWndProc=self._wndproc, hInstance=hinst,
                         lpszClassName="DupeCleanNativeSplash")
        user32.RegisterClassExW(ctypes.byref(wc))
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                           wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
        hwnd = user32.CreateWindowExW(WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, "DupeCleanNativeSplash",
                                      "DupeClean", WS_POPUP, x, y, width, height, None, None, hinst, None)
        if not hwnd:
            raise OSError("CreateWindowExW failed")

        # Top-down 32-bit DIB holding the premultiplied BGRA pixels; per-pixel alpha keeps corners and shadow
        bmi = BITMAPINFOHEADER(biSize=ctypes.sizeof(BITMAPINFOHEADER), biWidth=width, biHeight=-height,
                               biPlanes=1, biBitCount=32, biCompression=0)
        user32.GetDC.restype = wintypes.HDC
        gdi32.CreateCompatibleDC.restype = wintypes.HDC
        gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP
        gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                           ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
        gdi32.SelectObject.restype = wintypes.HGDIOBJ
        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        screen_dc = user32.GetDC(None)
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        bits = ctypes.c_void_p()
        bitmap = gdi32.CreateDIBSection(mem_dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not bitmap or not bits:
            raise OSError("CreateDIBSection failed")
        ctypes.memmove(bits, pixels, len(pixels))
        old = gdi32.SelectObject(mem_dc, bitmap)
        blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
        user32.UpdateLayeredWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
                                               ctypes.POINTER(wintypes.SIZE), wintypes.HDC,
                                               ctypes.POINTER(wintypes.POINT), wintypes.COLORREF,
                                               ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD]
        ok = user32.UpdateLayeredWindow(hwnd, screen_dc, ctypes.byref(wintypes.POINT(x, y)),
                                        ctypes.byref(wintypes.SIZE(width, height)), mem_dc,
                                        ctypes.byref(wintypes.POINT(0, 0)), 0, ctypes.byref(blend), ULW_ALPHA)
        gdi32.SelectObject(mem_dc, old)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(None, screen_dc)
        if not ok:
            user32.DestroyWindow(hwnd)
            raise OSError("UpdateLayeredWindow failed")
        user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
        self._hwnd = hwnd
        self._ready.set()


def show() -> Optional[NativeSplash]:
    """Show the native splash in the packaged app on Windows; None when not applicable or on any failure."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return None
    if any(a.startswith("--multiprocessing-fork") for a in sys.argv):  # worker processes show no UI
        return None
    try:
        splash = NativeSplash()
        return splash if splash.start() else None
    except Exception:
        return None
