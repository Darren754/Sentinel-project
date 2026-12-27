"""Picamera2 helpers for preview startup, frame conversion, and cleanup."""

from __future__ import annotations

import os
from typing import Any, Optional


CAMERA_MAIN_SIZE = (640, 480)
CAMERA_MAIN_FORMAT = "XRGB8888"


def camera_main_config() -> dict:
    return {"size": CAMERA_MAIN_SIZE, "format": CAMERA_MAIN_FORMAT}


def display_available(environ: Optional[dict] = None) -> bool:
    env = os.environ if environ is None else environ
    return bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def camera_frame_to_rgb(frame):
    """Convert a Picamera2 frame to 3-channel RGB.

    Picamera2 XRGB8888 frames are 4-channel and stored as B, G, R, X in numpy
    (OpenCV BGRA). RGB888 frames are treated as already RGB.
    """
    if frame is None:
        return None

    import numpy as np

    arr = np.asarray(frame)
    if arr.ndim == 2:
        import cv2  # type: ignore

        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3:
        raise ValueError(f"Unsupported camera frame shape: {arr.shape}")

    channels = int(arr.shape[2])
    if channels == 3:
        return arr
    if channels == 4:
        import cv2  # type: ignore

        return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Unsupported camera frame channel count: {channels}")


def camera_frame_to_gray(frame):
    rgb = camera_frame_to_rgb(frame)
    if rgb is None:
        return None
    import cv2  # type: ignore

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def close_picamera(picam2: Any, *, stop_preview: bool = True) -> None:
    """Stop preview/camera and release the handle. Safe to call more than once."""
    if picam2 is None:
        return
    if getattr(picam2, "_sentinel_closed", False) is True:
        return
    try:
        picam2._sentinel_closed = True
    except Exception:
        pass

    if stop_preview:
        try:
            picam2.stop_preview()
        except Exception:
            pass
    try:
        picam2.stop()
    except Exception:
        pass
    try:
        picam2.close()
    except Exception:
        pass


def configure_picamera(picam2: Any) -> None:
    picam2.configure(picam2.create_preview_configuration(main=camera_main_config()))


def configured_main_format(picam2: Any) -> str:
    try:
        return str(picam2.camera_configuration()["main"]["format"])
    except Exception:
        return CAMERA_MAIN_FORMAT


def start_preview_camera(preview_mode: str, log) -> Optional[Any]:
    """Start QTGL/DRM preview before the asyncio loop. Fall back on failure."""
    preview_mode = str(preview_mode).lower()
    if preview_mode not in {"qtgl", "drm"}:
        return None

    if preview_mode == "qtgl" and not display_available():
        log.warning(
            "QTGL preview requires a desktop session (DISPLAY or WAYLAND_DISPLAY). "
            "Continuing without preview."
        )
        return None

    picam2 = None
    try:
        from picamera2 import Picamera2, Preview  # type: ignore

        picam2 = Picamera2()
        configure_picamera(picam2)
        log.info(
            "Preview enabled (%s); camera main format=%s",
            preview_mode,
            configured_main_format(picam2),
        )
        preview_target = Preview.QTGL if preview_mode == "qtgl" else Preview.DRM
        picam2.start_preview(preview_target)
        picam2.start()
        return picam2
    except Exception as exc:
        log.warning(
            "Failed to start %s preview (%s). Continuing without preview.",
            preview_mode,
            exc,
        )
        close_picamera(picam2, stop_preview=True)
        return None
    except BaseException:
        close_picamera(picam2, stop_preview=True)
        raise
