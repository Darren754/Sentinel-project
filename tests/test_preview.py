from __future__ import annotations

import logging
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.camera import (
    CAMERA_MAIN_FORMAT,
    camera_frame_to_gray,
    camera_frame_to_rgb,
    camera_main_config,
    close_picamera,
    display_available,
    start_preview_camera,
)


class FrameConversionTests(unittest.TestCase):
    def test_xrgb8888_config(self) -> None:
        self.assertEqual(camera_main_config()["format"], "XRGB8888")
        self.assertEqual(CAMERA_MAIN_FORMAT, "XRGB8888")

    def test_four_channel_xrgb_converts_to_rgb(self) -> None:
        frame = np.zeros((4, 5, 4), dtype=np.uint8)
        frame[..., 0] = 10  # B
        frame[..., 1] = 20  # G
        frame[..., 2] = 30  # R
        frame[..., 3] = 255

        rgb = camera_frame_to_rgb(frame)
        self.assertEqual(rgb.shape, (4, 5, 3))
        self.assertEqual(rgb[0, 0].tolist(), [30, 20, 10])

        gray = camera_frame_to_gray(frame)
        self.assertEqual(gray.shape, (4, 5))

    def test_three_channel_rgb_passthrough(self) -> None:
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        frame[0, 0] = (9, 8, 7)
        rgb = camera_frame_to_rgb(frame)
        self.assertEqual(rgb[0, 0].tolist(), [9, 8, 7])


class DisplayDetectionTests(unittest.TestCase):
    def test_wayland_counts_as_display(self) -> None:
        self.assertTrue(display_available({"WAYLAND_DISPLAY": "wayland-0"}))
        self.assertTrue(display_available({"DISPLAY": ":0"}))
        self.assertFalse(display_available({}))


class CameraCleanupTests(unittest.TestCase):
    def test_close_picamera_is_idempotent(self) -> None:
        cam = MagicMock()
        close_picamera(cam)
        close_picamera(cam)
        cam.stop_preview.assert_called_once()
        cam.stop.assert_called_once()
        cam.close.assert_called_once()

    def test_preview_start_failure_releases_camera(self) -> None:
        cam = MagicMock()
        cam.camera_configuration.return_value = {"main": {"format": "XRGB8888"}}
        cam.start_preview.side_effect = RuntimeError("DRM commit failed")

        fake_picamera2 = types.ModuleType("picamera2")
        fake_picamera2.Picamera2 = MagicMock(return_value=cam)
        fake_picamera2.Preview = types.SimpleNamespace(QTGL="qtgl", DRM="drm")

        log = logging.getLogger("test-preview")
        with patch.dict(sys.modules, {"picamera2": fake_picamera2}):
            result = start_preview_camera("drm", log)

        self.assertIsNone(result)
        cam.stop_preview.assert_called()
        cam.stop.assert_called()
        cam.close.assert_called()

    def test_qtgl_without_display_skips_camera(self) -> None:
        log = logging.getLogger("test-preview")
        with patch("src.camera.display_available", return_value=False):
            with patch.dict(sys.modules, {"picamera2": types.ModuleType("picamera2")}):
                result = start_preview_camera("qtgl", log)
        self.assertIsNone(result)

    def test_preview_uses_xrgb8888(self) -> None:
        cam = MagicMock()
        cam.camera_configuration.return_value = {"main": {"format": "XRGB8888"}}
        fake_picamera2 = types.ModuleType("picamera2")
        fake_picamera2.Picamera2 = MagicMock(return_value=cam)
        fake_picamera2.Preview = types.SimpleNamespace(QTGL="qtgl", DRM="drm")

        log = logging.getLogger("test-preview")
        with patch.dict(sys.modules, {"picamera2": fake_picamera2}):
            with patch("src.camera.display_available", return_value=True):
                result = start_preview_camera("qtgl", log)

        self.assertIs(result, cam)
        cam.configure.assert_called_once()
        config_arg = cam.create_preview_configuration.call_args
        self.assertEqual(config_arg.kwargs["main"]["format"], "XRGB8888")
        cam.start_preview.assert_called_once_with("qtgl")
        cam.start.assert_called_once()


class MotionSensorFrameTests(unittest.TestCase):
    def test_motion_sensor_accepts_xrgb8888_frames(self) -> None:
        cam = MagicMock()
        frame = np.zeros((48, 64, 4), dtype=np.uint8)
        frame[..., 3] = 255
        cam.capture_array.return_value = frame

        fake_picamera2 = types.ModuleType("picamera2")
        fake_picamera2.Picamera2 = MagicMock(return_value=cam)

        import sentinel

        with patch.dict(sys.modules, {"picamera2": fake_picamera2}):
            sensor = sentinel.PiCameraMotionSensor(picam2=cam)
            triggered, direction, score, x_norm = sensor.check_motion_direction()
            rgb = sensor.get_last_frame_rgb()
            sensor.close()
            sensor.close()

        self.assertFalse(triggered)
        self.assertEqual(direction, "center")
        self.assertEqual(score, 0)
        self.assertEqual(rgb.shape, (48, 64, 3))
        cam.stop.assert_called_once()
        cam.close.assert_called_once()


class CliTests(unittest.TestCase):
    def test_preview_flag_choices(self) -> None:
        import sentinel

        parser = sentinel.build_arg_parser(sentinel.CFG)
        args = parser.parse_args(["--preview", "qtgl"])
        self.assertEqual(args.preview, "qtgl")
        args = parser.parse_args(["--preview", "drm"])
        self.assertEqual(args.preview, "drm")


if __name__ == "__main__":
    unittest.main()
