from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import sentinel


class FakeServoChannel:
    def __init__(self) -> None:
        self.writes: list[int] = []
        self._angle = None

    @property
    def angle(self):
        return self._angle

    @angle.setter
    def angle(self, value) -> None:
        self._angle = value
        self.writes.append(int(value))


class FakeKit:
    def __init__(self) -> None:
        self.servo = [FakeServoChannel() for _ in range(16)]


class ServoSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._original_cfg = sentinel.CFG
        sentinel.CFG = sentinel.Settings()

    def tearDown(self) -> None:
        sentinel.CFG = self._original_cfg

    def test_default_settings_leave_tilt_unconfigured(self) -> None:
        self.assertIsNone(sentinel.CFG.tilt_channel)
        self.assertFalse(sentinel.tilt_configured())
        sentinel.validate_servo_settings(sentinel.CFG)

    def test_load_settings_without_tilt_channel_keeps_tilt_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(
                "hardware:\n  servo_channel: 0\n  servo_left: 130\n  servo_center: 90\n  servo_right: 50\n",
                encoding="utf-8",
            )
            settings, loaded = sentinel.load_settings(path)

        self.assertTrue(loaded)
        self.assertIsNone(settings.tilt_channel)
        self.assertEqual(settings.tilt_up, 130)
        self.assertEqual(settings.tilt_center, 90)
        self.assertEqual(settings.tilt_down, 50)
        self.assertEqual(settings.tilt_min, 20)
        self.assertEqual(settings.tilt_max, 160)

    def test_load_settings_reads_explicit_tilt_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(
                "\n".join(
                    [
                        "hardware:",
                        "  servo_channel: 0",
                        "  tilt_channel: 1",
                        "  servo_left: 130",
                        "  servo_center: 90",
                        "  servo_right: 50",
                        "  tilt_min: 40",
                        "  tilt_max: 140",
                        "  tilt_up: 120",
                        "  tilt_center: 85",
                        "  tilt_down: 60",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            settings, loaded = sentinel.load_settings(path)

        self.assertTrue(loaded)
        self.assertEqual(settings.tilt_channel, 1)
        self.assertEqual(settings.tilt_min, 40)
        self.assertEqual(settings.tilt_max, 140)
        self.assertEqual(settings.tilt_up, 120)
        self.assertEqual(settings.tilt_center, 85)
        self.assertEqual(settings.tilt_down, 60)

    def test_channel_validation_rejects_out_of_range_and_collisions(self) -> None:
        with self.assertRaises(SystemExit):
            sentinel.validate_servo_settings(replace(sentinel.CFG, servo_channel=16))
        with self.assertRaises(SystemExit):
            sentinel.validate_servo_settings(replace(sentinel.CFG, servo_channel=15, tilt_channel=16))
        with self.assertRaises(SystemExit):
            sentinel.validate_servo_settings(replace(sentinel.CFG, servo_channel=15, tilt_channel=15))
        sentinel.validate_servo_settings(replace(sentinel.CFG, servo_channel=15, tilt_channel=14))

    def test_hardware_init_does_not_write_pwm(self) -> None:
        kit = FakeKit()
        servo = sentinel.Pca9685Servo(kit=kit)

        self.assertIsNone(servo._current_pan_angle)
        self.assertIsNone(servo._current_tilt_angle)
        self.assertEqual(kit.servo[0].writes, [])
        self.assertEqual(kit.servo[1].writes, [])

    def test_pan_commands_do_not_drive_unconfigured_tilt(self) -> None:
        kit = FakeKit()
        servo = sentinel.Pca9685Servo(kit=kit)

        servo.set_angle(90)
        asyncio.run(servo.move_to(pan_target=110, tilt_target=None))

        self.assertGreater(len(kit.servo[0].writes), 0)
        self.assertEqual(kit.servo[1].writes, [])
        self.assertIsNone(servo._tilt_channel)

    def test_move_to_tilt_requires_explicit_channel(self) -> None:
        kit = FakeKit()
        servo = sentinel.Pca9685Servo(kit=kit)
        with self.assertRaises(SystemExit):
            asyncio.run(servo.move_to(tilt_target=90))
        self.assertEqual(kit.servo[1].writes, [])

    def test_configured_tilt_uses_separate_limits(self) -> None:
        sentinel.CFG = replace(
            sentinel.CFG,
            tilt_channel=1,
            tilt_min=40,
            tilt_max=140,
            tilt_up=120,
            tilt_center=90,
            tilt_down=60,
            ramp_step_deg=10,
            ramp_step_ms=0,
        )
        kit = FakeKit()
        servo = sentinel.Pca9685Servo(kit=kit)

        asyncio.run(servo.move_to(tilt_target=200))

        self.assertEqual(kit.servo[0].writes, [])
        self.assertTrue(kit.servo[1].writes)
        self.assertTrue(all(40 <= angle <= 140 for angle in kit.servo[1].writes))
        self.assertEqual(servo._current_tilt_angle, 140)

    def test_first_center_move_writes_hold_without_assuming_hardware_was_centered(self) -> None:
        kit = FakeKit()
        servo = sentinel.Pca9685Servo(kit=kit)

        asyncio.run(servo.move_to(pan_target=sentinel.CFG.servo_center))

        self.assertEqual(kit.servo[0].writes, [sentinel.CFG.servo_center])
        self.assertEqual(kit.servo[1].writes, [])

    def test_servo_test_tilt_without_config_fails_cleanly(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch("sys.argv", ["sentinel.py", "--simulate", "servo-test", "tilt", "up"]):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    sentinel.dispatch_cli()
        self.assertIn("Tilt is not configured", str(raised.exception))

    def test_servo_test_pan_simulate_succeeds_without_tilt(self) -> None:
        stdout = io.StringIO()
        with patch("sys.argv", ["sentinel.py", "--simulate", "servo-test", "pan", "left"]):
            with redirect_stdout(stdout):
                sentinel.dispatch_cli()
        self.assertIn("physical position is unknown", stdout.getvalue())

    def test_servo_test_tilt_simulate_succeeds_when_configured(self) -> None:
        stdout = io.StringIO()
        with patch(
            "sys.argv",
            ["sentinel.py", "--simulate", "--tilt-channel", "1", "servo-test", "tilt", "up"],
        ):
            with redirect_stdout(stdout):
                sentinel.dispatch_cli()
        self.assertIn("physical position is unknown", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
