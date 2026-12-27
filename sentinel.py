#!/usr/bin/env python3
# /home/pi/droid/sentinel.py
from __future__ import annotations

"""
Sentinel Droid controller: motion tracking + LED eye + servo + optional LBPH face recognition
plus dataset utilities (capture / scan+move-bad / train).

Default run (motion only):
  python3 sentinel.py

Run with face recognition:
  python3 sentinel.py --enable-face --model ./models/lbph.yml --labels ./models/labels.json

Backward-compatible dataset capture (your command style):
  python3 sentinel.py --capture-face Darren --capture-count 25 --capture-out ./faces

Recommended dataset utilities:
  python3 sentinel.py capture-face --name Darren --count 25 --out ./faces
  python3 sentinel.py scan-faces --dataset ./faces --move-bad
  python3 sentinel.py train-lbph --dataset ./faces --model-out ./models/lbph.yml --labels-out ./models/labels.json

Simulation (no Pi hardware libs):
  python3 sentinel.py --simulate --duration 60

Notes:
- LBPH requires OpenCV "contrib" (cv2.face.LBPHFaceRecognizer_create).
- Picamera2 + rpi_ws281x + ServoKit are used only in hardware mode.
"""

from dataclasses import dataclass, field, replace
from enum import Enum, auto
from pathlib import Path
from typing import Any, Optional, Protocol, Tuple

import argparse
import asyncio
import logging
import random
import math
import signal
import time

from src.camera import (
    camera_frame_to_gray,
    camera_frame_to_rgb,
    close_picamera,
    configure_picamera,
    start_preview_camera,
)
from src.face import (
    FaceAuth,
    capture_face_dataset,
    scan_faces_dataset,
    train_lbph,
)


# -----------------------
# CONFIG
# -----------------------
@dataclass(frozen=True)
class Settings:
    # Paths
    faces_dir: str = "faces"
    models_dir: str = "models"
    model_path: str = "models/lbph.yml"
    labels_path: str = "models/labels.json"

    # LEDs
    led_count: int = 8
    led_pin: int = 18
    led_brightness: int = 35
    eye_rgb: Tuple[int, int, int] = (255, 20, 10)

    # Servo (PCA9685)
    pca9685_i2c_address: int = 0x40
    servo_channel: int = 0
    servo_min: int = 20
    servo_max: int = 160
    servo_left: int = 130
    servo_right: int = 50
    servo_center: int = 90
    # Tilt is opt-in. Leave unset unless a tilt servo is wired.
    tilt_channel: Optional[int] = None
    tilt_min: int = 20
    tilt_max: int = 160
    tilt_up: int = 130
    tilt_down: int = 50
    tilt_center: int = 90
    ramp_step_deg: int = 2
    ramp_step_ms: int = 20

    move_step_deg: int = 2
    servo_tick_sec: float = 0.03

    # Motion detection
    motion_threshold: int = 6000
    cooldown_sec: float = 1.2
    return_to_idle_sec: float = 2.5
    process_pause_sec: float = 0.45
    camera_tick_sec: float = 0.12

    # LEDs
    led_tick_sec: float = 0.04

    # Face recognition (LBPH)
    face_check_interval_sec: float = 0.8
    face_threshold: float = 65.0  # lower is stricter

    # Capture defaults
    capture_count_default: int = 25


CFG = Settings()


def _load_yaml_config(config_path: Path) -> dict:
    import yaml

    try:
        raw = config_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}

    data = yaml.safe_load(raw) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config file must be a mapping: {config_path}")
    return data


PCA9685_CHANNEL_MIN = 0
PCA9685_CHANNEL_MAX = 15


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _config_get(primary: dict, secondary: dict, key: str, default: Any) -> Any:
    if key in primary:
        return primary.get(key)
    if key in secondary:
        return secondary.get(key)
    return default


def _optional_channel(value: Any, name: str) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        channel = int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{name} must be an integer PCA9685 channel 0-15, got {value!r}") from exc
    return channel


def validate_servo_settings(settings: Settings) -> None:
    pan = int(settings.servo_channel)
    if pan < PCA9685_CHANNEL_MIN or pan > PCA9685_CHANNEL_MAX:
        raise SystemExit(
            f"servo_channel must be between {PCA9685_CHANNEL_MIN} and {PCA9685_CHANNEL_MAX}, got {pan}"
        )

    if settings.servo_min > settings.servo_max:
        raise SystemExit("servo_min cannot be greater than servo_max")

    if settings.tilt_channel is None:
        return

    tilt = int(settings.tilt_channel)
    if tilt < PCA9685_CHANNEL_MIN or tilt > PCA9685_CHANNEL_MAX:
        raise SystemExit(
            f"tilt_channel must be between {PCA9685_CHANNEL_MIN} and {PCA9685_CHANNEL_MAX}, got {tilt}"
        )
    if tilt == pan:
        raise SystemExit("tilt_channel must be different from servo_channel")
    if settings.tilt_min > settings.tilt_max:
        raise SystemExit("tilt_min cannot be greater than tilt_max")


def tilt_configured(settings: Optional[Settings] = None) -> bool:
    cfg = CFG if settings is None else settings
    return cfg.tilt_channel is not None


def load_settings(config_path: Path) -> Tuple[Settings, bool]:
    if not config_path.exists():
        validate_servo_settings(CFG)
        return CFG, False

    data = _load_yaml_config(config_path)

    paths = _mapping(data.get("paths", {}))
    hardware = _mapping(data.get("hardware", {}))
    servo = _mapping(data.get("servo", {}))
    capture = _mapping(data.get("capture", {}))

    models_dir = paths.get("models_dir", CFG.models_dir)
    model_path = paths.get("model_path")
    labels_path = paths.get("labels_path")
    if model_path is None and "models_dir" in paths:
        model_path = str(Path(models_dir) / "lbph.yml")
    if labels_path is None and "models_dir" in paths:
        labels_path = str(Path(models_dir) / "labels.json")

    servo_left = hardware.get("servo_left", CFG.servo_left)
    servo_center = hardware.get("servo_center", CFG.servo_center)
    servo_right = hardware.get("servo_right", CFG.servo_right)
    tilt_channel = _optional_channel(
        _config_get(hardware, servo, "tilt_channel", CFG.tilt_channel),
        "tilt_channel",
    )

    settings = replace(
        CFG,
        faces_dir=paths.get("faces_dir", CFG.faces_dir),
        models_dir=models_dir,
        model_path=model_path or CFG.model_path,
        labels_path=labels_path or CFG.labels_path,
        led_count=hardware.get("led_count", CFG.led_count),
        led_pin=hardware.get("led_pin", CFG.led_pin),
        led_brightness=hardware.get("led_brightness", CFG.led_brightness),
        pca9685_i2c_address=hardware.get("pca9685_i2c_address", CFG.pca9685_i2c_address),
        servo_channel=hardware.get("servo_channel", CFG.servo_channel),
        servo_left=servo_left,
        servo_center=servo_center,
        servo_right=servo_right,
        tilt_channel=tilt_channel,
        # When tilt is enabled, omitted tilt limits fall back to the pan range.
        tilt_min=int(_config_get(hardware, servo, "tilt_min", CFG.servo_min)),
        tilt_max=int(_config_get(hardware, servo, "tilt_max", CFG.servo_max)),
        tilt_up=int(_config_get(hardware, servo, "tilt_up", servo_left)),
        tilt_down=int(_config_get(hardware, servo, "tilt_down", servo_right)),
        tilt_center=int(_config_get(hardware, servo, "tilt_center", servo_center)),
        ramp_step_deg=servo.get("ramp_step_deg", CFG.ramp_step_deg),
        ramp_step_ms=servo.get("ramp_step_ms", CFG.ramp_step_ms),
        capture_count_default=capture.get("capture_count_default", CFG.capture_count_default),
    )
    validate_servo_settings(settings)
    return settings, True


# -----------------------
# STATE MACHINE
# -----------------------
class State(Enum):
    IDLE = auto()
    PROCESS = auto()
    OBSERVE = auto()
    ACK = auto()
    ALERT = auto()


@dataclass
class Shared:
    state: State = State.IDLE
    last_motion_time: float = 0.0
    desired_observe_angle: int = field(default_factory=lambda: CFG.servo_center)

    pending_ack: bool = False
    last_seen_name: str = ""
    last_seen_conf: float = 999.0

    state_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    led_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


# -----------------------
# PORTABLE ABSTRACTIONS
# -----------------------
class LedRing(Protocol):
    def set_all(self, rgb: Tuple[int, int, int]) -> None: ...
    def clear(self) -> None: ...


class ServoDriver(Protocol):
    def set_angle(self, angle: int) -> None: ...
    async def move_to(
        self,
        pan_target: Optional[int] = None,
        tilt_target: Optional[int] = None,
    ) -> None: ...
    def close(self) -> None: ...


class MotionSensor(Protocol):
    def check_motion_direction(self) -> Tuple[bool, str, int, float]: ...
    def get_last_frame_rgb(self): ...
    def close(self) -> None: ...


# -----------------------
# HELPERS
# -----------------------
def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def rgb_scaled(rgb: Tuple[int, int, int], intensity: float) -> Tuple[int, int, int]:
    r, g, b = rgb
    r = int(clamp(r * intensity, 0, 255))
    g = int(clamp(g * intensity, 0, 255))
    b = int(clamp(b * intensity, 0, 255))
    return r, g, b


async def set_state(shared: Shared, new_state: State) -> None:
    async with shared.state_lock:
        shared.state = new_state


async def get_state(shared: Shared) -> State:
    async with shared.state_lock:
        return shared.state


def angle_from_x_norm(x_norm: float) -> int:
    x_norm = float(clamp(x_norm, 0.0, 1.0))
    span = CFG.servo_right - CFG.servo_left
    target = CFG.servo_left + span * x_norm
    return int(clamp(target, CFG.servo_min, CFG.servo_max))


def build_logger(level: str) -> logging.Logger:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return logging.getLogger("sentinel")


def auto_train_lbph(dataset_dir: Path, name: str, *, model_out: Path, labels_out: Path) -> None:
    person_dir = dataset_dir.expanduser().resolve() / name
    if not person_dir.exists():
        raise SystemExit(f"Expected capture folder not found: {person_dir}")
    images = [
        p
        for p in person_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ]
    if not images:
        raise SystemExit(f"No images found in {person_dir}. Capture may have failed.")

    try:
        train_lbph(dataset_dir, model_out, labels_out)
    except (ImportError, RuntimeError) as exc:
        print("Auto-training skipped.")
        print(f"Reason: {exc}")
        print("Tip: install opencv-contrib-python to enable cv2.face.LBPHFaceRecognizer_create.")
        return

    print("Auto-training complete.")
    print(f"  model:  {model_out.expanduser().resolve()}")
    print(f"  labels: {labels_out.expanduser().resolve()}")
    print("Next: run recognition with:")
    print(
        f"  python sentinel.py --enable-face --model {model_out} --labels {labels_out}"
    )


# -----------------------
# LED TASK
# -----------------------
async def led_task(shared: Shared, ring: LedRing) -> None:
    t0 = time.time()
    while True:
        t = time.time() - t0
        s = await get_state(shared)

        if s == State.IDLE:
            period = 7.0
            x = (math.sin(2 * math.pi * (t / period)) + 1) / 2
            intensity = 0.10 + 0.10 * x
            ring.set_all(rgb_scaled(CFG.eye_rgb, intensity))

        elif s == State.PROCESS:
            phase = t % 2.4
            if phase < 0.25:
                ring.set_all(rgb_scaled(CFG.eye_rgb, 0.26))
            elif phase < 0.55:
                ring.set_all(rgb_scaled(CFG.eye_rgb, 0.18))
            elif phase < 0.80:
                ring.set_all(rgb_scaled(CFG.eye_rgb, 0.24))
            else:
                ring.set_all(rgb_scaled(CFG.eye_rgb, 0.16))

        elif s == State.OBSERVE:
            ring.set_all(rgb_scaled(CFG.eye_rgb, 0.22))

        elif s == State.ALERT:
            period = 3.5
            x = (math.sin(2 * math.pi * (t / period)) + 1) / 2
            intensity = 0.28 + 0.08 * x
            ring.set_all(rgb_scaled(CFG.eye_rgb, intensity))

        elif s == State.ACK:
            ring.set_all(rgb_scaled(CFG.eye_rgb, 0.05))
            await asyncio.sleep(0.12)
            ring.set_all(rgb_scaled(CFG.eye_rgb, 0.20))
            await asyncio.sleep(0.12)
            # Return to OBSERVE so the droid stays "watching" the recognized person.
            await set_state(shared, State.OBSERVE)

        await asyncio.sleep(CFG.led_tick_sec)


# -----------------------
# SERVO TASK (continuous tracking + pending ACK)
# -----------------------
def _step_towards(current: int, target: int, step: int) -> int:
    if current == target:
        return current
    if current < target:
        return min(target, current + step)
    return max(target, current - step)


def _clamp_pan(angle: int) -> int:
    return int(clamp(angle, CFG.servo_min, CFG.servo_max))


def _clamp_tilt(angle: int) -> int:
    return int(clamp(angle, CFG.tilt_min, CFG.tilt_max))


def _assumed_pan_center() -> int:
    return _clamp_pan(CFG.servo_center)


def _assumed_tilt_center() -> int:
    return _clamp_tilt(CFG.tilt_center)


async def servo_task(shared: Shared, servo: ServoDriver) -> None:
    current = int(clamp(CFG.servo_center, CFG.servo_min, CFG.servo_max))
    servo.set_angle(current)

    while True:
        s = await get_state(shared)

        if s in (State.OBSERVE, State.ALERT):
            # Always track latest desired angle.
            target = int(clamp(shared.desired_observe_angle, CFG.servo_min, CFG.servo_max))
            nxt = _step_towards(current, target, CFG.move_step_deg)
            if nxt != current:
                servo.set_angle(nxt)
                current = nxt

            if shared.pending_ack:
                shared.pending_ack = False
                await set_state(shared, State.ACK)

            now = time.time()
            if (now - shared.last_motion_time) > CFG.return_to_idle_sec:
                # drift back to neutral then idle
                await set_state(shared, State.IDLE)

        elif s == State.IDLE:
            target = int(clamp(CFG.servo_center, CFG.servo_min, CFG.servo_max))
            nxt = _step_towards(current, target, CFG.move_step_deg)
            if nxt != current:
                servo.set_angle(nxt)
                current = nxt

        await asyncio.sleep(CFG.servo_tick_sec)




# -----------------------
# CAMERA TASK (motion + optional face)
# -----------------------
async def camera_task(
    shared: Shared,
    sensor: MotionSensor,
    face: Optional[FaceAuth],
    *,
    unknown_alert: bool,
    log: logging.Logger,
) -> None:
    last_face_check = 0.0

    while True:
        s = await get_state(shared)

        if s in (State.IDLE, State.OBSERVE, State.ALERT):
            triggered, direction, strength, x_norm = sensor.check_motion_direction()

            # Presence refresh: keeps OBSERVE alive even if cooldown blocks "triggered".
            if strength > CFG.motion_threshold:
                shared.last_motion_time = time.time()

            if triggered:
                shared.desired_observe_angle = angle_from_x_norm(x_norm)

                if s == State.IDLE:
                    await set_state(shared, State.PROCESS)
                    await asyncio.sleep(CFG.process_pause_sec)
                    await set_state(shared, State.OBSERVE)

            # Face checks only when there's meaningful motion/presence
            now = time.time()
            if face and strength > CFG.motion_threshold and (now - last_face_check) >= CFG.face_check_interval_sec:
                last_face_check = now
                frame = sensor.get_last_frame_rgb()
                if frame is not None:
                    name, dist = face.recognize(frame)
                    if name:
                        shared.last_seen_name = name
                        shared.last_seen_conf = dist
                        shared.pending_ack = True
                        log.info("FACE recognized=%s dist=%.2f", name, dist)
                    else:
                        log.info("FACE unknown dist=%.2f", dist)
                        if unknown_alert:
                            await set_state(shared, State.ALERT)

        await asyncio.sleep(CFG.camera_tick_sec)




# -----------------------
# HARDWARE / SIM BACKENDS
# -----------------------
class SimLedRing:
    def set_all(self, rgb: Tuple[int, int, int]) -> None:
        return

    def clear(self) -> None:
        return


class SimServo:
    def __init__(self) -> None:
        # Simulation does not invent a physical pose at construction time.
        self._current_pan_angle: Optional[int] = None
        self._current_tilt_angle: Optional[int] = None

    def set_angle(self, angle: int) -> None:
        self._current_pan_angle = _clamp_pan(angle)

    async def move_to(
        self,
        pan_target: Optional[int] = None,
        tilt_target: Optional[int] = None,
    ) -> None:
        if pan_target is not None:
            self._current_pan_angle = _clamp_pan(pan_target)
        if tilt_target is not None:
            if not tilt_configured():
                raise SystemExit(
                    "Tilt is not configured. Set hardware.tilt_channel in config.yaml "
                    "or pass --tilt-channel to enable tilt."
                )
            self._current_tilt_angle = _clamp_tilt(tilt_target)
        await asyncio.sleep(0)

    def close(self) -> None:
        return


class SimSensor:
    def __init__(self) -> None:
        self._phase = 0.0

    def check_motion_direction(self) -> Tuple[bool, str, int, float]:
        self._phase += 0.2
        x = (math.sin(self._phase) + 1) / 2
        strength = 8000 if random.random() < 0.4 else 0  # type: ignore[name-defined]
        triggered = strength > 0
        direction = "left" if x < 0.33 else ("right" if x > 0.66 else "center")
        return triggered, direction, strength, float(x)

    def get_last_frame_rgb(self):
        return None

    def close(self) -> None:
        return


class Ws281xRing:
    def __init__(self) -> None:
        from rpi_ws281x import PixelStrip, Color  # type: ignore

        self._Color = Color
        self._strip = PixelStrip(
            CFG.led_count,
            CFG.led_pin,
            freq_hz=800000,
            dma=10,
            invert=False,
            brightness=CFG.led_brightness,
            channel=0,
        )
        self._strip.begin()

    def set_all(self, rgb: Tuple[int, int, int]) -> None:
        r, g, b = rgb
        c = self._Color(r, g, b)
        for i in range(self._strip.numPixels()):
            self._strip.setPixelColor(i, c)
        self._strip.show()

    def clear(self) -> None:
        self.set_all((0, 0, 0))


class Pca9685Servo:
    def __init__(self, kit: Any = None) -> None:
        validate_servo_settings(CFG)
        if kit is None:
            from adafruit_servokit import ServoKit  # type: ignore

            kit = ServoKit(channels=16, address=CFG.pca9685_i2c_address)

        self._kit = kit
        self._pan_channel = int(CFG.servo_channel)
        self._tilt_channel = None if CFG.tilt_channel is None else int(CFG.tilt_channel)
        # Physical position is unknown until the first explicit command.
        # Do not write PWM here: a blind center write can jump an off-center servo,
        # and an unconfigured tilt channel must stay untouched.
        self._current_pan_angle: Optional[int] = None
        self._current_tilt_angle: Optional[int] = None

    def _set_pan_angle(self, angle: int) -> None:
        self._kit.servo[self._pan_channel].angle = angle

    def _set_tilt_angle(self, angle: int) -> None:
        if self._tilt_channel is None:
            raise SystemExit(
                "Tilt is not configured. Set hardware.tilt_channel in config.yaml "
                "or pass --tilt-channel to enable tilt."
            )
        self._kit.servo[self._tilt_channel].angle = angle

    def set_angle(self, angle: int) -> None:
        angle = _clamp_pan(angle)
        self._set_pan_angle(angle)
        self._current_pan_angle = angle

    def _prepare_axis_start(
        self,
        current: Optional[int],
        assumed_center: int,
    ) -> Tuple[int, bool]:
        """Return the software start angle and whether a first hold write is needed.

        If the axis has never been commanded, physical position is unknown. Ramping
        then uses the configured center as the software reference. When the target
        equals that assumed center, a hold write is still required so the axis is
        actually commanded.
        """
        if current is not None:
            return current, False
        return assumed_center, True

    async def move_to(
        self,
        pan_target: Optional[int] = None,
        tilt_target: Optional[int] = None,
    ) -> None:
        move_pan = pan_target is not None
        move_tilt = tilt_target is not None
        if move_tilt and self._tilt_channel is None:
            raise SystemExit(
                "Tilt is not configured. Set hardware.tilt_channel in config.yaml "
                "or pass --tilt-channel to enable tilt."
            )

        if move_pan:
            pan_target = _clamp_pan(int(pan_target))
            start_pan, pan_needs_hold = self._prepare_axis_start(
                self._current_pan_angle, _assumed_pan_center()
            )
            self._current_pan_angle = start_pan
            if pan_needs_hold and pan_target == start_pan:
                self._set_pan_angle(start_pan)
        else:
            pan_target = self._current_pan_angle

        if move_tilt:
            tilt_target = _clamp_tilt(int(tilt_target))
            start_tilt, tilt_needs_hold = self._prepare_axis_start(
                self._current_tilt_angle, _assumed_tilt_center()
            )
            self._current_tilt_angle = start_tilt
            if tilt_needs_hold and tilt_target == start_tilt:
                self._set_tilt_angle(start_tilt)
        else:
            tilt_target = self._current_tilt_angle

        step = max(1, int(CFG.ramp_step_deg))
        pause_sec = max(0, int(CFG.ramp_step_ms)) / 1000.0

        def _pan_done() -> bool:
            return (not move_pan) or self._current_pan_angle == pan_target

        def _tilt_done() -> bool:
            return (not move_tilt) or self._current_tilt_angle == tilt_target

        while not _pan_done() or not _tilt_done():
            if move_pan and self._current_pan_angle != pan_target:
                next_pan = _step_towards(int(self._current_pan_angle), int(pan_target), step)
                self._set_pan_angle(next_pan)
                self._current_pan_angle = next_pan

            if move_tilt and self._current_tilt_angle != tilt_target:
                next_tilt = _step_towards(int(self._current_tilt_angle), int(tilt_target), step)
                self._set_tilt_angle(next_tilt)
                self._current_tilt_angle = next_tilt

            if not _pan_done() or not _tilt_done():
                await asyncio.sleep(pause_sec)

    def close(self) -> None:
        return


class PiCameraMotionSensor:
    def __init__(self, picam2=None) -> None:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        from picamera2 import Picamera2  # type: ignore

        self._cv2 = cv2
        self._np = np

        self._last_frame = None
        self._last_trigger = 0.0
        self._prev_gray = None
        self._closed = False

        if picam2 is None:
            self.picam2 = Picamera2()
            try:
                configure_picamera(self.picam2)
                self.picam2.start()
            except Exception:
                close_picamera(self.picam2, stop_preview=False)
                raise
        else:
            self.picam2 = picam2

    def get_last_frame_rgb(self):
        return self._last_frame

    def check_motion_direction(self) -> Tuple[bool, str, int, float]:
        cv2 = self._cv2
        frame = camera_frame_to_rgb(self.picam2.capture_array())
        self._last_frame = frame
        h, w = frame.shape[:2]

        gray = camera_frame_to_gray(frame)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            return False, "center", 0, 0.5

        delta = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray

        thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        motion_score = int(self._np.sum(thresh))
        now = time.time()

        if motion_score <= CFG.motion_threshold:
            return False, "center", motion_score, 0.5

        cooldown_active = (now - self._last_trigger) <= CFG.cooldown_sec

        res = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = res[0] if len(res) == 2 else res[1]
        if not contours:
            return (not cooldown_active), "center", motion_score, 0.5

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 500:
            return (not cooldown_active), "center", motion_score, 0.5

        x, y, ww, hh = cv2.boundingRect(largest)
        cx = x + ww / 2.0

        if cx < w / 3:
            direction = "left"
        elif cx > 2 * w / 3:
            direction = "right"
        else:
            direction = "center"

        x_norm = float(clamp(cx / w, 0.0, 1.0))
        if cooldown_active:
            return False, direction, motion_score, x_norm

        self._last_trigger = now
        return True, direction, motion_score, x_norm

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close_picamera(self.picam2, stop_preview=True)


def build_servo(simulate: bool) -> ServoDriver:
    if simulate:
        return SimServo()
    return Pca9685Servo()


def build_system(simulate: bool, picam2=None) -> Tuple[LedRing, ServoDriver, MotionSensor, bool]:
    if simulate:
        return SimLedRing(), SimServo(), SimSensor(), True
    return Ws281xRing(), Pca9685Servo(), PiCameraMotionSensor(picam2=picam2), False


class UnknownFaceAuth:
    """Fallback recognizer that always reports unknown."""

    def recognize(self, frame_rgb) -> Tuple[Optional[str], float]:
        return None, 999.0


# -----------------------
# MAIN RUNNER
# -----------------------
async def run_sentinel(*, simulate: bool, duration: Optional[float], run_mode: str, enable_face: bool,
                       model: Path, labels: Path, face_threshold: float, unknown_alert: bool,
                       log_level: str, picam2=None) -> None:
    log = build_logger(log_level)
    shared = Shared()

    if run_mode != "continuous":
        raise ValueError(f"Unsupported run mode: {run_mode}")

    ring = None
    servo = None
    sensor = None
    tasks = []
    try:
        ring, servo, sensor, sim_active = build_system(simulate, picam2=picam2)
        if sim_active:
            log.info("Simulation mode active.")

        face = None
        if enable_face and not sim_active:
            try:
                face = FaceAuth(model, labels, threshold=face_threshold)
                log.info("Face recognition enabled threshold=%.1f", face_threshold)
            except (FileNotFoundError, RuntimeError, OSError, ValueError, ImportError) as exc:
                face = UnknownFaceAuth()
                log.warning("Face recognition unavailable (%s). Falling back to Unknown.", exc)

        tasks = [
            asyncio.create_task(led_task(shared, ring), name="led_task"),
            asyncio.create_task(servo_task(shared, servo), name="servo_task"),
            asyncio.create_task(camera_task(shared, sensor, face, unknown_alert=unknown_alert, log=log), name="camera_task"),
        ]

        stop_event = asyncio.Event()

        def _request_shutdown() -> None:
            if not stop_event.is_set():
                log.info("Shutdown requested. Stopping Sentinel...")
                stop_event.set()

        if duration is None:
            try:
                loop = asyncio.get_running_loop()
                for sig in (signal.SIGINT, signal.SIGTERM):
                    loop.add_signal_handler(sig, _request_shutdown)
            except (NotImplementedError, RuntimeError, ValueError):
                pass

        try:
            if duration is None:
                await stop_event.wait()
            else:
                await asyncio.sleep(duration)
        except KeyboardInterrupt:
            _request_shutdown()
    finally:
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if ring is not None:
            try:
                ring.clear()
            except Exception:
                pass

        if servo is not None:
            try:
                servo.set_angle(CFG.servo_center)
            except Exception:
                pass

            try:
                servo.close()
            except Exception:
                pass

        if sensor is not None:
            try:
                sensor.close()
            except Exception:
                pass
        elif picam2 is not None:
            close_picamera(picam2, stop_preview=True)


# -----------------------
# CLI
# -----------------------
def build_arg_parser(settings: Settings) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sentinel Droid controller")
    p.add_argument("--simulate", action="store_true", help="Run without Pi hardware libs.")
    p.add_argument("--run", choices=["continuous"], default="continuous", help="Runtime mode.")
    p.add_argument("--duration", type=float, default=None, help="Run for N seconds then exit.")
    p.add_argument("--log-level", default="INFO", help="DEBUG|INFO|WARNING|ERROR")
    p.add_argument("--preview", choices=["off", "none", "qtgl", "drm"], default="off", help="Camera preview mode.")

    p.add_argument("--enable-face", action="store_true", help="Enable LBPH recognition during runtime.")
    p.add_argument("--model", default=settings.model_path, help="LBPH model file.")
    p.add_argument("--labels", default=settings.labels_path, help="Labels json file.")
    p.add_argument("--face-threshold", type=float, default=settings.face_threshold, help="LBPH distance threshold (lower=stiffer).")
    p.add_argument("--unknown-alert", action="store_true", help="Set ALERT state when face is unknown.")
    p.add_argument(
        "--tilt-channel",
        type=int,
        default=None,
        help="Enable the tilt servo on this PCA9685 channel (0-15). Omit to leave tilt unused.",
    )

    sub = p.add_subparsers(dest="cmd", required=False)

    cap = sub.add_parser("capture-face", help="Capture face dataset for one person (Pi camera)")
    cap.add_argument("--name", required=True)
    cap.add_argument("--count", type=int, default=settings.capture_count_default)
    cap.add_argument("--out", required=True)
    cap.add_argument("--no-train", action="store_true", help="Skip auto-training after capture.")

    scan = sub.add_parser("scan-faces", help="Scan dataset and optionally move bad images")
    scan.add_argument("--dataset", required=True)
    scan.add_argument("--move-bad", action="store_true")

    tr = sub.add_parser("train-lbph", help="Train LBPH model from dataset")
    tr.add_argument("--dataset", required=True)
    tr.add_argument("--model-out", required=True)
    tr.add_argument("--labels-out", required=True)

    servo_test = sub.add_parser("servo-test", help="Ramped pan/tilt servo movement test")
    servo_test.add_argument("axis", choices=["pan", "tilt"])
    servo_test.add_argument("direction", choices=["left", "right", "up", "down", "center"])

    return p


def dispatch_cli() -> None:
    import sys

    config_path = Path(__file__).resolve().parent / "config.yaml"
    settings, loaded = load_settings(config_path)
    global CFG
    CFG = settings
    if loaded:
        print(f"Config: loaded {config_path}")
    else:
        print(f"Config: not found ({config_path}), using defaults")

    raw = sys.argv[1:]

    # Backwards-compatible flags (your command style)
    if "--capture-face" in raw:
        i = raw.index("--capture-face")
        name = raw[i + 1] if i + 1 < len(raw) else ""
        if not name:
            raise SystemExit("Missing value for --capture-face NAME")

        count = CFG.capture_count_default
        out = CFG.faces_dir
        if "--capture-count" in raw:
            j = raw.index("--capture-count")
            count = int(raw[j + 1])
        if "--capture-out" in raw:
            j = raw.index("--capture-out")
            out = raw[j + 1]

        no_train = "--no-train" in raw
        capture_face_dataset(name=name, count=count, out_dir=Path(out))
        if not no_train:
            auto_train_lbph(
                Path(out),
                name,
                model_out=Path(CFG.model_path),
                labels_out=Path(CFG.labels_path),
            )
        return

    parser = build_arg_parser(CFG)
    args = parser.parse_args()

    if args.tilt_channel is not None:
        CFG = replace(CFG, tilt_channel=int(args.tilt_channel))
    validate_servo_settings(CFG)

    if args.cmd == "capture-face":
        capture_face_dataset(name=args.name, count=args.count, out_dir=Path(args.out))
        if not args.no_train:
            auto_train_lbph(
                Path(args.out),
                args.name,
                model_out=Path(CFG.model_path),
                labels_out=Path(CFG.labels_path),
            )
        return

    if args.cmd == "scan-faces":
        scan_faces_dataset(Path(args.dataset), move_bad=bool(args.move_bad))
        return

    if args.cmd == "train-lbph":
        train_lbph(Path(args.dataset), Path(args.model_out), Path(args.labels_out))
        return

    if args.cmd == "servo-test":
        pan_target: Optional[int] = None
        tilt_target: Optional[int] = None

        if args.axis == "pan":
            if args.direction == "left":
                pan_target = CFG.servo_left
            elif args.direction == "right":
                pan_target = CFG.servo_right
            elif args.direction == "center":
                pan_target = CFG.servo_center
            else:
                raise SystemExit("pan direction must be one of: left, right, center")
        else:
            if not tilt_configured():
                raise SystemExit(
                    "Tilt is not configured. Set hardware.tilt_channel in config.yaml "
                    "or pass --tilt-channel before running a tilt servo-test."
                )
            if args.direction == "up":
                tilt_target = CFG.tilt_up
            elif args.direction == "down":
                tilt_target = CFG.tilt_down
            elif args.direction == "center":
                tilt_target = CFG.tilt_center
            else:
                raise SystemExit("tilt direction must be one of: up, down, center")

        print(
            "Servo startup: physical position is unknown until the first command. "
            "Construction does not write PWM. The first ramped move uses the configured "
            "center as the software reference, so the first write can still move a servo "
            "that was not already near center."
        )

        servo = build_servo(simulate=bool(args.simulate))

        async def _run_servo_test() -> None:
            try:
                await servo.move_to(pan_target, tilt_target)
            finally:
                servo.close()

        asyncio.run(_run_servo_test())
        return

    preview_camera: Optional[Any] = None
    preview_mode = str(args.preview).lower()
    log = build_logger(str(args.log_level))
    try:
        if args.simulate and preview_mode in {"qtgl", "drm"}:
            log.info("Preview ignored in simulation mode.")
        elif not args.simulate and preview_mode in {"qtgl", "drm"}:
            preview_camera = start_preview_camera(preview_mode, log)

        asyncio.run(
            run_sentinel(
                simulate=bool(args.simulate),
                duration=args.duration,
                run_mode=str(args.run),
                enable_face=bool(args.enable_face),
                model=Path(args.model).expanduser(),
                labels=Path(args.labels).expanduser(),
                face_threshold=float(args.face_threshold),
                unknown_alert=bool(args.unknown_alert),
                log_level=str(args.log_level),
                picam2=preview_camera,
            )
        )
    finally:
        close_picamera(preview_camera, stop_preview=True)


if __name__ == "__main__":
    try:
        dispatch_cli()
    except KeyboardInterrupt:
        pass
