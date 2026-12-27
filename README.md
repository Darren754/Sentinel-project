# Sentinel-project

Mobile robot project with motion tracking, LED "eye," servo scanning, and optional LBPH face recognition. The main entry point is `sentinel.py`.

## Features
- Motion detection with servo tracking and LED feedback.
- Optional LBPH face recognition using OpenCV contrib.
- Dataset utilities: capture, scan, and train helpers.
- Simulation mode to run without Raspberry Pi hardware.

## Requirements
- Python 3.9+ recommended
- Optional Raspberry Pi hardware libraries (see Hardware setup)
- Configuration uses YAML via PyYAML (included in `requirements.txt`).

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python sentinel.py --run continuous
```

`--run continuous` is the default runtime mode and keeps Sentinel in the idle/observe/recognize loop until stopped.
Press `Ctrl+C` for a graceful shutdown (LEDs off, servo centered, camera closed).

Optional camera preview (hardware mode):
```bash
python sentinel.py --run continuous --preview qtgl
python sentinel.py --run continuous --preview drm
```

`--preview qtgl` needs a desktop session (`DISPLAY` or `WAYLAND_DISPLAY`). `--preview drm` uses the DRM preview backend. If preview startup fails, Sentinel logs a warning, releases the camera, and continues without preview.

## Configuration
Sentinel reads `config.yaml` from the same directory as `sentinel.py`. If the file is missing, the defaults below are used.

```bash
cp config.example.yaml config.yaml
```

CLI flags always override config values when provided (e.g., `--model`, `--labels`, `--capture-count`).

Config fields:
- **Paths**
  - `faces_dir` (default `faces`)
  - `models_dir` (default `models`)
  - `model_path` (default `models/lbph.yml`)
  - `labels_path` (default `models/labels.json`)
- **Hardware**
  - `led_count`
  - `led_pin` (default GPIO18)
  - `led_brightness` (0-255)
  - `pca9685_i2c_address` (default `0x40`)
  - `servo_channel` (pan, `0-15`)
  - `tilt_channel` (optional tilt, `0-15`; leave unset/null unless a tilt servo is wired)
  - `servo_left` / `servo_center` / `servo_right`
  - `tilt_min` / `tilt_max` / `tilt_up` / `tilt_center` / `tilt_down` (used only when tilt is enabled; omitted values fall back to the pan range)
- **Capture defaults**
  - `capture_count_default` (default `25`)
- **Servo ramping**
  - `ramp_step_deg` (default `2`)
  - `ramp_step_ms` (default `20`)

## Usage
### Simulation (no Pi hardware)
```bash
python sentinel.py --simulate --duration 60
```


### Servo ramp test
```bash
python sentinel.py --simulate servo-test pan left
python sentinel.py --simulate --tilt-channel 1 servo-test tilt up
```
These commands use ramped movement (small angle steps + async delays) instead of instant jumps.

Tilt is opt-in. Pan-only setups must leave `tilt_channel` unset; Sentinel will not invent a tilt channel or write PWM to an unused PCA9685 output. Channel numbers must be in `0-15`, and pan/tilt cannot share a channel.

Servo construction does not command either axis. Physical position is unknown at startup, so the first ramped move uses the configured center as the software reference. Keep the mechanism clear: that first PWM write can still move a servo that was not already near center. After an axis has been commanded, later moves ramp from the last written angle.

A normal tracking run still centers the pan servo when the servo task starts, matching previous pan-only behavior. Tilt is not driven during tracking unless you add a later tilt-tracking change.

### Face recognition (requires trained model)
```bash
python sentinel.py --enable-face --model ./models/lbph.yml --labels ./models/labels.json
```

If model files are missing/unreadable, Sentinel now continues running and treats recognitions as `Unknown` instead of crashing.

### Dataset structure
Store face images under `faces/<name>/<image>.jpg` (one folder per person). The capture tool writes this structure automatically.

### Dataset utilities (capture, train, recognition)
```bash
# 1) Capture faces (Pi camera) into faces/<name>/<image>.jpg
python sentinel.py capture-face --name Darren --count 25 --out ./faces
# (Optional) Skip auto-training:
# python sentinel.py capture-face --name Darren --count 25 --out ./faces --no-train

# 2) (Optional) scan for bad images and auto-move them into faces/_bad/...
python sentinel.py scan-faces --dataset ./faces --move-bad

# 3) Auto-training runs immediately after capture (writes ./models/lbph.yml + ./models/labels.json).
#    You can also train manually:
python sentinel.py train-lbph --dataset ./faces --model-out ./models/lbph.yml --labels-out ./models/labels.json

# 4) Run recognition using the trained model
python sentinel.py --enable-face --model ./models/lbph.yml --labels ./models/labels.json
```

Backward-compatible capture flags:
```bash
python sentinel.py --capture-face Darren --capture-count 25 --capture-out ./faces
# (Optional) skip auto-training:
# python sentinel.py --capture-face Darren --capture-count 25 --capture-out ./faces --no-train
```

## Raspberry Pi setup
### System packages (apt)
```bash
sudo apt update
sudo apt install -y python3-picamera2 libcamera-apps i2c-tools
```

### Enable I2C
```bash
sudo raspi-config
```
Navigate to **Interface Options** → **I2C** and enable it, then reboot if prompted.

### Python dependencies (pip)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-pi.txt
```

### Hardware run command
```bash
sudo -E .venv/bin/python sentinel.py
```

### Hardware assumptions
- WS2812 data on GPIO18 (Pin 12)
- PCA9685 at I2C address `0x40`
- Pan servo on `servo_channel` (default `0`)
- Optional tilt servo only when `tilt_channel` is set explicitly
- Camera uses picamera2/libcamera

These are imported only in hardware mode, so simulation can run on any machine.

## Project layout
- `sentinel.py`: main entry point.
- `src/`: supporting modules (legacy or experimental).

## Notes
- LBPH requires OpenCV contrib (`opencv-contrib-python`).
