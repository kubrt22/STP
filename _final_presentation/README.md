# STP – Full Pipeline: Sensors → AI → Robotic Hand

```
AD8232 (×3) → ESP1 → USB Serial → Laptop (laptop_ai.py) → UDP WiFi → ESP2 → Servos (×5)
```

---

## Files

| File | Purpose |
|---|---|
| `esp1_sensor/esp1_sensor.ino` | Reads 3 AD8232 sensors, streams CSV over USB |
| `laptop_ai/laptop_ai.py` | AI classification + sends command to ESP2 |
| `esp2_servos/esp2_servos.ino` | Receives UDP command, drives 5 servos |

---

## 1 · ESP1 – Sensor reader

### Wiring
| AD8232 pin | ESP32 GPIO |
|---|---|
| OUTPUT #1 | 34 |
| OUTPUT #2 | 35 |
| OUTPUT #3 | 32 |
| 3.3V | 3.3V |
| GND | GND |

> If you have the LO+/LO- leads-off detection wired, set `#define USE_LEADS_OFF 1`
> and assign `LO1_PIN / LO2_PIN / LO3_PIN` (default 25/26/27).

### Serial output
`emg1,emg2,emg3\n` at 115200 baud, ~200 Hz.

---

## 2 · Laptop – `laptop_ai.py`

### Requirements
```
pip install pyserial joblib numpy scipy
```
`process_data.py` must be in the same folder (it's already in your project).

### Run
```bash
python laptop_ai.py --port COM4 --esp2-ip 192.168.1.42
```

| Argument | Default | Description |
|---|---|---|
| `--port` | COM4 | Serial port of ESP1 |
| `--baud` | 115200 | Baud rate |
| `--model` | rf_realtime_bundle.joblib | Trained RF model |
| `--esp2-ip` | 192.168.1.42 | IP of ESP2 (see its Serial Monitor after boot) |
| `--calibration-seconds` | 3 | Hold arm still at start |
| `--smoothing` | 5 | Majority-vote window |
| `--print-every-step` | off | Print every prediction, not only on change |

### What it does
1. Calibrates baseline (3 s, arm relaxed)
2. Runs sliding-window inference using the same `process_data.py` features as training
3. Sends UDP packet `"gesture:t,i,m,r,p"` to ESP2 **only when gesture changes**

### Gesture → servo angles
| Gesture | Thumb | Index | Middle | Ring | Pinky |
|---|---|---|---|---|---|
| rest | 90 | 90 | 90 | 90 | 90 |
| fist | 180 | 180 | 180 | 180 | 180 |
| index | 90 | 0 | 180 | 180 | 180 |
| peace | 90 | 0 | 0 | 180 | 180 |
| thumbs_up | 0 | 180 | 180 | 180 | 180 |
| ok | 0 | 0 | 180 | 180 | 180 |
| gang_gang | 0 | 0 | 180 | 180 | 0 |

> 0° = finger extended / open · 180° = finger closed
> Adjust to your hand's physical limits in `GESTURE_SERVO_POSITIONS` (laptop) and `GESTURES` table (ESP2).

---

## 3 · ESP2 – Servo controller

### Setup
Edit these two lines before flashing:
```cpp
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
```

After boot, open Serial Monitor – it prints the IP address.  
Pass that IP to `laptop_ai.py --esp2-ip <IP>`.

### Wiring
| Servo | Finger | GPIO |
|---|---|---|
| 0 | Thumb | 13 |
| 1 | Index | 12 |
| 2 | Middle | 14 |
| 3 | Ring | 27 |
| 4 | Pinky | 26 |

> Power servos from an **external 5 V supply** with shared GND – ESP32 3.3 V cannot drive 5 servos.

### Library needed
**ESP32Servo** by Kevin Harrington (Arduino Library Manager or PlatformIO).

### UDP protocol
Listens on port **5005**.  
Message format: `"gesture:t,i,m,r,p"` — e.g. `"fist:180,180,180,180,180"`  
The board falls back to its own lookup table if only the gesture name is sent.

---

## Quick-start checklist

- [ ] Flash `esp1_sensor.ino` to ESP1 (no WiFi needed)
- [ ] Flash `esp2_servos.ino` to ESP2, set SSID/password first
- [ ] Note ESP2's IP from its Serial Monitor
- [ ] Copy `laptop_ai.py` next to `process_data.py` and `rf_realtime_bundle.joblib`
- [ ] `python laptop_ai.py --port <port> --esp2-ip <esp2-ip>`
- [ ] Hold arm still during the 3-second calibration
- [ ] Make a gesture → hand moves!
