"""
laptop_ai.py  –  EMG Gesture Recognition + WiFi Command Sender
==============================================================
Pipeline:
  1. Read raw EMG from ESP1 over USB Serial (115200 baud, "e1,e2,e3\\n")
  2. Buffer a sliding window, normalise, bandpass-filter, extract features
  3. Run the pre-trained Random Forest model to classify the gesture
  4. Apply majority-vote smoothing for stable output
  5. Send the gesture name to ESP2 via UDP over WiFi

Usage:
  python laptop_ai.py --port COM4 --esp2-ip 192.168.1.42

Dependencies:
  pip install pyserial joblib numpy scipy
"""

import argparse
import socket
import time
from collections import deque

import numpy as np
import serial
from joblib import load

from process_data import bandpass_filter, extract_features


# ── Servo positions for each gesture (degrees, 5 servos: thumb, index, middle, ring, pinky) ──
GESTURE_SERVO_POSITIONS = {
    "rest":      [90,  90,  90,  90,  90],   # all half-open / relaxed
    "fist":      [180, 180, 180, 180, 180],   # all fingers closed
    "index":     [90,   0, 180, 180, 180],   # index extended, rest closed
    "peace":     [90,   0,   0, 180, 180],   # index + middle extended
    "thumbs_up": [ 0, 180, 180, 180, 180],   # thumb up, fingers closed
    "ok":        [  0,   0, 180, 180, 180],  # thumb + index touching
    "gang_gang": [ 0,   0, 180, 180,   0],   # thumb + index + pinky (shaka)
}

UDP_PORT = 5005          # must match ESP2 sketch
CHANNELS = 3


# ── Helpers ────────────────────────────────────────────────────────────────────

def parse_sample(line: str) -> np.ndarray | None:
    """Parse "e1,e2,e3" into a float32 array, return None on bad lines."""
    parts = line.strip().split(",")
    if len(parts) != CHANNELS:
        return None
    try:
        vals = [float(x) for x in parts]
        if any(v < 0 for v in vals):   # leads-off sentinel (-1,-1,-1)
            return None
        return np.array(vals, dtype=np.float32)
    except ValueError:
        return None


def estimate_highcut(fs: float, lowcut: float = 15.0, cap: float = 250.0) -> float:
    nyquist = fs * 0.5
    highcut = min(cap, nyquist - 1.0)
    if highcut <= lowcut:
        highcut = nyquist * 0.9
    return highcut


def calibrate(ser: serial.Serial, seconds: float = 3.0, channels: int = CHANNELS):
    """Collect a baseline window to estimate mean, std, and sampling rate."""
    print(f"  Calibrating for {seconds:.0f}s — keep arm relaxed...")
    samples = []
    start = time.perf_counter()

    while time.perf_counter() - start < seconds:
        if not ser.in_waiting:
            continue
        line = ser.readline().decode("utf-8", errors="ignore")
        s = parse_sample(line)
        if s is not None:
            samples.append(s)

    if not samples:
        raise RuntimeError("No valid samples during calibration. Check serial port / wiring.")

    elapsed = max(time.perf_counter() - start, 1e-6)
    arr = np.vstack(samples)
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)
    std[std == 0] = 1.0
    fs = len(samples) / elapsed
    print(f"  Done. {len(samples)} samples, estimated fs = {fs:.1f} Hz")
    return arr, mean, std, fs


def send_udp(sock: socket.socket, esp2_ip: str, gesture: str):
    """Send gesture name + servo angles as a compact UDP message."""
    angles = GESTURE_SERVO_POSITIONS.get(gesture, [90, 90, 90, 90, 90])
    # Format: "gesture:t,i,m,r,p"  e.g.  "fist:180,180,180,180,180"
    msg = f"{gesture}:{','.join(str(a) for a in angles)}"
    sock.sendto(msg.encode(), (esp2_ip, UDP_PORT))


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="EMG Gesture → Robotic Hand via WiFi UDP")
    parser.add_argument("--model",              default="rf_realtime_bundle.joblib",
                        help="Path to the trained RF bundle (.joblib)")
    parser.add_argument("--port",               default="COM4",
                        help="Serial port for ESP1  (e.g. COM4 or /dev/ttyUSB0)")
    parser.add_argument("--baud",               type=int, default=115200)
    parser.add_argument("--esp2-ip",            default="192.168.1.42",
                        help="IP address of ESP2 on the local WiFi network")
    parser.add_argument("--calibration-seconds",type=float, default=3.0)
    parser.add_argument("--smoothing",          type=int, default=5,
                        help="Majority-vote window (number of predictions to smooth over)")
    parser.add_argument("--print-every-step",   action="store_true",
                        help="Print every prediction (default: only on change)")
    args = parser.parse_args()

    # ── Load model ─────────────────────────────────────────────────────────────
    print(f"Loading model: {args.model}")
    bundle = load(args.model)
    model          = bundle["model"]
    label_to_name  = {int(k): v for k, v in bundle["label_to_name"].items()}
    window_size    = int(bundle.get("window_size", 350))
    overlap        = int(bundle.get("overlap", 300))
    step           = int(bundle.get("step", max(1, window_size - overlap)))
    lowcut         = float(bundle.get("bandpass_lowcut", 15.0))
    highcut_cap    = float(bundle.get("bandpass_highcut_cap", 250.0))
    print(f"  window={window_size}, overlap={overlap}, step={step}")

    # ── Open serial ────────────────────────────────────────────────────────────
    print(f"Opening serial {args.port} @ {args.baud} baud...")
    ser = serial.Serial(args.port, args.baud, timeout=1)
    time.sleep(2.0)   # let ESP1 boot & print READY

    # Flush any startup noise
    ser.reset_input_buffer()

    # ── Open UDP socket ────────────────────────────────────────────────────────
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"UDP target: {args.esp2_ip}:{UDP_PORT}")

    try:
        # ── Calibration ────────────────────────────────────────────────────────
        cal_samples, baseline_mean, baseline_std, fs_est = calibrate(
            ser, seconds=args.calibration_seconds)

        highcut = estimate_highcut(fs_est, lowcut, highcut_cap)
        print(f"Bandpass: {lowcut}–{highcut:.1f} Hz  |  fs ≈ {fs_est:.1f} Hz")

        # Pre-fill buffer with calibration tail so we start inferring immediately
        buffer       = deque(cal_samples[-window_size:], maxlen=window_size)
        vote_history = deque(maxlen=max(1, args.smoothing))
        prev_features = None
        step_counter  = 0
        last_gesture  = None

        print("─" * 50)
        print("Live inference started. Press Ctrl+C to stop.")
        print("─" * 50)

        # ── Inference loop ──────────────────────────────────────────────────────
        while True:
            if not ser.in_waiting:
                continue

            line   = ser.readline().decode("utf-8", errors="ignore")
            sample = parse_sample(line)
            if sample is None:
                continue

            buffer.append(sample)
            step_counter += 1

            # Only run inference every `step` new samples
            if len(buffer) < window_size or step_counter < step:
                continue

            step_counter = 0

            # Normalise + filter the current window
            window_raw      = np.vstack(buffer)
            window_norm     = (window_raw - baseline_mean) / baseline_std
            window_filtered = bandpass_filter(window_norm,
                                              lowcut=lowcut,
                                              highcut=highcut,
                                              fs=fs_est)

            # Feature extraction with time-history (matches training)
            current_features = extract_features(window_filtered)
            if prev_features is None:
                features = np.concatenate((current_features, current_features))
            else:
                features = np.concatenate((prev_features, current_features))
            prev_features = current_features

            # Predict
            pred      = int(model.predict(features.reshape(1, -1))[0])
            pred_name = label_to_name.get(pred, str(pred))

            # Confidence (if model supports it)
            confidence = None
            if hasattr(model, "predict_proba"):
                probs     = model.predict_proba(features.reshape(1, -1))[0]
                idx       = int(np.where(model.classes_ == pred)[0][0])
                confidence = float(probs[idx])

            # Majority-vote smoothing
            vote_history.append(pred)
            stable_pred = max(set(vote_history), key=vote_history.count)
            stable_name = label_to_name.get(int(stable_pred), str(stable_pred))

            # Send UDP on every change (or always if --print-every-step)
            gesture_changed = stable_name != last_gesture
            if gesture_changed or args.print_every_step:
                conf_str = f"  conf={confidence*100:.0f}%" if confidence else ""
                print(f"Gesture: {stable_name:12s}  (raw={pred_name}){conf_str}")

            if gesture_changed:
                send_udp(sock, args.esp2_ip, stable_name)
                last_gesture = stable_name

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        ser.close()
        sock.close()


if __name__ == "__main__":
    main()
