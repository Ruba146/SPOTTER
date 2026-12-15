"""Wait for IR_ALERT from Arduino UNO, capture several frames, submit them to OilScan API."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime
from pathlib import Path

CAMERA_URL = os.getenv("OILSCAN_CAMERA_URL", "http://192.168.4.1/capture")
API_URL = os.getenv("OILSCAN_API_URL", "http://127.0.0.1:8000/api/robot/observations")
ROBOT_ID = os.getenv("OILSCAN_ROBOT_ID", "OILSCAN-01")
SERIAL_PORT = os.getenv("OILSCAN_SERIAL_PORT", "COM10")
BAUD = int(os.getenv("OILSCAN_BAUD", "115200"))
FRAME_COUNT = int(os.getenv("OILSCAN_FRAME_COUNT", "3"))
FRAME_GAP = float(os.getenv("OILSCAN_FRAME_GAP", "0.7"))
SAVE_DIR = Path(os.getenv("OILSCAN_CAPTURE_DIR", "images"))


def capture() -> bytes:
    request = urllib.request.Request(CAMERA_URL, headers={"Cache-Control": "no-cache"})
    with urllib.request.urlopen(request, timeout=12) as response:
        image = response.read(12_000_001)
    if len(image) > 12_000_000 or not image.startswith(b"\xff\xd8"):
        raise ValueError("ESP32-CAM did not return a valid JPEG")
    return image


def submit(image: bytes, event_id: str, index: int, event: dict) -> dict:
    boundary = "OilScanBoundary7MA4YWxkTrZu0gW"
    fields = {
        "robot_id": ROBOT_ID,
        "event_id": event_id,
        "sensor_data": json.dumps(event.get("sensor_data", {})),
        "estimated_distance_mm": str(event.get("estimated_distance_mm", "")),
        "sensor_uptime_ms": str(event.get("sensor_uptime_ms", "")),
    }
    prefix = b""
    for name, value in fields.items():
        prefix += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").encode()
    prefix += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"frame_{index}.jpg\"\r\n"
               "Content-Type: image/jpeg\r\n\r\n").encode()
    body = prefix + image + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(API_URL, data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def parse_event(line: str) -> dict:
    parts = line.split(",")
    if len(parts) < 10:
        return {"event_id": datetime.now().strftime("%Y%m%d_%H%M%S"), "sensor_data": {}}
    counter, uptime, distance, left, center, right, dl, dc, dr = parts[1:10]
    return {
        "event_id": f"{ROBOT_ID}-{int(counter):04d}",
        "sensor_uptime_ms": int(uptime),
        "estimated_distance_mm": int(distance),
        "sensor_data": {"left": int(left), "center": int(center), "right": int(right),
                        "delta_left": int(dl), "delta_center": int(dc), "delta_right": int(dr)},
    }


def process_event(event: dict) -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    event_id = event.get("event_id") or datetime.now().strftime("%Y%m%d_%H%M%S")
    results = []
    print(f"IR event {event_id}: capturing {FRAME_COUNT} images")
    for i in range(1, FRAME_COUNT + 1):
        try:
            image = capture()
            (SAVE_DIR / f"event_{event_id}_{i}.jpg").write_bytes(image)
            result = submit(image, event_id, i, event)
            results.append(result)
            print(f"Frame {i}: {result.get('status')} {result.get('label', result.get('reason', ''))}")
        except Exception as exc:
            print(f"Frame {i} failed: {exc}")
            results.append({"status": "uncertain", "reason": "capture_or_api_error", "message": str(exc)})
        if i < FRAME_COUNT:
            time.sleep(FRAME_GAP)
    classified = [r for r in results if r.get("status") == "classified"]
    if len(classified) >= 2 and len({r.get("label") for r in classified}) == 1:
        final = {"status": "classified", "label": classified[0]["label"],
                 "confidence": round(sum(r["confidence"] for r in classified) / len(classified), 4)}
    else:
        final = {"status": "uncertain", "reason": "frames_disagree_or_insufficient_confidence"}
    print("Event result:", json.dumps(final, ensure_ascii=False))


def main() -> None:
    try:
        import serial
    except ImportError as exc:
        raise SystemExit("pyserial is required. Install requirements.txt first.") from exc
    print(f"OilScan bridge listening on {SERIAL_PORT} at {BAUD} baud")
    print("The UNO calibrates while stopped, then waits for the START command below.")
    try:
        port = serial.Serial(SERIAL_PORT, BAUD, timeout=1)
    except serial.SerialException as exc:
        raise SystemExit(
            f"Cannot open {SERIAL_PORT}: {exc}. Close Arduino IDE Serial Monitor/Plotter and try again."
        ) from None
    with port:
        time.sleep(2)
        ready = False
        ready_deadline = time.monotonic() + 12
        while time.monotonic() < ready_deadline and not ready:
            line = port.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print("Arduino:", line)
                ready = line.startswith("OILSCAN_READY,")
        if not ready:
            raise SystemExit("UNO did not finish IR calibration. Keep the three sensors over a clean floor and retry.")
        command = input("Place the robot on the floor with wheels clear of edges. Type START to scan: ").strip().upper()
        if command != "START":
            port.write(b"STOP\n")
            print("Scan not started.")
            return
        port.write(b"START\n")
        print("Scan started. Ctrl+C stops the robot.")
        try:
            while True:
                line = port.readline().decode("utf-8", errors="ignore").strip()
                if line.startswith("IR_ALERT,"):
                    event = parse_event(line)
                    print("Suspicion:", json.dumps(event, ensure_ascii=False))
                    try:
                        process_event(event)
                    finally:
                        port.write(b"RESUME\n")
                elif line:
                    print("Arduino:", line)
        except KeyboardInterrupt:
            port.write(b"STOP\n")
            print("Stop sent to OilScan robot.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("OilScan bridge stopped")
