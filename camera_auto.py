import urllib.request
import time
from datetime import datetime
from pathlib import Path

url = "http://192.168.4.1/capture"
folder = Path("images")
folder.mkdir(exist_ok=True)

print("OilScan automatic capture started")
print("Press Ctrl+C to stop")

try:
    while True:
        try:
            response = urllib.request.urlopen(url, timeout=10)
            image = response.read()

            filename = folder / (
                "oilscan_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            )

            filename.write_bytes(image)
            print(f"Saved: {filename} | {len(image)} bytes")

        except Exception as e:
            print("Capture failed:", e)

        time.sleep(2)

except KeyboardInterrupt:
    print("\nCapture stopped.")
