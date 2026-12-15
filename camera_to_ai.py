import urllib.request
import time
from datetime import datetime

CAMERA_URL = "http://192.168.4.1/capture"
API_URL = "http://127.0.0.1:8000/api/robot/observations"
ROBOT_ID = "OILSCAN-01"

def send_image(image_bytes):
    boundary = "----OilScanBoundary12345"

    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="robot_id"\r\n\r\n'
        f"{ROBOT_ID}\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="image"; filename="robot_capture.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode() + image_bytes + f"\r\n--{boundary}--\r\n".encode()

    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST"
    )

    return urllib.request.urlopen(request, timeout=30).read().decode()

print("OilScan live camera-to-AI started")
print("Press Ctrl+C to stop")

try:
    while True:
        try:
            image = urllib.request.urlopen(CAMERA_URL, timeout=10).read()
            result = send_image(image)

            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Image sent successfully")
            print(result)

        except Exception as e:
            print("Error:", e)

        time.sleep(3)

except KeyboardInterrupt:
    print("\nOilScan stopped.")
