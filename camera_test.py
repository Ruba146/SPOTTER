import urllib.request
from datetime import datetime

url = "http://192.168.4.1/capture"

try:
    response = urllib.request.urlopen(url, timeout=10)
    image = response.read()

    filename = "capture_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"

    with open(filename, "wb") as f:
        f.write(image)

    print("Image captured:", filename)
    print("Bytes:", len(image))

except Exception as e:
    print("Camera error:", e)
