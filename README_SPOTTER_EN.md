# SPOTTER Dashboard Project

SPOTTER is a local web dashboard and API for the vehicle-fluid inspection robot prototype. The web interface is in English and follows the poster's navy, blue, and green visual identity.

## Start the service

1. Copy this folder's contents into `C:\OilScan-Camera`, preserving your existing `best.pt`, Wi-Fi settings, and robot configuration.
2. Install the packages once if needed: `py -m pip install -r requirements.txt`.
3. Run `start_spotter.bat` or run `py oilscan_api.py` from this folder.
4. Open `http://127.0.0.1:8000`.
5. Keep the laptop and camera on the same Wi-Fi network. The laptop hosts the dashboard and the YOLO analysis service.

## Permanent image and result storage

Every accepted JPEG is saved in `images`. Its analysis record is appended to `observations.jsonl`. Both paths are based on this script's folder, not the shell's current directory, so refreshes and service restarts do not erase observations. Keep these two items when backing up or moving the project. Existing image data is not automatically deleted.

The dashboard shows the most recent 100 records from the persistent history file, along with saved images, model confidence, nearest prediction for uncertain images, IR readings, event ID, and estimated travel distance. It includes robot connection status, Start Inspection and Stop Robot controls, a search field, and result filters.

## What the current prototype demonstrates

The recent user-provided test screenshots show new camera images arriving at the dashboard. Most displayed predictions were uncertain and the images were dark, so the interface reports uncertainty without claiming validated classification accuracy. No detection-accuracy percentage, response-time result, or exact geographic location is stated as a measured outcome. Estimated travel distance is sensor-derived, not GPS coordinates.

The model class list shown by the dashboard is read from the loaded YOLO weights. Only those names should be reported as model-supported fluid classes.

## Robot firmware

The folder includes the OilScan camera and UNO sketches. Preserve your working Wi-Fi credentials in the camera's local `NetworkConfig.h`; do not publish them. Upload the camera sketch only when needed and verify the UNO and camera UART wiring before field tests. Conduct initial movement tests with wheels safely lifted and use supervised, controlled test areas.
