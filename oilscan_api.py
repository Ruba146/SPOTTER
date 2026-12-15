"""OilScan LAN API, dashboard, robot control and YOLO inference."""
from __future__ import annotations

import cgi
import json
import os
import re
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent
HOST = os.getenv("OILSCAN_HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", os.getenv("OILSCAN_PORT", "8000")))
MODEL_PATH = os.getenv("OILSCAN_MODEL", str(ROOT_DIR / "best.pt"))
CONFIDENCE = float(os.getenv("OILSCAN_CONFIDENCE", "0.60"))
IMAGE_DIR = Path(os.getenv("OILSCAN_IMAGE_DIR", str(ROOT_DIR / "images")))
HISTORY_FILE = ROOT_DIR / "observations.jsonl"
MAX_IMAGE_BYTES = 12_000_000
DASHBOARD_VERSION = "2026.12.15-spotter-dashboard-v9"

camera_lock = threading.Lock()
camera_ip: str | None = None
camera_last_seen = 0.0
robot_ready = False
session_started_at = None
MODEL = None
MODEL_ERROR = None

try:
    from ultralytics import YOLO
    MODEL = YOLO(MODEL_PATH)
except Exception as exc:
    MODEL_ERROR = str(exc)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def analyze(image_path: Path) -> dict:
    if MODEL is None:
        return {"status": "uncertain", "reason": "model_unavailable", "detections": []}
    try:
        detections = []
        for result in MODEL.predict(source=str(image_path), verbose=False):
            for box in result.boxes or []:
                confidence = float(box.conf[0].item())
                class_id = int(box.cls[0].item())
                detections.append({"class": str(result.names.get(class_id, class_id)),
                                   "confidence": round(confidence, 4),
                                   "box": [round(float(v), 1) for v in box.xyxy[0].tolist()]})
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        if not detections:
            return {"status": "uncertain", "reason": "no_detection", "detections": []}
        if detections[0]["confidence"] < CONFIDENCE:
            return {"status": "uncertain", "reason": "low_confidence", "detections": detections}
        return {"status": "classified", "label": detections[0]["class"],
                "confidence": detections[0]["confidence"], "detections": detections}
    except Exception as exc:
        return {"status": "uncertain", "reason": "inference_error", "message": str(exc), "detections": []}


def save_observation(image_bytes: bytes, robot_id: str, event_id: str,
                     sensor_data: dict, distance_mm: int, uptime_ms: int,
                     frame_index: int) -> dict:
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("empty_or_too_large_image")
    if not image_bytes.startswith(b"\xff\xd8"):
        raise ValueError("jpeg_required")
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", robot_id)[:80]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = IMAGE_DIR / f"{safe_id}_{stamp}.jpg"
    image_path.write_bytes(image_bytes)
    result = analyze(image_path)
    observation = {"robot_id": robot_id, "event_id": event_id,
                   "timestamp": utc_now(), "frame_index": frame_index,
                   "sensor_data": sensor_data, "estimated_distance_mm": distance_mm,
                   "sensor_uptime_ms": uptime_ms, "image": image_path.name,
                   "image_url": f"/images/{image_path.name}", **result}
    with HISTORY_FILE.open("a", encoding="utf-8") as history:
        history.write(json.dumps(observation, ensure_ascii=False) + "\n")
    return observation


class Handler(BaseHTTPRequestHandler):
    server_version = "SPOTTERLAN/3.0"

    def send_json(self, status: int, value: dict) -> None:
        data = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def read_body(self, limit: int) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > limit:
            raise ValueError("request_too_large")
        return self.rfile.read(length)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            classes = list(MODEL.names.values()) if MODEL is not None and isinstance(MODEL.names, dict) else (list(MODEL.names) if MODEL is not None else [])
            return self.send_json(200, {"service": "SPOTTER", "status": "ready",
                                        "dashboard_version": DASHBOARD_VERSION,
                                        "model_loaded": MODEL is not None, "model_error": MODEL_ERROR,
                                        "model_classes": classes,
                                        "confidence_threshold": CONFIDENCE})
        if path == "/api/robot/status":
            with camera_lock:
                online = bool(camera_ip and time.time() - camera_last_seen < 30)
                return self.send_json(200, {"camera_online": online,
                                            "camera_ip": camera_ip if online else None,
                                            "robot_ready": robot_ready if online else False,
                                            "last_seen": camera_last_seen if online else None})
        if path == "/api/history":
            try:
                query = parse_qs(urlparse(self.path).query)
                limit = min(100, max(1, int(query.get("limit", ["100"])[0])))
                before = query.get("before", [""])[0]
                lines = HISTORY_FILE.read_text(encoding="utf-8").splitlines() if HISTORY_FILE.exists() else []
                all_items = [json.loads(line) for line in lines if line.strip()]
                all_items.sort(key=lambda item: item.get("timestamp", ""), reverse=True)
                eligible = [item for item in all_items if not before or item.get("timestamp", "") < before]
                items = eligible[:limit]
                return self.send_json(200, {"items": items, "total": len(all_items),
                                            "has_more": len(eligible) > len(items)})
            except Exception as exc:
                return self.send_json(500, {"error": "history_read_failed", "message": str(exc)})
        if path == "/assets/spotter_hero.jpg":
            asset_path = ROOT_DIR / "spotter_hero.jpg"
            if not asset_path.is_file():
                return self.send_json(404, {"error": "asset_not_found"})
            data = asset_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path.startswith("/images/"):
            image_path = IMAGE_DIR / Path(path.removeprefix("/images/")).name
            if not image_path.is_file():
                return self.send_json(404, {"error": "image_not_found"})
            data = image_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if path == "/":
            page = DASHBOARD.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            return self.wfile.write(page)
        return self.send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        global camera_ip, camera_last_seen, robot_ready
        path = urlparse(self.path).path
        try:
            if path == "/api/robot/register":
                payload = self.read_body(2048)
                info = json.loads(payload.decode("utf-8")) if payload else {}
                with camera_lock:
                    camera_ip = self.client_address[0]
                    camera_last_seen = time.time()
                    robot_ready = bool(info.get("robot_ready", False))
                return self.send_json(200, {"registered": True, "camera_ip": camera_ip})

            if path == "/api/robot/command":
                payload = json.loads(self.read_body(2048).decode("utf-8"))
                command = str(payload.get("command", "")).upper()
                if command not in {"START", "STOP"}:
                    return self.send_json(400, {"error": "command_must_be_START_or_STOP"})
                with camera_lock:
                    ip = camera_ip if camera_ip and time.time() - camera_last_seen < 30 else None
                    ready = robot_ready
                if not ip:
                    return self.send_json(503, {"error": "camera_offline"})
                if command == "START" and not ready:
                    return self.send_json(409, {"error": "robot_not_ready"})
                request = urllib.request.Request(f"http://{ip}/command", data=command.encode("ascii"),
                                                 headers={"Content-Type": "text/plain"}, method="POST")
                try:
                    with urllib.request.urlopen(request, timeout=4) as response:
                        reply = response.read(2048).decode("utf-8", errors="replace")
                except Exception as exc:
                    return self.send_json(502, {"error": "camera_command_failed", "message": str(exc)})
                return self.send_json(200, {"sent": True, "command": command, "camera_reply": reply})

            if path != "/api/robot/observations":
                return self.send_json(404, {"error": "not_found"})
            content_type = self.headers.get("Content-Type", "").lower()
            if content_type.startswith("image/jpeg"):
                image_bytes = self.read_body(MAX_IMAGE_BYTES)
                robot_id = self.headers.get("X-Robot-Id", "OILSCAN-01")[:80]
                event_id = self.headers.get("X-Event-Id", "")[:80]
                try:
                    sensor_data = json.loads(self.headers.get("X-Sensor-Data", "{}"))
                except json.JSONDecodeError:
                    sensor_data = {}
                distance_mm = int(self.headers.get("X-Estimated-Distance-Mm", "0") or 0)
                uptime_ms = int(self.headers.get("X-Sensor-Uptime-Ms", "0") or 0)
                frame_index = int(self.headers.get("X-Frame-Index", "0") or 0)
            elif content_type.startswith("multipart/form-data"):
                form = cgi.FieldStorage(fp=self.rfile, headers=self.headers,
                                        environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                                                 "CONTENT_LENGTH": self.headers.get("Content-Length", "0")})
                image_field = form["image"]
                if isinstance(image_field, list):
                    image_field = image_field[0]
                image_bytes = image_field.file.read(MAX_IMAGE_BYTES + 1) if getattr(image_field, "file", None) else b""
                robot_id = str(form.getfirst("robot_id", "OILSCAN-01"))[:80]
                event_id = str(form.getfirst("event_id", ""))[:80]
                try:
                    sensor_data = json.loads(form.getfirst("sensor_data", "{}"))
                except json.JSONDecodeError:
                    sensor_data = {}
                distance_mm = int(form.getfirst("estimated_distance_mm", "0") or 0)
                uptime_ms = int(form.getfirst("sensor_uptime_ms", "0") or 0)
                frame_index = int(form.getfirst("frame_index", "0") or 0)
            else:
                return self.send_json(415, {"error": "jpeg_or_multipart_required"})

            record = save_observation(image_bytes, robot_id, event_id, sensor_data,
                                      distance_mm, uptime_ms, frame_index)
            return self.send_json(200, record)
        except (ValueError, json.JSONDecodeError) as exc:
            return self.send_json(400, {"error": str(exc) or "invalid_request"})
        except Exception as exc:
            return self.send_json(500, {"error": "request_failed", "message": str(exc)})

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")


DASHBOARD = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#082d5d"><title>SPOTTER | Vehicle Fluid Leak Detection</title>
<style>
:root{--navy:#082d5d;--navy2:#0b4770;--blue:#087fb0;--cyan:#27d5e8;--teal:#08a99b;--green:#13aa83;--ink:#102e52;--muted:#617a94;--paper:#edf6fc;--white:#fff;--line:#d8e8f3;--amber:#9b5a00;--red:#cf3449;--shadow:0 10px 28px #174b7212}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:linear-gradient(180deg,#e8f3fb,#f5faff 48%,#edf6fc);color:var(--ink);font:14px/1.45 "Segoe UI",Arial,sans-serif}.topbar{height:76px;background:#f8fbffed;backdrop-filter:blur(14px);border-bottom:1px solid #d7e6f1;display:flex;align-items:center;justify-content:space-between;gap:22px;padding:8px max(26px,calc((100% - 1600px)/2));position:sticky;top:0;z-index:10}.brand{display:flex;align-items:center;gap:16px;min-width:290px}.brandmark{font-size:25px;font-weight:900;font-style:italic;letter-spacing:-1.8px;line-height:.9;color:var(--navy)}.brandmark svg{display:block;width:100px;height:18px;margin:0 auto -3px}.brandmark span{display:block;color:#079cae;font-size:9px;letter-spacing:0;font-style:italic;text-align:center;margin-top:5px}.brandmeta{border-left:1px solid #b9cedd;padding-left:18px;font-size:12px;line-height:1.35;color:#284563}.nav{display:flex;gap:7px;align-items:center;justify-content:center}.nav a{padding:10px 15px;border-radius:25px;color:#163758;text-decoration:none;font-weight:700;white-space:nowrap}.nav a.active,.nav a:hover{background:linear-gradient(110deg,#0875a9,#0c9dbc);color:white;box-shadow:0 5px 14px #0788af30}.prototype{display:flex;align-items:center;gap:8px;padding:9px 15px;border-radius:30px;background:#e6f5fb;color:var(--navy);border:1px solid #c9e7f2;font-weight:700;white-space:nowrap}.prototype:before{content:"";width:9px;height:9px;border-radius:50%;background:#a96b08;box-shadow:0 0 0 4px #f8e8c9}.prototype.online:before{background:#0bb782;box-shadow:0 0 0 4px #ccefe3}.prototype.offline:before{background:#d33a4d;box-shadow:0 0 0 4px #f6dce0}.hero{min-height:315px;color:#fff;background-color:#0a4771;background-image:linear-gradient(90deg,rgba(7,41,71,1) 0%,rgba(8,57,91,.98) 38%,rgba(9,46,80,.38) 58%,rgba(9,46,80,.02) 100%),url("/assets/spotter_hero.jpg");background-position:center,right center;background-size:auto,auto 100%;background-repeat:no-repeat;position:relative;overflow:hidden}.hero:before{content:"";position:absolute;inset:0;background:radial-gradient(ellipse at 75% 95%,#39d4e580,transparent 30%),linear-gradient(112deg,transparent 49%,#16b9d744 49.1%,#16b9d744 52%,transparent 52.1%)}.heroin{max-width:1600px;min-height:315px;margin:auto;padding:34px 54px;display:grid;grid-template-columns:1fr .95fr;align-items:center;gap:30px;position:relative}.eyebrow{text-transform:uppercase;color:#72f0e7;letter-spacing:3px;font-size:11px;font-weight:850}.hero h1{font-size:clamp(32px,3.4vw,55px);line-height:1.02;letter-spacing:-1.2px;margin:12px 0 13px;max-width:680px}.hero h1 em{color:#73e7eb;font-style:normal}.hero p{color:#e3f1fb;font-size:15px;max-width:630px;margin:0}.heroactions{display:flex;gap:12px;margin-top:20px}.btn{border:0;border-radius:24px;padding:11px 19px;font:700 14px "Segoe UI",Arial,sans-serif;color:#fff;background:linear-gradient(110deg,#078bb8,#0bb39e);cursor:pointer;box-shadow:0 5px 16px #001c3940}.btn.light{background:#f8fbff;color:var(--navy)}.btn.outline{background:#082d5d40;border:1px solid #70e7f0;color:#fff}.btn.stop{background:linear-gradient(110deg,#e33450,#d52941)}.btn:disabled{opacity:.46;cursor:not-allowed}.heroart{height:238px;position:relative}.featurebar{max-width:1600px;margin:-14px auto 0;padding:0 38px;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;position:relative;z-index:2}.feature{background:#f9fcffed;border:1px solid #d2e7f4;border-radius:17px;min-height:65px;display:flex;align-items:center;justify-content:center;gap:14px;padding:9px 12px;box-shadow:0 7px 20px #164c7212;color:var(--navy);font-size:13px;font-weight:750}.feature svg{width:32px;height:32px;flex:none;color:#079ab0;stroke:currentColor;fill:none;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}main{max-width:1600px;margin:18px auto 26px;padding:0 38px}.dashboard{display:grid;grid-template-columns:1.08fr 1.3fr 1.02fr;gap:14px;margin:0 0 14px}.panel{background:#ffffffdc;border:1px solid #d7e7f2;border-radius:19px;padding:17px 19px;box-shadow:var(--shadow);min-width:0}.panelhead{display:flex;align-items:center;gap:10px;margin:0 0 11px;font-size:17px;line-height:1.2;color:var(--navy);font-weight:800}.panelicon{width:39px;height:39px;flex:none;display:grid;place-items:center;border-radius:13px;background:linear-gradient(140deg,#06aebb,#0675a3);color:white;font-size:19px}.panelicon svg{width:22px;height:22px;stroke:#fff;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}.overview p{font-size:13px;margin:0;color:#234562}.pillrow{display:flex;gap:7px;flex-wrap:wrap;margin-top:12px}.pill{border-radius:20px;padding:5px 10px;background:#e0f5f5;color:#087b80;font-size:11px;font-weight:750}.flow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.step{background:linear-gradient(180deg,#f5fbff,#fff);border:1px solid #deebf5;border-radius:14px;padding:9px 7px;text-align:center;min-height:130px;box-shadow:0 4px 10px #174c720d}.step svg{display:block;width:28px;height:28px;margin:0 auto 4px;color:#087fa2;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}.step b{display:block;font-size:12px;color:var(--navy);line-height:1.22;min-height:29px}.step small{display:block;color:#36516e;font-size:11px;line-height:1.28;margin-top:5px}.statewrap{background:#f3faff;border:1px solid #e1edf5;border-radius:14px;padding:10px}.state{font-weight:800;font-size:13px}.online{color:#07805e}.offline,.uncertain{color:var(--amber)}.classified{color:#087f59}.badge{border-radius:20px;background:#e5f3fa;padding:5px 9px;color:#24516f;font-size:11px}.control{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.control p{font-size:11px;color:#35516e;line-height:1.35;margin:8px 0}.controls{display:flex;gap:9px;margin-top:9px}.controls .btn{flex:1;padding:9px 10px;font-size:12px}.alert{padding:8px 10px;border-radius:10px;background:#fff3da;color:#805300;margin-top:8px;font-size:11px}.bottomgrid{display:grid;grid-template-columns:minmax(0,1fr);gap:12px;align-items:start}.summary,.observations{min-height:0}.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}.metric{background:linear-gradient(145deg,#f5fbff,#eaf5fc);border:1px solid #dcebf5;border-radius:15px;padding:12px 9px;text-align:center;min-width:0}.metric span{display:block;font-size:11px;line-height:1.25;color:#34536e}.metric span svg{width:15px;height:15px;display:inline-block;vertical-align:-3px;margin-right:3px;stroke:#0796a5;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}.metric strong{display:block;font-size:28px;line-height:1.05;margin-top:8px;color:var(--navy)}.summary .subtle{display:none}.obshead{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}.obshead .panelhead{margin-bottom:8px}.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:0 0 10px}.toolbar input,.toolbar select{border:1px solid #d5e5f0;border-radius:10px;padding:8px 10px;background:#fff;color:var(--ink);font:12px "Segoe UI",Arial,sans-serif;min-width:0}.toolbar input{flex:1;min-width:170px}.toolbar .btn{padding:8px 12px;font-size:12px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;align-items:start}.card{background:#f8fbff;border:1px solid #dceaf4;border-radius:14px;overflow:hidden;box-shadow:0 5px 14px #174c720c;min-width:0}.cardtitle{position:absolute;z-index:1;margin:0;padding:5px 9px;top:auto;bottom:9px;left:10px;min-height:0;border:0;border-radius:18px;background:#9b6200;color:white;font-size:10px;font-weight:800;max-width:calc(100% - 20px)}.cardtitle h3{margin:0;font-size:10px;line-height:1.2;color:#fff!important;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.photo{height:auto;aspect-ratio:2.5/1;background:#dce9ef;display:block;position:relative}.photo img{width:100%;height:100%;object-fit:cover;filter:brightness(1.24) contrast(1.06) saturate(1.08);display:block}.cardbody{padding:6px 10px 8px}.cardbody .details{display:none}.cardbody small{display:block;color:#36526c;font-size:10px;line-height:1.3;overflow-wrap:anywhere}.card .details-toggle{margin:0 10px 8px;color:#45617a;font-size:10px}.card details{padding:0 10px 8px;font-size:10px;color:#45617a}.card details summary{cursor:pointer}.card details .details{display:grid;font-size:10px;line-height:1.35;padding-top:5px}.card details .details div{margin:1px 0}.carddetails{border-top:1px solid #e1edf5}.subtle{color:var(--muted);font-size:11px}.archivebar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:8px}.empty{grid-column:1/-1;text-align:center;padding:24px;color:var(--muted);background:#fff;border:1px solid var(--line);border-radius:14px}.hidden{display:none!important}footer{max-width:1600px;margin:0 auto;padding:8px 38px 18px;text-align:center;color:#617991;font-size:11px}@media(max-width:1050px){.topbar{padding:8px 20px}.brand{min-width:210px}.brandmeta{display:none}.nav a{padding:9px 10px;font-size:12px}.heroin{padding:28px 30px}.featurebar{padding:0 25px}.dashboard{grid-template-columns:1fr 1.15fr}.dashboard>.controlpanel{grid-column:1/-1}.bottomgrid{grid-template-columns:1fr}.summary{min-height:0}.summary .subtle{display:block;margin:7px 0}.summary .metrics{max-width:680px}.observations{min-height:0}}@media(max-width:700px){.topbar{height:auto;min-height:65px;flex-wrap:wrap;gap:5px;padding:8px 14px}.brand{min-width:0;flex:1}.brandmark{font-size:21px}.prototype{font-size:10px;padding:7px 9px}.nav{order:3;width:100%;justify-content:space-between;overflow:auto}.nav a{padding:8px 9px;font-size:11px}.heroin{grid-template-columns:1fr;padding:27px 20px 17px;gap:0}.hero{min-height:0}.heroart{height:150px}.robot{height:180px}.hero h1{font-size:34px}.hero p{font-size:13px}.heroactions{margin-top:14px}.featurebar{padding:0 14px;grid-template-columns:repeat(2,1fr);gap:8px}.feature{min-height:54px;font-size:11px;justify-content:flex-start}.feature svg{width:26px;height:26px}main{padding:0 14px;margin-top:13px}.dashboard{grid-template-columns:1fr;gap:10px}.dashboard>.controlpanel{grid-column:auto}.bottomgrid{grid-template-columns:1fr;gap:10px}.panel{padding:14px}.panelhead{font-size:15px}.flow{gap:6px}.step{padding:8px 5px;min-height:122px}.step small{font-size:10px}.grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.metrics{gap:7px}.metric{padding:10px 5px}.metric span{font-size:10px}.metric strong{font-size:23px}.obshead{display:block}.obshead .panelhead{margin-bottom:9px}.toolbar input{min-width:120px}.toolbar select{max-width:112px}.photo{aspect-ratio:1.5/1}.cardbody{padding:5px 7px}.cardbody small{font-size:9px}footer{padding:10px 14px 16px}}
#about,#workflow,#system,#observations{scroll-margin-top:94px}.summary{padding:13px 18px}.summary .panelhead{margin-bottom:8px}.summary .metrics{grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.feature{min-width:0}.feature span{min-width:0}body,body *{cursor:default!important}button:not(:disabled),a,select,summary,[role=button]{cursor:pointer!important}button:disabled{cursor:not-allowed!important}input,textarea,[contenteditable=true]{cursor:text!important}@media(max-width:900px){.featurebar{grid-template-columns:repeat(2,minmax(0,1fr));padding:0 20px}}
</style></head><body>
<header class="topbar"><div class="brand"><div class="brandmark"><svg viewBox="0 0 100 18" aria-hidden="true"><path d="M4 15C18 13 24 3 42 3c11 0 17 5 27 5 9 0 13-4 23-6-5 7-10 11-20 11H22" fill="none" stroke="#082d5d" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>SPOTTER<span>Vehicle Fluid Leak Detection</span></div><div class="brandmeta">IoT Fundamentals Project<br>University of Jeddah</div></div><nav class="nav"><a href="#about">⌂ &nbsp;About</a><a href="#workflow">◈ &nbsp;How It Works</a><a href="#system">◉ &nbsp;Live System</a><a href="#observations">▣ &nbsp;Observations</a></nav><div id="prototype" class="prototype">Checking prototype…</div></header>
<section class="hero"><div class="heroin"><div><div class="eyebrow">Smart inspection prototype ━━━</div><h1>IoT Robot for Vehicle<br><em>Fluid Leak Detection</em></h1><p>An autonomous IoT robot prototype for inspecting parking areas. It combines ground-reflectance sensing, camera imaging, and computer vision to capture and review suspected fluid spots.</p><div class="heroactions"><button id="heroStart" class="btn light" onclick="sendCommand('START')" disabled>▶ &nbsp;Start Inspection</button><a class="btn outline" href="#observations" style="text-decoration:none">▥ &nbsp;View Observations</a></div></div>
<div class="heroart" aria-hidden="true"></div></div></section>
<div class="featurebar"><div class="feature"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 14l1.5-5h15L21 14v5h-2v-2H5v2H3zM5 9l2-4h10l2 4M6 13h.01M18 13h.01"/><circle cx="7" cy="16" r="1.5"/><circle cx="17" cy="16" r="1.5"/></svg><span>Ground-Reflectance<br>Sensing</span></div><div class="feature"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h3l1.5-2h7L17 7h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="4"/></svg><span>ESP32 Camera<br>Imaging</span></div><div class="feature"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 9 5-9 5-9-5 9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/></svg><span>YOLO Image<br>Analysis</span></div><div class="feature"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 8.5a15 15 0 0 1 20 0M5.5 12a10 10 0 0 1 13 0M9 15.5a5 5 0 0 1 6 0"/><circle cx="12" cy="19" r="1"/></svg><span>Local Wi-Fi<br>Dashboard</span></div></div>
<main><div class="dashboard"><section id="about" class="panel overview"><h2 class="panelhead"><span class="panelicon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 9 5-9 5-9-5 9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/></svg></span>Project Overview</h2><p>SPOTTER is a working prototype that combines a mobile robot, three IR sensors, an ESP32 camera, a YOLO model, and a web dashboard. When the robot detects a surface-reflectance change, it stops, captures images, sends them to the local service, and displays the model output for review. Low-confidence results are marked uncertain.</p><div class="pillrow"><span class="pill">IoT</span><span class="pill">Computer Vision</span><span class="pill">YOLO</span><span class="pill">Robotics</span><span class="pill">Dashboard</span></div><div id="notices"></div></section>
<section id="workflow" class="panel"><h2 class="panelhead"><span class="panelicon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v2m0 14v2M3 12h2m14 0h2M5.6 5.6 7 7m10 10 1.4 1.4M18.4 5.6 17 7M7 17l-1.4 1.4"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg></span>How It Works</h2><div class="flow"><div class="step"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 14l1.5-5h15L21 14v5h-2v-2H5v2H3zM5 9l2-4h10l2 4"/><circle cx="7" cy="16" r="1.5"/><circle cx="17" cy="16" r="1.5"/></svg><b>1 · Patrol</b><small>The prototype moves through the test area.</small></div><div class="step"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 8.5a15 15 0 0 1 20 0M5.5 12a10 10 0 0 1 13 0M9 15.5a5 5 0 0 1 6 0"/><circle cx="12" cy="19" r="1"/></svg><b>2 · Sense & Capture</b><small>IR sensors flag a surface change; the camera captures frames.</small></div><div class="step"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M9 4v4m6-4v4M9 16v4m6-4v4M4 9H2m2 6H2m20-6h-2m2 6h-2M9 9h6v6H9z"/></svg><b>3 · Analyze</b><small>The YOLO model evaluates each uploaded image.</small></div><div class="step"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9" r="1.5"/><path d="m4 18 5-5 3 3 3-4 5 6"/></svg><b>4 · Review</b><small>SPOTTER shows the image, prediction, confidence, and sensor data.</small></div></div></section>
<section id="system" class="panel controlpanel"><h2 class="panelhead"><span class="panelicon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 4V2m6 2V2M5 9h14v10H5zM2 11v6m20-6v6"/><circle cx="9" cy="13" r="1"/><circle cx="15" cy="13" r="1"/><path d="M9 16h6"/></svg></span>Live System & Robot Control</h2><div class="statewrap"><div class="control"><strong id="camera" class="state">Connecting to robot…</strong><span id="model" class="badge">Checking model…</span><span id="cameraIp" class="subtle"></span></div><p>Keep the laptop and robot on the same Wi-Fi network. The dashboard and saved observations are served by the SPOTTER computer.</p><div class="controls"><button id="start" class="btn" onclick="sendCommand('START')" disabled>▶ &nbsp;Start Inspection</button><button id="stop" class="btn stop" onclick="sendCommand('STOP')" disabled>■ &nbsp;Stop Robot</button></div><span id="message" class="subtle" aria-live="polite"></span></div></section></div>
<div class="bottomgrid"><section class="panel summary"><h2 class="panelhead"><span class="panelicon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20V12h3v8M10.5 20V5h3v15M17 20V9h3v11"/></svg></span>Session Summary</h2><p class="subtle">Current observation totals</p><div class="metrics"><article class="metric"><span><svg viewBox="0 0 24 24" aria-hidden="true"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v5c0 1.7 3.6 3 8 3s8-1.3 8-3V5m-16 5v5c0 1.7 3.6 3 8 3m8-8v4"/></svg>Observations<br>Loaded</span><strong id="totalCount">—</strong></article><article class="metric"><span><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="m8 12 2.5 2.5L16 9"/></svg>Classified in<br>this View</span><strong id="classifiedCount">—</strong></article><article class="metric"><span><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>Needs Review<br>in this View</span><strong id="uncertainCount">—</strong></article></div></section>
<section id="observations" class="panel observations"><div class="obshead"><h2 class="panelhead"><span class="panelicon"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9" r="1.5"/><path d="m4 18 5-5 3 3 3-4 5 6"/></svg></span>Saved Image Observations</h2><span id="updated" class="subtle"></span></div><div class="toolbar"><input id="search" type="search" placeholder="⌕  Search class, event ID, or robot…" aria-label="Search observations"><select id="filter" aria-label="Filter observations"><option value="all">All results</option><option value="classified">Classified</option><option value="uncertain">Uncertain</option></select><button class="btn" onclick="refresh()">⟳ &nbsp;Refresh</button></div><div id="items" class="grid"><div class="empty">Loading saved observations…</div></div><div class="archivebar"><button id="loadOlder" class="btn hidden" style="padding:8px 12px;font-size:11px" onclick="loadOlder()">Load Earlier Observations</button><span id="archiveInfo" class="subtle"></span></div></section></div></main><footer>SPOTTER · IoT Robot for Vehicle Fluid Leak Detection · University of Jeddah</footer>
<script>
const labels={oil:'Oil',water:'Water',coolant:'Coolant',fuel:'Fuel',hydraulic_fluid:'Hydraulic fluid',chemical_other:'Other liquid'};const reasons={low_confidence:'The model confidence was below the configured threshold.',no_detection:'No clear fluid region was detected in this image.',model_unavailable:'The YOLO model is unavailable.',inference_error:'Image analysis could not be completed.'};let observations=[],totalRecords=0,hasMore=false,loadingOlder=false;function esc(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}function nameOf(v){return labels[String(v||'').toLowerCase()]||String(v||'Unknown')}function syncArchive(){document.querySelector('#archiveInfo').textContent=`Loaded ${observations.length} of ${totalRecords} saved records`;const b=document.querySelector('#loadOlder');b.classList.toggle('hidden',!hasMore);b.disabled=loadingOlder;b.textContent=loadingOlder?'Loading…':'Load Earlier Observations'}function render(){const q=document.querySelector('#search').value.trim().toLowerCase(),f=document.querySelector('#filter').value;const shown=observations.filter(x=>(f==='all'||x.status===f)&&(!q||[x.label,x.event_id,x.robot_id,...(x.detections||[]).map(d=>d.class)].join(' ').toLowerCase().includes(q)));document.querySelector('#totalCount').textContent=observations.length;document.querySelector('#classifiedCount').textContent=observations.filter(x=>x.status==='classified').length;document.querySelector('#uncertainCount').textContent=observations.filter(x=>x.status!=='classified').length;document.querySelector('#items').innerHTML=shown.map(x=>{const best=x.detections?.[0],score=x.confidence??best?.confidence,title=x.status==='classified'?nameOf(x.label):'Uncertain'+(best?' · nearest: '+nameOf(best.class):'');const distance=Number(x.estimated_distance_mm||0);return `<article class="card"><div class="photo"><img loading="lazy" src="${esc(x.image_url)}" alt="SPOTTER captured observation" onerror="this.alt='Image file unavailable'"><div class="cardtitle"><h3 class="${esc(x.status)}">${esc(title)}</h3></div></div><div class="cardbody"><small>${esc(x.robot_id||'SPOTTER robot')} · ${esc(x.event_id||'No event ID')}<br>${x.timestamp?new Date(x.timestamp).toLocaleString('en-US'):'Time unavailable'}</small></div><details><summary>Analysis & sensor details</summary><div class="details"><div><strong>Confidence:</strong> ${score==null?'—':Math.round(Number(score)*100)+'%'}</div>${x.reason?`<div><strong>Review note:</strong> ${esc(reasons[x.reason]||x.reason)}</div>`:''}<div><strong>Estimated travel distance:</strong> ${distance} mm</div><div><strong>IR readings:</strong> ${esc(JSON.stringify(x.sensor_data||{}))}</div></div></details></article>`}).join('')||'<div class="empty">No saved observations match this view.</div>';document.querySelector('#updated').textContent='Updated '+new Date().toLocaleTimeString('en-US');syncArchive()}
async function refresh(){try{const [h,c,d]=await Promise.all([fetch('/health',{cache:'no-store'}).then(r=>r.json()),fetch('/api/robot/status',{cache:'no-store'}).then(r=>r.json()),fetch('/api/history?limit=100',{cache:'no-store'}).then(r=>r.json())]);const recent=d.items||[],ids=new Set(recent.map(x=>x.image));observations=[...recent,...observations.filter(x=>!ids.has(x.image))].sort((a,b)=>String(b.timestamp).localeCompare(String(a.timestamp)));totalRecords=Number(d.total||recent.length);hasMore=observations.length<totalRecords;document.querySelector('#model').textContent=h.model_loaded?'YOLO model ready':'YOLO model unavailable';document.querySelector('#camera').textContent=c.camera_online?(c.robot_ready?'Camera and robot connected · Ready':'Camera connected · Robot not ready'):'Camera offline';document.querySelector('#camera').className='state '+(c.camera_online?'online':'offline');const proto=document.querySelector('#prototype');proto.textContent=c.camera_online?'Prototype Online':'Camera Offline';proto.className='prototype '+(c.camera_online?'online':'offline');document.querySelector('#cameraIp').textContent=c.camera_ip?'Camera IP: '+c.camera_ip:'';document.querySelector('#start').disabled=!(c.camera_online&&c.robot_ready);document.querySelector('#heroStart').disabled=!(c.camera_online&&c.robot_ready);document.querySelector('#stop').disabled=!c.camera_online;document.querySelector('#notices').innerHTML=h.model_loaded?'':'<div class="alert">The camera can still save images, but AI classification is unavailable until a model is loaded.</div>';const classes=h.model_classes||[];render()}catch(e){document.querySelector('#camera').textContent='SPOTTER service unavailable';document.querySelector('#camera').className='state offline';document.querySelector('#prototype').textContent='Service Offline';document.querySelector('#prototype').className='prototype offline';document.querySelector('#message').textContent='Check that the local SPOTTER service is running.'}}
async function loadOlder(){if(loadingOlder||!hasMore||!observations.length)return;loadingOlder=true;syncArchive();try{const before=observations[observations.length-1].timestamp;const d=await fetch(`/api/history?limit=100&before=${encodeURIComponent(before)}`,{cache:'no-store'}).then(r=>r.json());const older=d.items||[],ids=new Set(observations.map(x=>x.image));observations=[...observations,...older.filter(x=>!ids.has(x.image))].sort((a,b)=>String(b.timestamp).localeCompare(String(a.timestamp)));totalRecords=Number(d.total||totalRecords);hasMore=observations.length<totalRecords}catch(e){document.querySelector('#message').textContent='Could not load earlier observations.'}finally{loadingOlder=false;render()}}async function sendCommand(command){const m=document.querySelector('#message');m.textContent=command==='START'?'Sending start command…':'Sending stop command…';try{const r=await fetch('/api/robot/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command})}),d=await r.json();m.textContent=r.ok?(command==='START'?'Inspection started.':'Robot stopped.'):(d.error==='robot_not_ready'?'Robot is not ready. Check the UNO connection and IR sensor calibration.':d.message||d.error||'Command could not be sent.')}catch(e){m.textContent='Could not contact the SPOTTER service.'}refresh()}function syncNav(){const hash=location.hash||'#about';document.querySelectorAll('.nav a').forEach(a=>a.classList.toggle('active',a.getAttribute('href')===hash))}window.addEventListener('hashchange',syncNav);syncNav();document.querySelector('#search').addEventListener('input',render);document.querySelector('#filter').addEventListener('change',render);refresh();setInterval(refresh,3000);
</script></body></html>'''


if __name__ == "__main__":
    session_started_at = utc_now()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"SPOTTER service listening on http://{HOST}:{PORT}")
    print(f"YOLO model: {MODEL_PATH if MODEL else 'not loaded'}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()



