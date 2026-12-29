from __future__ import annotations

import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import uuid

from scripts import build_plugin
from src.comfy_client import ComfyClient, ComfyError
from src.gateway import MiniMaxGatewayServer, _extract_output_video_ref, _parse_multipart_form
from src.presets import load_builtin_registry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# Minimal 1x1 PNG (red & blue with distinct bytes)
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_TINY_PNG_BLUE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkWPjfDwAEfQHzb1V22QAAAABJRU5ErkJggg=="
)
_FAKE_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"OUT_" * 512


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ws_send_server_text(conn: socket.socket, text: str) -> None:
    payload = text.encode("utf-8")
    header = bytearray([0x81])
    if len(payload) < 126:
        header.append(len(payload))
    else:
        header.append(126)
        header.extend(struct.pack("!H", len(payload)))
    conn.sendall(bytes(header) + payload)


class MockComfyServer:
    """HTTP + RFC6455 WS mock of ComfyUI for end-to-end gateway tests."""

    def __init__(self, comfy_dir: str):
        self.comfy_dir = comfy_dir
        os.makedirs(os.path.join(comfy_dir, "input"), exist_ok=True)
        os.makedirs(os.path.join(comfy_dir, "output"), exist_ok=True)
        self.lock = threading.Lock()
        self.uploaded_fields: list[str] = []
        self.uploaded_records: list[dict] = []
        self.uploaded_fps: list[str] = []
        self.uploaded_dims: list[tuple[int, int]] = []
        self.uploaded_sars: list[str] = []
        self.submitted_prompts: list[tuple[str, dict]] = []
        self.history: dict[str, dict] = {}
        self.queue_running: list[list] = []
        self.queue_pending: list[list] = []
        self.deleted_queue_ids: list[str] = []
        self.fail_queue_polls = 0
        self.ignore_queue_delete = False
        self.ws_clients: dict[str, socket.socket] = {}
        self.interrupt_count = 0
        self.free_count = 0
        self.mode = "success"  # success | error | hold | pending_hold | vanish
        self.hold_event = threading.Event()
        self.prompt_started = threading.Event()
        self.last_client_id = ""
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # noqa: A002
                pass

            def _send_json(self, code: int, obj: dict) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/ws":
                    if self.headers.get("Upgrade", "").lower() != "websocket":
                        self._send_json(400, {"error": "expected ws"})
                        return
                    key = self.headers["Sec-WebSocket-Key"]
                    accept = base64.b64encode(
                        hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
                    ).decode("ascii")
                    qs = urllib.parse.parse_qs(parsed.query)
                    cid = qs.get("clientId", [""])[0]
                    self.send_response(101, "Switching Protocols")
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", accept)
                    self.end_headers()
                    with mock.lock:
                        mock.ws_clients[cid] = self.connection
                    try:
                        while True:
                            data = self.connection.recv(1024)
                            if not data:
                                break
                    except OSError:
                        pass
                    finally:
                        with mock.lock:
                            mock.ws_clients.pop(cid, None)
                    return
                if parsed.path == "/system_stats":
                    self._send_json(
                        200,
                        {"devices": [{"vram_total": 40 * 1024**3, "vram_free": 36 * 1024**3}]},
                    )
                    return
                if parsed.path == "/queue":
                    with mock.lock:
                        if mock.fail_queue_polls > 0:
                            mock.fail_queue_polls -= 1
                            self._send_json(500, {"error": "transient queue error"})
                            return
                        running = list(mock.queue_running)
                        pending = list(mock.queue_pending)
                    self._send_json(200, {"queue_running": running, "queue_pending": pending})
                    return
                if parsed.path.startswith("/history/"):
                    pid = parsed.path[len("/history/"):]
                    with mock.lock:
                        entry = mock.history.get(pid)
                    self._send_json(200, {pid: entry} if entry else {})
                    return
                if parsed.path == "/view":
                    qs = urllib.parse.parse_qs(parsed.query)
                    fn = qs.get("filename", [""])[0]
                    sub = qs.get("subfolder", [""])[0]
                    ftype = qs.get("type", ["output"])[0]
                    full = os.path.join(mock.comfy_dir, ftype, sub, fn)
                    if not os.path.isfile(full):
                        self._send_json(404, {"error": "missing"})
                        return
                    with open(full, "rb") as fh:
                        data = fh.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length else b""
                if self.path == "/upload/image":
                    ctype = self.headers.get("Content-Type", "")
                    parts = _parse_multipart_form(ctype, body)
                    if "image" in parts:
                        mock.uploaded_fields.append("image")
                    else:
                        mock.uploaded_fields.append(ctype)
                    raw_name, _, file_bytes = parts["image"]
                    raw_name = os.path.basename(raw_name) or f"up_{uuid.uuid4().hex[:8]}.bin"
                    overwrite = parts.get("overwrite", ("", "", b"false"))[2].decode("utf-8").lower() == "true"
                    input_dir = os.path.join(mock.comfy_dir, "input")
                    name = raw_name
                    if not overwrite and os.path.exists(os.path.join(input_dir, name)):
                        stem, ext = os.path.splitext(raw_name)
                        seq = 1
                        while os.path.exists(os.path.join(input_dir, f"{stem} ({seq}){ext}")):
                            seq += 1
                        name = f"{stem} ({seq}){ext}"
                    in_path = os.path.join(input_dir, name)
                    with open(in_path, "wb") as fh:
                        fh.write(file_bytes)
                    with mock.lock:
                        mock.uploaded_records.append(
                            {
                                "name": name,
                                "requested_name": raw_name,
                                "overwrite": overwrite,
                                "data": file_bytes,
                            }
                        )
                    if b"ftyp" in file_bytes[:64] and shutil.which("ffprobe"):
                        pr = subprocess.run(
                            [
                                "ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=width,height,r_frame_rate,sample_aspect_ratio",
                                "-of", "json", in_path,
                            ],
                            capture_output=True, text=True, timeout=10,
                        )
                        if pr.returncode == 0 and pr.stdout.strip():
                            streams = json.loads(pr.stdout).get("streams") or []
                            if streams:
                                s0 = streams[0]
                                if s0.get("r_frame_rate"):
                                    mock.uploaded_fps.append(s0["r_frame_rate"])
                                if isinstance(s0.get("width"), int) and isinstance(s0.get("height"), int):
                                    mock.uploaded_dims.append((s0["width"], s0["height"]))
                                if s0.get("sample_aspect_ratio"):
                                    mock.uploaded_sars.append(s0["sample_aspect_ratio"])
                    self._send_json(200, {"name": name, "subfolder": "", "type": "input"})
                    return
                if self.path == "/prompt":
                    req = json.loads(body.decode("utf-8"))
                    pid = f"p_{uuid.uuid4().hex[:8]}"
                    cid = req.get("client_id", "")
                    mode = mock.mode
                    with mock.lock:
                        mock.submitted_prompts.append((pid, req["prompt"]))
                        mock.last_client_id = cid
                        if mode == "pending_hold":
                            mock.queue_pending.append([0, pid])
                        elif mode != "vanish":
                            mock.queue_running.append([0, pid])
                    mock.prompt_started.set()
                    threading.Thread(
                        target=mock._simulate_job,
                        args=(pid, cid, mode, req["prompt"]),
                        daemon=True,
                    ).start()
                    self._send_json(200, {"prompt_id": pid})
                    return
                if self.path == "/queue":
                    req = json.loads(body.decode("utf-8")) if body else {}
                    to_delete = req.get("delete") or []
                    with mock.lock:
                        mock.deleted_queue_ids.extend(to_delete)
                        if not mock.ignore_queue_delete:
                            mock.queue_pending = [item for item in mock.queue_pending if item[1] not in to_delete]
                    self._send_json(200, {})
                    return
                if self.path == "/interrupt":
                    with mock.lock:
                        mock.interrupt_count += 1
                    mock.hold_event.set()
                    self._send_json(200, {})
                    return
                if self.path == "/free":
                    with mock.lock:
                        mock.free_count += 1
                    self._send_json(200, {})
                    return
                self._send_json(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.httpd.daemon_threads = True

    def start(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.hold_event.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def _emit_ws(self, client_id: str, payload: dict) -> None:
        with self.lock:
            conn = self.ws_clients.get(client_id)
        if conn is not None:
            try:
                _ws_send_server_text(conn, json.dumps(payload))
            except OSError:
                pass

    def _simulate_job(self, pid: str, cid: str, mode: str, graph: dict) -> None:
        if mode in ("pending_hold", "vanish"):
            return
        if mode == "hold":
            self.hold_event.wait(timeout=10.0)
            self.hold_event.clear()
            with self.lock:
                self.queue_running = [item for item in self.queue_running if item[1] != pid]
                self.history[pid] = {
                    "status": {"status_str": "error", "messages": [["execution_error", {"exception_message": "interrupted"}]]},
                    "outputs": {},
                }
            return
        if mode == "error":
            time.sleep(0.1)
            with self.lock:
                self.queue_running = [item for item in self.queue_running if item[1] != pid]
                self.history[pid] = {
                    "status": {
                        "status_str": "error",
                        "messages": [["execution_error", {"node_type": "SamplerCustomAdvanced", "exception_message": "OOM on GPU"}]],
                    },
                    "outputs": {},
                }
            return

        sampler_id = next((nid for nid, node in graph.items() if node.get("class_type") == "SamplerCustomAdvanced"), None)
        save_id = next((nid for nid, node in graph.items() if node.get("class_type") == "SaveVideo"), "99")
        self._emit_ws(cid, {"type": "progress", "data": {"prompt_id": pid, "node": sampler_id, "value": 1, "max": 2}})
        time.sleep(0.15)
        self._emit_ws(cid, {"type": "progress", "data": {"prompt_id": pid, "node": sampler_id, "value": 2, "max": 2}})
        out_sub = "minimax_h3"
        out_name = f"{pid}.mp4"
        out_dir = os.path.join(self.comfy_dir, "output", out_sub)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, out_name), "wb") as fh:
            fh.write(_FAKE_MP4)
        # Put LoadVideo preview (type="input") BEFORE SaveVideo (type="output") to guard against false selection.
        outputs: dict[str, dict] = {}
        for nid, node in graph.items():
            if node.get("class_type") == "LoadVideo":
                ref_file = node["inputs"]["file"]
                outputs[nid] = {
                    "videos": [{"filename": ref_file, "subfolder": "", "type": "input"}]
                }
        outputs[save_id] = {
            "videos": [{"filename": out_name, "subfolder": out_sub, "type": "output"}]
        }
        with self.lock:
            self.queue_running = [item for item in self.queue_running if item[1] != pid]
            self.history[pid] = {
                "status": {"status_str": "success"},
                "outputs": outputs,
            }


def _http_json(url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json", **(headers or {})} if data is not None else dict(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8"))
        finally:
            exc.close()


def _upload_multipart(url: str, field_name: str, filename: str, ctype: str, content: bytes, headers: dict | None = None) -> tuple[int, dict]:
    boundary = f"----TestBound{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="purpose"\r\n\r\nvideo_generation_input\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    hdrs = {"Content-Type": f"multipart/form-data; boundary={boundary}", **(headers or {})}
    req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8"))
        finally:
            exc.close()


class GatewayIntegrationTests(unittest.TestCase):
    def test_bundled_worker_gateway_end_to_end(self) -> None:
        build_plugin.build()
        worker_script = os.path.join(ROOT, "worker.py")
        with tempfile.TemporaryDirectory() as tmp:
            comfy_dir = os.path.join(tmp, "comfy")
            work_dir = os.path.join(tmp, "work")
            mock = MockComfyServer(comfy_dir)
            mock.start()
            gw_port = _free_port()
            proc = subprocess.Popen(
                [
                    sys.executable,
                    worker_script,
                    "--gateway-only",
                    "--comfy-url",
                    mock.base_url,
                    "--port",
                    str(gw_port),
                    "--work-dir",
                    work_dir,
                    "--preset",
                    "official-turbo",
                    "--comfy-dir",
                    comfy_dir,
                    "--api-key",
                    "secret-key-123",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            base = f"http://127.0.0.1:{gw_port}"
            auth = {"Authorization": "Bearer secret-key-123"}
            try:
                # Wait for /health (no auth required)
                for _ in range(40):
                    try:
                        code, health = _http_json(f"{base}/health")
                        if code == 200:
                            break
                    except Exception:
                        time.sleep(0.1)
                else:
                    self.fail("bundled worker.py --gateway-only failed to become healthy")
                self.assertTrue(health["ok"])
                self.assertEqual(health["preset"], "official-turbo")

                # Auth enforced on /v1, /v2, /_admin
                code, _ = _http_json(f"{base}/v1/get_voice", method="POST", payload={"voice_type": "system"})
                self.assertEqual(code, 401)
                code, voice = _http_json(f"{base}/v1/get_voice", method="POST", payload={"voice_type": "system"}, headers=auth)
                self.assertEqual(code, 200)
                self.assertEqual(voice["base_resp"]["status_code"], 0)

                # Multi-ref simultaneous expiry returns generic 400 / 2013 / "file not found" without IDs.
                code, err = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    headers=auth,
                    payload={
                        "model": "MiniMax-H3",
                        "content": [
                            {"type": "text", "text": "test"},
                            {"type": "image_url", "image_url": {"url": "mm_file://expired_aaa"}, "role": "reference_image"},
                            {"type": "image_url", "image_url": {"url": "mm_file://expired_bbb"}, "role": "reference_image"},
                        ],
                        "resolution": "768P",
                        "duration": 5,
                        "ratio": "16:9",
                    },
                )
                self.assertEqual(code, 400)
                self.assertEqual(err["base_resp"]["status_code"], 2013)
                self.assertEqual(err["base_resp"]["status_msg"], "file not found")
                self.assertNotIn("expired_aaa", json.dumps(err))
                self.assertNotIn("expired_bbb", json.dumps(err))

                # Upload PNG, submit FL2VA job, verify /upload/image field "image" and cleanup.
                code, up = _upload_multipart(f"{base}/v1/files/upload", "file", "first.png", "image/png", _TINY_PNG, headers=auth)
                self.assertEqual(code, 200)
                fid = up["file"]["file_id"]
                code, sub = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    headers=auth,
                    payload={
                        "model": "MiniMax-H3",
                        "content": [
                            {"type": "text", "text": "animate"},
                            {"type": "image_url", "image_url": {"url": f"mm_file://{fid}"}, "role": "first_frame"},
                        ],
                        "resolution": "768P",
                        "duration": 5,
                        "ratio": "adaptive",
                    },
                )
                self.assertEqual(code, 200)
                tid = sub["task_id"]

                for _ in range(50):
                    code, st = _http_json(f"{base}/v2/query/video_generation/{tid}", headers=auth)
                    self.assertEqual(code, 200)
                    if st["status"] == "succeeded":
                        break
                    time.sleep(0.1)
                self.assertEqual(st["status"], "succeeded")
                self.assertEqual(st["progress"], 100)
                self.assertIn("image", mock.uploaded_fields)
                # ComfyUI input and raw output cleaned up after archiving.
                self.assertEqual(os.listdir(os.path.join(comfy_dir, "input")), [])
                out_sub = os.path.join(comfy_dir, "output", "minimax_h3")
                self.assertEqual(os.listdir(out_sub) if os.path.isdir(out_sub) else [], [])

                # Range download works on output MP4.
                dl_req = urllib.request.Request(st["content"]["url"], headers={**auth, "Range": "bytes=0-15"})
                with urllib.request.urlopen(dl_req, timeout=10) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(resp.read(), _FAKE_MP4[:16])

                # Hold running task -> queued task can be cancelled, running returns 409, /_admin/interrupt frees worker.
                mock.mode = "hold"
                mock.prompt_started.clear()
                _, s1 = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    headers=auth,
                    payload={"model": "MiniMax-H3", "content": [{"type": "text", "text": "hold"}], "resolution": "480P", "duration": 5, "ratio": "16:9"},
                )
                tid1 = s1["task_id"]
                self.assertTrue(mock.prompt_started.wait(timeout=5.0))
                _, s2 = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    headers=auth,
                    payload={"model": "MiniMax-H3", "content": [{"type": "text", "text": "queued"}], "resolution": "480P", "duration": 5, "ratio": "16:9"},
                )
                tid2 = s2["task_id"]

                # Cancel running -> 409
                code, _ = _http_json(f"{base}/v2/video_generation/{tid1}", method="DELETE", headers=auth)
                self.assertEqual(code, 409)
                # Cancel queued -> 200 cancelled
                code, c2 = _http_json(f"{base}/v2/video_generation/{tid2}", method="DELETE", headers=auth)
                self.assertEqual(code, 200)
                self.assertEqual(c2["status"], "cancelled")

                # Wait briefly for WS progress event from sampler node to appear on tid1
                _, hold_graph = mock.submitted_prompts[-1]
                sampler_id = next(nid for nid, n in hold_graph.items() if n["class_type"] == "SamplerCustomAdvanced")
                pid1 = mock.submitted_prompts[-1][0]
                seen_ws_progress = False
                for _ in range(15):
                    mock._emit_ws(mock.last_client_id, {"type": "progress", "data": {"prompt_id": pid1, "node": sampler_id, "value": 2, "max": 8}})
                    _, st1 = _http_json(f"{base}/v2/query/video_generation/{tid1}", headers=auth)
                    if st1.get("progress", 0) > 0:
                        seen_ws_progress = True
                        break
                    time.sleep(0.1)
                self.assertTrue(seen_ws_progress)

                # Manual interrupt unblocks running task cleanly.
                code, ir = _http_json(f"{base}/_admin/interrupt", method="POST", headers=auth, payload={})
                self.assertEqual(code, 200)
                self.assertEqual(ir["interrupted_task_id"], tid1)
                for _ in range(40):
                    _, st1 = _http_json(f"{base}/v2/query/video_generation/{tid1}", headers=auth)
                    if st1["status"] == "failed":
                        break
                    time.sleep(0.1)
                self.assertEqual(st1["status"], "failed")
                self.assertEqual(st1["error"]["code"], "inference_error")

                # Evicted/missing output returns 410 Gone.
                code, _ = _http_json(f"{base}/v2/files/{'a' * 32}.mp4", headers=auth)
                self.assertEqual(code, 410)

                # Partition switch triggers /free on ComfyUI.
                mock.mode = "success"
                _, ref_sub = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    headers=auth,
                    payload={
                        "model": "MiniMax-H3",
                        "content": [
                            {"type": "text", "text": "<Picture 1> waves"},
                            {"type": "image_url", "image_url": {"url": f"mm_file://{fid}"}, "role": "reference_image"},
                        ],
                        "resolution": "480P",
                        "duration": 5,
                        "ratio": "adaptive",
                    },
                )
                ref_tid = ref_sub["task_id"]
                for _ in range(50):
                    _, rst = _http_json(f"{base}/v2/query/video_generation/{ref_tid}", headers=auth)
                    if rst["status"] == "succeeded":
                        break
                    time.sleep(0.1)
                self.assertEqual(rst["status"], "succeeded")
                self.assertGreaterEqual(mock.free_count, 1)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                mock.stop()

    def test_heartbeat_skips_health_and_real_ref_video_normalization(self) -> None:
        _, registry = load_builtin_registry(os.path.join(ROOT, "presets.json"))
        with tempfile.TemporaryDirectory() as tmp:
            comfy_dir = os.path.join(tmp, "comfy")
            work_dir = os.path.join(tmp, "work")
            mock = MockComfyServer(comfy_dir)
            mock.start()
            beats: list[float] = []
            gw = MiniMaxGatewayServer(
                comfy_url=mock.base_url,
                work_dir=work_dir,
                preset=registry["official-full"],
                bind_host="127.0.0.1",
                port=0,
                comfy_dir=comfy_dir,
                on_activity=lambda: beats.append(time.time()),
                poll_interval_s=0.1,
            )
            gw.start()
            base = f"http://127.0.0.1:{gw.bound_port}"
            try:
                code, _ = _http_json(f"{base}/health")
                self.assertEqual(code, 200)
                self.assertEqual(len(beats), 0)

                _http_json(f"{base}/v1/get_voice", method="POST", payload={})
                self.assertEqual(len(beats), 1)

                # Generate real 30fps tiny (64x64), 4K (3840x2160), rotated portrait
                # (1920x1080 @ 90°), and ultrawide (2560x1080) MP4s to verify 24fps
                # normalization, proportional downscale <= 768*1344, SAR=1:1, no upscale,
                # and output != input preview.
                if shutil.which("ffmpeg") and shutil.which("ffprobe"):
                    cases = [
                        ("ref30.mp4", "64x64", "0.5", None, (64, 64), 1.0),
                        ("ref4k.mp4", "3840x2160", "0.25", None, (1354, 760), 3840 / 2160),
                        ("ref_rot90.mp4", "1920x1080", "0.25", "90", (760, 1354), 1080 / 1920),
                        ("ref_ultrawide.mp4", "2560x1080", "0.25", None, (1564, 658), 2560 / 1080),
                    ]
                    for fname, size, dur, rotation, expected_dims, expected_ar in cases:
                        with self.subTest(fname=fname):
                            src_mp4 = os.path.join(tmp, fname)
                            if rotation is not None:
                                raw_mp4 = os.path.join(tmp, f"raw_{fname}")
                                subprocess.run(
                                    [
                                        "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=blue:s={size}:d={dur}:r=30",
                                        "-c:v", "libx264", "-pix_fmt", "yuv420p", raw_mp4,
                                    ],
                                    check=True,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                                subprocess.run(
                                    [
                                        "ffmpeg", "-y", "-display_rotation:v:0", rotation, "-i", raw_mp4,
                                        "-c", "copy", src_mp4,
                                    ],
                                    check=True,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                            else:
                                subprocess.run(
                                    [
                                        "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=blue:s={size}:d={dur}:r=30",
                                        "-c:v", "libx264", "-pix_fmt", "yuv420p", src_mp4,
                                    ],
                                    check=True,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                            with open(src_mp4, "rb") as fh:
                                mp4_bytes = fh.read()
                            mock.uploaded_fps.clear()
                            mock.uploaded_dims.clear()
                            mock.uploaded_sars.clear()
                            code, up = _upload_multipart(f"{base}/v1/files/upload", "file", fname, "video/mp4", mp4_bytes)
                            self.assertEqual(code, 200)
                            vid_id = up["file"]["file_id"]
                            code, sub = _http_json(
                                f"{base}/v2/video_generation",
                                method="POST",
                                payload={
                                    "model": "MiniMax-H3",
                                    "content": [
                                        {"type": "text", "text": "follow <Video 1>"},
                                        {"type": "video_url", "video_url": {"url": f"mm_file://{vid_id}"}, "role": "reference_video"},
                                    ],
                                    "resolution": "480P",
                                    "duration": 5,
                                    "ratio": "adaptive",
                                },
                            )
                            self.assertEqual(code, 200)
                            tid = sub["task_id"]
                            for _ in range(120):
                                _, st = _http_json(f"{base}/v2/query/video_generation/{tid}")
                                if st["status"] in ("succeeded", "failed"):
                                    break
                                time.sleep(0.1)
                            self.assertEqual(st["status"], "succeeded", st)
                            self.assertEqual(mock.uploaded_fps, ["24/1"])
                            self.assertEqual(mock.uploaded_dims, [expected_dims])
                            self.assertEqual(mock.uploaded_sars, ["1:1"])
                            out_w, out_h = mock.uploaded_dims[0]
                            self.assertEqual(out_w % 2, 0)
                            self.assertEqual(out_h % 2, 0)
                            self.assertLessEqual(min(out_w, out_h), 768)
                            self.assertLessEqual(out_w * out_h, 768 * 1344)
                            self.assertAlmostEqual(out_w / out_h, expected_ar, delta=0.02)
                            # Ensure archived file came from SaveVideo (type=output), NOT LoadVideo (type=input).
                            with urllib.request.urlopen(st["content"]["url"], timeout=10) as resp:
                                self.assertEqual(resp.read(), _FAKE_MP4)
                            _, ref_graph = mock.submitted_prompts[-1]
                            ref_node = next(n for n in ref_graph.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")
                            self.assertIn("ref_videos.ref_video_0", ref_node["inputs"])
                            self.assertFalse(any(k.startswith("ref_video_audios.") for k in ref_node["inputs"]))
                            # Also confirm history ordering placed LoadVideo input before SaveVideo output.
                            last_pid = mock.submitted_prompts[-1][0]
                            out_items = list(mock.history[last_pid]["outputs"].values())
                            self.assertEqual(out_items[0]["videos"][0]["type"], "input")
                            self.assertEqual(out_items[-1]["videos"][0]["type"], "output")
            finally:
                gw.stop()
                mock.stop()

    def test_extract_output_video_ref_excludes_input_and_temp(self) -> None:
        entry = {
            "outputs": {
                "10": {"videos": [{"filename": "ref.mp4", "subfolder": "", "type": "input"}]},
                "11": {"videos": [{"filename": "preview.mp4", "subfolder": "", "type": "temp"}]},
                "20": {"videos": [{"filename": "final.mp4", "subfolder": "minimax_h3", "type": "output"}]},
            }
        }
        self.assertEqual(_extract_output_video_ref(entry), ("final.mp4", "minimax_h3", "output"))
        with self.assertRaises(ComfyError):
            _extract_output_video_ref(
                {
                    "outputs": {
                        "10": {"videos": [{"filename": "ref.mp4", "subfolder": "", "type": "input"}]},
                        "11": {"images": [{"filename": "tmp.mp4", "subfolder": "", "type": "temp"}]},
                    }
                },
                save_node_id="99",
            )

    def test_same_filename_media_do_not_overwrite_and_mock_enforces_overwrite(self) -> None:
        _, registry = load_builtin_registry(os.path.join(ROOT, "presets.json"))
        with tempfile.TemporaryDirectory() as tmp:
            comfy_dir = os.path.join(tmp, "comfy")
            work_dir = os.path.join(tmp, "work")
            mock = MockComfyServer(comfy_dir)
            mock.start()
            gw = MiniMaxGatewayServer(
                comfy_url=mock.base_url,
                work_dir=work_dir,
                preset=registry["official-full"],
                bind_host="127.0.0.1",
                port=0,
                comfy_dir=comfy_dir,
                poll_interval_s=0.1,
            )
            gw.start()
            base = f"http://127.0.0.1:{gw.bound_port}"
            try:
                # Confirm Mock truly overwrites when overwrite=true on identical filenames.
                p1 = os.path.join(tmp, "a.png")
                p2 = os.path.join(tmp, "b.png")
                with open(p1, "wb") as fh:
                    fh.write(_TINY_PNG)
                with open(p2, "wb") as fh:
                    fh.write(_TINY_PNG_BLUE)
                client = ComfyClient(mock.base_url)
                n1 = client.upload_file(p1, filename="dup.png", content_type="image/png", overwrite=True)
                n2 = client.upload_file(p2, filename="dup.png", content_type="image/png", overwrite=True)
                self.assertEqual(n1, "dup.png")
                self.assertEqual(n2, "dup.png")
                with open(os.path.join(comfy_dir, "input", "dup.png"), "rb") as fh:
                    self.assertEqual(fh.read(), _TINY_PNG_BLUE)

                # Upload two distinct images with the SAME basename "frame.png" as first/last frame.
                mock.uploaded_records.clear()
                _, up1 = _upload_multipart(f"{base}/v1/files/upload", "file", "frame.png", "image/png", _TINY_PNG)
                _, up2 = _upload_multipart(f"{base}/v1/files/upload", "file", "frame.png", "image/png", _TINY_PNG_BLUE)
                code, sub = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    payload={
                        "model": "MiniMax-H3",
                        "content": [
                            {"type": "text", "text": "morph"},
                            {"type": "image_url", "image_url": {"url": f"mm_file://{up1['file']['file_id']}"}, "role": "first_frame"},
                            {"type": "image_url", "image_url": {"url": f"mm_file://{up2['file']['file_id']}"}, "role": "last_frame"},
                        ],
                        "resolution": "480P",
                        "duration": 5,
                        "ratio": "adaptive",
                    },
                )
                self.assertEqual(code, 200)
                tid = sub["task_id"]
                for _ in range(50):
                    _, st = _http_json(f"{base}/v2/query/video_generation/{tid}")
                    if st["status"] in ("succeeded", "failed"):
                        break
                    time.sleep(0.1)
                self.assertEqual(st["status"], "succeeded", st)
                self.assertEqual(len(mock.uploaded_records), 2)
                r0, r1 = mock.uploaded_records
                self.assertEqual(r0["name"], f"ref_{tid}_0.png")
                self.assertEqual(r1["name"], f"ref_{tid}_1.png")
                self.assertEqual(r0["data"], _TINY_PNG)
                self.assertEqual(r1["data"], _TINY_PNG_BLUE)
            finally:
                gw.stop()
                mock.stop()

    def test_restart_generation_missing_queue_pending_interrupt_and_ws_node_filter(self) -> None:
        _, registry = load_builtin_registry(os.path.join(ROOT, "presets.json"))
        with tempfile.TemporaryDirectory() as tmp:
            comfy_dir = os.path.join(tmp, "comfy")
            work_dir = os.path.join(tmp, "work")
            mock = MockComfyServer(comfy_dir)
            mock.start()
            gen = [1]
            restarts = [0]
            gw = MiniMaxGatewayServer(
                comfy_url=mock.base_url,
                work_dir=work_dir,
                preset=registry["official-full"],
                bind_host="127.0.0.1",
                port=0,
                comfy_dir=comfy_dir,
                comfy_generation=lambda: gen[0],
                restart_comfy=lambda: restarts.__setitem__(0, restarts[0] + 1),
                poll_interval_s=0.05,
                interrupt_grace_s=0.6,
            )
            gw.start()
            base = f"http://127.0.0.1:{gw.bound_port}"
            try:
                # 1. WS progress strictly requires matching sampler node ID; missing/empty/other nodes are ignored.
                mock.mode = "hold"
                mock.prompt_started.clear()
                _, s1 = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    payload={"model": "MiniMax-H3", "content": [{"type": "text", "text": "ws"}], "resolution": "480P", "duration": 5, "ratio": "16:9"},
                )
                tid1 = s1["task_id"]
                self.assertTrue(mock.prompt_started.wait(timeout=5.0))
                pid1, g1 = mock.submitted_prompts[-1]
                sampler_id = next(nid for nid, n in g1.items() if n["class_type"] == "SamplerCustomAdvanced")
                other_id = next(nid for nid, n in g1.items() if n["class_type"] == "UNETLoader")
                # Emit 100% from UNETLoader -> progress must stay 0.
                mock._emit_ws(mock.last_client_id, {"type": "progress", "data": {"prompt_id": pid1, "node": other_id, "value": 1, "max": 1}})
                time.sleep(0.15)
                _, st1 = _http_json(f"{base}/v2/query/video_generation/{tid1}")
                self.assertEqual(st1["progress"], 0)
                # Emit 25% from SamplerCustomAdvanced -> progress becomes 25.
                mock._emit_ws(mock.last_client_id, {"type": "progress", "data": {"prompt_id": pid1, "node": sampler_id, "value": 1, "max": 4}})
                for _ in range(15):
                    _, st1 = _http_json(f"{base}/v2/query/video_generation/{tid1}")
                    if st1["progress"] == 25:
                        break
                    time.sleep(0.05)
                self.assertEqual(st1["progress"], 25)
                # Emit 50% with missing/empty node field -> must be ignored; progress stays 25.
                mock._emit_ws(mock.last_client_id, {"type": "progress", "data": {"prompt_id": pid1, "value": 2, "max": 4}})
                mock._emit_ws(mock.last_client_id, {"type": "progress", "data": {"prompt_id": pid1, "node": "", "value": 3, "max": 4}})
                mock._emit_ws(mock.last_client_id, {"type": "progress", "data": {"prompt_id": pid1, "node": None, "value": 4, "max": 4}})
                time.sleep(0.15)
                _, st1 = _http_json(f"{base}/v2/query/video_generation/{tid1}")
                self.assertEqual(st1["progress"], 25)

                # 2. ComfyUI generation bump fails task immediately and unlocks worker.
                gen[0] += 1
                for _ in range(40):
                    _, st1 = _http_json(f"{base}/v2/query/video_generation/{tid1}")
                    if st1["status"] == "failed":
                        break
                    time.sleep(0.05)
                self.assertEqual(st1["status"], "failed")
                self.assertIn("restarted", st1["error"]["message"])
                with mock.lock:
                    mock.queue_running.clear()

                # 3. Missing from /queue and /history unlocks task after confirm polls.
                mock.mode = "vanish"
                mock.prompt_started.clear()
                _, s2 = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    payload={"model": "MiniMax-H3", "content": [{"type": "text", "text": "vanish"}], "resolution": "480P", "duration": 5, "ratio": "16:9"},
                )
                tid2 = s2["task_id"]
                self.assertTrue(mock.prompt_started.wait(timeout=5.0))
                for _ in range(40):
                    _, st2 = _http_json(f"{base}/v2/query/video_generation/{tid2}")
                    if st2["status"] == "failed":
                        break
                    time.sleep(0.05)
                self.assertEqual(st2["status"], "failed")
                self.assertIn("lost prompt", st2["error"]["message"])

                # 4. Pending interrupt sends POST /queue delete and survives transient /queue 500s.
                mock.mode = "pending_hold"
                mock.prompt_started.clear()
                mock.deleted_queue_ids.clear()
                mock.fail_queue_polls = 2
                _, s3 = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    payload={"model": "MiniMax-H3", "content": [{"type": "text", "text": "pending"}], "resolution": "480P", "duration": 5, "ratio": "16:9"},
                )
                tid3 = s3["task_id"]
                self.assertTrue(mock.prompt_started.wait(timeout=5.0))
                pid3 = mock.submitted_prompts[-1][0]
                for _ in range(20):
                    if gw.query_task(tid3).prompt_id == pid3:
                        break
                    time.sleep(0.05)
                restarts_before = restarts[0]
                _http_json(f"{base}/_admin/interrupt", method="POST", payload={})
                for _ in range(40):
                    _, st3 = _http_json(f"{base}/v2/query/video_generation/{tid3}")
                    if st3["status"] == "failed":
                        break
                    time.sleep(0.05)
                self.assertEqual(st3["status"], "failed")
                self.assertIn(pid3, mock.deleted_queue_ids)
                self.assertEqual(restarts[0], restarts_before)

                # 5. Stuck pending + persistent /queue errors triggers restart_comfy() after grace.
                mock.ignore_queue_delete = True
                mock.fail_queue_polls = 100
                mock.prompt_started.clear()
                _, s4 = _http_json(
                    f"{base}/v2/video_generation",
                    method="POST",
                    payload={"model": "MiniMax-H3", "content": [{"type": "text", "text": "stuck"}], "resolution": "480P", "duration": 5, "ratio": "16:9"},
                )
                tid4 = s4["task_id"]
                self.assertTrue(mock.prompt_started.wait(timeout=5.0))
                pid4 = mock.submitted_prompts[-1][0]
                for _ in range(20):
                    if gw.query_task(tid4).prompt_id == pid4:
                        break
                    time.sleep(0.05)
                _http_json(f"{base}/_admin/interrupt", method="POST", payload={})
                for _ in range(60):
                    _, st4 = _http_json(f"{base}/v2/query/video_generation/{tid4}")
                    if st4["status"] == "failed":
                        break
                    time.sleep(0.05)
                self.assertEqual(st4["status"], "failed")
                self.assertEqual(restarts[0], restarts_before + 1)
            finally:
                gw.stop()
                mock.stop()


if __name__ == "__main__":
    unittest.main()
