from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import random
import re
import shutil
import struct
import subprocess
import threading
import time
import urllib.parse
import uuid

from .capabilities import (
    RESOLUTION_TIERS,
    ResolvedMediaItem,
    ValidationError,
    capability_summary,
    finalize_task_spec,
    validate_video_v2_payload,
)
from .comfy_client import ComfyClient, ComfyError, ComfyProgressSocket, _extract_comfy_error
from .presets import PresetSpec
from .workflow import build_comfy_workflow

_MAX_BODY_BYTES = 64 * 1024 * 1024
_TASK_ID_RE = re.compile(r"^[a-f0-9]{8,64}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9.\-:\[\]]+$")
_DATA_URI_RE = re.compile(r"^data:([^;,]+)(?:;[^,]*)?;base64,(.+)$", re.DOTALL | re.IGNORECASE)
_SAFE_EXT_RE = re.compile(r"^\.[a-z0-9]{1,8}$")
_QUEUE_MISSING_CONFIRM_POLLS = 3
_UPLOAD_EXT_BY_MIME = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
}


class _TaskInterrupted(Exception):
    """Raised when a running task is cancelled via /_admin/interrupt."""


@dataclass
class UploadRecord:
    file_id: str
    file_path: str
    mime: str
    kind: str
    width: int | None
    height: int | None
    duration_s: float | None
    original_name: str
    size_bytes: int
    last_used_at: float


@dataclass
class GatewayTask:
    task_id: str
    spec: object  # NormalizedTaskSpec
    status: str = "queued"  # queued | running | succeeded | failed | cancelled
    progress: float = 0.0
    error_message: str = ""
    prompt_id: str = ""
    interrupt_requested: bool = False
    created_at: float = field(default_factory=time.time)
    upload_refs: tuple[str, ...] = ()
    temp_files: tuple[str, ...] = ()


def _sniff_mime(data: bytes, filename: str = "", declared: str = "") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data.startswith(b"fLaC"):
        return "audio/flac"
    if data.startswith(b"OggS"):
        return "audio/ogg"
    if data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mpeg"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand == b"qt  ":
            return "video/quicktime"
        return "video/mp4"
    clean_declared = declared.split(";", 1)[0].strip().lower()
    if clean_declared and clean_declared != "application/octet-stream":
        return clean_declared
    guessed, _ = mimetypes.guess_type(filename)
    return (guessed or "application/octet-stream").lower()


def _probe_png(data: bytes) -> tuple[int, int] | None:
    if len(data) >= 24 and data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        if w > 0 and h > 0:
            return w, h
    return None


def _probe_gif(data: bytes) -> tuple[int, int] | None:
    if len(data) >= 10 and data.startswith((b"GIF87a", b"GIF89a")):
        w, h = struct.unpack("<HH", data[6:10])
        if w > 0 and h > 0:
            return w, h
    return None


def _probe_jpeg(data: bytes) -> tuple[int, int] | None:
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None
    pos = 2
    n = len(data)
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            continue
        if pos + 2 > n:
            break
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if pos + 7 <= n:
                h, w = struct.unpack(">HH", data[pos + 3 : pos + 7])
                if w > 0 and h > 0:
                    return w, h
            break
        pos += seg_len
    return None


def _probe_webp(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return (w, h) if w > 0 and h > 0 else None
    if chunk == b"VP8 " and len(data) >= 30:
        w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
        h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
        return (w, h) if w > 0 and h > 0 else None
    if chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = struct.unpack("<I", data[21:25])[0]
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return (w, h) if w > 0 and h > 0 else None
    return None


def _probe_media_file(file_path: str, kind: str) -> tuple[int | None, int | None, float | None]:
    if kind == "image":
        try:
            with open(file_path, "rb") as fh:
                head = fh.read(256 * 1024)
            dims = _probe_png(head) or _probe_gif(head) or _probe_jpeg(head) or _probe_webp(head)
            if dims is not None:
                return dims[0], dims[1], None
        except OSError:
            pass
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None, None, None
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
    ]
    if kind in ("image", "video"):
        cmd.extend(["-select_streams", "v:0", "-show_entries", "stream=width,height,duration"])
    cmd.extend(["-of", "json", file_path])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)
        info = json.loads(proc.stdout)
    except Exception:
        return None, None, None
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    streams = info.get("streams") or []
    if streams and isinstance(streams[0], dict):
        w = streams[0].get("width")
        h = streams[0].get("height")
        if isinstance(w, int) and w > 0:
            width = w
        if isinstance(h, int) and h > 0:
            height = h
        sd = streams[0].get("duration")
        if isinstance(sd, str) and sd not in ("", "N/A"):
            try:
                duration_s = float(sd)
            except ValueError:
                pass
    if duration_s is None:
        fd = (info.get("format") or {}).get("duration")
        if isinstance(fd, str) and fd not in ("", "N/A"):
            try:
                duration_s = float(fd)
            except ValueError:
                pass
    return width, height, duration_s


def _parse_multipart_form(content_type: str, body: bytes) -> dict[str, tuple[str, str, bytes]]:
    """Minimal stdlib multipart/form-data parser (Python 3.13+ has no cgi module)."""
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.IGNORECASE)
    if not match:
        raise ValidationError("multipart/form-data boundary is missing")
    boundary = (match.group(1) or match.group(2)).encode("latin-1")
    delimiter = b"--" + boundary
    parts = body.split(delimiter)
    result: dict[str, tuple[str, str, bytes]] = {}
    for raw_part in parts[1:]:
        if raw_part.startswith(b"--"):
            break
        if raw_part.startswith(b"\r\n"):
            raw_part = raw_part[2:]
        elif raw_part.startswith(b"\n"):
            raw_part = raw_part[1:]
        if raw_part.endswith(b"\r\n"):
            raw_part = raw_part[:-2]
        elif raw_part.endswith(b"\n"):
            raw_part = raw_part[:-1]
        if b"\r\n\r\n" in raw_part:
            hdr_blob, payload = raw_part.split(b"\r\n\r\n", 1)
            lines = hdr_blob.decode("utf-8", errors="replace").split("\r\n")
        elif b"\n\n" in raw_part:
            hdr_blob, payload = raw_part.split(b"\n\n", 1)
            lines = hdr_blob.decode("utf-8", errors="replace").split("\n")
        else:
            continue
        headers: dict[str, str] = {}
        for line in lines:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        disp = headers.get("content-disposition", "")
        name_m = re.search(r'name="([^"]+)"', disp)
        if not name_m:
            continue
        field_name = name_m.group(1)
        fn_m = re.search(r'filename="([^"]*)"', disp)
        filename = fn_m.group(1) if fn_m else ""
        part_ctype = headers.get("content-type", "")
        result[field_name] = (filename, part_ctype, payload)
    return result


def _safe_upload_ext(mime: str, filename: str) -> str:
    ext = _UPLOAD_EXT_BY_MIME.get(mime.lower())
    if ext:
        return ext
    raw_ext = os.path.splitext(filename)[1].lower()
    if _SAFE_EXT_RE.match(raw_ext):
        return raw_ext
    return ".bin"


def _prompt_in_queue(queue_payload: dict, prompt_id: str) -> bool:
    for key in ("queue_running", "queue_pending"):
        items = queue_payload.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, list) and len(item) >= 2 and item[1] == prompt_id:
                return True
    return False


def _normalize_video_24fps(
    src_path: str,
    dst_path: str,
    width: int | None = None,
    height: int | None = None,
) -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to normalize reference videos to 24 fps")
    max_short, max_pixels = RESOLUTION_TIERS["768P"]
    scale_factor = f"min(1\\,min({max_short}/min(iw\\,ih)\\,sqrt({max_pixels}/(iw*ih))))"
    vf = (
        f"fps=24,"
        f"scale=w=max(2\\,trunc(iw*{scale_factor}/2)*2)"
        f":h=max(2\\,trunc(ih*{scale_factor}/2)*2),"
        f"setsar=1"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        src_path,
        "-an",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        dst_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not os.path.isfile(dst_path):
        raise RuntimeError(f"ffmpeg 24fps normalization failed: {proc.stderr[-500:]}")
    return dst_path


def _extract_output_video_ref(
    history_entry: dict,
    save_node_id: str | None = None,
) -> tuple[str, str, str]:
    outputs = history_entry.get("outputs")
    if not isinstance(outputs, dict):
        outputs = {}
    ordered: list[tuple[bool, object]] = []
    if save_node_id and save_node_id in outputs:
        ordered.append((True, outputs[save_node_id]))
    for node_id, node_out in outputs.items():
        if not (save_node_id and node_id == save_node_id):
            ordered.append((False, node_out))
    fallback: tuple[str, str, str] | None = None
    for is_save_node, node_out in ordered:
        if not isinstance(node_out, dict):
            continue
        node_fallback: tuple[str, str, str] | None = None
        for key in ("videos", "images", "gifs"):
            items = node_out.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                filename = str(item.get("filename", "")).strip()
                if not filename:
                    continue
                raw_type = item.get("type")
                folder_type = (
                    str(raw_type).strip().lower() if raw_type is not None else "output"
                ) or "output"
                if folder_type != "output":
                    continue
                subfolder = str(item.get("subfolder", "")).strip()
                candidate = (filename, subfolder, "output")
                if filename.lower().endswith(".mp4") or key == "videos":
                    return candidate
                if node_fallback is None:
                    node_fallback = candidate
        if is_save_node and node_fallback is not None:
            return node_fallback
        if fallback is None:
            fallback = node_fallback
    if fallback is not None:
        return fallback
    raise ComfyError("ComfyUI finished without producing an output video file")


def _safe_remove_under(root_dir: str, rel_path: str) -> None:
    if not root_dir or not rel_path:
        return
    clean = rel_path.replace("\\", "/").lstrip("/")
    if not clean or any(part in ("", ".", "..") for part in clean.split("/")):
        return
    try:
        real_root = os.path.realpath(root_dir)
        target = os.path.realpath(os.path.join(real_root, *clean.split("/")))
        if os.path.commonpath([real_root, target]) != real_root or target == real_root:
            return
        if os.path.isfile(target) or os.path.islink(target):
            os.remove(target)
    except OSError:
        pass


def _parse_byte_range(range_header: str, total_size: int) -> tuple[int, int] | None:
    if not range_header or total_size <= 0:
        return None
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip(), re.IGNORECASE)
    if not m:
        return None
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        return None
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        return max(0, total_size - suffix), total_size - 1
    start = int(start_s)
    end = int(end_s) if end_s else total_size - 1
    if start >= total_size or end < start:
        return None
    return start, min(end, total_size - 1)


class MiniMaxGatewayServer:
    """MiniMax Video V2 HTTP gateway backed by a single serial ComfyUI worker."""

    def __init__(
        self,
        comfy_url: str,
        work_dir: str,
        preset: PresetSpec,
        bind_host: str = "0.0.0.0",
        port: int = 8788,
        api_key: str = "",
        gpu_name: str = "",
        vram_mib: int = 0,
        comfy_dir: str = "",
        on_activity=None,
        is_comfy_alive=None,
        restart_comfy=None,
        comfy_generation=None,
        task_timeout_s: float = 0.0,
        max_queue_size: int = 20,
        poll_interval_s: float = 0.25,
        interrupt_grace_s: float = 5.0,
        max_upload_bytes: int = 4 * 1024 * 1024 * 1024,
        max_output_files: int = 30,
        max_output_bytes: int = 10 * 1024 * 1024 * 1024,
        min_free_vram_mib: int = 12000,
    ):
        self.preset = preset
        self.bind_host = bind_host
        self.port = port
        self.api_key = api_key
        self.gpu_name = gpu_name
        self.vram_mib = vram_mib
        self.comfy_dir = comfy_dir
        self.comfy = ComfyClient(comfy_url)
        self.work_dir = os.path.abspath(work_dir)
        self.uploads_dir = os.path.join(self.work_dir, "uploads")
        self.outputs_dir = os.path.join(self.work_dir, "outputs")
        self.tmp_dir = os.path.join(self.work_dir, "tmp")
        os.makedirs(self.uploads_dir, exist_ok=True)
        os.makedirs(self.outputs_dir, exist_ok=True)
        os.makedirs(self.tmp_dir, exist_ok=True)

        self.on_activity = on_activity
        self.is_comfy_alive = is_comfy_alive
        self.restart_comfy = restart_comfy
        self.comfy_generation = comfy_generation
        self.task_timeout_s = float(task_timeout_s)
        self.max_queue_size = int(max_queue_size)
        self.poll_interval_s = float(poll_interval_s)
        self.interrupt_grace_s = float(interrupt_grace_s)
        self.max_upload_bytes = int(max_upload_bytes)
        self.max_output_files = int(max_output_files)
        self.max_output_bytes = int(max_output_bytes)
        self.min_free_vram_mib = int(min_free_vram_mib)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._uploads: dict[str, UploadRecord] = {}
        self._tasks: dict[str, GatewayTask] = {}
        self._queue: deque[str] = deque()
        self._running_task_id: str | None = None
        self._evicted_outputs: set[str] = set()
        self._last_partition: str | None = None
        self._stopping = False

        self._load_existing_uploads()

        self._worker = threading.Thread(target=self._worker_loop, name="h3-worker", daemon=True)
        handler_cls = _make_http_handler(self)
        self.httpd = ThreadingHTTPServer((self.bind_host, self.port), handler_cls)
        self.httpd.daemon_threads = True
        self.bound_port = self.httpd.server_address[1]

    def _load_existing_uploads(self) -> None:
        try:
            entries = os.listdir(self.uploads_dir)
        except OSError:
            return
        for name in entries:
            if not name.endswith(".json"):
                continue
            meta_path = os.path.join(self.uploads_dir, name)
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                fp = str(meta["file_path"])
                if not os.path.isfile(fp):
                    continue
                rec = UploadRecord(
                    file_id=str(meta["file_id"]),
                    file_path=fp,
                    mime=str(meta["mime"]),
                    kind=str(meta["kind"]),
                    width=meta.get("width"),
                    height=meta.get("height"),
                    duration_s=meta.get("duration_s"),
                    original_name=str(meta.get("original_name", "")),
                    size_bytes=int(meta["size_bytes"]),
                    last_used_at=float(meta.get("last_used_at", time.time())),
                )
                self._uploads[rec.file_id] = rec
            except Exception:
                continue

    def start(self) -> None:
        self._worker.start()
        self._http_thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.25},
            name="h3-http",
            daemon=True,
        )
        self._http_thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            self.httpd.server_close()
        except Exception:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=5.0)

    def serve_forever(self) -> None:
        self._worker.start()
        try:
            self.httpd.serve_forever(poll_interval=0.25)
        finally:
            self.stop()

    def notify_activity(self) -> None:
        if self.on_activity is not None:
            try:
                self.on_activity()
            except Exception:
                pass

    def has_active_work(self) -> bool:
        with self._lock:
            return bool(self._queue) or self._running_task_id is not None

    def check_auth(self, auth_header: str) -> bool:
        if not self.api_key:
            return True
        if not auth_header.startswith("Bearer "):
            return False
        token = auth_header[len("Bearer "):]
        return hmac.compare_digest(token.encode("utf-8"), self.api_key.encode("utf-8"))

    def health_payload(self) -> dict:
        with self._lock:
            queue_depth = len(self._queue)
            running_id = self._running_task_id
        return {
            "ok": True,
            "preset": self.preset.id,
            "gpu": self.gpu_name,
            "vram_mib": self.vram_mib,
            "queue_depth": queue_depth,
            "running_task_id": running_id,
            "capabilities": capability_summary(self.preset),
        }

    def store_upload(self, filename: str, declared_mime: str, data: bytes) -> UploadRecord:
        if not data:
            raise ValidationError("uploaded file is empty")
        if len(data) > _MAX_BODY_BYTES:
            raise ValidationError("uploaded file exceeds 64 MiB limit")
        mime = _sniff_mime(data, filename=filename, declared=declared_mime)
        kind = mime.split("/", 1)[0]
        if kind not in ("image", "video", "audio"):
            raise ValidationError(f"unsupported media type {mime!r}")
        ext = _UPLOAD_EXT_BY_MIME.get(mime) or os.path.splitext(filename)[1].lower() or ".bin"
        file_id = uuid.uuid4().hex
        file_path = os.path.join(self.uploads_dir, f"{file_id}{ext}")
        with open(file_path, "wb") as fh:
            fh.write(data)
        width, height, duration_s = _probe_media_file(file_path, kind)
        now = time.time()
        rec = UploadRecord(
            file_id=file_id,
            file_path=file_path,
            mime=mime,
            kind=kind,
            width=width,
            height=height,
            duration_s=duration_s,
            original_name=os.path.basename(filename) or f"upload{ext}",
            size_bytes=len(data),
            last_used_at=now,
        )
        meta_path = os.path.join(self.uploads_dir, f"{file_id}.json")
        meta = {
            "file_id": rec.file_id,
            "file_path": rec.file_path,
            "mime": rec.mime,
            "kind": rec.kind,
            "width": rec.width,
            "height": rec.height,
            "duration_s": rec.duration_s,
            "original_name": rec.original_name,
            "size_bytes": rec.size_bytes,
            "last_used_at": rec.last_used_at,
        }
        tmp_meta = f"{meta_path}.tmp"
        with open(tmp_meta, "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        os.replace(tmp_meta, meta_path)
        with self._lock:
            self._uploads[file_id] = rec
            self._evict_uploads_locked()
        return rec

    def _protected_upload_ids_locked(self) -> set[str]:
        protected: set[str] = set()
        if self._running_task_id and self._running_task_id in self._tasks:
            protected.update(self._tasks[self._running_task_id].upload_refs)
        for tid in self._queue:
            task = self._tasks.get(tid)
            if task is not None:
                protected.update(task.upload_refs)
        return protected

    def _evict_uploads_locked(self) -> None:
        total = sum(r.size_bytes for r in self._uploads.values())
        if total <= self.max_upload_bytes:
            return
        protected = self._protected_upload_ids_locked()
        candidates = sorted(
            (r for r in self._uploads.values() if r.file_id not in protected),
            key=lambda r: r.last_used_at,
        )
        for rec in candidates:
            if total <= self.max_upload_bytes:
                break
            self._uploads.pop(rec.file_id, None)
            total -= rec.size_bytes
            for path in (rec.file_path, os.path.join(self.uploads_dir, f"{rec.file_id}.json")):
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass

    def _evict_outputs_locked(self) -> None:
        files: list[tuple[float, int, str, str]] = []
        try:
            names = os.listdir(self.outputs_dir)
        except OSError:
            return
        for name in names:
            if not name.endswith(".mp4"):
                continue
            path = os.path.join(self.outputs_dir, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            files.append((st.st_mtime, st.st_size, name[:-4], path))
        files.sort(key=lambda item: item[0])
        total_bytes = sum(item[1] for item in files)
        while len(files) > self.max_output_files or total_bytes > self.max_output_bytes:
            _, size, tid, path = files.pop(0)
            total_bytes -= size
            try:
                os.remove(path)
            except OSError:
                pass
            self._evicted_outputs.add(tid)

    def _cleanup_temp_files(self, paths: list[str] | tuple[str, ...]) -> None:
        for path in paths:
            try:
                if path and os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass

    def submit_task(self, payload: object) -> str:
        prelim = validate_video_v2_payload(payload, self.preset)

        temp_files: list[str] = []
        media_items: list[ResolvedMediaItem] = []
        upload_refs: list[str] = []
        missing_upload = False
        encoded_total = 0

        try:
            with self._lock:
                # Resolve ALL refs first so any missing mm_file:// returns generic
                # "file not found" without leaking specific IDs.
                resolved_records: list[tuple[int, UploadRecord]] = []
                for idx, ref in enumerate(prelim.media_refs):
                    if ref.url.startswith("mm_file://"):
                        fid = ref.url[len("mm_file://"):].strip()
                        rec = self._uploads.get(fid)
                        if rec is None or not os.path.isfile(rec.file_path):
                            missing_upload = True
                            continue
                        rec.last_used_at = time.time()
                        resolved_records.append((idx, rec))
                if missing_upload:
                    raise ValidationError("file not found")
                rec_by_idx = dict(resolved_records)

            for idx, ref in enumerate(prelim.media_refs):
                if ref.url.startswith("mm_file://"):
                    rec = rec_by_idx[idx]
                    if rec.kind != ref.kind:
                        raise ValidationError(
                            f"uploaded file kind {rec.kind!r} does not match expected {ref.kind!r}"
                        )
                    upload_refs.append(rec.file_id)
                    media_items.append(
                        ResolvedMediaItem(
                            kind=rec.kind,
                            role=ref.role,
                            file_path=rec.file_path,
                            mime=rec.mime,
                            filename=rec.original_name,
                            width=rec.width,
                            height=rec.height,
                            duration_s=rec.duration_s,
                            upload_id=rec.file_id,
                            is_temp=False,
                        )
                    )
                elif ref.url.lower().startswith("data:"):
                    m = _DATA_URI_RE.match(ref.url)
                    if not m:
                        raise ValidationError("invalid base64 data URI")
                    declared_mime = m.group(1).strip().lower()
                    b64_data = re.sub(r"\s+", "", m.group(2))
                    encoded_total += len(ref.url)
                    if encoded_total > _MAX_BODY_BYTES:
                        raise ValidationError("inline media payload exceeds 64 MiB limit")
                    try:
                        raw = base64.b64decode(b64_data, validate=False)
                    except Exception as exc:
                        raise ValidationError("invalid base64 media payload") from exc
                    if not raw:
                        raise ValidationError("inline media payload is empty")
                    mime = _sniff_mime(raw, declared=declared_mime)
                    kind = mime.split("/", 1)[0]
                    if kind != ref.kind:
                        raise ValidationError(
                            f"inline media MIME {mime!r} does not match expected {ref.kind!r}"
                        )
                    ext = _UPLOAD_EXT_BY_MIME.get(mime, ".bin")
                    tmp_path = os.path.join(self.tmp_dir, f"inline_{uuid.uuid4().hex}{ext}")
                    with open(tmp_path, "wb") as fh:
                        fh.write(raw)
                    temp_files.append(tmp_path)
                    w, h, dur = _probe_media_file(tmp_path, kind)
                    media_items.append(
                        ResolvedMediaItem(
                            kind=kind,
                            role=ref.role,
                            file_path=tmp_path,
                            mime=mime,
                            filename=os.path.basename(tmp_path),
                            width=w,
                            height=h,
                            duration_s=dur,
                            is_temp=True,
                        )
                    )
                elif ref.url.lower().startswith(("http://", "https://")):
                    raise ValidationError(
                        "external http(s):// media URLs are not supported; upload via /v1/files/upload or use data: URI"
                    )
                else:
                    raise ValidationError(f"unsupported media URL scheme: {ref.url[:32]!r}")

            norm_spec = finalize_task_spec(prelim, media_items)
        except Exception:
            self._cleanup_temp_files(temp_files)
            raise

        with self._cond:
            if len(self._queue) >= self.max_queue_size:
                self._cleanup_temp_files(temp_files)
                raise ValidationError("queue full", status_code=429, biz_code=1045)
            task_id = uuid.uuid4().hex
            task = GatewayTask(
                task_id=task_id,
                spec=norm_spec,
                upload_refs=tuple(upload_refs),
                temp_files=tuple(temp_files),
            )
            self._tasks[task_id] = task
            self._queue.append(task_id)
            self._cond.notify_all()
            return task_id

    def query_task(self, task_id: str) -> GatewayTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def cancel_queued_task(self, task_id: str) -> tuple[int, dict]:
        temp_to_clean: tuple[str, ...] = ()
        with self._cond:
            task = self._tasks.get(task_id)
            if task is None:
                return 404, {"base_resp": {"status_code": 2013, "status_msg": "task_id not found"}}
            if task.status != "queued":
                return 409, {"task_id": task_id, "status": task.status}
            try:
                self._queue.remove(task_id)
            except ValueError:
                return 409, {"task_id": task_id, "status": task.status}
            task.status = "cancelled"
            temp_to_clean = task.temp_files
            task.temp_files = ()
            task.upload_refs = ()
            self._evict_uploads_locked()
        self._cleanup_temp_files(temp_to_clean)
        return 200, {"task_id": task_id, "status": "cancelled"}

    def request_interrupt(self) -> dict:
        with self._lock:
            tid = self._running_task_id
            task = self._tasks.get(tid) if tid else None
            if task is None or task.status != "running":
                return {"ok": True, "interrupted_task_id": None, "status": "idle"}
            task.interrupt_requested = True
            target_id = task.task_id
            prompt_id = task.prompt_id
        if prompt_id:
            try:
                self.comfy.delete_queue_items([prompt_id])
            except Exception:
                pass
        try:
            self.comfy.interrupt()
        except Exception:
            pass
        return {"ok": True, "interrupted_task_id": target_id, "status": "interrupting"}

    def output_file_path(self, task_id: str) -> tuple[str | None, bool]:
        if not _TASK_ID_RE.match(task_id):
            return None, False
        path = os.path.join(self.outputs_dir, f"{task_id}.mp4")
        if os.path.isfile(path):
            return path, False
        with self._lock:
            evicted = task_id in self._evicted_outputs
        return None, evicted

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stopping:
                    self._cond.wait(timeout=0.5)
                if self._stopping and not self._queue:
                    return
                if not self._queue:
                    continue
                task_id = self._queue.popleft()
                task = self._tasks[task_id]
                if task.status != "queued":
                    continue
                task.status = "running"
                task.progress = 0.0
                self._running_task_id = task_id

            try:
                self._run_task(task)
            finally:
                with self._cond:
                    if self._running_task_id == task_id:
                        self._running_task_id = None
                    temp_to_clean = task.temp_files
                    task.temp_files = ()
                    task.upload_refs = ()
                    self._evict_uploads_locked()
                    self._evict_outputs_locked()
                self._cleanup_temp_files(temp_to_clean)

    def _maybe_prepare_partition(self, partition: str) -> None:
        if self._last_partition is None or self._last_partition == partition:
            return
        try:
            self.comfy.free_memory(unload_models=True, free_memory=True)
        except Exception:
            pass
        free_mib = self.comfy.free_vram_mib()
        total_mib = self.comfy.total_vram_mib()
        if (
            self.restart_comfy is not None
            and free_mib is not None
            and total_mib is not None
            and total_mib >= self.preset.min_vram_mib
            and free_mib < self.min_free_vram_mib
        ):
            self.restart_comfy()

    def _run_task(self, task: GatewayTask) -> None:
        spec = task.spec
        comfy_inputs: list[str] = []
        comfy_outputs: list[str] = []
        local_norm_files: list[str] = []
        ws: ComfyProgressSocket | None = None
        client_id = uuid.uuid4().hex
        prompt_holder = [""]
        sampler_node_holder = [""]
        last_beat = time.monotonic()

        def on_ws_event(msg: dict) -> None:
            mtype = msg.get("type")
            data = msg.get("data")
            if not isinstance(data, dict):
                return
            pid = prompt_holder[0]
            evt_pid = data.get("prompt_id")
            if pid and evt_pid and evt_pid != pid:
                return
            if mtype == "progress":
                evt_node = data.get("node")
                evt_node_id = str(evt_node).strip() if evt_node is not None else ""
                sampler_id = sampler_node_holder[0]
                if sampler_id and evt_node_id != sampler_id:
                    return
                val = data.get("value")
                mx = data.get("max")
                if isinstance(val, (int, float)) and isinstance(mx, (int, float)) and mx > 0:
                    pct = max(0.0, min(100.0, (float(val) / float(mx)) * 100.0))
                    with self._lock:
                        if task.status == "running" and pct > task.progress:
                            task.progress = pct

        try:
            if task.interrupt_requested:
                raise _TaskInterrupted("interrupted by user")

            self._maybe_prepare_partition(spec.partition)
            start_generation = self.comfy_generation() if self.comfy_generation is not None else None

            uploaded_names: dict[int, str] = {}
            for idx, item in enumerate(spec.media_items):
                upload_path = item.file_path
                upload_mime = item.mime
                if item.kind == "video":
                    norm_path = os.path.join(self.tmp_dir, f"norm24_{task.task_id}_{idx}.mp4")
                    _normalize_video_24fps(
                        item.file_path,
                        norm_path,
                        width=item.width,
                        height=item.height,
                    )
                    local_norm_files.append(norm_path)
                    upload_path = norm_path
                    upload_mime = "video/mp4"
                ext = ".mp4" if item.kind == "video" else _safe_upload_ext(upload_mime, item.filename)
                upload_name = f"ref_{task.task_id}_{idx}{ext}"
                comfy_name = self.comfy.upload_file(
                    upload_path,
                    filename=upload_name,
                    content_type=upload_mime,
                    overwrite=False,
                )
                uploaded_names[idx] = comfy_name
                comfy_inputs.append(comfy_name)

            seed = random.SystemRandom().randint(1, 2**31 - 1)
            workflow = build_comfy_workflow(
                spec=spec,
                preset=self.preset,
                uploaded_names=uploaded_names,
                seed=seed,
                filename_prefix=f"minimax_h3/{task.task_id}",
            )
            sampler_node_holder[0] = next(
                (nid for nid, node in workflow.items() if node.get("class_type") == "SamplerCustomAdvanced"),
                "",
            )
            save_node_id = next(
                (nid for nid, node in workflow.items() if node.get("class_type") == "SaveVideo"),
                "",
            )

            if start_generation is not None and self.comfy_generation() != start_generation:
                raise ComfyError("ComfyUI restarted during generation")

            ws = ComfyProgressSocket(self.comfy.base_url, client_id, on_ws_event)
            ws.start()
            ws.wait_connected(timeout_s=0.5)

            prompt_id = self.comfy.submit_prompt(workflow, client_id=client_id)
            prompt_holder[0] = prompt_id
            with self._lock:
                task.prompt_id = prompt_id

            started_at = time.monotonic()
            missing_queue_polls = 0
            while True:
                now = time.monotonic()
                if now - last_beat >= 25.0:
                    self.notify_activity()
                    last_beat = now

                if task.interrupt_requested:
                    self._handle_interrupt_wait(prompt_id)
                    raise _TaskInterrupted("interrupted by user")

                if self.task_timeout_s > 0 and (now - started_at) > self.task_timeout_s:
                    self._handle_interrupt_wait(prompt_id)
                    raise ComfyError(f"generation timed out after {self.task_timeout_s:.1f}s")

                if start_generation is not None and self.comfy_generation() != start_generation:
                    raise ComfyError("ComfyUI restarted during generation")

                if self.is_comfy_alive is not None and not self.is_comfy_alive():
                    if self.restart_comfy is not None:
                        try:
                            self.restart_comfy()
                        except Exception:
                            pass
                    raise ComfyError("ComfyUI exited unexpectedly during generation")

                history = self.comfy.get_history(prompt_id)
                if prompt_id in history:
                    entry = history[prompt_id]
                    status = entry.get("status") or {}
                    if status.get("status_str") == "error":
                        raise ComfyError(_extract_comfy_error(status))
                    filename, subfolder, folder_type = _extract_output_video_ref(
                        entry,
                        save_node_id=save_node_id or None,
                    )
                    rel_out = f"{subfolder}/{filename}" if subfolder else filename
                    comfy_outputs.append(rel_out)
                    dest_path = os.path.join(self.outputs_dir, f"{task.task_id}.mp4")
                    self.comfy.download_output(
                        filename=filename,
                        dest_path=dest_path,
                        subfolder=subfolder,
                        folder_type=folder_type,
                    )
                    self._cleanup_task_artifacts(local_norm_files, comfy_inputs, comfy_outputs)
                    local_norm_files.clear()
                    comfy_inputs.clear()
                    comfy_outputs.clear()
                    with self._lock:
                        task.status = "succeeded"
                        task.progress = 100.0
                        self._last_partition = spec.partition
                    return

                try:
                    q = self.comfy.get_queue(timeout_s=5.0)
                    if _prompt_in_queue(q, prompt_id):
                        missing_queue_polls = 0
                    else:
                        missing_queue_polls += 1
                        if missing_queue_polls >= _QUEUE_MISSING_CONFIRM_POLLS:
                            history_recheck = self.comfy.get_history(prompt_id)
                            if prompt_id in history_recheck:
                                missing_queue_polls = 0
                                continue
                            raise ComfyError("ComfyUI lost prompt (missing from queue and history)")
                except ComfyError as exc:
                    if "lost prompt" in str(exc):
                        raise
                except Exception:
                    pass

                time.sleep(self.poll_interval_s)
        except _TaskInterrupted as exc:
            with self._lock:
                task.status = "failed"
                task.error_message = str(exc) or "interrupted by user"
        except Exception as exc:
            with self._lock:
                task.status = "failed"
                task.error_message = str(exc)[:600] or "inference failed"
        finally:
            if ws is not None:
                ws.close()
            self._cleanup_task_artifacts(local_norm_files, comfy_inputs, comfy_outputs)

    def _cleanup_task_artifacts(
        self,
        local_norm_files: list[str],
        comfy_inputs: list[str],
        comfy_outputs: list[str],
    ) -> None:
        self._cleanup_temp_files(local_norm_files)
        if self.comfy_dir:
            for rel in comfy_inputs:
                _safe_remove_under(os.path.join(self.comfy_dir, "input"), rel)
            for rel in comfy_outputs:
                _safe_remove_under(os.path.join(self.comfy_dir, "output"), rel)

    def _handle_interrupt_wait(self, prompt_id: str) -> None:
        try:
            self.comfy.delete_queue_items([prompt_id])
        except Exception:
            pass
        try:
            self.comfy.interrupt()
        except Exception:
            pass
        deadline = time.monotonic() + self.interrupt_grace_s
        while time.monotonic() < deadline:
            try:
                q = self.comfy.get_queue(timeout_s=5.0)
            except Exception:
                time.sleep(0.25)
                continue
            if not _prompt_in_queue(q, prompt_id):
                return
            time.sleep(0.25)
        if self.restart_comfy is not None:
            try:
                self.restart_comfy()
            except Exception:
                pass


def _make_http_handler(gateway: MiniMaxGatewayServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:  # noqa: A002
            # Never log request headers/secrets; emit concise line to stderr.
            msg = fmt % args
            print(f"[gateway] {msg}", flush=True)

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_error_resp(self, http_code: int, biz_code: int, msg: str) -> None:
            self._send_json(http_code, {"base_resp": {"status_code": biz_code, "status_msg": msg}})

        def _require_auth(self) -> bool:
            if not gateway.check_auth(self.headers.get("Authorization", "")):
                self._send_error_resp(401, 1004, "unauthorized")
                return False
            return True

        def _read_body(self) -> bytes | None:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return b""
            try:
                length = int(raw_len)
            except ValueError:
                self._send_error_resp(400, 2013, "invalid Content-Length")
                return None
            if length < 0:
                self._send_error_resp(400, 2013, "invalid Content-Length")
                return None
            if length > _MAX_BODY_BYTES:
                self._send_error_resp(400, 2013, "request body exceeds 64 MiB limit")
                return None
            return self.rfile.read(length)

        def _build_file_url(self, task_id: str) -> str:
            proto = self.headers.get("X-Forwarded-Proto", "").strip().lower()
            scheme = proto if proto in ("http", "https") else "http"
            host = self.headers.get("Host", "").strip()
            if not host or not _HOST_RE.match(host):
                host = f"127.0.0.1:{gateway.bound_port}"
            return f"{scheme}://{host}/v2/files/{task_id}.mp4"

        def do_GET(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            if path == "/health":
                self._send_json(200, gateway.health_payload())
                return
            gateway.notify_activity()
            if path.startswith("/v2/query/video_generation/"):
                if not self._require_auth():
                    return
                task_id = path[len("/v2/query/video_generation/"):].strip("/")
                task = gateway.query_task(task_id)
                if task is None:
                    self._send_error_resp(404, 2013, "task_id not found")
                    return
                if task.status == "succeeded":
                    self._send_json(
                        200,
                        {
                            "task_id": task.task_id,
                            "status": "succeeded",
                            "progress": 100,
                            "content": {"url": self._build_file_url(task.task_id)},
                        },
                    )
                elif task.status == "failed":
                    self._send_json(
                        200,
                        {
                            "task_id": task.task_id,
                            "status": "failed",
                            "progress": round(task.progress, 2),
                            "error": {
                                "code": "inference_error",
                                "message": task.error_message or "inference failed",
                            },
                        },
                    )
                else:
                    self._send_json(
                        200,
                        {
                            "task_id": task.task_id,
                            "status": task.status,
                            "progress": round(task.progress, 2),
                        },
                    )
                return

            if path.startswith("/v2/files/") and path.endswith(".mp4"):
                if not self._require_auth():
                    return
                task_id = path[len("/v2/files/") : -len(".mp4")]
                self._serve_mp4(task_id)
                return

            self._send_error_resp(404, 2013, "not found")

        def _serve_mp4(self, task_id: str) -> None:
            file_path, _evicted = gateway.output_file_path(task_id)
            if file_path is None:
                self._send_error_resp(410, 2013, "file gone")
                return
            try:
                total_size = os.path.getsize(file_path)
            except OSError:
                self._send_error_resp(410, 2013, "file gone")
                return
            range_hdr = self.headers.get("Range", "")
            start, end = 0, total_size - 1
            status = 200
            if range_hdr:
                parsed_range = _parse_byte_range(range_hdr, total_size)
                if parsed_range is None:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                start, end = parsed_range
                status = 206
            content_len = (end - start + 1) if total_size > 0 else 0
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(content_len))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
            self.send_header("Connection", "close")
            self.end_headers()
            if content_len <= 0:
                return
            with open(file_path, "rb") as fh:
                fh.seek(start)
                remaining = content_len
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_POST(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            gateway.notify_activity()

            if path == "/v1/get_voice":
                if not self._require_auth():
                    return
                _ = self._read_body()
                self._send_json(
                    200,
                    {
                        "base_resp": {"status_code": 0, "status_msg": "success"},
                        "system_voice": [],
                    },
                )
                return

            if path == "/v1/files/upload":
                if not self._require_auth():
                    return
                body = self._read_body()
                if body is None:
                    return
                ctype = self.headers.get("Content-Type", "")
                try:
                    parts = _parse_multipart_form(ctype, body)
                    if "file" not in parts:
                        raise ValidationError("multipart form missing 'file' field")
                    filename, part_ctype, payload = parts["file"]
                    rec = gateway.store_upload(filename, part_ctype, payload)
                except ValidationError as exc:
                    self._send_error_resp(exc.status_code, exc.biz_code, exc.message)
                    return
                self._send_json(
                    200,
                    {
                        "file": {"file_id": rec.file_id},
                        "base_resp": {"status_code": 0, "status_msg": "success"},
                    },
                )
                return

            if path == "/v2/video_generation":
                if not self._require_auth():
                    return
                body = self._read_body()
                if body is None:
                    return
                try:
                    payload = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_error_resp(400, 2013, "invalid JSON request body")
                    return
                try:
                    task_id = gateway.submit_task(payload)
                except ValidationError as exc:
                    self._send_error_resp(exc.status_code, exc.biz_code, exc.message)
                    return
                self._send_json(
                    200,
                    {
                        "task_id": task_id,
                        "base_resp": {"status_code": 0, "status_msg": "success"},
                    },
                )
                return

            if path == "/_admin/interrupt":
                if not self._require_auth():
                    return
                _ = self._read_body()
                self._send_json(200, gateway.request_interrupt())
                return

            self._send_error_resp(404, 2013, "not found")

        def do_DELETE(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            gateway.notify_activity()
            if path.startswith("/v2/video_generation/"):
                if not self._require_auth():
                    return
                task_id = path[len("/v2/video_generation/"):].strip("/")
                code, payload = gateway.cancel_queued_task(task_id)
                self._send_json(code, payload)
                return
            self._send_error_resp(404, 2013, "not found")

    return Handler
