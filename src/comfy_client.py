from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class ComfyError(RuntimeError):
    """Raised when ComfyUI returns an HTTP or execution error."""


def _encode_multipart(
    fields: list[tuple[str, str]],
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[bytes, str]:
    boundary = f"----MiniMaxH3Boundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(value.encode("utf-8"))
        chunks.append(b"\r\n")
    safe_name = filename.replace('"', "_").replace("\r", "").replace("\n", "")
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{safe_name}"\r\n'.encode(
            "utf-8"
        )
    )
    chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _extract_comfy_error(status: dict) -> str:
    messages = status.get("messages")
    if isinstance(messages, list):
        for entry in messages:
            if not (isinstance(entry, list) and len(entry) >= 2 and entry[0] == "execution_error"):
                continue
            detail = entry[1]
            if isinstance(detail, dict):
                node = detail.get("node_type") or detail.get("node_id") or ""
                msg = str(detail.get("exception_message") or detail.get("exception_type") or "").strip()
                if node and msg:
                    return f"ComfyUI {node}: {msg}"[:600]
                if msg:
                    return f"ComfyUI error: {msg}"[:600]
    raw = json.dumps(status, ensure_ascii=False)
    return f"ComfyUI execution error: {raw[:500]}"


class ComfyClient:
    """Pure-stdlib HTTP client for ComfyUI."""

    def __init__(self, base_url: str, timeout_s: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request(
        self,
        method: str,
        path: str,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> bytes:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:800]
            raise ComfyError(f"ComfyUI {method} {path} returned HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ComfyError(f"ComfyUI {method} {path} failed: {exc}") from exc

    def _json(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        raw = self._request(method, path, data=data, headers=headers, timeout_s=timeout_s)
        if not raw.strip():
            return {}
        return json.loads(raw.decode("utf-8"))

    def health(self, timeout_s: float = 5.0) -> bool:
        try:
            self.system_stats(timeout_s=timeout_s)
            return True
        except Exception:
            return False

    def system_stats(self, timeout_s: float = 10.0) -> dict:
        return self._json("GET", "/system_stats", timeout_s=timeout_s)

    def free_vram_mib(self) -> int | None:
        try:
            stats = self.system_stats(timeout_s=10.0)
        except Exception:
            return None
        devices = stats.get("devices")
        if not isinstance(devices, list) or not devices:
            return None
        free_bytes = devices[0].get("vram_free")
        if isinstance(free_bytes, (int, float)) and free_bytes >= 0:
            return int(free_bytes // (1024 * 1024))
        return None

    def total_vram_mib(self) -> int | None:
        try:
            stats = self.system_stats(timeout_s=10.0)
        except Exception:
            return None
        devices = stats.get("devices")
        if not isinstance(devices, list) or not devices:
            return None
        total_bytes = devices[0].get("vram_total")
        if isinstance(total_bytes, (int, float)) and total_bytes >= 0:
            return int(total_bytes // (1024 * 1024))
        return None

    def upload_file(
        self,
        file_path: str,
        filename: str | None = None,
        content_type: str = "application/octet-stream",
        subfolder: str = "",
        overwrite: bool = False,
        timeout_s: float = 120.0,
    ) -> str:
        """Upload any media input via ComfyUI's /upload/image with field 'image'."""
        with open(file_path, "rb") as fh:
            file_bytes = fh.read()
        fields = [("overwrite", "true" if overwrite else "false")]
        if subfolder:
            fields.append(("subfolder", subfolder))
        body, ctype = _encode_multipart(
            fields=fields,
            file_field="image",
            filename=filename or os.path.basename(file_path),
            content_type=content_type,
            file_bytes=file_bytes,
        )
        raw = self._request(
            "POST",
            "/upload/image",
            data=body,
            headers={"Content-Type": ctype},
            timeout_s=timeout_s,
        )
        resp = json.loads(raw.decode("utf-8"))
        name = str(resp.get("name", "")).strip()
        if not name:
            raise ComfyError(f"ComfyUI /upload/image response missing 'name': {resp}")
        sub = str(resp.get("subfolder", "")).strip().strip("/")
        return f"{sub}/{name}" if sub else name

    def submit_prompt(self, workflow: dict, client_id: str | None = None) -> str:
        payload: dict = {"prompt": workflow}
        if client_id:
            payload["client_id"] = client_id
        resp = self._json("POST", "/prompt", payload=payload, timeout_s=30.0)
        prompt_id = str(resp.get("prompt_id", "")).strip()
        if not prompt_id:
            raise ComfyError(f"ComfyUI /prompt response missing 'prompt_id': {resp}")
        return prompt_id

    def get_queue(self, timeout_s: float = 15.0) -> dict:
        return self._json("GET", "/queue", timeout_s=timeout_s)

    def get_history(self, prompt_id: str, timeout_s: float = 15.0) -> dict:
        quoted = urllib.parse.quote(prompt_id, safe="")
        return self._json("GET", f"/history/{quoted}", timeout_s=timeout_s)

    def download_output(
        self,
        filename: str,
        dest_path: str,
        subfolder: str = "",
        folder_type: str = "output",
        timeout_s: float = 300.0,
    ) -> str:
        params = urllib.parse.urlencode(
            {"filename": filename, "subfolder": subfolder, "type": folder_type}
        )
        url = f"{self.base_url}/view?{params}"
        req = urllib.request.Request(url, method="GET")
        tmp_path = f"{dest_path}.tmp"
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                with open(tmp_path, "wb") as out:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out.write(chunk)
            os.replace(tmp_path, dest_path)
            return dest_path
        except Exception as exc:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise ComfyError(f"ComfyUI /view download failed for {filename!r}: {exc}") from exc

    def interrupt(self, timeout_s: float = 10.0) -> None:
        self._json("POST", "/interrupt", payload={}, timeout_s=timeout_s)

    def delete_queue_items(self, prompt_ids: list[str], timeout_s: float = 10.0) -> None:
        if not prompt_ids:
            return
        self._json("POST", "/queue", payload={"delete": list(prompt_ids)}, timeout_s=timeout_s)

    def free_memory(
        self,
        unload_models: bool = True,
        free_memory: bool = True,
        timeout_s: float = 30.0,
    ) -> None:
        self._json(
            "POST",
            "/free",
            payload={"unload_models": unload_models, "free_memory": free_memory},
            timeout_s=timeout_s,
        )


def _ws_send_masked(sock: socket.socket, opcode: int, payload: bytes) -> None:
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def _ws_recv_exact(
    sock: socket.socket,
    buf: bytearray,
    count: int,
    stop_event: threading.Event,
) -> bytes | None:
    while len(buf) < count:
        if stop_event.is_set():
            return None
        try:
            chunk = sock.recv(max(4096, count - len(buf)))
        except socket.timeout:
            continue
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    out = bytes(buf[:count])
    del buf[:count]
    return out


class ComfyProgressSocket:
    """Lightweight stdlib RFC6455 WebSocket listener for ComfyUI progress events."""

    def __init__(self, base_url: str, client_id: str, on_event):
        self.base_url = base_url.rstrip("/")
        self.client_id = client_id
        self.on_event = on_event
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="comfy-ws", daemon=True)
        self._thread.start()

    def wait_connected(self, timeout_s: float = 0.5) -> bool:
        return self._ready.wait(timeout=timeout_s)

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _connect(self) -> tuple[socket.socket, bytearray]:
        parsed = urllib.parse.urlparse(self.base_url)
        use_tls = parsed.scheme in ("https", "wss")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        base_path = parsed.path.rstrip("/")
        ws_path = f"{base_path}/ws?clientId={urllib.parse.quote(self.client_id, safe='')}"

        raw_sock = socket.create_connection((host, port), timeout=5.0)
        if use_tls:
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock
        sock.settimeout(0.5)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        host_hdr = f"{host}:{port}" if parsed.port else host
        req = (
            f"GET {ws_path} HTTP/1.1\r\n"
            f"Host: {host_hdr}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("ascii"))

        buf = bytearray()
        deadline = time.monotonic() + 5.0
        while b"\r\n\r\n" not in buf:
            if self._stop.is_set() or time.monotonic() > deadline:
                sock.close()
                raise ComfyError("WebSocket handshake timed out")
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                sock.close()
                raise ComfyError("WebSocket closed during handshake")
            buf.extend(chunk)
            if len(buf) > 65536:
                sock.close()
                raise ComfyError("WebSocket handshake header too large")

        sep = buf.index(b"\r\n\r\n")
        header_bytes = bytes(buf[:sep])
        del buf[: sep + 4]
        lines = header_bytes.decode("latin-1").split("\r\n")
        if not lines or " 101" not in lines[0]:
            sock.close()
            raise ComfyError(f"WebSocket handshake rejected: {lines[0] if lines else ''}")
        hdrs: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
        if hdrs.get("sec-websocket-accept") != expected_accept:
            sock.close()
            raise ComfyError("WebSocket Sec-WebSocket-Accept mismatch")
        return sock, buf

    def _run(self) -> None:
        while not self._stop.is_set():
            sock: socket.socket | None = None
            try:
                sock, buf = self._connect()
                self._sock = sock
                self._ready.set()
                frag_opcode: int | None = None
                frag_data = bytearray()
                while not self._stop.is_set():
                    hdr = _ws_recv_exact(sock, buf, 2, self._stop)
                    if hdr is None:
                        break
                    b0, b1 = hdr[0], hdr[1]
                    fin = bool(b0 & 0x80)
                    opcode = b0 & 0x0F
                    masked = bool(b1 & 0x80)
                    length = b1 & 0x7F
                    if length == 126:
                        ext = _ws_recv_exact(sock, buf, 2, self._stop)
                        if ext is None:
                            break
                        length = struct.unpack("!H", ext)[0]
                    elif length == 127:
                        ext = _ws_recv_exact(sock, buf, 8, self._stop)
                        if ext is None:
                            break
                        length = struct.unpack("!Q", ext)[0]
                    mask_key = b""
                    if masked:
                        mk = _ws_recv_exact(sock, buf, 4, self._stop)
                        if mk is None:
                            break
                        mask_key = mk
                    payload = _ws_recv_exact(sock, buf, length, self._stop) if length else b""
                    if payload is None:
                        break
                    if masked:
                        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

                    if opcode == 0x8:  # close
                        try:
                            _ws_send_masked(sock, 0x8, b"")
                        except OSError:
                            pass
                        return
                    if opcode == 0x9:  # ping
                        try:
                            _ws_send_masked(sock, 0xA, payload)
                        except OSError:
                            return
                        continue
                    if opcode == 0xA:  # pong
                        continue
                    if opcode == 0x0:
                        if frag_opcode == 0x1:
                            frag_data.extend(payload)
                            if fin:
                                self._emit_text(bytes(frag_data))
                                frag_opcode = None
                                frag_data.clear()
                        continue
                    if not fin:
                        frag_opcode = opcode
                        frag_data = bytearray(payload)
                        continue
                    if opcode == 0x1:
                        self._emit_text(payload)
            except Exception:
                # Best-effort progress channel; HTTP /queue + /history stays authoritative.
                if self._stop.wait(0.5):
                    return
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                self._sock = None

    def _emit_text(self, payload: bytes) -> None:
        try:
            msg = json.loads(payload.decode("utf-8"))
        except Exception:
            return
        if isinstance(msg, dict):
            self.on_event(msg)
