from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from .comfy_client import ComfyClient
from .gateway import MiniMaxGatewayServer
from .presets import (
    PresetError,
    parse_asset_source,
    parse_exact_int,
    resolve_active_preset,
    resolve_drive_path,
)

_COMFY_DIR = "/content/ComfyUI"
_COMFY_PORT = 8188
_HEARTBEAT_INTERVAL_S = 25.0
_COPY_CHUNK_BYTES = 16 * 1024 * 1024
_HF_DOWNLOAD_SCRIPT = (
    "import json, os, sys\n"
    "from huggingface_hub import hf_hub_download\n"
    "repo_id, filename, local_dir, result_path = sys.argv[1:5]\n"
    "kwargs = {'repo_id': repo_id, 'filename': filename}\n"
    "token = os.environ.get('HF_TOKEN')\n"
    "if token:\n"
    "    kwargs['token'] = token\n"
    "if local_dir:\n"
    "    kwargs['local_dir'] = local_dir\n"
    "path = hf_hub_download(**kwargs)\n"
    "with open(result_path, 'w', encoding='utf-8') as fh:\n"
    "    json.dump({'path': path}, fh)\n"
)


class _DeployCancelled(Exception):
    """Raised when SIGTERM/SIGINT interrupts deployment before ready."""


def _check_cancelled(stop_event: threading.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise _DeployCancelled("deployment cancelled by signal")


def _run_cancellable(
    cmd: list[str],
    stop_event: threading.Event | None = None,
    check: bool = True,
    stdout=None,
    stderr=None,
    env: dict[str, str] | None = None,
) -> int:
    if stop_event is None:
        return subprocess.run(cmd, check=check, stdout=stdout, stderr=stderr, env=env).returncode
    _check_cancelled(stop_event)
    proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
    while True:
        rc = proc.poll()
        if rc is not None:
            if check and rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)
            return rc
        if stop_event.wait(0.2):
            _stop_process_group(proc, timeout_s=5.0)
            raise _DeployCancelled("deployment cancelled by signal")


class _StatusWriter:
    def __init__(self, status_file: str, secrets: list[str]):
        self.status_file = status_file
        self.secrets = [s for s in secrets if len(s) >= 4]
        self.stage = "detect"
        self._lock = threading.Lock()

    def _redact(self, text: str) -> str:
        out = text
        for secret in self.secrets:
            out = out.replace(secret, "***")
        return out

    def write(
        self,
        state: str,
        stage: str | None = None,
        message: str = "",
        progress: float | None = None,
        outputs: dict | None = None,
    ) -> None:
        with self._lock:
            if stage:
                self.stage = stage
            doc: dict = {
                "state": state,
                "stage": self.stage,
                "message": self._redact(message),
            }
            if progress is not None:
                doc["progress"] = max(0.0, min(1.0, float(progress)))
            if outputs is not None:
                doc["outputs"] = outputs
            print(
                f"[{time.strftime('%H:%M:%S')}] {state}/{doc['stage']}: {doc['message']}",
                flush=True,
            )
            parent = os.path.dirname(self.status_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = f"{self.status_file}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, ensure_ascii=False)
            os.replace(tmp, self.status_file)


def _touch_heartbeat(heartbeat_path: str) -> None:
    if not heartbeat_path:
        return
    try:
        parent = os.path.dirname(heartbeat_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(heartbeat_path, "a", encoding="utf-8"):
            pass
        os.utime(heartbeat_path, None)
    except OSError:
        pass


def _nvidia_smi(query: str) -> str | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return lines[0] if lines else None
    except Exception:
        return None


def _probe_gpu() -> tuple[str, int]:
    out = _nvidia_smi("name,memory.total")
    if not out:
        return "", 0
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 2:
        return parts[0], 0
    try:
        return parts[0], int(float(parts[1]))
    except ValueError:
        return parts[0], 0


def _ensure_ffmpeg(stop_event: threading.Event | None = None) -> None:
    _check_cancelled(stop_event)
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    print("Installing ffmpeg via apt-get...", flush=True)
    _run_cancellable(
        ["apt-get", "update", "-qq"],
        stop_event=stop_event,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _run_cancellable(
        ["apt-get", "install", "-y", "-qq", "ffmpeg"],
        stop_event=stop_event,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _install_comfyui(
    comfy_dir: str,
    run_dir: str,
    stop_event: threading.Event | None = None,
) -> None:
    _check_cancelled(stop_event)
    os.makedirs(os.path.dirname(comfy_dir), exist_ok=True)
    log_path = os.path.join(run_dir, "setup.log")
    with open(log_path, "a", encoding="utf-8") as log_fh:
        if not os.path.isdir(comfy_dir):
            _run_cancellable(
                ["git", "clone", "--depth", "1", "https://github.com/Comfy-Org/ComfyUI.git", comfy_dir],
                stop_event=stop_event,
                check=True,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
        _check_cancelled(stop_event)
        req_src = os.path.join(comfy_dir, "requirements.txt")
        filtered: list[str] = []
        with open(req_src, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                low = s.lower()
                # Never overwrite Colab's preinstalled CUDA-matched PyTorch stack.
                if (
                    low == "torch"
                    or any(
                        low.startswith(prefix)
                        for prefix in ("torch==", "torch>", "torch<", "torch ", "torchvision", "torchaudio")
                    )
                ):
                    continue
                filtered.append(s)
        req_filtered = os.path.join(run_dir, "comfy_reqs_notorch.txt")
        with open(req_filtered, "w", encoding="utf-8") as fh:
            fh.write("\n".join(filtered) + "\n")
        extra_pkgs = ["hf_transfer", "av", "imageio-ffmpeg"]
        if shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--system", "-r", req_filtered, *extra_pkgs]
        else:
            cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", req_filtered, *extra_pkgs]
        _run_cancellable(cmd, stop_event=stop_event, check=True, stdout=log_fh, stderr=subprocess.STDOUT)


def _copy_file_cancellable(
    src_path: str,
    dst_path: str,
    stop_event: threading.Event | None = None,
) -> None:
    tmp_path = f"{dst_path}.tmp"
    try:
        with open(src_path, "rb") as src_fh, open(tmp_path, "wb") as dst_fh:
            while True:
                _check_cancelled(stop_event)
                chunk = src_fh.read(_COPY_CHUNK_BYTES)
                if not chunk:
                    break
                dst_fh.write(chunk)
        shutil.copystat(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _download_hf_asset(
    repo_id: str,
    filename: str,
    dest_rel: str,
    models_dir: str,
    hf_token: str,
    stop_event: threading.Event | None = None,
) -> str:
    _check_cancelled(stop_event)
    dst_path = os.path.join(models_dir, *dest_rel.split("/"))
    meta_path = f"{dst_path}.source"
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    child_env = os.environ.copy()
    child_env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    child_env["HF_XET_HIGH_PERFORMANCE"] = "1"
    if hf_token:
        child_env["HF_TOKEN"] = hf_token

    use_local_dir = filename == dest_rel
    if use_local_dir and (os.path.lexists(meta_path) or os.path.islink(dst_path)):
        if os.path.lexists(meta_path):
            os.remove(meta_path)
        if os.path.lexists(dst_path):
            os.remove(dst_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        result_path = os.path.join(tmp_dir, "result.json")
        _run_cancellable(
            [
                sys.executable,
                "-c",
                _HF_DOWNLOAD_SCRIPT,
                repo_id,
                filename,
                models_dir if use_local_dir else "",
                result_path,
            ],
            stop_event=stop_event,
            check=True,
            env=child_env,
        )
        with open(result_path, "r", encoding="utf-8") as fh:
            resolved_path = json.load(fh)["path"]

    _check_cancelled(stop_event)
    if os.path.lexists(meta_path):
        os.remove(meta_path)
    if use_local_dir:
        return resolved_path
    if os.path.lexists(dst_path):
        if os.path.islink(dst_path) and os.path.realpath(dst_path) == os.path.realpath(resolved_path):
            return dst_path
        os.remove(dst_path)
    try:
        os.symlink(resolved_path, dst_path)
    except OSError:
        _copy_file_cancellable(resolved_path, dst_path, stop_event=stop_event)
    return dst_path


def _copy_drive_asset(
    drive_dir: str,
    rel_path: str,
    dest_rel: str,
    models_dir: str,
    stop_event: threading.Event | None = None,
) -> str:
    _check_cancelled(stop_event)
    src_path = resolve_drive_path(drive_dir, rel_path)
    if not os.path.isfile(src_path):
        raise PresetError(f"Drive weight file not found: {src_path}")
    dst_path = os.path.join(models_dir, *dest_rel.split("/"))
    meta_path = f"{dst_path}.source"
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    src_stat = os.stat(src_path)
    expected_meta = {
        "source": src_path,
        "size": src_stat.st_size,
        "mtime_ns": src_stat.st_mtime_ns,
    }
    if os.path.isfile(dst_path) and not os.path.islink(dst_path) and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                cached_meta = json.load(fh)
            if cached_meta == expected_meta and os.stat(dst_path).st_size == src_stat.st_size:
                return dst_path
        except (OSError, ValueError):
            pass
    # Always copy from Drive mount onto local VM disk; never load directly from Drive.
    _copy_file_cancellable(src_path, dst_path, stop_event=stop_event)
    tmp_meta = f"{meta_path}.tmp"
    try:
        with open(tmp_meta, "w", encoding="utf-8") as fh:
            json.dump(expected_meta, fh)
        os.replace(tmp_meta, meta_path)
    except Exception:
        try:
            if os.path.exists(tmp_meta):
                os.remove(tmp_meta)
        except OSError:
            pass
        raise
    return dst_path


def _stop_process_group(proc: subprocess.Popen | None, timeout_s: float = 10.0) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _start_comfy_process(comfy_dir: str, comfy_port: int, log_path: str) -> subprocess.Popen:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_fh = open(log_path, "a", encoding="utf-8")
    try:
        return subprocess.Popen(
            [
                sys.executable,
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                str(comfy_port),
                "--disable-auto-launch",
            ],
            cwd=comfy_dir,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_fh.close()


def _wait_comfy_ready(
    client: ComfyClient,
    proc: subprocess.Popen,
    timeout_s: float = 300.0,
    stop_event: threading.Event | None = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _check_cancelled(stop_event)
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early with code {proc.returncode}")
        if client.health(timeout_s=3.0):
            return
        if stop_event is not None:
            if stop_event.wait(1.0):
                raise _DeployCancelled("deployment cancelled by signal")
        else:
            time.sleep(1.0)
    raise RuntimeError(f"ComfyUI did not become ready within {timeout_s:.0f}s")


def _wait_gateway_ready(
    port: int,
    timeout_s: float = 15.0,
    stop_event: threading.Event | None = None,
) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _check_cancelled(stop_event)
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            if stop_event is not None:
                if stop_event.wait(0.2):
                    raise _DeployCancelled("deployment cancelled by signal")
            else:
                time.sleep(0.2)
    raise RuntimeError(f"Gateway /health did not respond 200 on port {port}")


def _run_gateway_only(args: argparse.Namespace) -> int:
    steps_override = parse_exact_int(str(args.steps_override), "steps_override", 0, 50)
    port = parse_exact_int(str(args.port), "port", 0, 65535)
    if port == 8080:
        raise PresetError("port 8080 is reserved by Colab")
    preset = resolve_active_preset(
        preset_id=args.preset,
        drive_preset_path=args.drive_preset_path,
        drive_dir=args.drive_dir,
        extra_lora_raw=args.extra_lora,
        steps_override=steps_override,
    )
    gw = MiniMaxGatewayServer(
        comfy_url=args.comfy_url,
        work_dir=args.work_dir,
        preset=preset,
        bind_host=args.bind,
        port=port,
        api_key=args.api_key or os.environ.get("PLUGIN_INPUT_API_KEY", ""),
        gpu_name=args.gpu_name,
        vram_mib=args.vram_mib,
        comfy_dir=args.comfy_dir,
        task_timeout_s=0.0,
    )
    shutdown_event = threading.Event()

    def _on_signal(signum, _frame):
        shutdown_event.set()
        threading.Thread(target=gw.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    print(
        f"[gateway-only] listening on http://{args.bind}:{gw.bound_port} "
        f"preset={preset.id} comfy={args.comfy_url}",
        flush=True,
    )
    try:
        gw.serve_forever()
    except KeyboardInterrupt:
        gw.stop()
    return 0


def _run_colab_worker() -> int:
    env = os.environ.get
    run_dir = env("PLUGIN_RUN_DIR", "/root/.colab-playground/runs/manual")
    os.makedirs(run_dir, exist_ok=True)
    status_file = env("PLUGIN_STATUS_FILE", os.path.join(run_dir, "status.json"))
    heartbeat_path = env("PLUGIN_HEARTBEAT", "")
    hf_token = env("PLUGIN_HF_TOKEN", "")
    drive_dir = env("PLUGIN_DRIVE_DIR", "")
    api_key = env("PLUGIN_INPUT_API_KEY", "")
    preset_id = env("PLUGIN_INPUT_PRESET", "").strip()
    drive_preset_path = env("PLUGIN_INPUT_DRIVE_PRESET_PATH", "").strip()
    extra_lora = env("PLUGIN_INPUT_EXTRA_LORA", "").strip()
    raw_steps = env("PLUGIN_INPUT_STEPS_OVERRIDE", "0").strip() or "0"
    raw_port = env("PLUGIN_INPUT_PORT", "8788").strip() or "8788"

    status = _StatusWriter(status_file, secrets=[api_key, hf_token])
    stop_event = threading.Event()
    setup_done = threading.Event()
    comfy_lock = threading.Lock()
    comfy_proc: list[subprocess.Popen | None] = [None]
    comfy_gen = [0]
    gateway_ref: list[MiniMaxGatewayServer | None] = [None]

    def _handle_sig(signum, _frame):
        print(f"Received signal {signum}, shutting down...", flush=True)
        stop_event.set()
        setup_done.set()
        gw = gateway_ref[0]
        if gw is not None:
            threading.Thread(target=gw.stop, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    def _setup_heartbeat_loop():
        while not setup_done.wait(_HEARTBEAT_INTERVAL_S):
            _touch_heartbeat(heartbeat_path)

    _touch_heartbeat(heartbeat_path)
    threading.Thread(target=_setup_heartbeat_loop, name="hb-setup", daemon=True).start()

    try:
        # 1. detect
        _check_cancelled(stop_event)
        status.write("running", stage="detect", message="Validating inputs and probing GPU", progress=0.1)
        port = parse_exact_int(raw_port, "port", 1024, 65535)
        if port == 8080:
            raise PresetError("port 8080 is reserved by Colab; choose another port")
        steps_override = parse_exact_int(raw_steps, "steps_override", 0, 50)
        preset = resolve_active_preset(
            preset_id=preset_id,
            drive_preset_path=drive_preset_path,
            drive_dir=drive_dir,
            extra_lora_raw=extra_lora,
            steps_override=steps_override,
        )
        gpu_name, vram_mib = _probe_gpu()
        if vram_mib <= 0:
            raise RuntimeError("No CUDA GPU detected via nvidia-smi")
        if vram_mib < preset.min_vram_mib:
            raise RuntimeError(
                f"GPU VRAM {vram_mib} MiB ({gpu_name}) is below required {preset.min_vram_mib} MiB "
                f"for preset '{preset.id}'. Select an L4/A100 GPU session."
            )
        status.write(
            "running",
            stage="detect",
            message=f"GPU {gpu_name} ({vram_mib} MiB) | preset={preset.id}",
            progress=1.0,
        )

        # 2. setup
        _check_cancelled(stop_event)
        status.write("running", stage="setup", message="Installing ComfyUI (preserving Colab torch)", progress=0.1)
        _ensure_ffmpeg(stop_event=stop_event)
        _install_comfyui(_COMFY_DIR, run_dir, stop_event=stop_event)
        status.write("running", stage="setup", message="ComfyUI dependencies ready", progress=1.0)

        # 3. download
        _check_cancelled(stop_event)
        assets = preset.all_assets()
        models_dir = os.path.join(_COMFY_DIR, "models")
        for idx, asset in enumerate(assets):
            _check_cancelled(stop_event)
            scheme, info = parse_asset_source(asset.source)
            frac = idx / max(1, len(assets))
            if scheme == "hf":
                status.write(
                    "running",
                    stage="download",
                    message=f"Downloading {asset.dest} ({idx + 1}/{len(assets)})",
                    progress=frac,
                )
                _download_hf_asset(
                    repo_id=info["repo_id"],
                    filename=info["filename"],
                    dest_rel=asset.dest,
                    models_dir=models_dir,
                    hf_token=hf_token,
                    stop_event=stop_event,
                )
            else:
                status.write(
                    "running",
                    stage="download",
                    message=f"Copying {asset.dest} from Google Drive ({idx + 1}/{len(assets)})",
                    progress=frac,
                )
                _copy_drive_asset(
                    drive_dir=drive_dir,
                    rel_path=info["rel_path"],
                    dest_rel=asset.dest,
                    models_dir=models_dir,
                    stop_event=stop_event,
                )
            _check_cancelled(stop_event)
            _touch_heartbeat(heartbeat_path)
        status.write("running", stage="download", message=f"All {len(assets)} model files ready", progress=1.0)

        # 4. comfyui
        _check_cancelled(stop_event)
        comfy_url = f"http://127.0.0.1:{_COMFY_PORT}"
        comfy_log = os.path.join(run_dir, "comfyui.log")
        comfy_client = ComfyClient(comfy_url)

        def _is_comfy_alive() -> bool:
            proc = comfy_proc[0]
            return proc is not None and proc.poll() is None

        def _comfy_generation() -> int:
            return comfy_gen[0]

        def _restart_comfy() -> None:
            with comfy_lock:
                _check_cancelled(stop_event)
                comfy_gen[0] += 1
                _stop_process_group(comfy_proc[0])
                _check_cancelled(stop_event)
                proc = _start_comfy_process(_COMFY_DIR, _COMFY_PORT, comfy_log)
                comfy_proc[0] = proc
                _wait_comfy_ready(comfy_client, proc, timeout_s=300.0, stop_event=stop_event)

        status.write("running", stage="comfyui", message="Starting ComfyUI backend", progress=0.2)
        _restart_comfy()
        _check_cancelled(stop_event)
        status.write("running", stage="comfyui", message="ComfyUI backend ready", progress=1.0)

        # 5. gateway
        _check_cancelled(stop_event)
        status.write("running", stage="gateway", message=f"Starting MiniMax V2 gateway on port {port}", progress=0.3)
        work_dir = os.path.join(run_dir, "gateway_work")
        gw = MiniMaxGatewayServer(
            comfy_url=comfy_url,
            work_dir=work_dir,
            preset=preset,
            bind_host="0.0.0.0",
            port=port,
            api_key=api_key,
            gpu_name=gpu_name,
            vram_mib=vram_mib,
            comfy_dir=_COMFY_DIR,
            on_activity=lambda: _touch_heartbeat(heartbeat_path),
            is_comfy_alive=_is_comfy_alive,
            restart_comfy=_restart_comfy,
            comfy_generation=_comfy_generation,
            task_timeout_s=0.0,
        )
        gateway_ref[0] = gw
        _check_cancelled(stop_event)
        gw.start()
        _wait_gateway_ready(port, stop_event=stop_event)
        _check_cancelled(stop_event)

        setup_done.set()
        status.write(
            "ready",
            stage="gateway",
            message=f"Ready on port {port} | preset={preset.id} ({', '.join(preset.enabled_partitions())})",
            progress=1.0,
            outputs={
                "preset": preset.id,
                "port": port,
                "gpu": gpu_name,
                "vram_mib": vram_mib,
                "partitions": list(preset.enabled_partitions()),
            },
        )

        while not stop_event.wait(_HEARTBEAT_INTERVAL_S):
            if gw.has_active_work():
                _touch_heartbeat(heartbeat_path)
            if not _is_comfy_alive() and not stop_event.is_set():
                try:
                    _restart_comfy()
                except Exception as exc:
                    print(f"[watchdog] ComfyUI restart failed: {exc}", flush=True)
        return 0
    except _DeployCancelled as exc:
        setup_done.set()
        status.write("failed", message=str(exc))
        return 1
    except Exception as exc:
        setup_done.set()
        status.write("failed", message=str(exc)[:1000])
        return 1
    finally:
        setup_done.set()
        gw = gateway_ref[0]
        if gw is not None:
            gw.stop()
        with comfy_lock:
            _stop_process_group(comfy_proc[0])
            comfy_proc[0] = None


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="colab-minimax-h3-to-api Colab Playground worker")
    parser.add_argument("--gateway-only", action="store_true")
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", default="8788")
    parser.add_argument("--work-dir", default="./gateway_work")
    parser.add_argument("--preset", default="official-full")
    parser.add_argument("--drive-preset-path", default="")
    parser.add_argument("--drive-dir", default="")
    parser.add_argument("--extra-lora", default="")
    parser.add_argument("--steps-override", default="0")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--gpu-name", default="mock-gpu")
    parser.add_argument("--vram-mib", type=int, default=40960)
    parser.add_argument("--comfy-dir", default="")
    args = parser.parse_args(argv)
    if args.gateway_only:
        return _run_gateway_only(args)
    return _run_colab_worker()


if __name__ == "__main__":
    raise SystemExit(_main())
