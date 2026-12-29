from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from unittest import mock

from scripts import build_plugin
from src import runner
from src.presets import (
    PresetError,
    load_builtin_registry,
    parse_asset_source,
    parse_exact_int,
    resolve_active_preset,
    resolve_drive_path,
)
from src.runner import _DeployCancelled, _copy_drive_asset, _download_hf_asset, _run_cancellable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PresetsAndBuildTests(unittest.TestCase):
    def test_builtin_registry_and_manifest_bundle_valid(self) -> None:
        default_id, registry = load_builtin_registry(os.path.join(ROOT, "presets.json"))
        self.assertEqual(default_id, "official-full")
        self.assertEqual(
            list(registry.keys()),
            ["official-full", "official-fl2va-only", "official-turbo", "anime2d-turbo"],
        )
        self.assertIsNone(registry["official-fl2va-only"].ref2va)
        self.assertEqual(registry["official-turbo"].fl2va.steps, 8)
        self.assertEqual(registry["official-turbo"].ref2va.steps, 4)

        manifest_path, worker_path = build_plugin.build()
        self.assertLessEqual(os.path.getsize(manifest_path), build_plugin.MAX_MANIFEST_BYTES)
        self.assertLessEqual(os.path.getsize(worker_path), build_plugin.MAX_SCRIPT_BYTES)
        self.assertFalse(os.path.islink(manifest_path))
        self.assertFalse(os.path.islink(worker_path))

        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = build_plugin.validate_manifest(fh.read())
        self.assertEqual(manifest["id"], "colab-minimax-h3-to-api")
        self.assertEqual(manifest["needs"], ["hf_token", "drive"])
        self.assertEqual(len(manifest["endpoints"]), 1)
        self.assertEqual(manifest["run"]["script"], "worker.py")
        self.assertIn("en", manifest["name"])
        self.assertIn("zh-CN", manifest["name"])
        preset_input = next(i for i in manifest["inputs"] if i["id"] == "preset")
        self.assertEqual(preset_input["options"], list(registry.keys()))
        # Confirm generated TOML parses cleanly via stdlib tomllib.
        with open(manifest_path, "rb") as fh:
            parsed = tomllib.load(fh)
        self.assertEqual(parsed["api"], 1)

    def test_drive_preset_copy_and_traversal_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drive_dir = os.path.join(tmp, "drive")
            models_dir = os.path.join(tmp, "models")
            os.makedirs(os.path.join(drive_dir, "weights"), exist_ok=True)
            weight_src = os.path.join(drive_dir, "weights", "custom.safetensors")
            with open(weight_src, "wb") as fh:
                fh.write(b"fake-safetensors-bytes")

            preset_doc = {
                "id": "my-private-h3",
                "description": "Private Drive preset",
                "supported_resolutions": ["480P", "768P"],
                "max_duration": 15,
                "min_vram_mib": 20000,
                "shared_assets": {
                    "clip": {"dest": "text_encoders/clip.safetensors", "source": "drive://weights/custom.safetensors"},
                    "video_vae": {"dest": "vae/vvae.safetensors", "source": "hf://Comfy-Org/MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors"},
                    "audio_vae": {"dest": "vae/avae.safetensors", "source": "hf://Comfy-Org/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"},
                },
                "partitions": {
                    "fl2va": {
                        "enabled": True,
                        "unet": {"dest": "diffusion_models/fl2va.safetensors", "source": "drive://weights/custom.safetensors"},
                        "steps": 12,
                        "loras": [],
                    },
                    "ref2va": {"enabled": False},
                },
            }
            preset_file = os.path.join(drive_dir, "my_preset.json")
            with open(preset_file, "w", encoding="utf-8") as fh:
                json.dump(preset_doc, fh)

            # Missing Drive connection fails fast with actionable message.
            with self.assertRaises(PresetError) as ctx:
                resolve_active_preset(drive_preset_path="my_preset.json", drive_dir="")
            self.assertIn("Google Drive", str(ctx.exception))

            # Valid Drive preset + extra drive LoRA + integer steps override.
            lora_src = os.path.join(drive_dir, "weights", "style.safetensors")
            with open(lora_src, "wb") as fh:
                fh.write(b"lora-bytes")
            active = resolve_active_preset(
                drive_preset_path="my_preset.json",
                drive_dir=drive_dir,
                extra_lora_raw="drive::weights/style.safetensors::0.65",
                steps_override=6,
            )
            self.assertEqual(active.id, "my-private-h3")
            self.assertEqual(active.fl2va.steps, 6)
            self.assertEqual(len(active.fl2va.loras), 1)
            self.assertAlmostEqual(active.fl2va.loras[0].strength, 0.65)

            # Drive weights are copied (regular file, NOT symlink) to local models dir.
            copied = _copy_drive_asset(drive_dir, "weights/custom.safetensors", "diffusion_models/fl2va.safetensors", models_dir)
            self.assertTrue(os.path.isfile(copied))
            self.assertFalse(os.path.islink(copied))
            with open(copied, "rb") as fh:
                self.assertEqual(fh.read(), b"fake-safetensors-bytes")

            # Path traversal and symlink escape are rejected.
            with self.assertRaises(PresetError):
                resolve_drive_path(drive_dir, "../secret.safetensors")
            with self.assertRaises(PresetError):
                parse_asset_source("drive://weights/../../etc/passwd")
            outside = os.path.join(tmp, "outside.safetensors")
            with open(outside, "wb") as fh:
                fh.write(b"nope")
            link_path = os.path.join(drive_dir, "escape.safetensors")
            os.symlink(outside, link_path)
            with self.assertRaises(PresetError):
                resolve_drive_path(drive_dir, "escape.safetensors")

    def test_exact_int_validation_and_hf_extra_lora(self) -> None:
        self.assertEqual(parse_exact_int("8", "steps_override", 0, 50), 8)
        with self.assertRaises(PresetError):
            parse_exact_int("8.5", "steps_override", 0, 50)
        with self.assertRaises(PresetError):
            parse_exact_int("51", "steps_override", 0, 50)

        active = resolve_active_preset(
            preset_id="anime2d-turbo",
            extra_lora_raw="hf::owner/repo::loras/custom_style.safetensors::0.4",
            presets_json_path=os.path.join(ROOT, "presets.json"),
        )
        self.assertEqual(active.fl2va.loras[-1].dest, "loras/custom_style.safetensors")
        self.assertAlmostEqual(active.fl2va.loras[-1].strength, 0.4)
        self.assertEqual(active.ref2va.loras[-1].source, "hf://owner/repo/loras/custom_style.safetensors")

    def test_drive_cache_sidecar_invalidates_on_source_switch_same_size_and_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drive_dir = os.path.join(tmp, "drive")
            models_dir = os.path.join(tmp, "models")
            os.makedirs(drive_dir, exist_ok=True)
            a_path = os.path.join(drive_dir, "model_a.safetensors")
            b_path = os.path.join(drive_dir, "model_b.safetensors")
            fixed_ns = 1_700_000_000_123_456_789
            with open(a_path, "wb") as fh:
                fh.write(b"AAAA_WEIGHT_DATA")
            with open(b_path, "wb") as fh:
                fh.write(b"BBBB_WEIGHT_DATA")
            os.utime(a_path, ns=(fixed_ns, fixed_ns))
            os.utime(b_path, ns=(fixed_ns, fixed_ns))

            dst = _copy_drive_asset(drive_dir, "model_a.safetensors", "diffusion_models/active.safetensors", models_dir)
            meta_path = f"{dst}.source"
            self.assertTrue(os.path.isfile(meta_path))
            ino_first = os.stat(dst).st_ino
            # Identical source + size + mtime_ns reuses cached file without rewriting.
            dst2 = _copy_drive_asset(drive_dir, "model_a.safetensors", "diffusion_models/active.safetensors", models_dir)
            self.assertEqual(os.stat(dst2).st_ino, ino_first)
            with open(dst2, "rb") as fh:
                self.assertEqual(fh.read(), b"AAAA_WEIGHT_DATA")

            # Switching to a different Drive file with same size & mtime_ns MUST overwrite cache.
            dst3 = _copy_drive_asset(drive_dir, "model_b.safetensors", "diffusion_models/active.safetensors", models_dir)
            with open(dst3, "rb") as fh:
                self.assertEqual(fh.read(), b"BBBB_WEIGHT_DATA")
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            self.assertEqual(meta["source"], os.path.realpath(b_path))
            self.assertEqual(meta["mtime_ns"], fixed_ns)

    def test_drive_hf_cross_source_switch_invalidates_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drive_dir = os.path.join(tmp, "drive")
            models_dir = os.path.join(tmp, "models")
            hf_cache = os.path.join(tmp, "hf_cache")
            fake_pkg_dir = os.path.join(tmp, "fake_hf_pkg")
            token_record = os.path.join(tmp, "captured.json")
            os.makedirs(drive_dir, exist_ok=True)
            os.makedirs(hf_cache, exist_ok=True)
            os.makedirs(fake_pkg_dir, exist_ok=True)

            drive_a = os.path.join(drive_dir, "model_a.safetensors")
            hf_b = os.path.join(hf_cache, "model_b.safetensors")
            with open(drive_a, "wb") as fh:
                fh.write(b"DRIVE_A_16_BYTES")
            with open(hf_b, "wb") as fh:
                fh.write(b"HF_BBBB_16_BYTES")
            self.assertEqual(os.path.getsize(drive_a), os.path.getsize(hf_b))

            with open(os.path.join(fake_pkg_dir, "huggingface_hub.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "import json, os, shutil, sys\n"
                    "def hf_hub_download(repo_id, filename, token=None, local_dir=None):\n"
                    "    with open(os.environ['TEST_CAPTURE'], 'w', encoding='utf-8') as out:\n"
                    "        json.dump({'token': token, 'argv': sys.argv, 'local_dir': local_dir}, out)\n"
                    "    src = os.environ['TEST_HF_FILE']\n"
                    "    if local_dir:\n"
                    "        target = os.path.join(local_dir, *filename.split('/'))\n"
                    "        os.makedirs(os.path.dirname(target), exist_ok=True)\n"
                    "        shutil.copy2(src, target)\n"
                    "        return target\n"
                    "    return src\n"
                )

            env_patch = {
                "PYTHONPATH": fake_pkg_dir + os.pathsep + os.environ.get("PYTHONPATH", ""),
                "TEST_CAPTURE": token_record,
                "TEST_HF_FILE": hf_b,
            }
            dest_rel = "loras/shared_slot.safetensors"
            with mock.patch.dict(os.environ, env_patch, clear=False):
                # 1. Drive A -> regular file + .source
                dst = _copy_drive_asset(drive_dir, "model_a.safetensors", dest_rel, models_dir)
                meta_path = f"{dst}.source"
                self.assertFalse(os.path.islink(dst))
                self.assertTrue(os.path.isfile(meta_path))
                with open(meta_path, "r", encoding="utf-8") as fh:
                    stale_meta = fh.read()

                # 2. Same-size HF B (filename != dest_rel) -> symlink, removes stale .source, token only in env
                hf_dst = _download_hf_asset(
                    repo_id="owner/repo",
                    filename="checkpoints/model_b.safetensors",
                    dest_rel=dest_rel,
                    models_dir=models_dir,
                    hf_token="hf_secret_tok_123",
                )
                self.assertEqual(hf_dst, dst)
                self.assertTrue(os.path.islink(dst))
                self.assertFalse(os.path.lexists(meta_path))
                with open(dst, "rb") as fh:
                    self.assertEqual(fh.read(), b"HF_BBBB_16_BYTES")
                with open(token_record, "r", encoding="utf-8") as fh:
                    cap = json.load(fh)
                self.assertEqual(cap["token"], "hf_secret_tok_123")
                self.assertNotIn("hf_secret_tok_123", " ".join(cap["argv"]))

                # Even if a stale .source remained, _copy_drive_asset MUST reject a symlink target.
                with open(meta_path, "w", encoding="utf-8") as fh:
                    fh.write(stale_meta)

                # 3. Drive A again -> replaces symlink with regular file without mutating HF cache
                dst_again = _copy_drive_asset(drive_dir, "model_a.safetensors", dest_rel, models_dir)
                self.assertFalse(os.path.islink(dst_again))
                with open(dst_again, "rb") as fh:
                    self.assertEqual(fh.read(), b"DRIVE_A_16_BYTES")
                with open(hf_b, "rb") as fh:
                    self.assertEqual(fh.read(), b"HF_BBBB_16_BYTES")

                # 4. local_dir branch (filename == dest_rel) also removes stale .source and overwrites Drive A
                local_rel = "diffusion_models/slot.safetensors"
                local_dst = _copy_drive_asset(drive_dir, "model_a.safetensors", local_rel, models_dir)
                local_meta = f"{local_dst}.source"
                self.assertTrue(os.path.isfile(local_meta))
                _download_hf_asset(
                    repo_id="owner/repo",
                    filename=local_rel,
                    dest_rel=local_rel,
                    models_dir=models_dir,
                    hf_token="",
                )
                self.assertFalse(os.path.lexists(local_meta))
                with open(local_dst, "rb") as fh:
                    self.assertEqual(fh.read(), b"HF_BBBB_16_BYTES")

    def test_hf_download_symlink_fallback_uses_cancellable_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            hf_file = os.path.join(tmp, "hf_fallback.safetensors")
            fake_pkg_dir = os.path.join(tmp, "fake_hf_pkg")
            os.makedirs(fake_pkg_dir, exist_ok=True)
            with open(hf_file, "wb") as fh:
                fh.write(b"FALLBACK_DATA")
            with open(os.path.join(fake_pkg_dir, "huggingface_hub.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "import os\n"
                    "def hf_hub_download(repo_id, filename, token=None, local_dir=None):\n"
                    "    return os.environ['TEST_HF_FILE']\n"
                )
            env_patch = {
                "PYTHONPATH": fake_pkg_dir + os.pathsep + os.environ.get("PYTHONPATH", ""),
                "TEST_HF_FILE": hf_file,
            }
            stop_event = threading.Event()
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(os, "symlink", side_effect=OSError("no symlinks")),
                mock.patch.object(runner, "_copy_file_cancellable", wraps=runner._copy_file_cancellable) as copy_spy,
            ):
                dst = _download_hf_asset(
                    repo_id="owner/repo",
                    filename="checkpoints/fb.safetensors",
                    dest_rel="loras/fb.safetensors",
                    models_dir=models_dir,
                    hf_token="",
                    stop_event=stop_event,
                )
            self.assertEqual(copy_spy.call_count, 1)
            self.assertFalse(os.path.islink(dst))
            with open(dst, "rb") as fh:
                self.assertEqual(fh.read(), b"FALLBACK_DATA")

    def test_deploy_cancellation_stops_subprocess_and_never_writes_ready(self) -> None:
        stop_event = threading.Event()
        timer = threading.Timer(0.25, stop_event.set)
        timer.start()
        t0 = time.monotonic()
        try:
            with self.assertRaises(_DeployCancelled):
                _run_cancellable([sys.executable, "-c", "import time; time.sleep(30)"], stop_event=stop_event)
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - t0, 5.0)

        with tempfile.TemporaryDirectory() as tmp:
            status_file = os.path.join(tmp, "status.json")
            downloaded: list[str] = []
            started_comfy = []

            def fake_download(**kwargs):
                downloaded.append(kwargs["dest_rel"])
                os.kill(os.getpid(), signal.SIGTERM)

            env_patch = {
                "PLUGIN_RUN_DIR": tmp,
                "PLUGIN_STATUS_FILE": status_file,
                "PLUGIN_INPUT_PRESET": "official-fl2va-only",
                "PLUGIN_INPUT_PORT": "18788",
            }
            old_term = signal.getsignal(signal.SIGTERM)
            old_int = signal.getsignal(signal.SIGINT)
            try:
                with (
                    mock.patch.dict(os.environ, env_patch, clear=False),
                    mock.patch.object(runner, "_COMFY_DIR", os.path.join(tmp, "comfy")),
                    mock.patch.object(runner, "_probe_gpu", return_value=("NVIDIA A100", 40960)),
                    mock.patch.object(runner, "_ensure_ffmpeg"),
                    mock.patch.object(runner, "_install_comfyui"),
                    mock.patch.object(runner, "_download_hf_asset", side_effect=fake_download),
                    mock.patch.object(runner, "_start_comfy_process", side_effect=lambda *a, **kw: started_comfy.append(1)),
                ):
                    rc = runner._run_colab_worker()
            finally:
                signal.signal(signal.SIGTERM, old_term)
                signal.signal(signal.SIGINT, old_int)
            self.assertEqual(rc, 1)
            self.assertEqual(len(downloaded), 1)
            self.assertEqual(started_comfy, [])
            with open(status_file, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            self.assertEqual(doc["state"], "failed")
            self.assertIn("cancelled", doc["message"])

        # Real SIGTERM during a blocking hf_hub_download subprocess aborts promptly.
        with tempfile.TemporaryDirectory() as tmp:
            status_file = os.path.join(tmp, "status.json")
            fake_pkg_dir = os.path.join(tmp, "fake_hf_pkg")
            marker_file = os.path.join(tmp, "download_started")
            os.makedirs(fake_pkg_dir, exist_ok=True)
            with open(os.path.join(fake_pkg_dir, "huggingface_hub.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "import os, time\n"
                    "def hf_hub_download(repo_id, filename, token=None, local_dir=None):\n"
                    "    open(os.environ['TEST_MARKER'], 'w').close()\n"
                    "    time.sleep(30)\n"
                )
            env_patch = {
                "PLUGIN_RUN_DIR": tmp,
                "PLUGIN_STATUS_FILE": status_file,
                "PLUGIN_INPUT_PRESET": "official-fl2va-only",
                "PLUGIN_INPUT_PORT": "18788",
                "PLUGIN_HF_TOKEN": "hf_env_only_secret",
                "PYTHONPATH": fake_pkg_dir + os.pathsep + os.environ.get("PYTHONPATH", ""),
                "TEST_MARKER": marker_file,
            }
            old_term = signal.getsignal(signal.SIGTERM)
            old_int = signal.getsignal(signal.SIGINT)
            pid = os.getpid()
            started_comfy = []

            def _send_term_when_downloading() -> None:
                for _ in range(50):
                    if os.path.exists(marker_file):
                        os.kill(pid, signal.SIGTERM)
                        return
                    time.sleep(0.05)

            watcher = threading.Thread(target=_send_term_when_downloading, daemon=True)
            t0 = time.monotonic()
            watcher.start()
            try:
                with (
                    mock.patch.dict(os.environ, env_patch, clear=False),
                    mock.patch.object(runner, "_COMFY_DIR", os.path.join(tmp, "comfy")),
                    mock.patch.object(runner, "_probe_gpu", return_value=("NVIDIA A100", 40960)),
                    mock.patch.object(runner, "_ensure_ffmpeg"),
                    mock.patch.object(runner, "_install_comfyui"),
                    mock.patch.object(runner, "_start_comfy_process", side_effect=lambda *a, **kw: started_comfy.append(1)),
                ):
                    rc = runner._run_colab_worker()
            finally:
                watcher.join(timeout=2.0)
                signal.signal(signal.SIGTERM, old_term)
                signal.signal(signal.SIGINT, old_int)
            self.assertLess(time.monotonic() - t0, 5.0)
            self.assertEqual(rc, 1)
            self.assertEqual(started_comfy, [])
            with open(status_file, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            self.assertEqual(doc["state"], "failed")
            self.assertIn("cancelled", doc["message"])


if __name__ == "__main__":
    unittest.main()
