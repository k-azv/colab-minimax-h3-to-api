from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
import posixpath
import re

VALID_MODEL_DIRS = ("diffusion_models", "text_encoders", "vae", "loras")
VALID_RESOLUTIONS = ("480P", "768P")
_PRESET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_EXACT_INT_RE = re.compile(r"^[+-]?\d+$")


class PresetError(ValueError):
    """Raised when a preset definition, override, or asset path is invalid."""


@dataclass(frozen=True)
class AssetSpec:
    dest: str
    source: str

    def comfy_name(self) -> str:
        _, _, rest = self.dest.partition("/")
        return rest


@dataclass(frozen=True)
class LoraSpec:
    dest: str
    source: str
    strength: float = 1.0

    def comfy_name(self) -> str:
        _, _, rest = self.dest.partition("/")
        return rest


@dataclass(frozen=True)
class PartitionSpec:
    unet: AssetSpec
    steps: int
    loras: tuple[LoraSpec, ...] = ()


@dataclass(frozen=True)
class PresetSpec:
    id: str
    description: str
    supported_resolutions: tuple[str, ...]
    max_duration: int
    min_vram_mib: int
    sigma_shift_video: float
    sigma_shift_audio: float
    sampler: str
    scheduler: str
    clip: AssetSpec
    video_vae: AssetSpec
    audio_vae: AssetSpec
    fl2va: PartitionSpec | None = None
    ref2va: PartitionSpec | None = None

    def partition(self, name: str) -> PartitionSpec | None:
        if name == "fl2va":
            return self.fl2va
        if name == "ref2va":
            return self.ref2va
        return None

    def enabled_partitions(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.fl2va is not None:
            out.append("fl2va")
        if self.ref2va is not None:
            out.append("ref2va")
        return tuple(out)

    def all_assets(self) -> list[AssetSpec]:
        seen: dict[str, AssetSpec] = {}
        candidates: list[AssetSpec] = [self.clip, self.video_vae, self.audio_vae]
        for part in (self.fl2va, self.ref2va):
            if part is None:
                continue
            candidates.append(part.unet)
            for lora in part.loras:
                candidates.append(AssetSpec(dest=lora.dest, source=lora.source))
        for asset in candidates:
            existing = seen.get(asset.dest)
            if existing is not None:
                if existing.source != asset.source:
                    raise PresetError(
                        f"Conflicting asset sources for dest '{asset.dest}': "
                        f"{existing.source!r} vs {asset.source!r}"
                    )
                continue
            seen[asset.dest] = asset
        return list(seen.values())


def parse_exact_int(raw: str, name: str, min_val: int, max_val: int) -> int:
    text = str(raw).strip()
    if not _EXACT_INT_RE.match(text):
        raise PresetError(f"{name} must be an integer between {min_val} and {max_val}, got {raw!r}")
    value = int(text, 10)
    if value < min_val or value > max_val:
        raise PresetError(f"{name} must be between {min_val} and {max_val}, got {value}")
    return value


def validate_relative_path(rel: str, label: str) -> str:
    if not isinstance(rel, str):
        raise PresetError(f"{label} must be a string")
    text = rel.strip()
    if not text or "\x00" in text or "\\" in text:
        raise PresetError(f"{label} is empty or contains invalid characters")
    if text.startswith("/") or text.endswith("/"):
        raise PresetError(f"{label} must be a relative path without leading/trailing slash: {text!r}")
    parts = text.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise PresetError(f"{label} contains forbidden path segment: {text!r}")
    return "/".join(parts)


def validate_models_dest(dest: str) -> str:
    clean = validate_relative_path(dest, "asset dest")
    top, _, rest = clean.partition("/")
    if top not in VALID_MODEL_DIRS or not rest:
        raise PresetError(
            f"asset dest must start with one of {', '.join(VALID_MODEL_DIRS)}: {dest!r}"
        )
    return clean


def parse_asset_source(source: str) -> tuple[str, dict[str, str]]:
    if not isinstance(source, str) or not source.strip():
        raise PresetError("asset source must be a non-empty string")
    text = source.strip()
    if text.startswith("hf://"):
        body = text[len("hf://"):]
        parts = body.split("/")
        if len(parts) < 3:
            raise PresetError(f"hf:// source must be hf://<owner>/<repo>/<filename>: {text!r}")
        owner, repo = parts[0], parts[1]
        if not _REPO_SEGMENT_RE.match(owner) or not _REPO_SEGMENT_RE.match(repo):
            raise PresetError(f"invalid Hugging Face repo id in {text!r}")
        filename = validate_relative_path("/".join(parts[2:]), "hf:// filename")
        return "hf", {"repo_id": f"{owner}/{repo}", "filename": filename}
    if text.startswith("drive://"):
        rel = validate_relative_path(text[len("drive://"):], "drive:// path")
        return "drive", {"rel_path": rel}
    raise PresetError(f"unsupported asset source scheme (expected hf:// or drive://): {text!r}")


def resolve_drive_path(drive_dir: str, rel_path: str) -> str:
    if not drive_dir or not drive_dir.strip():
        raise PresetError(
            "Google Drive is not connected (PLUGIN_DRIVE_DIR is unset). "
            "Enable Google Drive in the run form to use drive:// weights or drive_preset_path."
        )
    clean_rel = validate_relative_path(rel_path, "Drive relative path")
    root = os.path.realpath(drive_dir.strip())
    candidate = os.path.realpath(os.path.join(root, *clean_rel.split("/")))
    try:
        common = os.path.commonpath([root, candidate])
    except ValueError as exc:
        raise PresetError(f"Drive path escapes mount root: {clean_rel!r}") from exc
    if common != root or candidate == root:
        raise PresetError(f"Drive path escapes mount root: {clean_rel!r}")
    return candidate


def _require_finite_float(value: object, label: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PresetError(f"{label} must be a number")
    num = float(value)
    if not math.isfinite(num) or num < low or num > high:
        raise PresetError(f"{label} must be between {low} and {high}, got {num}")
    return num


def _require_positive_int(value: object, label: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PresetError(f"{label} must be an integer")
    if value < low or value > high:
        raise PresetError(f"{label} must be between {low} and {high}, got {value}")
    return value


def _parse_asset(raw: object, label: str) -> AssetSpec:
    if not isinstance(raw, dict):
        raise PresetError(f"{label} must be an object with 'dest' and 'source'")
    dest = validate_models_dest(raw.get("dest", ""))
    source = raw.get("source", "")
    parse_asset_source(source)
    return AssetSpec(dest=dest, source=source.strip())


def _parse_lora(raw: object, label: str) -> LoraSpec:
    asset = _parse_asset(raw, label)
    if not asset.dest.startswith("loras/"):
        raise PresetError(f"{label} dest must be under loras/: {asset.dest!r}")
    strength = _require_finite_float(raw.get("strength", 1.0), f"{label}.strength", -10.0, 10.0)
    return LoraSpec(dest=asset.dest, source=asset.source, strength=strength)


def _parse_partition(raw: object, name: str) -> PartitionSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise PresetError(f"partitions.{name} must be an object")
    if raw.get("enabled", True) is False:
        return None
    if not isinstance(raw.get("enabled", True), bool):
        raise PresetError(f"partitions.{name}.enabled must be a boolean")
    unet = _parse_asset(raw.get("unet"), f"partitions.{name}.unet")
    if not unet.dest.startswith("diffusion_models/"):
        raise PresetError(f"partitions.{name}.unet.dest must be under diffusion_models/")
    steps = _require_positive_int(raw.get("steps", 20), f"partitions.{name}.steps", 1, 50)
    raw_loras = raw.get("loras", [])
    if not isinstance(raw_loras, list):
        raise PresetError(f"partitions.{name}.loras must be a list")
    loras = tuple(_parse_lora(item, f"partitions.{name}.loras[{i}]") for i, item in enumerate(raw_loras))
    return PartitionSpec(unet=unet, steps=steps, loras=loras)


def parse_preset_dict(raw: object) -> PresetSpec:
    if not isinstance(raw, dict):
        raise PresetError("preset must be a JSON object")
    preset_id = raw.get("id")
    if not isinstance(preset_id, str) or not _PRESET_ID_RE.match(preset_id):
        raise PresetError(f"invalid preset id: {preset_id!r}")
    description = str(raw.get("description", "")).strip()
    raw_res = raw.get("supported_resolutions", ["480P", "768P"])
    if not isinstance(raw_res, list) or not raw_res:
        raise PresetError("supported_resolutions must be a non-empty list")
    resolutions: list[str] = []
    for item in raw_res:
        if not isinstance(item, str) or item not in VALID_RESOLUTIONS:
            raise PresetError(f"unsupported resolution in preset {preset_id!r}: {item!r}")
        if item not in resolutions:
            resolutions.append(item)
    max_duration = _require_positive_int(raw.get("max_duration", 15), "max_duration", 4, 15)
    min_vram_mib = _require_positive_int(raw.get("min_vram_mib", 20000), "min_vram_mib", 0, 1000000)
    sigma = raw.get("sigma_shift") or {}
    if not isinstance(sigma, dict):
        raise PresetError("sigma_shift must be an object")
    shift_video = _require_finite_float(sigma.get("video", 12.0), "sigma_shift.video", 0.01, 100.0)
    shift_audio = _require_finite_float(sigma.get("audio", 3.0), "sigma_shift.audio", 0.01, 100.0)
    sampler = str(raw.get("sampler", "res_multistep")).strip() or "res_multistep"
    scheduler = str(raw.get("scheduler", "simple")).strip() or "simple"

    shared = raw.get("shared_assets")
    if not isinstance(shared, dict):
        raise PresetError("shared_assets must be an object with clip, video_vae, and audio_vae")
    clip = _parse_asset(shared.get("clip"), "shared_assets.clip")
    video_vae = _parse_asset(shared.get("video_vae"), "shared_assets.video_vae")
    audio_vae = _parse_asset(shared.get("audio_vae"), "shared_assets.audio_vae")

    parts = raw.get("partitions")
    if not isinstance(parts, dict):
        raise PresetError("partitions must be an object")
    fl2va = _parse_partition(parts.get("fl2va"), "fl2va")
    ref2va = _parse_partition(parts.get("ref2va"), "ref2va")
    if fl2va is None and ref2va is None:
        raise PresetError(f"preset {preset_id!r} must enable at least one of fl2va or ref2va")

    preset = PresetSpec(
        id=preset_id,
        description=description,
        supported_resolutions=tuple(resolutions),
        max_duration=max_duration,
        min_vram_mib=min_vram_mib,
        sigma_shift_video=shift_video,
        sigma_shift_audio=shift_audio,
        sampler=sampler,
        scheduler=scheduler,
        clip=clip,
        video_vae=video_vae,
        audio_vae=audio_vae,
        fl2va=fl2va,
        ref2va=ref2va,
    )
    preset.all_assets()
    return preset


def load_builtin_registry(presets_json_path: str | None = None) -> tuple[str, dict[str, PresetSpec]]:
    embedded = globals().get("EMBEDDED_PRESETS_JSON")
    if presets_json_path is None and isinstance(embedded, str):
        data = json.loads(embedded)
    else:
        if presets_json_path is None:
            presets_json_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "presets.json",
            )
        with open(presets_json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("presets"), list) or not data["presets"]:
        raise PresetError("presets registry must contain a non-empty 'presets' list")
    registry: dict[str, PresetSpec] = {}
    for raw in data["presets"]:
        spec = parse_preset_dict(raw)
        if spec.id in registry:
            raise PresetError(f"duplicate preset id in registry: {spec.id!r}")
        registry[spec.id] = spec
    default_id = str(data.get("default_preset", "")).strip()
    if default_id not in registry:
        raise PresetError(f"default_preset {default_id!r} not found in registry")
    return default_id, registry


def load_drive_preset(drive_dir: str, rel_path: str) -> PresetSpec:
    resolved = resolve_drive_path(drive_dir, rel_path)
    if not os.path.isfile(resolved):
        raise PresetError(f"Drive preset file not found: {resolved}")
    try:
        with open(resolved, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise PresetError(f"Drive preset JSON is invalid ({rel_path}): {exc}") from exc
    return parse_preset_dict(data)


def parse_extra_lora(spec: str, existing_dests: dict[str, str] | None = None) -> LoraSpec:
    parts = [p.strip() for p in spec.strip().split("::")]
    if not parts or not parts[0]:
        raise PresetError(f"invalid extra_lora syntax: {spec!r}")
    scheme = parts[0]
    strength = 1.0
    if scheme == "drive":
        if len(parts) not in (2, 3):
            raise PresetError("extra_lora drive format must be drive::rel/path/to/lora.safetensors[::strength]")
        rel = validate_relative_path(parts[1], "extra_lora drive path")
        if len(parts) == 3 and parts[2]:
            strength = _parse_strength_text(parts[2])
        source = f"drive://{rel}"
        basename = posixpath.basename(rel)
    elif scheme == "hf":
        if len(parts) not in (3, 4):
            raise PresetError("extra_lora hf format must be hf::owner/repo::filename[::strength]")
        repo_parts = parts[1].split("/")
        if len(repo_parts) != 2 or not all(_REPO_SEGMENT_RE.match(p) for p in repo_parts):
            raise PresetError(f"invalid Hugging Face repo id in extra_lora: {parts[1]!r}")
        filename = validate_relative_path(parts[2], "extra_lora hf filename")
        if len(parts) == 4 and parts[3]:
            strength = _parse_strength_text(parts[3])
        source = f"hf://{parts[1]}/{filename}"
        basename = posixpath.basename(filename)
    else:
        raise PresetError(f"extra_lora must start with 'drive::' or 'hf::', got {spec!r}")

    if not basename or basename in (".", ".."):
        raise PresetError(f"invalid LoRA filename in extra_lora: {spec!r}")
    dest = f"loras/{basename}"
    if existing_dests and dest in existing_dests and existing_dests[dest] != source:
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:8]
        dest = f"loras/extra_{digest}_{basename}"
    return LoraSpec(dest=dest, source=source, strength=strength)


def _parse_strength_text(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise PresetError(f"extra_lora strength must be a number, got {raw!r}") from exc
    return _require_finite_float(value, "extra_lora strength", -10.0, 10.0)


def apply_preset_overrides(
    preset: PresetSpec,
    extra_lora_raw: str = "",
    steps_override: int = 0,
) -> PresetSpec:
    existing_dests = {a.dest: a.source for a in preset.all_assets()}
    extra_lora: LoraSpec | None = None
    if extra_lora_raw and extra_lora_raw.strip():
        extra_lora = parse_extra_lora(extra_lora_raw, existing_dests=existing_dests)

    def update_part(part: PartitionSpec | None) -> PartitionSpec | None:
        if part is None:
            return None
        new_steps = steps_override if steps_override > 0 else part.steps
        new_loras = part.loras + ((extra_lora,) if extra_lora is not None else ())
        return replace(part, steps=new_steps, loras=new_loras)

    updated = replace(
        preset,
        fl2va=update_part(preset.fl2va),
        ref2va=update_part(preset.ref2va),
    )
    updated.all_assets()
    return updated


def resolve_active_preset(
    preset_id: str = "",
    drive_preset_path: str = "",
    drive_dir: str = "",
    extra_lora_raw: str = "",
    steps_override: int = 0,
    presets_json_path: str | None = None,
) -> PresetSpec:
    if drive_preset_path and drive_preset_path.strip():
        base = load_drive_preset(drive_dir, drive_preset_path.strip())
    else:
        default_id, registry = load_builtin_registry(presets_json_path)
        chosen = preset_id.strip() or default_id
        if chosen not in registry:
            raise PresetError(
                f"unknown preset {chosen!r}; available: {', '.join(registry.keys())}"
            )
        base = registry[chosen]

    active = apply_preset_overrides(
        base,
        extra_lora_raw=extra_lora_raw,
        steps_override=steps_override,
    )
    for asset in active.all_assets():
        scheme, info = parse_asset_source(asset.source)
        if scheme == "drive":
            resolve_drive_path(drive_dir, info["rel_path"])
    return active
