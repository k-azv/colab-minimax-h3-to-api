from __future__ import annotations

from dataclasses import dataclass
import math

from .presets import PresetSpec

ALLOWED_MODELS = frozenset(
    {"MiniMax-H3", "MiniMax-H3-Max", "MiniMax-H3-Lite", "MiniMax-H3-Highspeed"}
)
ALLOWED_ASPECT_RATIOS = frozenset(
    {"", "adaptive", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9"}
)
RESOLUTION_TIERS: dict[str, tuple[int, int]] = {
    "480P": (480, 480 * 864),
    "768P": (768, 768 * 1344),
}
CANVAS_MULTIPLE = 32
FPS = 24
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3
MAX_TOTAL_REFS = 12
MIN_REF_VIDEO_FRAMES = 5
MAX_REF_VIDEO_TOTAL_DURATION_S = 15.0


class ValidationError(ValueError):
    """MiniMax Video V2 client validation error (HTTP 400 / business code 2013)."""

    def __init__(self, message: str, status_code: int = 400, biz_code: int = 2013):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.biz_code = biz_code


@dataclass(frozen=True)
class ParsedMediaRef:
    kind: str  # "image" | "video" | "audio"
    role: str  # "first_frame" | "last_frame" | "reference_image" | "reference_video" | "reference_audio"
    url: str


@dataclass(frozen=True)
class PreliminaryTaskSpec:
    model: str
    prompt: str
    partition: str  # "fl2va" | "ref2va"
    mode: str  # "text-to-video" | "first-frame" | "first-last-frame" | "omni-reference"
    resolution: str
    ratio: str
    duration: int
    frames: int
    steps: int
    media_refs: tuple[ParsedMediaRef, ...]


@dataclass(frozen=True)
class ResolvedMediaItem:
    kind: str
    role: str
    file_path: str
    mime: str
    filename: str
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    upload_id: str | None = None
    is_temp: bool = False


@dataclass(frozen=True)
class NormalizedTaskSpec:
    model: str
    prompt: str
    partition: str
    mode: str
    resolution: str
    ratio: str
    width: int
    height: int
    duration: int
    frames: int
    steps: int
    media_items: tuple[ResolvedMediaItem, ...]


def align_frame_count(n: int) -> int:
    value = max(5, int(n))
    while value % 17 != 5:
        value += 1
    return value


def adapt_canvas(width: float, height: float, short_edge: int, max_pixels: int) -> tuple[int, int]:
    """Scale preserving aspect ratio with short edge & area cap, 32-aligned."""
    if width <= 0 or height <= 0:
        raise ValidationError("media dimensions must be positive for adaptive aspect ratio")
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = short_edge * ratio, float(short_edge)
    else:
        nom_w, nom_h = float(short_edge), short_edge / ratio
    if nom_w * nom_h > max_pixels:
        scale = math.sqrt(max_pixels / (nom_w * nom_h))
        nom_w, nom_h = nom_w * scale, nom_h * scale
    return (
        max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
        max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
    )


def canvas_for_ratio(ratio: str, resolution: str) -> tuple[int, int]:
    short_edge, max_pixels = RESOLUTION_TIERS[resolution]
    w_part, h_part = ratio.split(":", 1)
    return adapt_canvas(float(w_part), float(h_part), short_edge, max_pixels)


def capability_summary(preset: PresetSpec) -> dict:
    modes: list[str] = []
    if preset.fl2va is not None:
        modes.extend(["text-to-video", "first-frame", "first-last-frame"])
    if preset.ref2va is not None:
        modes.append("omni-reference")
    return {
        "models": sorted(ALLOWED_MODELS),
        "resolutions": list(preset.supported_resolutions),
        "max_duration": preset.max_duration,
        "modes": modes,
        "partitions": list(preset.enabled_partitions()),
        "prompt_expansion": "disabled_only",
        "fps": FPS,
        "ref_limits": {
            "image": MAX_REF_IMAGES,
            "video": MAX_REF_VIDEOS,
            "audio": MAX_REF_AUDIOS,
            "total": MAX_TOTAL_REFS,
            "max_video_total_duration_s": MAX_REF_VIDEO_TOTAL_DURATION_S,
        },
    }


def _extract_url(item: dict, field: str) -> str:
    obj = item.get(field)
    if not isinstance(obj, dict) or not isinstance(obj.get("url"), str) or not obj["url"].strip():
        raise ValidationError(f"content item with type '{field[:-4]}_url' requires non-empty {field}.url")
    return obj["url"].strip()


def validate_video_v2_payload(payload: object, preset: PresetSpec) -> PreliminaryTaskSpec:
    if not isinstance(payload, dict):
        raise ValidationError("request body must be a JSON object")

    model = payload.get("model")
    if not isinstance(model, str) or model.strip() not in ALLOWED_MODELS:
        raise ValidationError(
            f"unsupported model {model!r}; allowed: {', '.join(sorted(ALLOWED_MODELS))}"
        )
    model = model.strip()

    extra = payload.get("extra")
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValidationError("extra must be an object")
        expansion = extra.get("prompt_expansion_mode")
        if expansion is not None:
            if not isinstance(expansion, str):
                raise ValidationError("extra.prompt_expansion_mode must be a string")
            exp_val = expansion.strip()
            if exp_val and exp_val != "disabled":
                raise ValidationError(
                    f"开源 MiniMax-H3 不支持提示词扩写 (prompt_expansion_mode={exp_val!r}); "
                    "please set prompt_expansion_mode to 'disabled' or omit it"
                )

    raw_resolution = payload.get("resolution")
    if raw_resolution is None or (isinstance(raw_resolution, str) and not raw_resolution.strip()):
        resolution = "768P" if "768P" in preset.supported_resolutions else preset.supported_resolutions[-1]
    elif isinstance(raw_resolution, str):
        resolution = raw_resolution.strip()
    else:
        raise ValidationError("resolution must be a string")
    if resolution not in preset.supported_resolutions:
        raise ValidationError(
            f"resolution {resolution!r} is not supported by active preset {preset.id!r}; "
            f"supported: {', '.join(preset.supported_resolutions)}"
        )

    raw_duration = payload.get("duration")
    if raw_duration is None:
        duration = 5
    elif isinstance(raw_duration, bool) or not isinstance(raw_duration, int):
        raise ValidationError(f"duration must be an integer between 4 and {preset.max_duration}")
    else:
        duration = raw_duration
    if duration < 4 or duration > preset.max_duration:
        raise ValidationError(
            f"duration {duration} out of range; must be between 4 and {preset.max_duration}"
        )

    raw_ratio = payload.get("ratio")
    if raw_ratio is None:
        ratio = ""
    elif isinstance(raw_ratio, str):
        ratio = raw_ratio.strip()
    else:
        raise ValidationError("ratio must be a string")
    if ratio not in ALLOWED_ASPECT_RATIOS:
        raise ValidationError(
            f"unsupported ratio {ratio!r}; allowed: adaptive, 16:9, 9:16, 1:1, 4:3, 3:4, 21:9"
        )

    raw_content = payload.get("content")
    if not isinstance(raw_content, list):
        raise ValidationError("content must be a list")

    texts: list[str] = []
    media_refs: list[ParsedMediaRef] = []
    for idx, item in enumerate(raw_content):
        if not isinstance(item, dict):
            raise ValidationError(f"content[{idx}] must be an object")
        item_type = item.get("type")
        if item_type == "text":
            txt = item.get("text")
            if not isinstance(txt, str):
                raise ValidationError(f"content[{idx}].text must be a string")
            if txt:
                texts.append(txt)
        elif item_type == "image_url":
            url = _extract_url(item, "image_url")
            role = (item.get("role") or "reference_image").strip() if isinstance(item.get("role") or "reference_image", str) else ""
            if role not in ("first_frame", "last_frame", "reference_image"):
                raise ValidationError(f"unsupported image role {role!r}")
            media_refs.append(ParsedMediaRef(kind="image", role=role, url=url))
        elif item_type == "video_url":
            url = _extract_url(item, "video_url")
            role = (item.get("role") or "reference_video").strip() if isinstance(item.get("role") or "reference_video", str) else ""
            if role != "reference_video":
                raise ValidationError(f"unsupported video role {role!r}")
            media_refs.append(ParsedMediaRef(kind="video", role=role, url=url))
        elif item_type == "audio_url":
            url = _extract_url(item, "audio_url")
            role = (item.get("role") or "reference_audio").strip() if isinstance(item.get("role") or "reference_audio", str) else ""
            if role != "reference_audio":
                raise ValidationError(f"unsupported audio role {role!r}")
            media_refs.append(ParsedMediaRef(kind="audio", role=role, url=url))
        else:
            raise ValidationError(f"unsupported content item type {item_type!r}")

    prompt = "\n".join(texts).strip()
    if not prompt and not media_refs:
        raise ValidationError("content must include a text prompt or at least one media input")

    first_frames = [m for m in media_refs if m.role == "first_frame"]
    last_frames = [m for m in media_refs if m.role == "last_frame"]
    ref_images = [m for m in media_refs if m.role == "reference_image"]
    ref_videos = [m for m in media_refs if m.role == "reference_video"]
    ref_audios = [m for m in media_refs if m.role == "reference_audio"]
    has_keyframe = bool(first_frames or last_frames)
    has_ref = bool(ref_images or ref_videos or ref_audios)

    if has_keyframe and has_ref:
        raise ValidationError("cannot mix first_frame/last_frame with reference_* inputs")
    if last_frames and not first_frames:
        raise ValidationError("last_frame requires first_frame")
    if len(first_frames) > 1:
        raise ValidationError("at most 1 first_frame is allowed")
    if len(last_frames) > 1:
        raise ValidationError("at most 1 last_frame is allowed")

    if has_ref:
        if len(ref_images) > MAX_REF_IMAGES:
            raise ValidationError(f"too many reference images ({len(ref_images)} > {MAX_REF_IMAGES})")
        if len(ref_videos) > MAX_REF_VIDEOS:
            raise ValidationError(f"too many reference videos ({len(ref_videos)} > {MAX_REF_VIDEOS})")
        if len(ref_audios) > MAX_REF_AUDIOS:
            raise ValidationError(f"too many reference audios ({len(ref_audios)} > {MAX_REF_AUDIOS})")
        total_refs = len(ref_images) + len(ref_videos) + len(ref_audios)
        if total_refs > MAX_TOTAL_REFS:
            raise ValidationError(f"too many reference items ({total_refs} > {MAX_TOTAL_REFS})")
        partition = "ref2va"
        mode = "omni-reference"
    elif last_frames:
        partition = "fl2va"
        mode = "first-last-frame"
    elif first_frames:
        partition = "fl2va"
        mode = "first-frame"
    else:
        partition = "fl2va"
        mode = "text-to-video"

    part_spec = preset.partition(partition)
    if part_spec is None:
        raise ValidationError(
            f"mode '{mode}' requires partition '{partition}', which is disabled in active preset {preset.id!r}"
        )

    if ratio in ("", "adaptive"):
        has_visual = any(m.kind in ("image", "video") for m in media_refs)
        if not has_visual:
            raise ValidationError("adaptive aspect ratio requires a first_frame or visual reference")

    frames = align_frame_count(round(duration * FPS))
    return PreliminaryTaskSpec(
        model=model,
        prompt=prompt,
        partition=partition,
        mode=mode,
        resolution=resolution,
        ratio=ratio,
        duration=duration,
        frames=frames,
        steps=part_spec.steps,
        media_refs=tuple(media_refs),
    )


def finalize_task_spec(
    prelim: PreliminaryTaskSpec,
    media_items: list[ResolvedMediaItem],
) -> NormalizedTaskSpec:
    # Validate reference videos (>= 5 frames at 24fps, total duration <= 15s)
    total_video_duration = 0.0
    for item in media_items:
        if item.kind != "video":
            continue
        if item.duration_s is None or not math.isfinite(item.duration_s) or item.duration_s <= 0:
            raise ValidationError("reference video duration could not be determined")
        frames_at_24fps = math.floor(item.duration_s * FPS + 1e-6)
        if frames_at_24fps < MIN_REF_VIDEO_FRAMES:
            raise ValidationError(
                f"reference video is too short ({frames_at_24fps} frames at 24fps; minimum {MIN_REF_VIDEO_FRAMES})"
            )
        total_video_duration += item.duration_s
    if total_video_duration > MAX_REF_VIDEO_TOTAL_DURATION_S + 1e-6:
        raise ValidationError(
            f"total reference video duration ({total_video_duration:.2f}s) exceeds {MAX_REF_VIDEO_TOTAL_DURATION_S:.0f}s limit"
        )

    if prelim.ratio in ("", "adaptive"):
        anchor: ResolvedMediaItem | None = None
        for role in ("first_frame", "reference_image", "reference_video"):
            for item in media_items:
                if item.role == role:
                    anchor = item
                    break
            if anchor is not None:
                break
        if anchor is None or not anchor.width or not anchor.height:
            raise ValidationError("adaptive aspect ratio requires a readable first_frame or visual reference")
        short_edge, max_pixels = RESOLUTION_TIERS[prelim.resolution]
        width, height = adapt_canvas(anchor.width, anchor.height, short_edge, max_pixels)
    else:
        width, height = canvas_for_ratio(prelim.ratio, prelim.resolution)

    return NormalizedTaskSpec(
        model=prelim.model,
        prompt=prelim.prompt,
        partition=prelim.partition,
        mode=prelim.mode,
        resolution=prelim.resolution,
        ratio=prelim.ratio or "adaptive",
        width=width,
        height=height,
        duration=prelim.duration,
        frames=prelim.frames,
        steps=prelim.steps,
        media_items=tuple(media_items),
    )
