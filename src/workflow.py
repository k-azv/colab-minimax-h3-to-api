from __future__ import annotations

from .capabilities import FPS, NormalizedTaskSpec
from .presets import PresetSpec


def build_comfy_workflow(
    spec: NormalizedTaskSpec,
    preset: PresetSpec,
    uploaded_names: dict[int, str],
    seed: int,
    filename_prefix: str = "minimax_h3/out",
) -> dict:
    """Build a ComfyUI API-format graph for MiniMax-H3 (T2VA / FL2VA / Ref2VA)."""
    part = preset.partition(spec.partition)
    if part is None:
        raise ValueError(f"partition '{spec.partition}' is not enabled in preset '{preset.id}'")

    graph: dict[str, dict] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": part.unet.comfy_name(),
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": preset.clip.comfy_name(),
                "type": "minimax",
                "device": "default",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": preset.video_vae.comfy_name()},
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": preset.audio_vae.comfy_name()},
        },
    }

    model_ref: list = ["1", 0]
    next_id = 5

    def add_node(class_type: str, inputs: dict) -> str:
        nonlocal next_id
        node_id = str(next_id)
        next_id += 1
        graph[node_id] = {"class_type": class_type, "inputs": inputs}
        return node_id

    for lora in part.loras:
        lora_id = add_node(
            "LoraLoaderModelOnly",
            {
                "model": model_ref,
                "lora_name": lora.comfy_name(),
                "strength_model": lora.strength,
            },
        )
        model_ref = [lora_id, 0]

    shift_id = add_node(
        "MiniMaxH3SigmaShift",
        {
            "model": model_ref,
            "shift_video": preset.sigma_shift_video,
            "shift_audio": preset.sigma_shift_audio,
        },
    )
    model_ref = [shift_id, 0]

    if spec.partition == "fl2va":
        h3_inputs: dict = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": spec.prompt,
            "width": spec.width,
            "height": spec.height,
            "length": spec.frames,
        }
        for idx, item in enumerate(spec.media_items):
            if item.role in ("first_frame", "last_frame"):
                img_id = add_node("LoadImage", {"image": uploaded_names[idx]})
                h3_inputs[item.role] = [img_id, 0]
        h3_id = add_node("MiniMaxH3ImageToVideo", h3_inputs)
    else:
        h3_inputs = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "audio_vae": ["4", 0],
            "prompt": spec.prompt,
            "width": spec.width,
            "height": spec.height,
            "length": spec.frames,
            "ref_image_size": "match",
        }
        img_idx = 0
        vid_idx = 0
        aud_idx = 0
        for idx, item in enumerate(spec.media_items):
            comfy_file = uploaded_names[idx]
            if item.role == "reference_image":
                node_id = add_node("LoadImage", {"image": comfy_file})
                h3_inputs[f"ref_images.ref_image_{img_idx}"] = [node_id, 0]
                img_idx += 1
            elif item.role == "reference_video":
                # Video frames only: do NOT wire ref_video_audios so standalone
                # reference_audio keeps exact <Audio 1> numbering matching Kurobako.
                load_vid_id = add_node("LoadVideo", {"file": comfy_file})
                comp_id = add_node("GetVideoComponents", {"video": [load_vid_id, 0]})
                h3_inputs[f"ref_videos.ref_video_{vid_idx}"] = [comp_id, 0]
                vid_idx += 1
            elif item.role == "reference_audio":
                node_id = add_node("LoadAudio", {"audio": comfy_file})
                h3_inputs[f"ref_audios.ref_audio_{aud_idx}"] = [node_id, 0]
                aud_idx += 1
        h3_id = add_node("MiniMaxH3ReferenceToVideo", h3_inputs)

    noise_id = add_node("RandomNoise", {"noise_seed": int(seed)})
    guider_id = add_node(
        "BasicGuider",
        {"model": model_ref, "conditioning": [h3_id, 0]},
    )
    sampler_id = add_node("KSamplerSelect", {"sampler_name": preset.sampler})
    sched_id = add_node(
        "BasicScheduler",
        {
            "model": model_ref,
            "scheduler": preset.scheduler,
            "steps": spec.steps,
            "denoise": 1.0,
        },
    )
    sample_id = add_node(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [sampler_id, 0],
            "sigmas": [sched_id, 0],
            "latent_image": [h3_id, 1],
        },
    )
    vdec_id = add_node("VAEDecode", {"samples": [sample_id, 0], "vae": ["3", 0]})
    adec_id = add_node("VAEDecodeAudio", {"samples": [sample_id, 0], "vae": ["4", 0]})
    create_id = add_node(
        "CreateVideo",
        {"images": [vdec_id, 0], "audio": [adec_id, 0], "fps": FPS},
    )
    add_node(
        "SaveVideo",
        {
            "video": [create_id, 0],
            "filename_prefix": filename_prefix,
            "format": "mp4",
            "codec": "h264",
        },
    )
    return graph
