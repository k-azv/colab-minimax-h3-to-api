from __future__ import annotations

import os
import unittest

from src.capabilities import (
    ResolvedMediaItem,
    ValidationError,
    align_frame_count,
    canvas_for_ratio,
    finalize_task_spec,
    validate_video_v2_payload,
)
from src.presets import load_builtin_registry
from src.workflow import build_comfy_workflow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CapabilitiesAndWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.registry = load_builtin_registry(os.path.join(ROOT, "presets.json"))
        cls.full = cls.registry["official-full"]
        cls.fl2va_only = cls.registry["official-fl2va-only"]
        cls.anime_turbo = cls.registry["anime2d-turbo"]

    def test_canvas_and_frame_grid_alignment(self) -> None:
        self.assertEqual(canvas_for_ratio("16:9", "768P"), (1344, 768))
        self.assertEqual(canvas_for_ratio("9:16", "768P"), (768, 1344))
        self.assertEqual(canvas_for_ratio("16:9", "480P"), (864, 480))
        self.assertEqual(canvas_for_ratio("9:16", "480P"), (480, 864))
        for res in ("480P", "768P"):
            for ratio in ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9"):
                w, h = canvas_for_ratio(ratio, res)
                self.assertEqual(w % 32, 0)
                self.assertEqual(h % 32, 0)
        self.assertEqual(align_frame_count(5 * 24), 124)
        self.assertEqual(align_frame_count(8 * 24), 192)
        self.assertEqual(align_frame_count(10 * 24), 243)
        self.assertEqual(align_frame_count(15 * 24), 362)

    def test_strict_validation_rejections(self) -> None:
        bad_cases = [
            # Unsupported model
            {"model": "MiniMax-Hailuo-2.3", "content": [{"type": "text", "text": "hi"}], "resolution": "768P", "duration": 5, "ratio": "16:9"},
            # Prompt expansion enabled
            {"model": "MiniMax-H3-Max", "content": [{"type": "text", "text": "hi"}], "resolution": "768P", "duration": 5, "ratio": "16:9", "extra": {"prompt_expansion_mode": "balanced"}},
            # Unsupported 1080P / 2K
            {"model": "MiniMax-H3", "content": [{"type": "text", "text": "hi"}], "resolution": "1080P", "duration": 5, "ratio": "16:9"},
            {"model": "MiniMax-H3", "content": [{"type": "text", "text": "hi"}], "resolution": "2K", "duration": 5, "ratio": "16:9"},
            # Mixing keyframe + reference
            {
                "model": "MiniMax-H3",
                "content": [
                    {"type": "image_url", "image_url": {"url": "mm_file://a"}, "role": "first_frame"},
                    {"type": "image_url", "image_url": {"url": "mm_file://b"}, "role": "reference_image"},
                ],
                "resolution": "768P",
                "duration": 5,
                "ratio": "adaptive",
            },
            # last_frame without first_frame
            {
                "model": "MiniMax-H3",
                "content": [{"type": "image_url", "image_url": {"url": "mm_file://a"}, "role": "last_frame"}],
                "resolution": "768P",
                "duration": 5,
                "ratio": "adaptive",
            },
            # adaptive without media
            {"model": "MiniMax-H3", "content": [{"type": "text", "text": "hi"}], "resolution": "768P", "duration": 5, "ratio": "adaptive"},
            # Duration out of range / float
            {"model": "MiniMax-H3", "content": [{"type": "text", "text": "hi"}], "resolution": "768P", "duration": 3, "ratio": "16:9"},
            {"model": "MiniMax-H3", "content": [{"type": "text", "text": "hi"}], "resolution": "768P", "duration": 16, "ratio": "16:9"},
            {"model": "MiniMax-H3", "content": [{"type": "text", "text": "hi"}], "resolution": "768P", "duration": 5.5, "ratio": "16:9"},
        ]
        for payload in bad_cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError) as ctx:
                    validate_video_v2_payload(payload, self.full)
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertEqual(ctx.exception.biz_code, 2013)

        # Disabled Ref2VA partition rejected on official-fl2va-only.
        with self.assertRaises(ValidationError) as ctx:
            validate_video_v2_payload(
                {
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "<Picture 1> moves"},
                        {"type": "image_url", "image_url": {"url": "mm_file://a"}, "role": "reference_image"},
                    ],
                    "resolution": "768P",
                    "duration": 5,
                    "ratio": "adaptive",
                },
                self.fl2va_only,
            )
        self.assertIn("ref2va", ctx.exception.message)

    def test_ref_video_constraints_and_workflow_wiring(self) -> None:
        prelim = validate_video_v2_payload(
            {
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "<Picture 1> dances like <Video 1> to <Audio 1>"},
                    {"type": "image_url", "image_url": {"url": "mm_file://i1"}, "role": "reference_image"},
                    {"type": "video_url", "video_url": {"url": "mm_file://v1"}, "role": "reference_video"},
                    {"type": "audio_url", "audio_url": {"url": "mm_file://a1"}, "role": "reference_audio"},
                ],
                "resolution": "768P",
                "duration": 8,
                "ratio": "adaptive",
                "extra": {"prompt_expansion_mode": "disabled"},
            },
            self.anime_turbo,
        )

        # Short video (< 5 frames at 24fps) rejected.
        with self.assertRaises(ValidationError):
            finalize_task_spec(
                prelim,
                [
                    ResolvedMediaItem("image", "reference_image", "/tmp/i.png", "image/png", "i.png", 1280, 720),
                    ResolvedMediaItem("video", "reference_video", "/tmp/v.mp4", "video/mp4", "v.mp4", 1280, 720, duration_s=0.16),
                    ResolvedMediaItem("audio", "reference_audio", "/tmp/a.wav", "audio/wav", "a.wav", duration_s=2.0),
                ],
            )

        # Total video duration > 15s rejected.
        with self.assertRaises(ValidationError):
            finalize_task_spec(
                prelim,
                [
                    ResolvedMediaItem("image", "reference_image", "/tmp/i.png", "image/png", "i.png", 1280, 720),
                    ResolvedMediaItem("video", "reference_video", "/tmp/v.mp4", "video/mp4", "v.mp4", 1280, 720, duration_s=15.5),
                    ResolvedMediaItem("audio", "reference_audio", "/tmp/a.wav", "audio/wav", "a.wav", duration_s=2.0),
                ],
            )

        spec = finalize_task_spec(
            prelim,
            [
                ResolvedMediaItem("image", "reference_image", "/tmp/i.png", "image/png", "i.png", 1920, 1080),
                ResolvedMediaItem("video", "reference_video", "/tmp/v.mp4", "video/mp4", "v.mp4", 1280, 720, duration_s=3.0),
                ResolvedMediaItem("audio", "reference_audio", "/tmp/a.wav", "audio/wav", "a.wav", duration_s=2.0),
            ],
        )
        graph = build_comfy_workflow(
            spec,
            self.anime_turbo,
            uploaded_names={0: "img0.png", 1: "vid0.mp4", 2: "aud0.wav"},
            seed=12345,
        )
        ref_node = next(n for n in graph.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")
        ref_inputs = ref_node["inputs"]
        self.assertIn("ref_images.ref_image_0", ref_inputs)
        self.assertIn("ref_videos.ref_video_0", ref_inputs)
        self.assertIn("ref_audios.ref_audio_0", ref_inputs)
        # Video frames only: never wire ref_video_audios.
        self.assertFalse(any(k.startswith("ref_video_audios.") for k in ref_inputs))
        comp_node_id, comp_output_idx = ref_inputs["ref_videos.ref_video_0"]
        self.assertEqual(graph[comp_node_id]["class_type"], "GetVideoComponents")
        self.assertEqual(comp_output_idx, 0)
        self.assertTrue(any(n["class_type"] == "MiniMaxH3SigmaShift" for n in graph.values()))
        loras = [n["inputs"] for n in graph.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertEqual(len(loras), 2)
        self.assertAlmostEqual(loras[1]["strength_model"], 0.75)


if __name__ == "__main__":
    unittest.main()
