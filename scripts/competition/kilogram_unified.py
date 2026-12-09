"""Unified Kilogram inference across text, image and frame-sampled video."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from peft import AutoPeftModelForSequenceClassification
from PIL import Image
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def record_pad_token_id(config, token_id: int) -> None:
    levels = [config]
    get_text_config = getattr(config, "get_text_config", None)
    if get_text_config is not None:
        text_config = get_text_config()
        if text_config is not config:
            levels.append(text_config)
    for level in levels:
        level.pad_token_id = token_id


def machine_class_index(config) -> int:
    label2id = getattr(config, "label2id", {}) or {}
    for key in ("1", "machine", "machine-generated", "ai"):
        if key in label2id:
            return int(label2id[key])
    return 1


def load_image_module(repo_id: str, revision: str | None, token: str | None):
    path = hf_hub_download(repo_id=repo_id, revision=revision, filename="inference.py", token=token)
    spec = importlib.util.spec_from_file_location("kilogram_photo_inference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aggregate_frame_scores(frame_results: list[dict]) -> dict:
    scores = np.asarray(
        [row.get("model_score_ai", row.get("machine_score")) for row in frame_results], dtype=np.float64
    )
    ai_share = float((scores >= 0.5).mean())
    mean_score = float(scores.mean())
    max_score = float(scores.max())
    if ai_share >= 0.3 or mean_score >= 0.5:
        verdict = "AI"
    elif max_score < 0.5 and mean_score < 0.2:
        verdict = "No AI"
    else:
        verdict = "Unsure"
    return {
        "verdict": verdict,
        "mean_ai_score": mean_score,
        "max_ai_score": max_score,
        "ai_frame_share": ai_share,
        "frames_scored": int(len(scores)),
        "aggregation": "unvalidated frame heuristic: AI when mean>=0.5 or at least 30% of frames score >=0.5",
    }


def sampled_video_frames(path: Path, max_frames: int) -> list[tuple[int, float, Image.Image]]:
    try:
        cv2 = importlib.import_module("cv2")
    except ImportError as error:
        raise RuntimeError("video scoring requires opencv-python") from error

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if frame_count <= 0:
        capture.release()
        raise ValueError(f"video has no frames: {path}")
    indices = sorted(set(np.linspace(0, frame_count - 1, min(max_frames, frame_count)).astype(int)))
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp = float(index / fps) if fps > 0 else None
        frames.append((int(index), timestamp, Image.fromarray(rgb)))
    capture.release()
    if not frames:
        raise ValueError(f"no frames could be decoded from: {path}")
    return frames


class KilogramUnified:
    def __init__(
        self,
        *,
        text_model: str | None = None,
        image_repo: str = "KreatixLabs/kilogram",
        image_revision: str | None = None,
        token: str | None = None,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.text_model = None
        self.tokenizer = None
        if text_model:
            self.tokenizer = AutoTokenizer.from_pretrained(text_model)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            try:
                self.text_model = AutoPeftModelForSequenceClassification.from_pretrained(text_model).to(self.device)
            except Exception:
                self.text_model = AutoModelForSequenceClassification.from_pretrained(text_model).to(self.device)
            record_pad_token_id(self.text_model.config, self.tokenizer.pad_token_id)
            self.text_model.eval()
        self.image_repo = image_repo
        self.image_revision = image_revision
        self.token = token
        self._image_predictor = None

    @property
    def image_predictor(self):
        if self._image_predictor is None:
            module = load_image_module(self.image_repo, self.image_revision, self.token)
            self._image_predictor = module.KilogramPhotoV5Predictor.from_pretrained(
                repo_id=self.image_repo,
                revision=self.image_revision,
                token=self.token,
                device=str(self.device),
            )
        return self._image_predictor

    @torch.inference_mode()
    def predict_text(self, text: str, max_length: int = 2048) -> dict:
        if self.text_model is None:
            raise RuntimeError("no text model was loaded")
        encoded = self.tokenizer([text], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        logits = self.text_model(**encoded).logits.float()
        probabilities = torch.softmax(logits, dim=-1)[0]
        index = machine_class_index(self.text_model.config)
        score = float(probabilities[index].cpu())
        return {
            "modality": "text",
            "machine_score": score,
            "verdict": "AI" if score >= 0.5 else "No AI",
            "threshold": 0.5,
        }

    def predict_image(self, image: str | Path | Image.Image) -> dict:
        record, _ = self.image_predictor.predict(image, return_heatmap=False)
        return {
            "modality": "image",
            "verdict": record["verdict"],
            "machine_score": record["model_score_ai"],
            "image_logit": record["image_logit"],
            "local_edit_score": record["local_edit_score"],
            "fused_margin": record["fused_margin"],
        }

    def predict_video(self, video: str | Path, max_frames: int = 16) -> dict:
        frames = []
        for frame_index, timestamp, image in sampled_video_frames(Path(video), max_frames):
            record = self.predict_image(image)
            record["frame_index"] = frame_index
            record["timestamp_seconds"] = timestamp
            frames.append(record)
        result = aggregate_frame_scores(frames)
        result.update({"modality": "video", "frames": frames})
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-model", default=None)
    parser.add_argument("--image-repo", default="KreatixLabs/kilogram")
    parser.add_argument("--image-revision", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-frames", type=int, default=16)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", default=None)
    inputs.add_argument("--image", type=Path, default=None)
    inputs.add_argument("--video", type=Path, default=None)
    args = parser.parse_args()

    system = KilogramUnified(
        text_model=args.text_model,
        image_repo=args.image_repo,
        image_revision=args.image_revision,
        token=args.token,
        device=args.device,
    )
    if args.text is not None:
        result = system.predict_text(args.text)
    elif args.image is not None:
        result = system.predict_image(args.image)
    else:
        result = system.predict_video(args.video, max_frames=args.max_frames)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
