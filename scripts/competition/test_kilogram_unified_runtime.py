"""Runtime smoke test for unified Kilogram image and frame-sampled video inference."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from kilogram_unified import KilogramUnified
from PIL import Image


def make_inputs(directory: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(20261209)
    array = rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)
    image_path = directory / "noise.png"
    Image.fromarray(array).save(image_path)

    video_path = directory / "noise.mp4"
    import cv2  # noqa: PLC0415

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (256, 256))
    for index in range(8):
        frame = array.copy()
        frame[:, :, 0] = (frame[:, :, 0] + index * 7) % 255
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return image_path, video_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-env", default="HF_TOKEN")
    args = parser.parse_args()

    import os  # noqa: PLC0415

    token = os.environ.get(args.token_env)
    with tempfile.TemporaryDirectory() as temporary:
        image_path, video_path = make_inputs(Path(temporary))
        system = KilogramUnified(token=token, device="cpu")
        image = system.predict_image(image_path)
        video = system.predict_video(video_path, max_frames=4)
        print(
            json.dumps(
                {
                    "image": {key: image[key] for key in ("verdict", "machine_score", "image_logit")},
                    "video": {key: video[key] for key in ("verdict", "mean_ai_score", "ai_frame_share")},
                    "frames": len(video["frames"]),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
