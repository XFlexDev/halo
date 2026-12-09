"""Upload the competition writeup to a Hugging Face Space."""

import argparse
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

DEFAULT_SPACE_REPO = "KreatixLabs/kilogram-halo-writeup"

SPACE_README = """---
title: Kilogram Halo Competition Writeup
emoji: 🔍
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---
"""

SPACE_APP = """from pathlib import Path

import gradio as gr

text = Path("writeup.md").read_text()
with gr.Blocks(title="Kilogram Halo Competition Writeup") as demo:
    gr.Markdown(text)

demo.launch()
"""


def publish_writeup(writeup_path: Path, repo_id: str, token: str | None, public: bool) -> str:
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="gradio", exist_ok=True, private=not public)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "README.md").write_text(SPACE_README)
        (root / "app.py").write_text(SPACE_APP)
        (root / "writeup.md").write_text(writeup_path.read_text())
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=root, path_in_repo="")
    api.update_repo_settings(repo_id=repo_id, repo_type="space", private=not public)
    visibility = "public" if public else "private"
    return f"https://huggingface.co/spaces/{repo_id} ({visibility})"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("writeup", type=Path)
    parser.add_argument("--repo", default=DEFAULT_SPACE_REPO)
    parser.add_argument("--token", default=None)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    print(publish_writeup(args.writeup, args.repo, args.token, args.public))


if __name__ == "__main__":
    main()
