"""Upload the competition writeup to a static Hugging Face Space."""

import argparse
import html
import tempfile
from pathlib import Path

import mistune
from huggingface_hub import HfApi

DEFAULT_SPACE_REPO = "KreatixLabs/kilogram-halo-writeup"

SPACE_README = """---
title: Kilogram Halo Competition Writeup
emoji: 🔍
colorFrom: gray
colorTo: blue
sdk: static
pinned: false
---
"""

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    body {{ margin: 0; background: #f8fafc; color: #172033; font-family: Inter, ui-sans-serif, system-ui, sans-serif; line-height: 1.62; }}
    main {{ box-sizing: border-box; margin: 0 auto; max-width: 920px; padding: 48px 24px 80px; }}
    h1, h2 {{ line-height: 1.2; }}
    table {{ border-collapse: collapse; display: block; margin: 20px 0; overflow-x: auto; width: 100%; }}
    th, td {{ border-bottom: 1px solid #d8e0ea; padding: 8px 12px; text-align: left; white-space: nowrap; }}
    code, pre {{ background: #edf2f7; border-radius: 5px; }}
    code {{ padding: 1px 4px; }}
    pre {{ overflow-x: auto; padding: 14px; }}
    pre code {{ background: transparent; padding: 0; }}
    a {{ color: #1d4ed8; }}
  </style>
</head>
<body><main>
{body}
</main></body>
</html>
"""


def writeup_html(markdown_text: str, title: str) -> str:
    return HTML_TEMPLATE.format(title=html.escape(title), body=mistune.html(markdown_text))


def publish_writeup(writeup_path: Path, repo_id: str, token: str | None, public: bool) -> str:
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", exist_ok=True, private=not public)
    markdown_text = writeup_path.read_text()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "README.md").write_text(SPACE_README)
        (root / "index.html").write_text(writeup_html(markdown_text, "Kilogram Halo Competition Writeup"))
        (root / "writeup.md").write_text(markdown_text)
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
