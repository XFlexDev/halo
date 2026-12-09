"""Run the Kilogram Halo training job on Modal."""

import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import modal

APP_NAME = "kilogram-halo-competition"
VOLUME_NAME = "kilogram-halo-work"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
REPO_REMOTE = "/data/halo"
DATASET_REMOTE = "/data/kilogram-ai-text"
OUTPUT_REMOTE = "/data/outputs"
CONFIG = "examples/classification/qwen3_5/clf-qwen3.5-9b-kilogram-text-lora.yaml"
BASE_MODEL = "Qwen/Qwen3.5-9B"


def modal_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "modal", *args], check=check, text=True, capture_output=True)


def remove_remote(path: str) -> None:
    modal_cli("volume", "rm", VOLUME_NAME, path, "--recursive", check=False)


def put_directory(local_path: Path, remote_path: str) -> None:
    result = modal_cli("volume", "put", VOLUME_NAME, str(local_path), remote_path, "--force")
    if result.stdout:
        print(result.stdout.strip())


def upload_repo(repo: Path) -> None:
    status = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True)
    if status.strip():
        raise RuntimeError(f"{repo} has uncommitted files; commit them before uploading so the run is recorded")
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", "HEAD"])
    with tempfile.TemporaryDirectory() as temporary:
        package = Path(temporary) / "halo"
        package.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
            source.extractall(package)
        remove_remote("/halo")
        put_directory(package, "/halo")


def upload_dataset(dataset: Path) -> None:
    if not (dataset / "dataset_dict.json").exists():
        raise RuntimeError(f"{dataset} is not a save_to_disk DatasetDict")
    remove_remote("/kilogram-ai-text")
    put_directory(dataset, "/kilogram-ai-text")


def job_shell(smoke: bool = False) -> str:
    if smoke:
        commands = f"""echo '== baseline smoke eval =='
  python scripts/competition/eval_ai_text_detector.py \\
    --model {BASE_MODEL} \\
    --dataset {DATASET_REMOTE} \\
    --split test \\
    --output {OUTPUT_REMOTE}/eval-base-smoke.json \\
    --batch-size 16 \\
    --max-length 1024 \\
    --max-rows 64
  echo '== training smoke =='
  python scripts/training/classification.py {CONFIG} \\
    --max_steps=5 \\
    --eval_strategy=no \\
    --save_strategy=no \\
    --output_dir=/data/outputs/smoke"""
    else:
        commands = f"""echo '== baseline eval =='
  python scripts/competition/eval_ai_text_detector.py \\
    --model {BASE_MODEL} \\
    --dataset {DATASET_REMOTE} \\
    --split test \\
    --output {OUTPUT_REMOTE}/eval-base.json \\
    --predictions {OUTPUT_REMOTE}/predictions-base.jsonl \\
    --batch-size 16 \\
    --max-length 1024
  echo '== training =='
  python scripts/training/classification.py {CONFIG}
  echo '== select best checkpoint =='
  python scripts/competition/select_best_checkpoint.py \\
    /data/outputs/kilogram-text-qwen3.5-9b-lora \\
    /data/outputs/final-adapter \\
    --tokenizer {BASE_MODEL}
  echo '== trained eval =='
  python scripts/competition/eval_ai_text_detector.py \\
    --model /data/outputs/final-adapter \\
    --dataset {DATASET_REMOTE} \\
    --split test \\
    --output {OUTPUT_REMOTE}/eval-trained.json \\
    --predictions {OUTPUT_REMOTE}/predictions-trained.jsonl \\
    --batch-size 16 \\
    --max-length 1024"""
    return f"""set -o pipefail
mkdir -p {OUTPUT_REMOTE} /data/hf
cd {REPO_REMOTE}
export PYTHONPATH={REPO_REMOTE}
export HF_HOME=/data/hf
export HF_DATASETS_CACHE=/data/hf/datasets
export TOKENIZERS_PARALLELISM=false
(
  set -e
  {commands}
) 2>&1 | tee {OUTPUT_REMOTE}/job.log
rc=${{PIPESTATUS[0]}}
echo "$rc" > {OUTPUT_REMOTE}/job.exit
exit "$rc"
"""


def launch(gpu: str, timeout_hours: float, smoke: bool) -> None:
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    remove_remote("/outputs")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    image = modal.Image.from_registry(IMAGE)
    sandbox = modal.Sandbox.create(
        "bash",
        "-lc",
        job_shell(smoke=smoke),
        app=app,
        image=image,
        gpu=gpu,
        volumes={"/data": volume},
        timeout=int(timeout_hours * 3600),
    )
    print(
        json.dumps({"sandbox_id": sandbox.object_id, "dashboard": sandbox.get_dashboard_url()}, indent=2), flush=True
    )


def status(sandbox_id: str) -> None:
    sandbox = modal.Sandbox.from_id(sandbox_id)
    state = sandbox.poll()
    print(json.dumps({"sandbox_id": sandbox_id, "state": str(state), "returncode": sandbox.returncode}, indent=2))


def download(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    result = modal_cli("volume", "get", VOLUME_NAME, "/outputs", str(destination), "--force")
    if result.stdout:
        print(result.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)

    upload = subparsers.add_parser("upload")
    upload.add_argument("--repo", type=Path, required=True)
    upload.add_argument("--dataset", type=Path, required=True)

    start = subparsers.add_parser("launch")
    start.add_argument("--gpu", default="H200")
    start.add_argument("--timeout-hours", type=float, default=8.0)
    start.add_argument("--smoke", action="store_true")

    check = subparsers.add_parser("status")
    check.add_argument("sandbox_id")

    pull = subparsers.add_parser("download")
    pull.add_argument("destination", type=Path)

    args = parser.parse_args()
    if args.action == "upload":
        upload_repo(args.repo)
        upload_dataset(args.dataset)
    elif args.action == "launch":
        launch(args.gpu, args.timeout_hours, args.smoke)
    elif args.action == "status":
        status(args.sandbox_id)
    elif args.action == "download":
        download(args.destination)


if __name__ == "__main__":
    main()
