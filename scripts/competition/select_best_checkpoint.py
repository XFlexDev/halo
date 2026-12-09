"""Select the best Halo checkpoint and copy it into one adapter directory."""

import argparse
import json
import re
import shutil
from pathlib import Path


def checkpoint_step(path: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    return int(match.group(1)) if match else -1


def read_best_checkpoint(checkpoints: list[Path]) -> str | None:
    for checkpoint in sorted(checkpoints, key=checkpoint_step, reverse=True):
        state_path = checkpoint / "trainer_state.json"
        if not state_path.exists():
            continue
        state = json.loads(state_path.read_text())
        best = state.get("best_model_checkpoint")
        if best:
            return str(best)
    return None


def select_checkpoint(root: Path) -> Path:
    checkpoints = sorted((path for path in root.iterdir() if checkpoint_step(path) >= 0), key=checkpoint_step)
    if not checkpoints:
        if (root / "adapter_config.json").exists() or (root / "config.json").exists():
            return root
        raise RuntimeError(f"{root} has no checkpoints or model files")
    best = read_best_checkpoint(checkpoints)
    if best:
        best_path = Path(best)
        if not best_path.is_absolute():
            best_path = root / best_path
        if best_path.exists():
            return best_path
    return checkpoints[-1]


def copy_checkpoint(source: Path, destination: Path, tokenizer_name: str | None) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for path in source.iterdir():
        if path.name.startswith(("optimizer", "scheduler", "rng_state", "scaler")):
            continue
        if path.is_dir():
            shutil.copytree(path, destination / path.name)
        else:
            shutil.copy2(path, destination / path.name)
    if tokenizer_name and not (destination / "tokenizer_config.json").exists():
        from transformers import AutoTokenizer  # noqa: PLC0415

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        tokenizer.save_pretrained(destination)
    metadata = {"selected_checkpoint": str(source)}
    (destination / "selected_checkpoint.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tokenizer", default=None)
    args = parser.parse_args()
    selected = select_checkpoint(args.root)
    copy_checkpoint(selected, args.destination, args.tokenizer)
    print(json.dumps({"selected_checkpoint": str(selected), "destination": str(args.destination)}, indent=2))


if __name__ == "__main__":
    main()
