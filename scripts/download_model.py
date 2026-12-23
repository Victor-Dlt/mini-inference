"""Download Qwen2.5-0.5B (config, tokenizer, weights) into models/."""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "Qwen/Qwen2.5-0.5B"
TARGET = Path(__file__).resolve().parent.parent / "models" / "Qwen2.5-0.5B"


def main() -> None:
    snapshot_download(REPO_ID, local_dir=TARGET, allow_patterns=["*.json", "*.safetensors"])
    print(f"Model downloaded to {TARGET}")


if __name__ == "__main__":
    main()
