"""Download the pinned AfroXLMR encoder for contextual restoration."""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "Davlan/afro-xlmr-base"
REVISION = "25f27299c247a6b73a767bd82d12444138b19337"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "afro-xlmr"


def download_model():
    snapshot_download(
        repo_id=REPO, revision=REVISION, local_dir=MODEL_DIR,
        allow_patterns=["*.json", "*.model", "*.safetensors"],
    )
    return MODEL_DIR


if __name__ == "__main__":
    print(f"Ready: {download_model()}")
