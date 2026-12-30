"""Download the pinned CLIP and Whisper weights into the local models folder."""

from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = {
    "clip": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
    "whisper": ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"),
}
ROOT = Path(__file__).resolve().parent / "models"


def download_models():
    for name, (repo, revision) in MODELS.items():
        snapshot_download(
            repo_id=repo, revision=revision, local_dir=ROOT / name,
            allow_patterns=["*.json", "*.txt"] + (
                ["pytorch_model.bin"] if name == "clip" else ["*.safetensors"]
            ),
        )
        print(f"Ready: {name}")


if __name__ == "__main__":
    download_models()
