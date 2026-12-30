"""Train both restoration methods using only the official training split."""

from corpus import load_splits
from download_model import download_model, MODEL_DIR
from evaluate import evaluate
from restoration import ARTIFACTS, ContextEncoder, save_classical, train_classical, train_context_bank


def main():
    if not (MODEL_DIR / "model.safetensors").exists():
        download_model()
    splits, _ = load_splits()
    ARTIFACTS.mkdir(exist_ok=True)
    save_classical(train_classical(splits["train"]))
    train_context_bank(ContextEncoder(), splits["train"])
    print(evaluate().to_string())


if __name__ == "__main__":
    main()
