"""Local CLIP embeddings and Whisper transcription."""

from io import BytesIO
from math import gcd
from pathlib import Path

import numpy as np
from PIL import Image
import soundfile as sf

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def fuse(vectors):
    available = [unit(vector) for vector in vectors if vector is not None]
    if not available:
        raise ValueError("At least one description or image is required.")
    return unit(np.mean(available, axis=0))


class ClipEncoder:
    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        path = MODELS / "clip"
        if not (path / "config.json").exists():
            raise RuntimeError("Download the models with python download_models.py.")
        torch.set_num_threads(4)
        self.torch = torch
        self.processor = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
        self.model = CLIPModel.from_pretrained(path, local_files_only=True).eval()

    def texts(self, texts):
        outputs = []
        for start in range(0, len(texts), 16):
            inputs = self.processor(
                text=texts[start:start + 16], padding=True, truncation=True, return_tensors="pt"
            )
            with self.torch.inference_mode():
                vectors = self.model.get_text_features(**inputs).numpy()
            outputs.extend(unit(vector) for vector in vectors)
        return outputs

    def images(self, images):
        outputs = []
        for start in range(0, len(images), 16):
            inputs = self.processor(images=images[start:start + 16], return_tensors="pt")
            with self.torch.inference_mode():
                vectors = self.model.get_image_features(**inputs).numpy()
            outputs.extend(unit(vector) for vector in vectors)
        return outputs


class WhisperTranscriber:
    def __init__(self):
        from transformers import pipeline

        path = MODELS / "whisper"
        if not (path / "config.json").exists():
            raise RuntimeError("Download the models with python download_models.py.")
        self.pipeline = pipeline("automatic-speech-recognition", model=str(path), device=-1)

    def transcribe(self, audio_bytes):
        from scipy.signal import resample_poly

        audio, rate = read_audio(audio_bytes)
        mono = audio.mean(axis=1)
        divisor = gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, rate // divisor).astype(np.float32)
        return self.pipeline({"raw": mono, "sampling_rate": 16000})["text"].strip()


def read_audio(audio_bytes):
    try:
        info = sf.info(BytesIO(audio_bytes))
        if not 0 < info.duration <= 30 or not 0 < info.channels <= 8:
            raise ValueError("Use an audio recording of up to 30 seconds.")
        return sf.read(BytesIO(audio_bytes), dtype="float32", always_2d=True)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Invalid audio: {error}") from error


def audio_as_wav(audio_bytes):
    audio, rate = read_audio(audio_bytes)
    output = BytesIO()
    sf.write(output, audio, rate, format="WAV", subtype="PCM_16")
    return output.getvalue()


def read_image(data):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("The image must be 25 megapixels or smaller.")
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("The image could not be decoded.") from error
