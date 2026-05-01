from __future__ import annotations

import os
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path as SysPath
from typing import Any

import torch
from cog import BasePredictor, Input, Path
from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration

# User requested microsoft/VibeVoice-ASR. The HF-native Transformers checkpoint is
# microsoft/VibeVoice-ASR-HF, which contains the processor/tokenizer files and the
# VibeVoiceAsrForConditionalGeneration architecture used by Transformers >= 5.3.
UPSTREAM_MODEL_ID = "microsoft/VibeVoice-ASR"
MODEL_ID = "microsoft/VibeVoice-ASR-HF"
MODEL_CACHE = "checkpoints"
WEIGHTS_URL = "https://weights.replicate.delivery/default/microsoft/VibeVoice-ASR/model.tar"


def _safe_extract(tar: tarfile.TarFile, dest: SysPath) -> None:
    dest_resolved = dest.resolve()
    for member in tar.getmembers():
        member_path = (dest / member.name).resolve()
        if not str(member_path).startswith(str(dest_resolved)):
            raise RuntimeError(f"Refusing to extract unsafe tar member: {member.name}")
    tar.extractall(dest)


def download_weights() -> None:
    start = time.time()
    dest = SysPath(MODEL_CACHE)
    tmp_dest = SysPath(f"{MODEL_CACHE}.tmp")
    tar_path = SysPath("/tmp/vibevoice-asr-model.tar")

    if tmp_dest.exists():
        shutil.rmtree(tmp_dest)
    tmp_dest.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {UPSTREAM_MODEL_ID} weights from {WEIGHTS_URL}...")
    try:
        with urllib.request.urlopen(WEIGHTS_URL) as response, tar_path.open("wb") as output:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            last_log = 0
            while True:
                chunk = response.read(16 * 1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_log >= 1024 * 1024 * 1024:
                    if total:
                        print(f"Downloaded {downloaded / 1024**3:.1f} / {total / 1024**3:.1f} GiB")
                    else:
                        print(f"Downloaded {downloaded / 1024**3:.1f} GiB")
                    last_log = downloaded

        print(f"Extracting weights to {dest}...")
        with tarfile.open(tar_path) as tar:
            _safe_extract(tar, tmp_dest)

        if dest.exists():
            shutil.rmtree(dest)
        tmp_dest.rename(dest)
        print(f"Weight download and extraction took {time.time() - start:.2f}s")
    finally:
        tar_path.unlink(missing_ok=True)
        if tmp_dest.exists():
            shutil.rmtree(tmp_dest)


def _segments_to_serializable(segments: Any) -> list[dict[str, Any]]:
    if not isinstance(segments, list):
        return []
    out: list[dict[str, Any]] = []
    for item in segments:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "start": float(item.get("Start", item.get("start", 0.0)) or 0.0),
                "end": float(item.get("End", item.get("end", 0.0)) or 0.0),
                "speaker": int(item.get("Speaker", item.get("speaker", 0)) or 0),
                "text": str(item.get("Content", item.get("text", ""))),
            }
        )
    return out


class Predictor(BasePredictor):
    def setup(self) -> None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if not SysPath(MODEL_CACHE, "config.json").exists():
            download_weights()

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for VibeVoice-ASR")

        self.device = torch.device("cuda")
        print("Loading processor...")
        self.processor = AutoProcessor.from_pretrained(MODEL_CACHE)
        print("Loading VibeVoice ASR model...")
        self.model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
            MODEL_CACHE,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
        )
        self.model.eval()
        print(f"Model loaded on {self.model.device} with dtype {self.model.dtype}")

    @torch.inference_mode()
    def predict(
        self,
        audio: Path = Input(description="Audio file to transcribe."),
        prompt: str = Input(
            description="Optional context or hotwords to improve recognition.",
            default="",
        ),
        max_new_tokens: int = Input(
            description="Maximum generated text tokens.",
            default=1024,
            ge=64,
            le=8192,
        ),
        tokenizer_chunk_size: int = Input(
            description="Audio tokenizer chunk size in samples. Use 64000 if VRAM is tight.",
            default=1440000,
            ge=64000,
            le=1440000,
        ),
    ) -> dict[str, Any]:
        start = time.time()
        audio_path = str(audio)
        if not isinstance(prompt, str):
            prompt = ""
        if not isinstance(max_new_tokens, int):
            max_new_tokens = 1024
        if not isinstance(tokenizer_chunk_size, int):
            tokenizer_chunk_size = 1440000
        context = prompt.strip() or None

        inputs = self.processor.apply_transcription_request(
            audio=audio_path,
            prompt=context,
        ).to(self.model.device, self.model.dtype)

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            acoustic_tokenizer_chunk_size=tokenizer_chunk_size,
        )
        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]

        raw_output = self.processor.decode(generated_ids)[0]
        parsed = self.processor.decode(generated_ids, return_format="parsed")[0]
        transcription = self.processor.decode(generated_ids, return_format="transcription_only")[0]
        segments = _segments_to_serializable(parsed)

        return {
            "transcription": transcription,
            "segments": segments,
            "raw_output": raw_output,
            "inference_time_seconds": round(time.time() - start, 3),
        }
