# VibeVoice-ASR Cog Model

Cog wrapper for Microsoft's VibeVoice-ASR, a long-form speech recognition model that returns transcription text plus structured speaker and timestamp segments.

This project packages the Transformers-native `microsoft/VibeVoice-ASR-HF` checkpoint for Cog/Replicate deployment. It targets the original `microsoft/VibeVoice-ASR` model, while using the HF checkpoint because it includes the processor, tokenizer, chat template, and `VibeVoiceAsrForConditionalGeneration` support required by Transformers 5.x.

## Features

- Long-form audio transcription.
- Optional prompt/hotword context for domain terms, names, and acronyms.
- Timestamped segment output with speaker ids.
- Cog-compatible local inference and deployment configuration.

## Requirements

- NVIDIA GPU with CUDA support.
- [Cog](https://github.com/replicate/cog) installed locally.
- Enough disk space for the downloaded model weights.

Python dependencies are declared in `requirements.txt` and installed by Cog from `cog.yaml`.

## Model Weights

Weights are not committed to this repository. On first setup, `predict.py` downloads a pre-packed model archive from `WEIGHTS_URL` and extracts it into `checkpoints/`.

To download weights manually:

```bash
script/download-weights
```

The `checkpoints/`, `checkpoints.tmp/`, `weights/`, and model binary patterns are ignored by Git so large weight files are not accidentally published.

## Run Locally

Run the included sample audio:

```bash
cog predict -i audio=@tests/vibevoice_tts_german.wav
```

Run with context or hotwords:

```bash
cog predict \
  -i audio=@tests/vibevoice_tts_german.wav \
  -i prompt="About VibeVoice" \
  -i tokenizer_chunk_size=64000
```

Expected output should include `VibeVoice` in the transcription or raw output for the included fixture.

## Inputs

- `audio`: Audio file to transcribe.
- `prompt`: Optional context or hotwords to improve recognition. Default: empty string.
- `max_new_tokens`: Maximum generated text tokens. Default: `1024`.
- `tokenizer_chunk_size`: Audio tokenizer chunk size in samples. Default: `1440000`. Use `64000` when VRAM is tight or for quick local tests.

## Output

The predictor returns JSON with:

- `transcription`: Plain transcription text.
- `segments`: List of timestamped segments with `start`, `end`, `speaker`, and `text`.
- `raw_output`: Raw model output.
- `inference_time_seconds`: Runtime for the prediction after the model is loaded.

Example shape:

```json
{
  "transcription": "...",
  "segments": [
    {
      "start": 0.0,
      "end": 3.2,
      "speaker": 0,
      "text": "..."
    }
  ],
  "raw_output": "...",
  "inference_time_seconds": 12.345
}
```

## Validation

`fuzz.sh` starts `cog serve`, checks the generated API schema, and runs a semantic smoke test against the included fixture:

```bash
./fuzz.sh
```

## Repository Layout

- `predict.py`: Cog predictor and model loading logic.
- `cog.yaml`: Cog build and runtime configuration.
- `requirements.txt`: Python dependencies.
- `script/download-weights`: Helper for downloading model weights.
- `tests/vibevoice_tts_german.wav`: Small fixture for smoke tests.
- `REPLICATE_MODEL_CARD.md`: Replicate-facing model card content.

## Limitations

- CUDA is required by this wrapper.
- ASR quality depends on audio clarity, background noise, accents, and speaker overlap.
- Speaker ids are model-produced segment labels, not a full diarization pipeline with persistent speaker identity guarantees.
- Very long audio may require a higher `max_new_tokens` value and more inference time.

## License

Wrapper code is licensed under Apache-2.0. Upstream model weights are governed by the Microsoft VibeVoice-ASR license and model card.
