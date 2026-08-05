# M1 task 1 load spike: prove ai4bharat/indic-conformer-600m-multilingual transcribes one WAV without NeMo.
import sys

import soundfile as sf
import torch
from transformers import AutoModel

MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"


def main(wav_path: str) -> None:
    audio, sr = sf.read(wav_path, dtype="float32")
    assert sr == 16000 and audio.ndim == 1, f"expected 16 kHz mono, got {sr} Hz shape {audio.shape}"
    wav = torch.from_numpy(audio).unsqueeze(0)

    model = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True)

    print(f"audio: {wav_path} ({wav.shape[1] / 16000:.1f}s)")
    print(f"cuda: {torch.cuda.is_available()}")
    for strategy in ("ctc", "rnnt"):
        text = model(wav, "hi", strategy)
        print(f"[{strategy}] {text}")


if __name__ == "__main__":
    main(sys.argv[1])
