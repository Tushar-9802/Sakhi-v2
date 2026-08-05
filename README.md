# Sakhi-v2

Open, offline, clinically-safe Hindi ASR for frontline health workers.

Sakhi-v2 is the ASR-research successor to [Sakhi](https://github.com/Tushar-9802/Sakhi),
an offline Hindi voice-to-form tool for ASHA community health workers. v1 showed
that the binding problem is speech recognition on *entity-dense clinical* Hindi —
blood-pressure readings, doses, drug and vaccine names — where both open
(Whisper, IndicConformer) and commercial (Sarvam) systems drop the numbers and
symptoms that matter.

This repo fine-tunes the open, MIT-licensed
[AI4Bharat IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
on synthetic entity-dense clinical Hindi audio, to close that gap without a
proprietary API or sending patient voice off-device.

## Status

Early. IndicConformer-600m loads and transcribes via `transformers`
`trust_remote_code` — no NeMo needed for inference (`src/spike_indicconformer.py`).
Next: ASR provider abstraction and the WER evaluation harness
(Whisper vs IndicConformer baseline), then the fine-tune. See `docs/ROADMAP.md`.

## Setup

```
uv venv venv
uv pip install -p .\venv torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install -p .\venv -r requirements.txt
```

`ai4bharat/indic-conformer-600m-multilingual` is gated (auto-approved) — request
access on its HF page and `hf auth login` first. Audio prep needs `ffmpeg` on
PATH (recordings are converted to 16 kHz mono WAV).

## Layout

```
src/            ASR provider abstraction (Whisper, IndicConformer)
eval/           WER / entity-WER evaluation harness
data/           real-voice recordings + role-play reference scripts (gitignored)
v1_reference/   reference scripts carried over from Sakhi v1
docs/ROADMAP.md phase plan
```

Text normalization uses [`hindi-normalize`](https://github.com/Tushar-9802/hindi-normalize).

## License

Code MIT. IndicConformer is MIT (AI4Bharat). Training corpus:
[Tushar9802/sakhi-asha-home-visit-conversations](https://huggingface.co/datasets/Tushar9802/sakhi-asha-home-visit-conversations)
(CC-BY-4.0).
