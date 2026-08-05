# Roadmap

Full context in `../CLAUDE.md`. This is the phase breakdown.

## M1 — integration + base A/B (days, low-risk)

Goal: a WER comparison of **Whisper vs IndicConformer-base** on the real-voice
recordings. This is the first artifact the paper needs.

1. **IndicConformer load spike.** Get `ai4bharat/indic-conformer-600m-multilingual`
   (or the Hindi `indicconformer_stt_hi_hybrid_ctc_rnnt_large`) transcribing one
   16 kHz mono WAV. Resolve NeMo vs non-NeMo load path first (see CLAUDE.md
   Environment). Deliverable: one printed Hindi transcript.
2. **ASR provider abstraction** (`src/`). `ASRProvider.transcribe(path) -> str`;
   `WhisperProvider` (exact v1 baseline), `IndicConformerProvider`.
3. **Audio prep.** Convert recordings (`.ogg`/`.mpeg`) → 16 kHz mono WAV.
4. **Reference manifest.** Map each recording in `data/recordings/` to its script
   text in `data/role_play_scripts.md` → `eval/manifest.jsonl`
   (`{audio, reference}`).
5. **WER harness** (`eval/`). Per provider: WER + CER (jiwer) + **entity-WER**
   (digits, `\d+/\d+` BP, checklist/danger terms). Normalize hyp+ref via
   `hindi-normalize` before scoring. Output per-file + aggregate table.
6. **The comparison table.** Whisper vs IndicConformer-base, standard WER vs
   entity-WER. Expect: IndicConformer better overall, both weak on entity-WER —
   which motivates M2.

## M2 — the fine-tune (weeks, higher-risk)

Goal: fine-tune IndicConformer on synthetic entity-dense clinical Hindi; show
entity-WER drops. The flywheel result (arXiv 2605.03073).

1. **Synthetic audio gen.** Corpus (`Tushar9802/sakhi-asha-home-visit-conversations`)
   → entity-dense utterances → TTS (see `v1_reference/scripts/generate_test_audio.py`).
   Prioritize entity coverage: BP values, weights, doses, drug/vaccine names,
   danger terms.
2. **Training env decision.** Native NeMo (if Phase-1 install worked) vs WSL2 vs
   cloud for the training step only.
3. **Fine-tune** IndicConformer (NeMo recipe) on synthetic + any real audio.
4. **Re-eval** on the M1 harness → the before/after entity-WER table.

## Parallel (paper, ASR-independent)

- **Ablation study** of v1's 6-layer anti-hallucination pipeline (disable each
  layer, re-run the 15-case rubric in `v1_reference/scripts/test_ollama_quality.py`,
  quantify each layer's false-alarm reduction). Needs no new ASR. This is the
  other paper must-have — do it whenever GPU is free.

## Paper

Assemble after M1 (M2 folds in if ready). Contribution = the ASR comparison +
fine-tune flywheel + the anti-hallucination ablation. Venues: IEEE R10-HTC/GHTC,
IEEE Access, ICHI/BHI 2027; NLP ML4H/ClinicalNLP. See v1 project memory for the
detailed venue map.
