# Model lineage and distillation

[Training guide](training.md) · [Runtime model catalog](https://github.com/RemakeLive/nnnoiseless/blob/main/docs/models.md)

There are two independent model families. Native RNNoise models use the Rust DSP and quantized recurrent weights. FastEnhancer students use a different streaming network trained with a neural teacher and exported to ONNX. The latter training code lives in the [fastenhancer-students training-code branch](https://github.com/nglmercer/fastenhancer-students/tree/training-code), not in this Python RNNoise pipeline.

## Native RNNoise: fine-tuning and resizing

The starting point is the original nnnoiseless [weights.rnn](https://github.com/RemakeLive/nnnoiseless/blob/20d949d6ea34a265ed72dc2f0b03970623849e4b/src/weights.rnn) from the BSD-3-Clause Rust port of Xiph RNNoise. The bridge pins that exact crate revision. The [frozen manifest](../training/results/variants/frozen.json) records the base and output hashes.

| Artifact | Initialization | Training / selection |
| --- | --- | --- |
| Original weights | Upstream | Unmodified default; v1 format |
| `candidate.rnn` | Original weights | T4, Adam, quantization-aware supervised gain/VAD loss; step 7,040 |
| `candidate-balanced.rnn` | Original weights (not the T4 candidate) | CPU spectral objective with pause weighting; step 960, gain scale 1.2 |
| `variant-small.rnn` (fast) | Balanced | Suppression GRU 96 → 48, projected retained units; CUDA, step 1,280, scale 1.30 |
| `variant-large.rnn` (best) | Balanced | Suppression GRU 96 → 160, new units initially have no outgoing gain connections; CUDA, step 2,560, scale 1.15 |

The first two fine-tunes learn from clean/noisy pairs, not Voice Isolator predictions. The resized models use balanced activations for initialization and supervised spectral/feature/VAD losses after resizing. In [variants.py](../training/variants.py), the width-48 model chooses units by activation norm times gain-head norm on training examples and fits a regularized least-squares projection (0.01 diagonal regularization). The width-160 model preserves the original units, zeroes new outgoing connections and fine-tunes. These shipped presets are not end-to-end neural teacher-output distillation. A separate native experiment did use Inworld supervision, described next.

All native exports use 42 input features, 22 band gains and one VAD output. The candidates use signed i8 weights at 1/256 scale; the original has 87,521 bytes, balanced 87,571, fast 49,219 and best 160,211. See the [native comparison and reproduction commands](https://github.com/RemakeLive/nnnoiseless-apps/blob/main/docs/model-results.md).

### Native Voice Isolator distillation experiment (not shipped presets)

The later [VI study](https://github.com/RemakeLive/nnnoiseless-apps/blob/main/docs/voice-isolator.md) initialized from the 160-wide `best` model and expanded the suppression GRU to 256, 384 or 512 units. The 256-wide control used the same data and optimizer without teacher labels. New units initially have zero outgoing connections.

- Teacher: offline `voice-isolator-v1`, 64,047,112 parameters, FP16 CUDA on Tesla T4; code revision `888c4d4c8a74d7edd8ae9973e21de989060d0b3e`, weights revision `9b0285b3fe8403aa8e2f1dbb2165a80a4294c970`. The exact offline SHA-256 is `647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53`; streaming evaluation uses `76598f05523c0669e76562a8b2f31c9d395fca316e80c907ee11775e7497ae0f`. These hashes come from the [frozen VI manifest](../training/results/vi/frozen.json), not from a new teacher download.
- Data: 1,024 existing mixtures plus 1,536 new sequences (1,396 mixtures, 70 noise-only, 70 clean). The first 128 new mixtures receive offline teacher targets; [127 qualified](../training/results/vi/teacher.jsonl) by exceeding both 4 dB and nominal mixture SNR. On their clean-energy frames only, the spectral quadratic target is 65% synthetic reference and 35% teacher. Gain and VAD targets stay anchored to clean/noisy inputs.
- [Training script](../training/vi_train.py): 3,840 Adam updates at LR 0.00006, seed 1729, batch 64, 50-frame truncated gradients, i8 simulation. [Selection](../training/vi_select.py) tested four steps and gain scales 1.1/1.2 on validation; all selected step 1,280, scale 1.1. The 512-wide model led the control by only 0.00125 dB on the selection score; the equal-width distillation difference was −0.00049 dB SI-SDR, +0.00051 dB SNR. This does not establish a practical improvement.
- The four candidates and their SHA-256 hashes are in the frozen manifest. The [original replay script](../training/vi_reproduce.sh) and VI study document the experiment. The frozen manifest predates the repository split: eleven Python source hashes have since changed through path adaptations, and the base model moved out of this checkout. Its strict historical source verification is not a passing test of the modular repository. Use the original source revision and archive for strict historical reproduction, or verify the model bytes separately with the command below. None changes the default model or the three native presets; the same unresolved source-data redistribution restriction applies.

Verify the recorded native weight hashes (not the historical source-code snapshot) from a current training checkout:
```bash
crate="$(python3 -c 'from training.paths import nnnoiseless_crate_dir; print(nnnoiseless_crate_dir())')"
python3 - "$crate" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest = json.loads(Path("training/results/vi/frozen.json").read_text())
for name, expected in manifest["sha256"].items():
    if not name.endswith(".rnn"):
        continue
    path = Path(sys.argv[1]) / name if name == "src/weights.rnn" else Path(name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    print(name, "OK")
PY
```

## FastEnhancer: teacher, student and derived models

- **Architecture and base family:** [FastEnhancer by AHN Sung Hwan](https://github.com/aask1357/fastenhancer) ([paper](https://arxiv.org/abs/2509.21867), [MIT notice](https://github.com/aask1357/fastenhancer/blob/main/LICENSE)). The pinned [v2 pipeline](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/PIPELINE-V2.md) identifies the public Tiny/Base checkpoints (local `00500.pth` files). The v3 Small starts from the public Small checkpoint (ckpt-v1.0.0-48khz), while Tiny/Base start from v2. Medium and historical Large started from the published checkpoints in [v6](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/PIPELINE-V6.md); the current runtime alias large is actually the Medium-sized i10 descendant. The exact upstream checkpoint checksums still need to be recovered. The upstream data plan flags AI-Hub export restrictions; MIT for the code does not settle rights to all original pretrained weights.
- **Teacher:** Inworld [Voice Isolator](https://github.com/inworld-ai/voice-isolator), streaming at 48 kHz. The [teacher project's license notice](https://github.com/inworld-ai/voice-isolator#license) identifies Apache-2.0 for code and weights. The pinned [v3 teacher script](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/scripts/v3/teacher.py) loads `denoiser_realtime.safetensors` in streaming CUDA FP16 with FP32 fallback. Do not infer its hash or lookahead from the separate native experiment or today's package defaults. Recover those exact historical inputs before claiming bit-identical retraining.
- **Students:** trained and published by nglmercer / RemakeLive in [fastenhancer-students](https://github.com/nglmercer/fastenhancer-students/tree/071b363850232ee03ba1744c6c3545408fb3929b), which declares MIT for its student weights and documents the two upstream licenses. The teacher checkpoint is not included or run during student inference.

### How training progressed

1. **v2–v5:** [v2](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/PIPELINE-V2.md) uses 7,680 static training mixtures and 512 validation pairs (teacher outputs), 95,744-sample segments, Tiny/Base public initialization, AdamP LR 0.0002, batch 64, up to 20 epochs, FP16 and seed 1. The selected v2 Tiny and Base blend 50% distilled and 50% original weights (epochs 10 and 15 respectively). [v3](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/PIPELINE-V3.md) adds 8,192 teacher-labeled mixtures; hybrid training uses input as clean target, zero for noise/silence and teacher outputs otherwise. v5 selects Tiny `tiny-half-enc`, Base `base-comp`, Small `small-front-dec` by comparing v2/v3/v4 weight regions, short fits and normalization statistics; [v5 report](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/scripts/v5/INFORME.md) and [pipeline](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/PIPELINE-V5.md) document their selection. Medium speech-v9 uses 15,872 previously hashed teacher/noisy examples with additional clean, room and pause objectives ([v9 pipeline](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/PIPELINE-V9.md)) and initializes later 516,147-parameter models.
2. **Dereverberation:** the [mixed-target run](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/docs/informe-iterfinal-mix90.md) starts from v9, uses 10,000 AdamP updates at peak LR 0.0002, batch 16 × 1 s mono 48 kHz, seed 73160428, 500-step warmup and cosine decay. Of 16 examples, seven contain room responses; the spectral objective for those uses 85% loss against a shortened reverberation target (RTS-150) and 15% compressed magnitude loss against the streaming VI output, with additional tail penalties. Dry examples preserve clean speech and anchor to v9. The base objective combines magnitude, complex spectrum, resynthesis consistency and waveform losses (0.30/0.20/0.30/0.20). VI generates 70,000 room labels before training, checked by the SHA-256 of regenerated audio; non-finite FP16 labels are recomputed in FP32. The selected mix90 interpolates 90% trained weights with 10% original v9 weights. The later [sala75](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/docs/informe-iter2-sala75.md) and [tono9](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/docs/informe-iter3-tono9.md) runs prioritize speech preservation, room tails and noisy pauses. Their reports document the actual objectives, training steps, configuration, validation and interpolation.
3. **Competing speech:** the [duo experiments](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/docs/informe-iter6.md) use mixtures with competing speakers and a dry principal-speaker reference. The [i10 selection](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/docs/informe-iter8-aislamiento.md) is a static interpolation of 90% rt15 and 10% tono9; it does not run two models or require another training step. rb50 trades some principal-speaker deletions for lower WER. [rc05](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/docs/informe-iter10.md) combines 95% rb50 and 5% of a later 2,000-step checkpoint. The latter experiment used two T4 training runs (4,800 updates, 24,000 new mixtures), not a new external teacher.

### Deployment identities

The shipped aliases are not the original upstream FastEnhancer model sizes. The original student checkpoint names below match the Git blob IDs of the six ONNX files in the [apps model directory](https://github.com/RemakeLive/nnnoiseless-apps/tree/main/web/public/models). The Rust [preset registry](https://github.com/RemakeLive/nnnoiseless/blob/8d3290d28d498243085367cc06b8ce1668e6413e/src/fastenhancer.rs#L57-L64) pins their SHA-256 hashes.

| Runtime preset | Student source | Parameters | Hop / alignment delay (samples) |
| --- | --- | ---: | --- |
| nano | [tiny.onnx](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/weights/tiny.onnx) | 28,078 | 512 / 512 |
| base | [base.onnx](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/weights/base.onnx) | 101,078 | 512 / 512 |
| mini | [small.onnx](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/weights/small.onnx) | 207,282 | 512 / 512 |
| large | [duo/i10.onnx](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/weights/duo/i10.onnx) | 516,147 | 320 / 704 |
| rb50 | [duo/rb50.onnx](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/weights/duo/rb50.onnx) | 516,147 | 320 / 704 |
| rc05 | [duo/rc05.onnx](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/weights/duo/rc05.onnx) | 516,147 | 320 / 704 |

At 48 kHz, one hop plus the alignment delay is 21.33 ms. That is a model budget, not measured microphone-to-speaker latency. The fp32 ONNX graphs carry explicit streaming state. Reset state per stream and flush at end. See [native runtime instructions and parity tests](https://github.com/RemakeLive/nnnoiseless/blob/main/docs/fastenhancer.md). The `large` alias is **i10**, not the earlier tono9, so do not transfer tono9's measured scores to it.

For the six shipped files, run this from the apps checkout (the expected hashes below are the runtime registry values):

```sh
cd web/public/models
sha256sum -c <<'EOF'
e1cbd1ee493dd5ee3a2168925b197769d8a287cc5bfd403a1961bf92769af81e  nano.onnx
1875884b9643d5e41024cd108cf180a6223e7a499d3252f03fd9afa9d8ea703d  base.onnx
02986810bd4ecfa0b1faf3d69cf874739068ab8579f6e8ebf0671cd102f0bf86  mini.onnx
1eefebfee4f1f2ce1c8227649d2f4b2873e61323b7c03128cf44762cad828000  large.onnx
1228ab7860fcc03eb436ebcca21dc9b90a5e9cc1bff026aff5ddaec68328a880  rb50.onnx
e46321769b5e76e44f35a95536a7c0cf3353f08d9cafa5cdc445acff0ec9b7b2  rc05.onnx
EOF
```

## Training data, evaluation and licenses

| Source / asset | Role | Declared terms / remaining evidence |
| --- | --- | --- |
| [LibriTTS](https://openslr.org/60/) | Student speech corpus v2 | CC BY 4.0; credit Heiga Zen et al. |
| [CSTR VCTK](https://doi.org/10.7488/ds/2645) | Student speech corpus v2 | Version 0.92 publisher record: CC BY 4.0; credit Yamagishi, Veaux and MacDonald. Confirm exact downloaded edition/terms. |
| Student noise and room impulse responses (RIRs) | Mixtures and dereverberation | Source-specific licenses; recorded v2 totals: 95.4 h combined speech, 34.4 h noise, 1,414 RIRs. Complete per-file source, attribution and split manifest still needed. The totals are not the size of the original upstream corpora. |
| [Xiph RNNoise source audio](https://media.xiph.org/rnnoise/data/) | Native fine-tunes | Exact input bytes are recorded, but source ranges and individual licenses/speaker membership are missing. See [native input manifest](../training/results/inputs.sha256). |
| VoiceBank-DEMAND, p232/p257 | Student development / external evaluation | Evaluation, not a blanket license to redistribute recordings; use the original dataset terms. p232 is development and p257 is the documented external comparison. |
| [Krisp VoiceIsolation benchmark](https://huggingface.co/spaces/Krisp-AI/VoiceIsolation-Competitor-Benchmark) | Competing-speaker evaluation | CC BY-NC 4.0 as recorded in the [benchmark report](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/docs/benchmarks/krisp-real.md); these recordings were not used for training according to that report. Do not repackage them for commercial use. |

The [student results](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/README.md) describe the v2 corpus and validation. Example: on the same 30 real recordings, i10 has 29.81% WER, 79 deletions and 8.72 background words/min; raw input has 41.29%, 63 and 69.04 respectively, and Krisp Default 23.54%, 65 and 3.34. rb50 has 29.12% WER/84 deletions and rc05 28.36%/87. These numbers are not results for all 265 benchmark recordings, and fewer background words may cost speech intelligibility. The earlier tono9 report found 18.323 dB SI-SDR on 431 p257 files, but VI had a perceptual advantage on the development room subset. These are recorded project results, not new independent reruns.

### Distribution rules

- Training code in this repository: [Apache-2.0](../LICENSE), retain [NOTICE](../NOTICE).
- Original native runtime and default weights: upstream [BSD-3-Clause](https://github.com/RemakeLive/nnnoiseless/blob/20d949d6ea34a265ed72dc2f0b03970623849e4b/COPYING). Native derived candidates: **no redistribution grant yet**; do not mirror, repackage or add them to release assets while provenance is incomplete.
- FastEnhancer students: MIT as declared by their publisher. Preserve the [FastEnhancer MIT text](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/LICENSE-fastenhancer), attribution and applicable upstream notices, including the [teacher Apache-2.0 text](https://github.com/nglmercer/fastenhancer-students/blob/071b363850232ee03ba1744c6c3545408fb3929b/LICENSE-voice-isolator). The declaration is not an independent clearance of every training recording, original FastEnhancer checkpoint or teacher. The [historical data plan](https://github.com/nglmercer/fastenhancer-students/blob/d6fbb2e529a8bc33d265a96de726e254907b7a9f/PLAN-DATOS-V2.md) explicitly flags the AI-Hub pretrained-weight provenance concern and lists proposed sources; do not equate planned corpora with verified usage.
- Training, inference, synthetic demos, source recordings and checkpoints are separate licensing surfaces. Never presume a code license covers a dataset or model.

## Reproducibility checklist for future training

Record the source repository and commit, checkpoint SHA-256, architecture and streaming configuration; exact input and label hashes, original source URLs/license/attribution, speaker/session-disjoint split IDs; environment, seeds, optimizer, objectives, training steps, hardware, export settings and artifact hashes. Select checkpoints on development data before any final evaluation. Publish the metric definitions, per-case results and limitations. The original data archives remain external; the documented scripts and hashes are evidence, not a guarantee of bit-for-bit retraining without those inputs.
