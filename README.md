<div align="center">

# RE-USE Lite with Inworld distillation

Small offline speech enhancement, fine-tuned with extra voice-isolation targets.

[![CI](https://github.com/Gitguy268/re-use-lite-inworld/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/re-use-lite-inworld/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-OpenMDW--1.1-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld)

</div>

This offline speech enhancement model fine-tunes the published four-block RE-USE Lite checkpoint. The downloadable weights contain 2,382,659 parameters and run with the bundled PyTorch inference code. Inworld Voice Isolator provided auxiliary targets during training.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld), with [GGUF](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/RE-USE-Lite-Inworld --include "model.safetensors" --local-dir .
```

## Enhance a recording

From the project folder, run the following commands. The inference script accepts a file or directory and writes floating-point WAV files to the output directory.

```sh
python -m pip install -r requirements.txt
python inference.py recording.wav -o enhanced
```

The script selects CUDA, Apple MPS or CPU. It preserves the input sample rate and channel count for supported recordings from 8 to 48 kHz. Each channel is processed independently.

## Training

A Modal NVIDIA L4 fine-tuned the published weights for 1,600 AdamW steps with a batch size of two. Offline Inworld v1 generated targets for 1,024 VoiceBank-DEMAND 16 kHz training crops with background noise. One in four batches drew from this pool and used both clean and Inworld targets. Other batches used paired clean speech and the original RE-USE teacher at 8 and 16 kHz, and the original teacher at 24 and 48 kHz. The dataset originates at 16 kHz. Higher-rate training examples were resampled.

Step 1,600 had the lowest validation loss of the four saved checkpoints. The training scripts checked that the training and validation utterance IDs were disjoint. The test set was reserved for evaluation. This experiment measured the combined effect of fine-tuning, the new loss and both teachers. It included no clean-only ablation to isolate Inworld's contribution.

The training directory records the source revisions, checksums, loss, sampling rules and validation history. The supplied training and benchmarking scripts are the experiment code and reference the prepared RE-USE Lite Modal volumes. End-user inference needs only this model package and its Python requirements.

## Held-out evaluation

Both checkpoints processed the same 824 VoiceBank-DEMAND test utterances in three conditions. The degraded condition uses the original project's deterministic reverb, low-pass filtering and clipping recipe. Numbers are clip means. Higher scores are better. PESQ uses wideband mode at 16 kHz and narrowband mode at 8 kHz.

| Condition | Metric | Released Lite | Fine-tune | Change |
| --- | --- | ---: | ---: | ---: |
| 16 kHz | PESQ | 2.8220 | 2.9603 | +0.1383 |
| 16 kHz | ESTOI | 0.8654 | 0.8652 | -0.0001 |
| 16 kHz | SI-SDR (dB) | 18.5040 | 18.8511 | +0.3471 |
| 16 kHz | DNSMOS overall | 3.2249 | 3.2277 | +0.0028 |
| 16 kHz | DNSMOS speech | 3.5008 | 3.4889 | -0.0119 |
| 16 kHz | DNSMOS background | 4.0507 | 4.0810 | +0.0303 |
| 8 kHz | PESQ | 3.6685 | 3.7267 | +0.0582 |
| 8 kHz | ESTOI | 0.8619 | 0.8628 | +0.0009 |
| 8 kHz | SI-SDR (dB) | 18.6405 | 18.7739 | +0.1334 |
| 8 kHz | DNSMOS overall | 3.2058 | 3.1999 | -0.0058 |
| 8 kHz | DNSMOS speech | 3.4734 | 3.4670 | -0.0064 |
| 8 kHz | DNSMOS background | 4.0681 | 4.0720 | +0.0039 |
| 16 kHz + degradation | PESQ | 1.9940 | 2.0562 | +0.0623 |
| 16 kHz + degradation | ESTOI | 0.7081 | 0.7076 | -0.0005 |
| 16 kHz + degradation | SI-SDR (dB) | 0.6128 | 0.8329 | +0.2201 |
| 16 kHz + degradation | DNSMOS overall | 3.1078 | 3.0952 | -0.0126 |
| 16 kHz + degradation | DNSMOS speech | 3.3949 | 3.3696 | -0.0254 |
| 16 kHz + degradation | DNSMOS background | 4.0306 | 4.0549 | +0.0243 |

Both models ran on Modal L4 GPUs with full-precision evaluation. The 8 kHz DNSMOS calculation explicitly upsamples to 16 kHz before scoring. The original model card used a different preprocessing path for that metric. Per-clip measurements and differences by speaker are in the evaluation directory. These tests cover two held-out English speakers. Perceptual quality at higher rates, listening-test preferences and the original Apple M4 speed gate were unmeasured.

The listening comparison accompanying the archive uses test utterance p232_010. It plays the degraded input, the released RE-USE Lite output and the fine-tuned output, with a half-second pause between versions. It was chosen as the first test utterance receiving all three added degradations.

## Sources

[RE-USE Lite](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite) · [Original training project](https://github.com/Gitguy268/re-use-lite) · [Inworld weights](https://huggingface.co/inworld/voice-isolator) · [Inworld implementation](https://github.com/inworld-ai/voice-isolator) · [VoiceBank-DEMAND data](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k)

The supplied LICENSE and NOTICE give the original model terms and attributions. The separate Apache 2.0 license applies to components identified in NOTICE.
