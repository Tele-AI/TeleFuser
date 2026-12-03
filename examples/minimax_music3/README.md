# MiniMax Music3 Examples

Generate stereo music from lyrics and a music description through TeleFuser's semantic, flow-matching and waveform-decoding stages. Numerical model components and sampling blocks are reused from the official Diffusers integration.

## Model Source

| Model | HuggingFace | ModelScope | Purpose |
| --- | --- | --- | --- |
| MiniMax Music3 | [MiniMaxAI/MiniMax-Music3](https://huggingface.co/MiniMaxAI/MiniMax-Music3) | [MiniMax/MiniMax-Music3](https://modelscope.cn/models/MiniMax/MiniMax-Music3) | Music language model, RVQ decoder, Flow Matching and vocoder |

## Feature Support

| Feature | Support | Notes |
| --- | --- | --- |
| Lyrics and description to music | Supported | Non-streaming, single song per request |
| Multi-GPU inference | Supported | AR TP2/4; FM Ulysses SP2/4, TP2/4, SP2 × TP2; optional serial stage placement |
| CPU offload | Supported | Existing stage `ModelRuntimeConfig.offload_config` with `MODEL_CPU_OFFLOAD` |
| FP8 GEMM | Supported | Native TF-kernel W8A8 on AR and FM block Linear layers; prediction heads stay BF16 |
| Sol attention | Supported | FM only, optionally FP8 QKV with KV mean smoothing; AR remains causal SDPA |
| CUDA Graph | Supported | RVQ prefixes and FM forwards; bounded shape caches, unchanged sampling and global LM KV cache |
| Server API | Unsupported | Python and CLI WAV generation |

## Requirements

- A CUDA GPU with sufficient memory for the complete model; validated on an H100 80GB with BF16; measurements are recorded in the PR. Two CUDA GPUs can separate autoregressive generation from synthesis.
- Install TeleFuser following the [development setup](../../CONTRIBUTING.md#development-setup), then install the model-specific dependencies:

```bash
pip install 'diffusers==0.40.0' 'transformers>=5.0,<6' accelerate soundfile
```

No remote Python code is executed. The integration requires Diffusers' `MiniMaxMusic3ModularPipeline` and its published Music3 blocks.

## Model Directory

Download the converted components from the official model repository:

```bash
hf download MiniMaxAI/MiniMax-Music3 --revision 1b525ccb685ae809f33027c51c351eeb5833cf72 \
  --local-dir /path/to/music3 \
  --include 'modular_model_index.json' 'language_model/*' 'tokenizer/*' \
  'rvq_depth_decoder/*' 'condition_encoder/*' 'transformer/*' 'scheduler/*' 'vocoder/*' 'LICENSE'
```

```text
music3/
|-- modular_model_index.json
|-- language_model/
|-- tokenizer/
|-- rvq_depth_decoder/
|-- condition_encoder/
|-- transformer/
|-- scheduler/
\-- vocoder/
```

The legacy `qwen_7B/`, `dav.pth` and `flowmatching_vae.pth` files belong to the native SGLang implementation and are not required by this converted checkpoint path.

## Quick Start

```bash
python examples/minimax_music3/minimax_music3_text_to_music.py \
  --model_root /path/to/music3 \
  --output_path work_dirs/minimax_music3.wav
```

The command uses the official example's lyrics, acoustic-pop description and seed 7. It writes a stereo PCM16 WAV. The duration parameter caps AR frame generation; the language model can emit an end token earlier. Native chunk decoding can round the final WAV duration slightly above that frame-based cap.

## Examples

### Lyrics and description to music

#### `minimax_music3_text_to_music.py`

```bash
python examples/minimax_music3/minimax_music3_text_to_music.py \
  --model_root /path/to/music3 --gpu_num 2 --audio_duration 60 \
  --prompt 'A warm acoustic pop song with intimate female vocals and fingerpicked guitar.' \
  --lyrics $'[Verse]\nMorning light filtering through the pine\n[Chorus]\nSoftly the world begins to breathe' \
  --output_path work_dirs/music3_stereo.wav
```

| Option | Default | Description |
| --- | --- | --- |
| `--model_root` | `MiniMaxAI/MiniMax-Music3` | Converted model directory or Hub repository |
| `--gpu_num` | `1` | Available GPUs: 1, 2 or 4; covers the requested SP × TP topology |
| `--tp_degree` / `--sp_degree` | `1` / `1` | TP for AR and FM; SP applies only to FM |
| `--fp8` | Disabled | Native W8A8 GEMM in AR/FM blocks |
| `--sol` | Disabled | Sparse FM attention; with `--fp8`, also uses FP8 QKV |
| `--depth_cuda_graph` / `--flow_cuda_graph` | Enabled | Replay RVQ prefixes and FM forwards; both have `--no-...` forms |
| `--prompt` | Official acoustic-pop description | Music description, corresponding to the native API's `instructions` |
| `--lyrics` | Official verse/chorus example | Lyric section tags must occupy their own lines |
| `--audio_duration` | `60.0` | Maximum seconds; upstream limit 9000 frames / 360 seconds |
| `--num_inference_steps` | `30` | Flow Matching steps per chunk |
| `--seed` | `7` | CPU generator seed shared by AR sampling and diffusion |
| `--output_path` | `work_dirs/minimax_music3.wav` | PCM16 WAV destination |

## Notes

- The vocoder configuration defines the output sample rate. The converted checkpoint at revision `1b525ccb685ae809f33027c51c351eeb5833cf72` specifies **44,100 Hz**, whereas the native SGLang README describes 32 kHz. The example writes the actual configured sample rate, without relabeling or resampling the waveform.
- TeleFuser owns model registration, stage device placement and onload/offload. Upstream blocks retain tokenization, AR CFG/top-k sampling, hidden-state fusion, chunk overlap/cropping and Flow Matching semantics.
- With SP1, pure TP skips Ulysses all-to-all entirely. SP2 × TP2 uses two AR TP ranks and four FM ranks, arranged with TeleFuser's existing device mesh and worker abstractions. AR-to-FM intermediates use the existing `WorkerTensorChannel` for direct GPU handoff, avoiding unsupported CUDA IPC forwarding through the parent process. The vocoder stays on one device.
- Sol pads the FM head dimension from 64 to 128 while retaining `1/sqrt(64)` scaling, preserves the timestep query with dense attention and keeps its key as a sink. It uses one dense warmup timestep and one dense layer. It is approximate and may change the audio; padding, routing and quantization overhead can outweigh savings on short sequences. Select the measured fastest configuration for the target workload.
- FP8 keeps embedding tables, RVQ prediction heads, the global LM output head, time projections, condition encoder and vocoder in BF16. It executes native FP8 GEMMs; there is no dequantize-to-BF16 GEMM path. Install a locally built, compatible [TF-kernel](../../tf-kernel/README.md) wheel. The validated acceleration environment uses PyTorch 2.11.0+cu130, Diffusers 0.40.0 and Transformers 5.14.1 on H100; optional xformers must match the PyTorch ABI. Native SM90 FP8 Sol also requires the CuTe runtime: the tested CUDA 13 environment uses `pip install "nvidia-cutlass-dsl[cu13]==4.5.3"`. Install the DSL variant matching your CUDA environment and ensure its `.pth` paths are active; merely placing an unprocessed site-packages directory on `PYTHONPATH` is insufficient.
- No shared framework APIs, registry entries, service schemas or environment variables are added. The two new pipeline-specific settings are `depth_cuda_graph` and `flow_cuda_graph`; acceleration otherwise uses existing runtime configs.

### Acceleration examples

```bash
# Native FP8 GEMM and RVQ graph replay on one GPU.
python examples/minimax_music3/minimax_music3_text_to_music.py \
  --model_root /path/to/music3 --fp8 --output_path work_dirs/music3_fp8.wav

# Pure TP4: no sequence-parallel all-to-all.
python examples/minimax_music3/minimax_music3_text_to_music.py \
  --model_root /path/to/music3 --gpu_num 4 --tp_degree 4 --fp8

# Hybrid SP2 × TP2 with FP8 Sol in FM.
python examples/minimax_music3/minimax_music3_text_to_music.py \
  --model_root /path/to/music3 --gpu_num 4 --tp_degree 2 --sp_degree 2 --fp8 --sol
```

The commands retain the published example's input, seed, 30 Flow Matching steps, CFG and 60-second maximum duration. End-of-song sampling can produce a shorter song, especially when quantization changes the sampled tokens. Benchmark both end-to-end latency and actual output duration / real-time factor; do not count an earlier EOS as a speedup. This integration compares to the official **Diffusers** path with the same converted checkpoint and decoder, not to the separate native SGLang-Omni serving stack. Performance charts, raw measurements and listening examples are recorded in the PR.

Reproduce the official-input comparison with [the Music3 benchmark](../../benchmarks/minimax_music3/README.md). Graph capture/JIT and model loading are excluded through a full warmup request. Captures retain workspace: the RVQ cache is limited to the checkpoint's seven prefix lengths; FM retains at most four shape/mode captures and clears them on device/dtype moves.
