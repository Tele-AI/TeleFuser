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
| Multi-GPU inference | Supported | Two-device stage placement: AR on GPU0, synthesis on GPU1; not SP or TP |
| CPU offload | Supported | Existing stage `ModelRuntimeConfig.offload_config` with `MODEL_CPU_OFFLOAD` |
| Quantization | Unsupported | Initial integration uses upstream BF16 components |
| Sol attention / SP / TP | Unsupported | No acceleration claims for this initial integration |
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
  --model_root /path/to/music3 --audio_duration 8 \
  --output_path work_dirs/minimax_music3.wav
```

The command uses the official example's lyrics, acoustic-pop description and seed 7. It writes a stereo PCM16 WAV. Duration is an upper bound; the language model can emit an end token earlier.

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
| `--gpu_num` | `1` | One GPU, or two GPUs with separate AR/synthesis placement |
| `--prompt` | Official acoustic-pop description | Music description, corresponding to the native API's `instructions` |
| `--lyrics` | Official verse/chorus example | Lyric section tags must occupy their own lines |
| `--audio_duration` | `60.0` | Maximum seconds; upstream limit 9000 frames / 360 seconds |
| `--num_inference_steps` | `30` | Flow Matching steps per chunk |
| `--seed` | `7` | CPU generator seed shared by AR sampling and diffusion |
| `--output_path` | `work_dirs/minimax_music3.wav` | PCM16 WAV destination |

## Notes

- The vocoder configuration defines the output sample rate. The converted checkpoint at revision `1b525ccb685ae809f33027c51c351eeb5833cf72` specifies **44,100 Hz**, whereas the native SGLang README describes 32 kHz. The example writes the actual configured sample rate, without relabeling or resampling the waveform.
- TeleFuser owns model registration, stage device placement and onload/offload. Upstream blocks retain tokenization, AR CFG/top-k sampling, hidden-state fusion, chunk overlap/cropping and Flow Matching semantics.
- GPU stage placement is serial model partitioning, not tensor or sequence parallelism. No shared framework APIs, registry entries, service schemas or environment variables are added.

Validation on four available H100 80GB cards exercised one-GPU generation, two-device stage placement,
and model CPU offload. For the official example input at an eight-second duration limit, the upstream
reference and TeleFuser produced identical waveforms (maximum absolute difference zero). The default
60-second-limit example generated 27.14 seconds before the model emitted its end token. These are
specific functional checks, not a general musical-quality score.
