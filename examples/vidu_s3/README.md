# Vidu S3 Examples

TeleFuser's Vidu S3 integration ports the official Avatar and Editing model components into
`telefuser/models/vidu_s3` and composes them with `BasePipeline`, `BaseStage`, `ModuleManager`,
`ParallelWorker`, and TeleFuser attention dispatch. The native pipeline keeps Vidu's causal KV state
between chunks and yields decoded video progressively.

## Model Source

| Model | HuggingFace | ModelScope | Purpose |
| --- | --- | --- | --- |
| Vidu S3 | [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) | [GensPI/Vidu-S3](https://modelscope.cn/models/GensPI/Vidu-S3) | Avatar and Editing checkpoints |

The model implementation is adapted from the official Vidu S3 repository at commit
`c03189aacaf4aed85d3cb26ef35ddae150c3086f`. The upstream license and notices are included under
`telefuser/models/vidu_s3/`.

## Feature Support

| Feature | Support | Notes |
| --- | --- | --- |
| Avatar | Supported | Native causal backbone, refiner, audio conditioning, and streaming VAE |
| Editing | Supported | Native causal backbone, refiner, source VAE, reference images, and streaming VAE |
| Mini backbone | Supported | BF16 or official INT8 exported checkpoint backend |
| Pro backbone | Supported | BF16 or official W4A8 exported checkpoint backend; TP4 path is wired |
| Attention backend | Supported | Uses TeleFuser `AttentionConfig` and public attention ops |
| Feature cache | Unsupported | Causal KV state is model-owned and is not substituted with AdaTaylor cache |
| CPU offload | Partial | Causal backbone/refiner/VAE workers stay resident; sequential stage offload is not wired yet |
| Server API | Supported | Native server-push adapter through existing `stream-serve` contract |

## Requirements

- GPU: NVIDIA CUDA GPU; official Mini/Pro checkpoint requirements apply. The official realtime layout uses a four-GPU backbone group and a four-GPU refiner group; the offline native pipeline supports one GPU or configured four-GPU stage workers.
- Software: TeleFuser development environment plus the official Vidu S3 model dependencies and checkpoint export
- Input assets: Avatar portrait and audio, or Editing video and up to two reference images

Install the official model components and download checkpoints according to the [Vidu S3 repository](https://github.com/shengshu-ai/Vidu-S3). The model root layout expected by this port is:

```text
/path/to/model_root/
|-- avatar-mini/backbone/quantized/  # or avatar-pro/
|-- editing-mini/backbone/quantized/ # or editing-pro/
|-- refiner/avatar/quantized/
|-- refiner/editing/quantized/
|-- local/text_encoder/
|-- local/video_vae/Wan2.2_VAE.pth
|-- local/wav2vec/                  # Avatar
|-- audio_vae/                      # Avatar
\-- lightvae/decoder.safetensors
```

## Input Assets

The official Avatar and Editing inputs are included under `examples/vidu_s3/assets/` with SHA-256 hashes in
`examples/vidu_s3/assets/SHA256SUMS`. They are copied from the official Vidu S3 repository and are only used as
reproducible test inputs; model weights are downloaded separately.

## Quick Start

Run the official Avatar sample through the native TeleFuser pipeline:

```bash
python examples/vidu_s3/vidu_s3_generate.py \
  --task avatar --variant mini --model-root /path/to/model_root \
  --official-assets examples/vidu_s3/assets \
  --duration 0.5 --output work_dirs/vidu-s3-avatar.mp4
```

Run the official 30-second Editing sample without a duration cap to process the complete source video:

```bash
python examples/vidu_s3/vidu_s3_generate.py \
  --task editing --variant mini --model-root /path/to/model_root \
  --official-assets examples/vidu_s3/assets \
  --output work_dirs/vidu-s3-editing.mp4
```

An explicit `--duration` caps Editing input for a quick smoke. Custom inputs are accepted with
`--image/--audio` for Avatar or `--video/--reference-image` for Editing.

## Serving

The stream adapter uses the existing TeleFuser server-push service contract:

```bash
telefuser stream-serve examples/vidu_s3/vidu_s3_stream.py \
  --livekit-url ws://127.0.0.1:7880 \
  --livekit-api-key devkey --livekit-api-secret secret \
  --skip-validation
```

The request configuration selects `model_root`, `task`, `variant`, `prompt`, and input assets. Each emitted chunk contains RGB frames, optional PCM16 audio, and stage timing facts for the existing TeleFuser metrics path.

## Configuration

```python
from examples.vidu_s3.common import pipeline_config
from telefuser.pipelines.vidu_s3 import ViduS3Pipeline

config = pipeline_config("avatar", "mini", gpu_num=1, attn_impl="TORCH_SDPA")
pipe = ViduS3Pipeline.from_pretrained("/path/to/model_root", config)
for chunk in pipe.stream(prompt, image=image, audio=audio, duration=1.0):
    consume(chunk.video, chunk.runtime_metrics)
```

`attn_impl` is resolved through TeleFuser's existing `AttentionConfig`. Exported Vidu INT8/W4A8 checkpoints select the corresponding official packed-weight GEMM backend; the pipeline does not silently apply a different quantizer.

## Performance

Measured on four NVIDIA H100 80 GB GPUs at 576x1024, seed 42, one warmup, and fixed INT8 refiner:

| Task | Backbone | Frames | Generation (s) | Generated FPS | Peak backbone memory (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Avatar | BF16 | 25 | 2.24 | 11.15 | 28.66 |
| Avatar | INT8 | 25 | 2.55 | 9.81 | 17.40 |
| Editing | BF16 | 720 | 96.65 | 7.45 | 22.82 |
| Editing | INT8 | 720 | 93.50 | 7.70 | 15.85 |

INT8 reduced backbone peak allocation by about 39% in both workloads. It was slower for Avatar and slightly faster
for the full Editing workload. INT8 versus BF16 decoded-video comparisons were PSNR 40.23 dB / SSIM 0.9902 for
Avatar and PSNR 25.33 dB / SSIM 0.9089 for Editing. Both workloads remain below real-time 24 FPS. The Editing
quality run used the complete official prompt and 720-frame source; the extracted frames show the reference
character and beach background replacement while preserving source motion.

The command in `tools/validation/benchmark_vidu_s3.py` reproduces these measurements. The public Vidu export
provides an INT8 refiner, so the BF16/INT8 comparison changes the backbone backend while keeping the refiner fixed.
