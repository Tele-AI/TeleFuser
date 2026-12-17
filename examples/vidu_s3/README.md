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
| CPU offload | Unsupported | Resident stage state is required for causal chunk execution |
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

Run an official sample through the native TeleFuser pipeline:

```bash
python examples/vidu_s3/vidu_s3_generate.py \
  --task avatar --variant mini --model-root /path/to/model_root \
  --official-assets examples/vidu_s3/assets \
  --duration 1 --output work_dirs/vidu-s3-avatar.mp4
```

For Editing, use `--task editing` and the same `--official-assets` directory. Custom inputs are accepted with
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

No GPU performance or quality measurements are included yet. The local GPU is reserved for another higher-priority task. Run the benchmark after obtaining permission to use the GPU and record the exact Vidu S3 commit, checkpoint export, TeleFuser commit, GPU topology, CUDA/PyTorch versions, prompt, seed, resolution, duration, first-chunk latency, steady chunk latency, generated FPS, peak VRAM, and output quality checks.
