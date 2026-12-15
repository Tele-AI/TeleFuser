# Vidu S3 Examples

This integration runs the official Vidu S3 Avatar or Editing offline example and publishes the result through TeleFuser's server-push stream contract. The official Vidu S3 repository owns model loading, distributed inference, and checkpoint compatibility.

## Model Source

| Model | HuggingFace | ModelScope | Purpose |
| --- | --- | --- | --- |
| Vidu S3 | [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) | [GensPI/Vidu-S3](https://modelscope.cn/models/GensPI/Vidu-S3) | Avatar and Editing checkpoints |

## Feature Support

| Feature | Support | Notes |
| --- | --- | --- |
| Avatar offline generation | Supported | Official `engine.apps.offline_inference avatar` |
| Editing offline generation | Supported | Official `engine.apps.offline_inference editing` |
| Multi-GPU inference | Supported | Requires 8 GPUs: 4 backbone and 4 refiner |
| Streaming output | Supported | Server-push RGB chunks after inference completes |
| LiveKit stream-serve | Supported | Existing TeleFuser server-push transport |
| Native interactive input | Unsupported | The official realtime WebSocket engine is a separate runtime |

## Requirements

- GPU: 8 CUDA GPUs supported by the official Vidu S3 release
- Software: follow the [official Vidu S3 installation](https://github.com/shengshu-ai/Vidu-S3)
- Input assets: official Avatar image/audio or Editing video/reference images

```bash
export VIDU_S3_ROOT=/path/to/Vidu-S3
```

## Quick Start

```bash
telefuser stream-serve examples/vidu_s3/vidu_s3_stream.py \
  --livekit-url ws://127.0.0.1:7880 \
  --livekit-api-key devkey --livekit-api-secret secret \
  --skip-validation
```

Pass `task=avatar` or `task=editing` in the stream session configuration. Avatar accepts `duration_s`, `prompt`, `image`, and `audio`; Editing accepts `video`, `reference_image`, and `prompt`.

## Notes

The adapter preserves the official offline example and uses TeleFuser for lifecycle, chunking, backpressure, metrics, and LiveKit delivery. The official realtime Avatar and Editing WebSocket protocol can be added as a follow-up adapter without changing this stream contract.
