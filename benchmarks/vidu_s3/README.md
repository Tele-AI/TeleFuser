# Vidu S3 Benchmark

This benchmark records native TeleFuser stage timing for Vidu S3 Avatar and Editing. It must run the same
`ViduS3Pipeline` used by the example and service entrypoints; it must not call the upstream subprocess runner.

Before running, obtain permission to use the shared GPU host. Record:

- Vidu S3 commit and checkpoint export manifest;
- TeleFuser commit, GPU model/topology, CUDA and PyTorch versions;
- task, Mini/Pro variant, packed GEMM backend, attention backend, resolution, duration, prompt, and seed;
- conditioning time, first chunk latency, steady chunk latency, generated FPS, and peak VRAM;
- decoded frame count, temporal variation, MP4 stream metadata, and an aligned BF16/reference quality comparison.

The `ViduS3Chunk.runtime_metrics` fields are the raw stage facts. Aggregate them with the existing TeleFuser metrics/AIPerf tooling so target compute and client delivery remain separate.

Run the same workload through BF16 and the official packed backend, then compare aligned decoded RGB frames:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python tools/validation/benchmark_vidu_s3.py \
  --model-root /path/to/model_root --task avatar --variant mini --gpu-num 4 --stage-placement \
  --image examples/vidu_s3/assets/avatar_example_image.png \
  --audio examples/vidu_s3/assets/avatar_example_audio.wav \
  --prompt "A person speaks to the camera." --duration 0.5 --resolution 384 --seed 42 \
  --warmup 1 \
  --output-dir work_dirs/vidu_s3_benchmark
```

Four-GPU stage placement uses GPU 0 for text/audio, GPU 1 for backbone, GPU 2 for refiner, and GPU 3 for video VAE.
The command writes `bf16.mp4`, `int8.mp4`, and `benchmark.json` with load time, generation time, generated FPS,
first/steady chunk facts, per-device peak allocated/reserved VRAM, PSNR, and SSIM. Editing can be run with the full
included source video and official prompt; omit `--duration` to process all 720 frames.
