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
