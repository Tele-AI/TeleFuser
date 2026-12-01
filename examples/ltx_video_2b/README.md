# LTX-Video 2B Examples

Generate text-to-video with the Diffusers-format LTX-Video 2B checkpoint through a TeleFuser pipeline. The RTX 5090 path uses TeleFuser's own dynamic-activation W4A4 NVFP4 implementation backed by the `tf-kernel` Blackwell CUTLASS GEMM.

## Model Source

| Model        | HuggingFace                                                         | ModelScope | Purpose                                       |
| ------------ | ------------------------------------------------------------------- | ---------- | --------------------------------------------- |
| LTX-Video 2B | [Lightricks/LTX-Video](https://huggingface.co/Lightricks/LTX-Video) | N/A        | Text-to-video transformer, T5 encoder and VAE |

## Feature Support

| Feature                                       | Support     | Notes                                                          |
| --------------------------------------------- | ----------- | -------------------------------------------------------------- |
| Text to video                                 | Supported   | Official Diffusers conditioning and sampler                    |
| NVFP4                                         | Supported   | Real W4A4 compute on Blackwell; quality profile quantizes FFNs |
| BF16                                          | Supported   | Official sequential model CPU offload baseline                 |
| Multi-GPU / LoRA / feature cache / server API | Unsupported | Not exposed by this integration                                |

## Requirements

- GPU: NVIDIA Blackwell with NVFP4 support; tested on one 24 GiB RTX 5090.
- Software: TeleFuser plus a `tf-kernel` SM100 wheel built with NVFP4 enabled. TorchAO is not used by this pipeline.
- Input assets: none.

Install TeleFuser by following the [development setup](../../CONTRIBUTING.md#development-setup), including the CUDA extra.

Build and install the native kernel from `tf-kernel` with a supported PyTorch/CUDA
combination:

```bash
cd tf-kernel
make build-sm100 PYTHON=/path/to/python
```

The build must report `ENABLE FP4 OPERATORS`; the runtime checks
`tf_kernel.FP4_AVAILABLE` and fails clearly if the wheel contains only FP8 operators.

## Model Directory

```text
ltx-video-2b/
|-- transformer/
|-- text_encoder/
|-- tokenizer/
|-- scheduler/
\-- vae/
```

## Quick Start

```bash
python examples/ltx_video_2b/ltx_video_2b_t2v_nvfp4_5090.py \
  --model_root /path/to/ltx-video-2b \
  --output_path work_dirs/ltx-video-2b-nvfp4.mp4
```

The command writes the official 161-frame, 512x768, 50-step workload at 24 fps.

## Examples

### Text-to-video

#### `ltx_video_2b_t2v_nvfp4_5090.py`

```bash
python examples/ltx_video_2b/ltx_video_2b_t2v_nvfp4_5090.py \
  --model_root /path/to/ltx-video-2b --nvfp4_profile quality

python examples/ltx_video_2b/ltx_video_2b_t2v_nvfp4_5090.py \
  --model_root /path/to/ltx-video-2b --quantization bf16
```

| Option            | Default   | Description                                                                        |
| ----------------- | --------- | ---------------------------------------------------------------------------------- |
| `--quantization`  | `nvfp4`   | `nvfp4` or the BF16 CPU-offload baseline                                           |
| `--nvfp4_profile` | `quality` | `quality` keeps attention/conditioning in BF16; `full` quantizes all Linear layers |
| `--num_frames`    | `161`     | Must be `8*k+1`                                                                    |
| `--gpu_num`       | `1`       | Only single-GPU execution is supported                                             |

The quality profile keeps T5 in BF16, encodes the prompts once, then releases T5 from GPU. The NVFP4 transformer and VAE remain resident; there is no per-block CPU offload during denoising.

## Performance

Measured with the official prompt, seed 123, 512x768, 161 frames, 50 steps, CFG 3.0 and the same VAE decode settings on one NVIDIA GeForce RTX 5090 Laptop GPU (24 GiB). Time includes prompt encoding, denoising and VAE decode; it excludes model loading and MP4 encoding.

| Configuration                                       | GPUs | Resolution | Frames | Steps | Time (s) | Generated FPS | Peak VRAM (GiB) |
| --------------------------------------------------- | ---: | ---------: | -----: | ----: | -------: | ------------: | --------------: |
| BF16 official model CPU offload                     |    1 |    768x512 |    161 |    50 |    80.88 |          1.99 |            8.92 |
| TeleFuser tf-kernel NVFP4 quality, resident DiT+VAE |    1 |    768x512 |    161 |    50 |    79.81 |          2.02 |           12.04 |

The native tf-kernel path is 2.02 generated FPS and is not real-time at 24 fps. Its measured latency is close to the BF16 offload baseline for this workload because dynamic activation quantization is included in each GEMM; the value of this path is native W4A4 compute and resident packed weights, not a fabricated speedup. BF16 reports lower peak allocated VRAM because the official baseline moves complete model stages between CPU and GPU; NVFP4 intentionally keeps the quantized transformer and VAE resident to avoid denoising-step PCIe transfers.

Reproduce the NVFP4 row:

```bash
python tools/validation/benchmark_ltx_nvfp4.py \
  --model-dir /path/to/ltx-video-2b \
  --quantization nvfp4 --nvfp4-profile quality \
  --output-dir outputs/ltx-telefuser-nvfp4
```

## Configuration

```python
from telefuser.pipelines.ltx_video_2b import LTXVideo2BPipeline

pipe = LTXVideo2BPipeline.from_pretrained("/path/to/ltx-video-2b", quantization="nvfp4", nvfp4_profile="quality")
frames = pipe("A cinematic close-up of two women talking", seed=123)
```

## Quality comparison

Compare quantized outputs to an aligned BF16 reference instead of treating brightness variation as quality error:

```bash
python tools/validation/compare_ltx_video_quality.py \
  --reference outputs/bf16/ltx-bf16.mp4 \
  --candidate outputs/nvfp4/ltx-nvfp4.mp4 \
  --label nvfp4-quality --output outputs/quality.json
```

The report contains normalized RMSE and three established full-reference metrics: PSNR, SSIM, and four-scale VIF. The videos must use the same prompt, seed, geometry, frame count, sampling parameters, and frame rate. Lower normalized RMSE is better; higher PSNR, SSIM, and VIF are better.

The native tf-kernel quality run compared with the checked-in BF16 reference measured normalized RMSE `0.067524`, PSNR `23.410877 dB`, SSIM `0.908088`, and mean VIF `0.408686`.

## Notes

- Quality NVFP4 quantizes every FFN Linear through tf-kernel and leaves temporal/cross attention, conditioning, and output projections in BF16. Full W4A4 is available for kernel coverage, but should be quality-checked against the aligned BF16 reference before deployment.
- `tf-kernel` also contains a SageAttention3 FP4 kernel, but its packed Q/K/V layout is not the standard LTX attention contract; this integration does not silently substitute it for LTX attention.
- The opt-in `telefuser.ops.enable_ltx_tf_kernel_nvfp4_attention` adapter is available for experiments with checkpoints whose rotary, mask, and cross-attention semantics match SageAttention3. Validate the generated video against BF16 before enabling it in a production profile.
- Mean-luminance variation is only an auxiliary flicker diagnostic. Use the BF16-reference metrics above for quantization fidelity.
