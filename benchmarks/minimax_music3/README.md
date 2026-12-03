# MiniMax Music3 official-input benchmark

Run the published Diffusers example and TeleFuser with the same converted checkpoint,
lyrics, caption, CPU seed 7, BF16 storage for unquantized components, 30 Flow Matching
steps, FM CFG 1.7, AR CFG 1.5 / top-50 filtering and sampling, and the default
60-second AR maximum. EOS may stop sooner; native chunk decoding can round
the resulting WAV duration slightly above the AR frame cap. This is a comparison
with the model card's Diffusers implementation, **not** native SGLang-Omni serving.

Install the [model dependencies and native TF-kernel](../../examples/minimax_music3/README.md#requirements).
Run each case serially on otherwise idle GPUs, using the same Python environment:

```bash
export OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python benchmarks/minimax_music3/benchmark.py --model_root /path/to/music3 \
  --implementation official --output_dir /tmp/music3-official

python benchmarks/minimax_music3/benchmark.py --model_root /path/to/music3 \
  --output_dir /tmp/music3-bf16 --no-cuda_graph

python benchmarks/minimax_music3/benchmark.py --model_root /path/to/music3 \
  --output_dir /tmp/music3-graphs

python benchmarks/minimax_music3/benchmark.py --model_root /path/to/music3 \
  --fp8 --output_dir /tmp/music3-fp8

python benchmarks/minimax_music3/benchmark.py --model_root /path/to/music3 \
  --fp8 --sol --tp_degree 2 --sp_degree 2 --output_dir /tmp/music3-hybrid

python benchmarks/minimax_music3/benchmark.py --model_root /path/to/music3 \
  --fp8 --tp_degree 4 --output_dir /tmp/music3-tp4
```

The default `--sdpa_backend flash` disables CuDNN SDPA in both the parent and
spawned workers, since that backend produced different same-seed AR outputs in
the tested PyTorch environment. Also run **both** implementations with
`--sdpa_backend auto` to compare the official default SDPA selection. Keep the
two backend groups separate in reports. The fixed backend supports numerical
parity checks; the default backend checks actual default-path performance. Run 0 is a full
excluded warmup; runs 1–3 are synchronized end-to-end measurements, including AR,
FM, vocoder, worker transport and CPU waveform delivery. Checkpoint loading,
metrics snapshots and WAV encoding are outside the timed interval. Artifacts
include exact inputs/configuration, per-request latency, actual sample count,
WAV hashes and generated stereo PCM16 WAV files.

For distributed runs, allocator peaks are reported **per worker process/rank**;
the parent peak alone does not represent multi-GPU model memory. Workers on the
same GPU have separate allocators. Distinguish these readings from total device
usage in `nvidia-smi`.

Report actual duration alongside latency, and real-time factor (`latency / audio
seconds`), because FP8 changes sampling and can change EOS. A shorter song alone
is not evidence of acceleration. An additional `--audio_duration 8` run provides
a fixed-length diagnostic with the same published text, but must be labeled with
its changed cap and kept distinct from the default workload. Waveform identity
is meaningful for the unchanged BF16 path; different AR samples require listening
and task-level quality evaluation. Finite/non-silent waveform checks and spectra
are not a general musical-quality score.

The compiled Sol kernel currently needs D=128 while Music3 uses D=64; the adapter
pads with zeros and preserves the original scale. FM uses fixed overlapping
200-AR-frame windows, so extending the song increases the number of windows,
not the attention sequence length of an individual window. Routing and padding
can therefore outweigh sparse attention savings. Benchmark Sol explicitly rather
than assuming that every supported optimization improves every workload.
