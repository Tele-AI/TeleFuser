# Vidu S3 Benchmark

Run the official Vidu S3 example through `examples/vidu_s3/vidu_s3_stream.py` on the same eight-GPU host and model export. Record the official Vidu-S3 commit, model variant, resolution, duration, CUDA/PyTorch versions, wall time, emitted frame count, and peak GPU memory. The adapter reports `elapsed_s`, `frame_count`, `fps`, and `resolution` in every chunk.
