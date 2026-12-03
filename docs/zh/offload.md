# CPU 卸载 (Offloading)

CPU 卸载是一种内存优化技术，通过在推理过程中临时将模型权重从 GPU 移动到 CPU 内存来减少 GPU 显存使用。TeleFuser 提供多种卸载策略来平衡内存使用和推理速度。

## 卸载策略

TeleFuser 支持四种卸载策略，通过 `WeightOffloadType` 配置：

| 策略 | 描述 | 适用场景 |
|----------|-------------|----------|
| `NO_CPU_OFFLOAD` | 不卸载，所有权重保留在 GPU | GPU 显存充足 |
| `MODEL_CPU_OFFLOAD` | 在阶段之间将整个模型卸载到 CPU | 显存中度受限 |
| `SEQUENTIAL_CPU_OFFLOAD` | 前向传播时逐层卸载 | 显存严重受限 |
| `ASYNC_CPU_OFFLOAD` | 带预取的异步逐层卸载 | 速度和内存的最佳平衡 |

## 多卡推理中的共享 CPU 权重

在单机 CUDA 上使用 CFG 或序列并行及 `MODEL_CPU_OFFLOAD` 时，stage 默认从 `model_names` 中识别支持共享卸载的模型，同一 pipeline 副本的多个 rank 复用冻结参数的共享 CPU 存储。推理期间会更新冻结权重的 stage 可以设置 `_share_cpu_weights = False`。启用 `pin_cpu_memory` 后，每个 worker 在初始化时将共享存储原地注册为 CUDA 锁页内存，退出时注销。关闭锁页或注册失败时，各 rank 仍使用同一份普通共享权重。Wan 的两个专家分别遵循各自的 offload 配置。

## 异步 CPU 卸载

`ASYNC_CPU_OFFLOAD` 是大多数场景推荐的策略。它使用 `AsyncOffloadManager` 来：

- **逐层卸载权重** 从 GPU 到固定（pinned）CPU 内存
- **异步预取即将使用的层** 使用专用 CUDA 流
- **重叠数据传输** 与计算以最小化延迟

### 异步卸载工作原理

```
时间 ──────────────────────────────────────────────►

第0层: [加载]──[计算]────────────────────────────
第1层:      [异步加载]──[计算]─────────────────
第2层:           [异步加载]──[计算]────────────
第3层:                [异步加载]──[计算]───────

数据传输（加载）与计算重叠，隐藏延迟
```

### 关键参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `offload_type` | `WeightOffloadType` | `NO_CPU_OFFLOAD` | 卸载策略 |
| `pin_cpu_memory` | bool | `True` | 使用固定内存加速 H2D 传输 |
| `offload_ratio` | float | `1.0` | 要卸载的层比例（1.0 = 所有层） |
| `prefetch_size` | int | `1` | 提前预取的层数 |

常驻层会沿 Transformer 执行顺序均匀分布。`offload_ratio` 独立决定常驻层数量，不再受
`prefetch_size` 下限约束，因此 `offload_ratio=1.0` 不会永久
保留任何层。预取按照非常驻层的执行顺序推进，每种 dtype 使用的有界 ring slot 数最多为
`min(2 * prefetch_size, non_resident_layers)`。

### AsyncOffloadManager 延迟 GPU 缓存

`lazy_gpu_cache` 是底层 `AsyncOffloadManager` 的构造参数，不是
`OffloadConfig` 字段。它控制是否在 manager 初始化时预分配 GPU 缓冲区：

- **`lazy_gpu_cache=False`（默认）**：在初始化期间分配 GPU 缓冲区池
- **`lazy_gpu_cache=True`**：在首次使用时分配可复用缓冲区池和首个非常驻预取窗口
  （如果配置了常驻层，常驻层仍会在初始化时加载）

在以下情况使用 `lazy_gpu_cache=True`：
- 管道初始化期间 GPU 显存极其有限
- 希望将显存分配推迟到推理开始

使用 `allocate_gpu_cache()` 和 `cleanup_gpu_cache()` 进行手动控制：

```python
# 示例：手动 GPU 缓存管理
from telefuser.offload.async_offload import AsyncOffloadManager

# 使用 lazy_gpu_cache=True 初始化
manager = AsyncOffloadManager(layers, lazy_gpu_cache=True)

# 在准备好时手动分配
manager.allocate_gpu_cache()

# 推理完成后，释放缓存以释放显存
manager.cleanup_gpu_cache()
```

## 在管道中使用

### 基础配置

```python
from telefuser.core.config import OffloadConfig, WeightOffloadType
from telefuser.pipelines.wan_video.wan21_video import Wan21VideoPipelineConfig

# 创建管道配置
pipe_config = Wan21VideoPipelineConfig()

# 为 DiT 启用异步卸载（最消耗内存的组件）
pipe_config.dit_config.offload_config = OffloadConfig(
    offload_type=WeightOffloadType.ASYNC_CPU_OFFLOAD,
    pin_cpu_memory=True,
    prefetch_size=1,
)

# 可选：为其他阶段启用卸载
pipe_config.vae_config.offload_config.offload_type = WeightOffloadType.MODEL_CPU_OFFLOAD
pipe_config.text_encoding_config.offload_config.offload_type = WeightOffloadType.MODEL_CPU_OFFLOAD
```

### WanVideo 示例

带 CPU 卸载的 Wan2.1 视频生成完整示例：

```python
import torch
from telefuser.core.config import (
    AttentionConfig,
    AttnImplType,
    OffloadConfig,
    WeightOffloadType,
)
from telefuser.core.module_manager import ModuleManager
from telefuser.pipelines.wan_video.wan21_video import (
    Wan21VideoPipeline,
    Wan21VideoPipelineConfig,
)

def get_pipeline(model_root, parallelism=1):
    """使用 CPU 卸载初始化 Wan2.1 管道。"""
    
    # 首先将模型加载到 CPU
    module_manager = ModuleManager(device="cpu")
    module_manager.load_models(
        [f"{model_root}/Wan2.1_VAE.pth"],
        torch_dtype=torch.bfloat16,
    )
    module_manager.load_models(
        [[f"{model_root}/diffusion_pytorch_model.safetensors"]],
        torch_dtype=torch.bfloat16,
    )
    module_manager.load_models(
        [f"{model_root}/models_t5_umt5-xxl-enc-bf16.pth"],
        torch_dtype=torch.bfloat16,
    )
    
    # 创建管道
    pipe = Wan21VideoPipeline(device="cuda", torch_dtype=torch.bfloat16)
    pipe_config = Wan21VideoPipelineConfig()
    
    # 配置注意力
    pipe_config.dit_config.attention_config = AttentionConfig.dense_attention(
        AttnImplType.SAGE_ATTN_2_8_8
    )
    
    # 为不同阶段配置卸载
    # DiT：使用异步逐层卸载（最适合大型 Transformer）
    pipe_config.dit_config.offload_config = OffloadConfig(
        offload_type=WeightOffloadType.ASYNC_CPU_OFFLOAD,
        pin_cpu_memory=True,
        offload_ratio=1.0,
        prefetch_size=1,
    )
    
    # VAE：使用模型级卸载（更简单，传输频率更低）
    pipe_config.vae_config.offload_config.offload_type = WeightOffloadType.MODEL_CPU_OFFLOAD
    
    # 文本编码器：使用模型级卸载
    pipe_config.text_encoding_config.offload_config.offload_type = WeightOffloadType.MODEL_CPU_OFFLOAD
    
    # 可选：启用分布式推理
    if parallelism > 1:
        pipe_config.dit_config.parallel_config.device_ids = list(range(parallelism))
        pipe_config.dit_config.parallel_config.sp_ulysses_degree = 2
        pipe_config.enable_denoising_parallel = True
    
    # 初始化管道
    pipe.init(module_manager, pipe_config)
    return pipe

# 使用
model_root = "/path/to/Wan2.1-T2V-1.3B"
pipe = get_pipeline(model_root, parallelism=1)

# 生成视频
video = pipe(
    prompt="A cat playing piano",
    num_inference_steps=40,
    num_frames=81,
    height=480,
    width=832,
)
```

### 大模型示例（14B+）

对于 Wan2.1-14B 等大型模型，卸载是必不可少的：

```python
# Wan2.1-14B (720P) 配置
pipe_config = Wan21VideoPipelineConfig()

# 使用异步卸载，更大的预取数以获得更好的重叠效果
pipe_config.dit_config.offload_config = OffloadConfig(
    offload_type=WeightOffloadType.ASYNC_CPU_OFFLOAD,
    pin_cpu_memory=True,
    prefetch_size=2,  # 提前预取 2 层
    offload_ratio=1.0,
)

# 为所有辅助模型启用卸载
pipe_config.clip_config.offload_config.offload_type = WeightOffloadType.MODEL_CPU_OFFLOAD
pipe_config.vae_config.offload_config.offload_type = WeightOffloadType.MODEL_CPU_OFFLOAD
pipe_config.text_encoding_config.offload_config.offload_type = WeightOffloadType.MODEL_CPU_OFFLOAD
```

## 性能考虑

### 内存与速度权衡

| 策略 | 显存节省 | 速度影响 | 推荐场景 |
|----------|--------------|--------------|----------------|
| `NO_CPU_OFFLOAD` | 无 | 最快 | 24GB+ 显存 |
| `MODEL_CPU_OFFLOAD` | 高（~50%）| 中等 | 16-24GB 显存 |
| `ASYNC_CPU_OFFLOAD` | 高（~60-70%）| 低 | 8-16GB 显存 |
| `SEQUENTIAL_CPU_OFFLOAD` | 最大 | 最慢 | <8GB 显存 |

### 调整预取大小

`prefetch_size` 参数影响数据传输与计算之间的重叠：

- **`prefetch_size=1`**：默认，适合大多数模型
- **`prefetch_size=2+`**：更大层的更好重叠，但更多显存使用

```python
# 对于非常大的层（例如 14B 模型）
pipe_config.dit_config.offload_config.prefetch_size = 2
```

### Qwen-Image H100 实测证据

以下数据用于验证 `AsyncOffloadManager` 的预取和计算重叠路径，并不是对所有模型、GPU 或
CPU-GPU 互联的通用性能承诺。测试使用单张 NVIDIA H100 80GB，PyTorch 2.11.0+cu130；
每个配置先运行一次完整 warmup，再运行一次完整生成。DiT 时间在 stage 入口和出口显式同步
CUDA 后测量，因此包含该阶段的异步权重传输、计算和卸载。

下面的 example 数据是 example 自身打印的 Pipeline wall time，与其他 benchmark 段落中的
DiT-only 时间分开统计。

#### BF16 基础 Qwen-Image Example

在单张 NVIDIA H100 80GB 上运行 `examples/qwen_image/qwen_image_t2i_h100.py`，使用
Qwen-Image-2512 BF16 权重、1664x928 输出、50 steps、CFG=4、`offload_ratio=0.5` 和默认的
`prefetch_size=1`。测试先执行一次完整 warmup，再执行一次 timing run：

| 实现 | Pipeline 时间 |
|---|---:|
| 均匀常驻与非常驻滑动窗口 | 37.757 s |

生成的 RGB 图片与优化前输出在全部 4,632,576 个通道值上逐像素一致
（`max_abs_diff=0`）。该结果是单次验证，不代表其他系统或配置的通用性能。

#### FP8 Lightning

修复预量化 checkpoint 加载后，当前使用 `TF_MODEL_ZOO_PATH=/hhb-data/aigc/model_zoo` 在
单张 H100 上运行 `examples/qwen_image/qwen_image_t2i_lightning_fp8_h100.py` 已经可以完成
推理。模型
`Qwen-Image-2512-Lightning/qwen_image_2512_fp8_e4m3fn_scaled_8steps_v1.0.safetensors`
包含 transformer block 线性层的按输出通道 `weight_scale`；loader 会在加载 state dict
之前构造带 scale 的 `LinearFP8` 模块。example 使用 1328x1328 输出、16 steps、CFG=1，先
执行一次 warmup，再执行一次 timing run。异步配置使用 `prefetch_size=2`，并保持默认的
`pin_cpu_memory=True`：

| 配置 | Pipeline 时间 | 峰值已分配显存 |
|---|---:|---:|
| 预量化 FP8 Lightning，`NO_CPU_OFFLOAD` | 5.106 s | 40.55 GiB |
| 预量化 FP8 Lightning，`ASYNC_CPU_OFFLOAD`，`offload_ratio=0.5`，`prefetch_size=2` | 5.236 s | 32.24 GiB |
| 预量化 FP8 Lightning，`ASYNC_CPU_OFFLOAD`，`offload_ratio=1.0`，`prefetch_size=2` | 6.481 s | 22.73 GiB |

`offload_ratio=0.5` 时少用 8.31 GiB 显存（20.5%），Pipeline 时间仅增加 2.5%，是该负载
下的均衡配置。`offload_ratio=1.0` 时少用 17.82 GiB 显存（43.9%），Pipeline 时间增加
26.9%。全部输出在 5,290,752 个 RGB 通道值上逐像素一致（`max_abs_diff=0`）。这是单次
H100 测量，不代表其他系统或配置的通用性能。

#### Cache-DiT 对比

使用固定的 Cache-DiT commit
[`ad9335f`](https://github.com/vipshop/cache-dit/commit/ad9335fdcc7d648b50a7d4ff46b1f25e2abdaf45)
重新测试，使用相同 checkpoint、prompt、1328x1328 输入、16 steps、CFG=1、一次 warmup 和
一次 timing run。Cache-DiT 使用默认 leaf-module 选择（1087 个 target），其中 543 个
常驻（约 50%），`persistent_bins=4`、`async_transfer=True`、`transfer_buckets=4`、
`prefetch_limit=False`。其 `max_inflight_prefetch_bytes=1,360,433,152`，等于 4 个 Qwen
transformer block 的 checkpoint state 大小（4 x 340,108,288 bytes），与 TeleFuser
`prefetch_size=4` 表示的未来非常驻权重体量一致。TeleFuser 使用 block 级异步卸载，
`offload_ratio=0.5`：

| 实现 | Pipeline 时间 | 峰值已分配显存 |
|---|---:|---:|
| TeleFuser block 级 `ASYNC_CPU_OFFLOAD`，`offload_ratio=0.5`，`prefetch_size=4` | 5.153 s | 33.50 GiB |
| Cache-DiT leafwise，543/1087 常驻，4-block 等价字节预算 | 8.040 s | 31.39 GiB |

Cache-DiT 少用 2.11 GiB 峰值显存（6.3%），但 TeleFuser 快约 1.56x（Pipeline 时间少 35.9%）。
作为对照，Cache-DiT 开启 `prefetch_limit=True` 时，同样的 `transfer_buckets=4` 会被限制为
8 个 leaf target，结果是 10.280 s 和 31.23 GiB。改为与 4 个 block 等价的字节窗口后，
Cache-DiT 的 Pipeline 时间缩短 21.8%，峰值显存增加 0.16 GiB。Cache-DiT 和 TeleFuser 的
输出都与 no-offload 输出在全部 5,290,752 个 RGB 通道值上逐像素一致
（`max_abs_diff=0`）。这是单次 H100 对比，target 粒度和配置细节是结果的一部分。

### 固定内存

设置 `pin_cpu_memory=True`（默认）使用页锁定内存以实现更快的 H2D 传输：

- **启用**：传输更快，CPU 内存使用略高
- **禁用**：传输更慢，CPU 内存使用更少

## 故障排除

### 初始化期间内存不足

如果管道初始化期间发生 GPU OOM：

```python
# 使用 OffloadConfig 当前暴露的最保守管线卸载配置
pipe_config.dit_config.offload_config = OffloadConfig(
    offload_type=WeightOffloadType.ASYNC_CPU_OFFLOAD,
    pin_cpu_memory=True,
    offload_ratio=1.0,
    prefetch_size=1,
)
```

如果明确需要延迟 GPU cache 分配，需要直接使用 `AsyncOffloadManager`，
或通过会传递 `lazy_gpu_cache=True` 的 pipeline 集成接入；当前
`OffloadConfig` dataclass 不暴露这个选项。

### 推理速度慢

如果卸载导致显著减速：

1. **增加预取大小** 以获得更好的重叠
2. **降低 offload_ratio** 以保留更多层常驻
3. **检查 CPU-GPU 互联**（PCIe 带宽很重要）

```python
# 保留 20% 的层常驻在 GPU 中
pipe_config.dit_config.offload_config.offload_ratio = 0.8
```

### CPU 内存问题

如果 CPU 内存不足：

```python
# 禁用固定内存
pipe_config.dit_config.offload_config.pin_cpu_memory = False
```

## API 参考

### OffloadConfig

```python
@dataclass
class OffloadConfig:
    offload_type: WeightOffloadType = WeightOffloadType.NO_CPU_OFFLOAD
    pin_cpu_memory: bool = True
    offload_ratio: float = 1.0
    prefetch_size: int = 1
```

### AsyncOffloadManager

```python
class AsyncOffloadManager:
    def __init__(
        self,
        layers: torch.nn.ModuleList,
        device: torch.device | None = None,
        *,
        enabled: bool = True,
        pin_cpu_memory: bool = True,
        offload_ratio: float = 1,
        prefetch_size: int = 1,
        lazy_gpu_cache: bool = False,
    ) -> None:
        ...
    
    def allocate_gpu_cache(self) -> None:
        """手动分配 GPU 缓存。"""
        ...
    def cleanup_gpu_cache(self) -> None:
        """释放 GPU 缓存。"""
        ...
    def disable_offload(self) -> None:
        """禁用卸载并加载所有层。"""
        ...
    def enable_offload(self) -> None:
        """重新启用卸载。"""
        ...
```

## 顺序 CPU 卸载 (Sequential CPU Offload)

对于需要细粒度显存管理的场景，TeleFuser 提供了 `enable_sequential_cpu_offload` —— 一种逐层卸载机制，为单个模块包装智能状态管理。

### 三态系统

每个被包装的模块在三种状态之一中运行：

| 状态 | 值 | 数据位置 | 描述 |
|------|-----|----------|------|
| **卸载 (Offload)** | `0` | `offload_device` (通常是 CPU) | 默认状态，最小显存占用 |
| **加载 (Onload)** | `1` | `onload_device` (通常是 GPU) | 已加载但可能使用不同数据类型 |
| **保持 (Keep)** | `2` | `computation_device` (GPU) | 固定在 GPU 中供重复使用 |

### 状态转换流程

```
┌─────────────────────────────────────────────────────────────────┐
│                       前向传播流程                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  如果 state == 2 (Keep):                                        │
│      → 直接使用权重（最快）                                      │
│                                                                  │
│  否则如果 onload 配置 == 计算配置:                              │
│      → 直接使用权重（无需转换）                                  │
│                                                                  │
│  否则如果设置了 vram_limit 且 GPU 有空闲显存:                   │
│      → 调用 keep() 提升到 state 2                               │
│      → 直接使用权重                                              │
│                                                                  │
│  否则:                                                          │
│      → cast_to() 临时复制到 GPU                                  │
│      → 计算完成后释放（状态不变）                                │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 使用方法

```python
from telefuser.offload import enable_sequential_cpu_offload, AutoWrappedLinear

# 定义要包装的模块
module_map = {
    torch.nn.Linear: AutoWrappedLinear,
}

# 为每个状态配置数据类型和设备
module_config = {
    "offload_dtype": torch.float32,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}

# 启用顺序卸载
enable_sequential_cpu_offload(
    model,
    module_map=module_map,
    module_config=module_config,
    vram_limit=20.0,  # GB - 当显存充足时提升到 Keep 状态
)
```

### 参数说明

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `model` | `nn.Module` | - | 要启用卸载的模型 |
| `module_map` | `dict` | - | 源模块类型到包装类的映射 |
| `module_config` | `dict` | - | 每个状态的数据类型/设备配置 |
| `max_num_param` | `int/None` | `None` | 使用溢出配置的参数阈值 |
| `overflow_module_config` | `dict/None` | `None` | 超过阈值层的替代配置 |
| `vram_limit` | `float/None` | `None` | 自动状态提升的显存限制 (GB) |

### 模块配置

`module_config` 字典控制数据放置：

```python
module_config = {
    # 卸载状态 (state=0) - 最小显存占用
    "offload_dtype": torch.float32,    # CPU 存储使用 FP32
    "offload_device": "cpu",            # 保留在 CPU 上
    
    # 加载状态 (state=1) - 准备使用
    "onload_dtype": torch.bfloat16,     # GPU 使用较低精度
    "onload_device": "cuda",            # 加载到 GPU
    
    # 计算状态 (state=2) - 实际计算
    "computation_dtype": torch.bfloat16,  # 必须与 onload 匹配才能提升
    "computation_device": "cuda",         # 必须是 GPU
}
```

### 可用包装器

| 包装器 | 源模块 | 描述 |
|---------|---------------|-------------|
| `AutoWrappedModule` | `nn.Module` | 任意模块的通用包装器 |
| `AutoWrappedLinear` | `nn.Linear` | 优化的 Linear 层，支持 LoRA |
| `WanAutoCastLayerNorm` | `nn.LayerNorm` | 支持自动混合精度的 LayerNorm |

### 分层配置

为不同参数大小的层使用不同配置：

```python
# 大多数层的标准配置
base_config = {
    "offload_dtype": torch.float32,
    "offload_device": "cpu",
    "onload_dtype": torch.bfloat16,
    "onload_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}

# 大层的配置（始终保留在 CPU）
overflow_config = {
    "offload_dtype": torch.float32,
    "offload_device": "cpu",
    "onload_dtype": torch.float32,
    "onload_device": "cpu",  # 从不加载到 GPU
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}

enable_sequential_cpu_offload(
    model,
    module_map={nn.Linear: AutoWrappedLinear},
    module_config=base_config,
    max_num_param=1_000_000_000,  # 10 亿参数阈值
    overflow_module_config=overflow_config,
    vram_limit=22.0,
)
```

### 手动状态控制

启用后，您可以手动控制模块状态：

```python
# 手动状态转换
for module in model.modules():
    if hasattr(module, 'offload'):
        module.offload()   # 强制切换到 state 0 (CPU)
        module.onload()    # 强制切换到 state 1 (加载设备)
        module.keep()      # 强制切换到 state 2 (GPU)

# 检查当前状态
if hasattr(module, 'state'):
    print(module.state)  # 0=卸载, 1=加载, 2=保持
```

### vram_limit 行为

`vram_limit` 参数控制自动状态提升：

| 设置 | 行为 |
|---------|----------|
| `None` (默认) | 保守模式 - 从不提升到 Keep 状态，始终使用临时转换 |
| `20.0` | 当显存使用 < 20GB 时，将常用模块提升到 Keep 状态 |

**建议**：生产环境始终设置 `vram_limit` 以提高性能。

### API 参考

```python
def enable_sequential_cpu_offload(
    model: torch.nn.Module,
    module_map: dict[type, type],
    module_config: dict[str, object],
    max_num_param: int | None = None,
    overflow_module_config: dict[str, object] | None = None,
    vram_limit: float | None = None,
) -> None:
    ...

class AutoWrappedLinear(torch.nn.Linear, AutoTorchModule):
    def __init__(
        self,
        module: torch.nn.Linear,
        offload_dtype: torch.dtype,
        offload_device: torch.device | str,
        onload_dtype: torch.dtype,
        onload_device: torch.device | str,
        computation_dtype: torch.dtype,
        computation_device: torch.device | str,
        vram_limit: float | None,
        name: str = "",
        **kwargs: object,
    ) -> None:
        ...
    
    def offload(self) -> None:   # 切换到 state 0
        ...

    def onload(self) -> None:    # 切换到 state 1
        ...

    def keep(self) -> None:      # 切换到 state 2
        ...
```

## 参考

- 异步卸载实现改编自 [SGLang](https://github.com/sgl-project/sglang) 的逐层卸载工具。
- 顺序 CPU 卸载实现改编自 [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)。
