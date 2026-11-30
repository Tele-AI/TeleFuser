"""MiniMax Music3 using the upstream numerical blocks and TeleFuser stage lifecycle."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any

import torch

from telefuser.core.base_pipeline import BasePipeline
from telefuser.core.base_stage import BaseStage, with_model_offload
from telefuser.core.config import AttnImplType, ModelRuntimeConfig, QuantKernelBackend, QuantType
from telefuser.core.module_manager import ModuleManager
from telefuser.models.minimax_music3.acceleration import DepthDecoderGraph, Music3FlowAdapter, parallelize_semantic
from telefuser.worker.parallel_worker import ParallelWorker
from telefuser.worker.tensor_channel import WorkerTensorChannel


@dataclass
class MiniMaxMusic3PipelineConfig:
    depth_cuda_graph: bool = False
    flow_cuda_graph: bool = False
    semantic_config: ModelRuntimeConfig = field(default_factory=ModelRuntimeConfig)
    denoise_config: ModelRuntimeConfig = field(default_factory=ModelRuntimeConfig)
    decode_config: ModelRuntimeConfig = field(default_factory=ModelRuntimeConfig)


class _MusicStage(BaseStage):
    def __init__(
        self,
        name: str,
        manager: ModuleManager,
        reference: Any,
        block: Any,
        config: ModelRuntimeConfig,
        model_names: list[str],
    ) -> None:
        super().__init__(name, config)
        self.empty_cache_after_call = False
        self.prepared = False
        self.model_names = model_names
        self.runtime = block.init_pipeline()
        components = {}
        for spec in block.expected_components:
            component = manager.fetch_module(spec.name) if spec.name in model_names else getattr(reference, spec.name)
            components[spec.name] = component
            if spec.name in model_names:
                setattr(self, spec.name, component)
        self.runtime.register_components(**components)

    def parallel_models(self) -> None:
        from telefuser.distributed.device_mesh import create_device_mesh_from_config, get_group

        mesh = create_device_mesh_from_config(self.model_runtime_config.parallel_config)
        tp_group, sp_group = get_group(mesh, "tp"), get_group(mesh, "ulysses")
        if self.name == "music3_semantic" and tp_group is not None:
            decoder = self.rvq_depth_decoder
            parallelize_semantic(
                self.language_model, decoder.wrapped if isinstance(decoder, DepthDecoderGraph) else decoder, tp_group
            )
        if self.name == "music3_denoise":
            self.transformer.parallelize(tp_group, sp_group)

    def _prepare(self) -> None:
        if self.prepared:
            return
        quant = self.model_runtime_config.quant_config
        if quant.enabled:
            from telefuser.ops.fp8_gemm import FP8GemmOptions, enable_fp8_gemm

            options = FP8GemmOptions(fp16_weight_storage="keep" if quant.keep_fp16_weight else "discard")
            for name in self.model_names:
                if name not in ("language_model", "rvq_depth_decoder", "transformer"):
                    continue
                module = getattr(self, name)

                # Leave embeddings, prediction heads and input/time projections in BF16.
                def selected(path: str, layer: torch.nn.Module) -> bool:
                    in_blocks = "layers." in path or "transformer_blocks." in path
                    requested = quant.quantize_modules is None or any(
                        fnmatch(path, pattern) for pattern in quant.quantize_modules
                    )
                    skipped = any(pattern in path or fnmatch(path, pattern) for pattern in quant.skip_modules)
                    return in_blocks and requested and not skipped

                enable_fp8_gemm(module, options=options, module_filter=selected)
        self.prepared = True

    def _execute(self, state: Any) -> Any:
        wire_state = isinstance(state, dict)
        if wire_state:
            from diffusers.modular_pipelines.modular_pipeline import PipelineState

            state = PipelineState(**state)
        self._prepare()
        if isinstance(getattr(self, "transformer", None), Music3FlowAdapter):
            self.transformer.calls = 0
            self.transformer.num_steps = state.get("num_inference_steps")

        # Move intermediates, never the CPU random generator, at the stage boundary.
        def move(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.to(self.device)
            if isinstance(value, list):
                return [move(item) for item in value]
            return value

        for key, value in list(state.values.items()):
            state.set(key, move(value))
        _, state = self.runtime.blocks(self.runtime, state)
        return state.to_dict() if wire_state else state


class Music3SemanticStage(_MusicStage):
    @with_model_offload(["language_model", "rvq_depth_decoder"])
    @torch.inference_mode()
    def process(self, state: Any) -> Any:
        return self._execute(state)


class Music3DenoiseStage(_MusicStage):
    @with_model_offload(["condition_encoder", "transformer"])
    @torch.inference_mode()
    def process(self, state: Any) -> Any:
        return self._execute(state)


class Music3DecodeStage(_MusicStage):
    @with_model_offload(["vocoder"])
    @torch.inference_mode()
    def process(self, state: Any) -> Any:
        return self._execute(state)


class MiniMaxMusic3Pipeline(BasePipeline):
    """Lyrics and music-description to stereo audio, with independent stage devices."""

    def init(self, module_manager: ModuleManager, config: MiniMaxMusic3PipelineConfig, reference: Any) -> None:
        from diffusers.modular_pipelines.minimax_music3.decoders import MiniMaxMusic3VocoderDecodeStep

        for runtime in (config.semantic_config, config.denoise_config, config.decode_config):
            parallel = runtime.parallel_config
            parallel.validate()
            if (
                any(getattr(parallel, name) != 1 for name in ("sp_ring_degree", "dp_degree", "cfg_degree", "pp_degree"))
                or parallel.enable_fsdp
            ):
                raise NotImplementedError("Music3 supports Ulysses SP and TP; Ring/DP/CFG/PP/FSDP are unsupported")
            if runtime.quant_config.enabled and runtime.quant_config.weight_block_size is not None:
                raise NotImplementedError("Music3 FP8 GEMM uses per-output-channel weights, not block quantization")
            if runtime.quant_config.enabled and (
                runtime.quant_config.quant_type != QuantType.FP8
                or runtime.quant_config.kernel_backend not in (QuantKernelBackend.AUTO, QuantKernelBackend.TF_KERNEL)
            ):
                raise NotImplementedError("Music3 quantization requires native TF-kernel FP8")
        if config.decode_config.quant_config.enabled or config.decode_config.parallel_config.world_size != 1:
            raise NotImplementedError("Music3 vocoder uses upstream single-device BF16")
        if config.semantic_config.parallel_config.sp_ulysses_degree != 1:
            raise NotImplementedError("Sequence parallelism applies to Flow Matching, not autoregressive decoding")
        if (
            config.semantic_config.attention_config.attn_impl != AttnImplType.TORCH_SDPA
            or config.decode_config.attention_config.attn_impl != AttnImplType.TORCH_SDPA
        ):
            raise NotImplementedError("Music3 AR and vocoder retain upstream attention")
        if config.denoise_config.attention_config.attn_impl not in (AttnImplType.TORCH_SDPA, AttnImplType.SOL_ATTN):
            raise NotImplementedError("Music3 FM supports SDPA and Sol attention")
        from diffusers.modular_pipelines.minimax_music3.modular_blocks_minimax_music3 import (
            MiniMaxMusic3CoreDenoiseStep,
            MiniMaxMusic3SemanticGenerationStep,
        )

        self.config = config
        self._model_info = module_manager.get_model_info()
        self.sampling_rate = reference.sampling_rate
        self.semantic_stage = Music3SemanticStage(
            "music3_semantic",
            module_manager,
            reference,
            MiniMaxMusic3SemanticGenerationStep(),
            config.semantic_config,
            ["language_model", "rvq_depth_decoder"],
        )
        self.denoise_stage = Music3DenoiseStage(
            "music3_denoise",
            module_manager,
            reference,
            MiniMaxMusic3CoreDenoiseStep(),
            config.denoise_config,
            ["condition_encoder", "transformer"],
        )
        self.decode_stage = Music3DecodeStage(
            "music3_decode",
            module_manager,
            reference,
            MiniMaxMusic3VocoderDecodeStep(),
            config.decode_config,
            ["vocoder"],
        )

        if self.semantic_stage.runtime.frame_rate != reference.frame_rate:
            raise ValueError("The upstream semantic block view requires this checkpoint's 25 Hz frame rate")
        if self.decode_stage.runtime.latent_hop_length != reference.latent_hop_length:
            raise ValueError("The upstream decode block view requires this checkpoint's 512-sample latent hop")

        if config.depth_cuda_graph:
            decoder = DepthDecoderGraph(self.semantic_stage.rvq_depth_decoder)
            self.semantic_stage.rvq_depth_decoder = decoder
            self.semantic_stage.runtime.register_components(rvq_depth_decoder=decoder)
        flow = Music3FlowAdapter(
            self.denoise_stage.transformer, config.denoise_config.attention_config, cuda_graph=config.flow_cuda_graph
        )
        self.denoise_stage.transformer = flow
        self.denoise_stage.runtime.register_components(transformer=flow)
        self.clear_memory_after_call = False
        self._semantic_handoff: WorkerTensorChannel | None = None
        semantic_parallel = config.semantic_config.parallel_config.world_size > 1
        denoise_parallel = config.denoise_config.parallel_config.world_size > 1
        if denoise_parallel:
            self._semantic_handoff = WorkerTensorChannel(
                config.denoise_config.parallel_config.world_size,
                timeout=max(
                    config.semantic_config.parallel_config.timeout, config.denoise_config.parallel_config.timeout
                ),
            )
        try:
            if semantic_parallel:
                self.semantic_stage = ParallelWorker(
                    self.semantic_stage,
                    tensor_output_channel=self._semantic_handoff,
                    tensor_output_methods=("process",) if self._semantic_handoff is not None else (),
                )
            elif self._semantic_handoff is not None:
                self._semantic_handoff.bind_producer()
            if denoise_parallel:
                self.denoise_stage = ParallelWorker(
                    self.denoise_stage,
                    tensor_input_channels=(self._semantic_handoff,),
                )
        except Exception:
            self.close()
            raise

    def _get_stages(self) -> list[BaseStage]:
        return [self.semantic_stage, self.denoise_stage, self.decode_stage]

    def close(self) -> None:
        """Stop distributed stage workers explicitly."""
        # Downstream workers can hold CUDA IPC views of upstream outputs.
        for stage in reversed(self._get_stages()):
            if isinstance(stage, ParallelWorker):
                stage.close()
        if self._semantic_handoff is not None:
            self._semantic_handoff.close()

    @classmethod
    def from_pretrained(
        cls,
        model_root: str,
        config: MiniMaxMusic3PipelineConfig | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> MiniMaxMusic3Pipeline:
        try:
            from diffusers import MiniMaxMusic3ModularPipeline
        except ImportError as exc:
            raise ImportError("MiniMax Music3 requires diffusers>=0.40 with MiniMaxMusic3ModularPipeline") from exc
        config = config or MiniMaxMusic3PipelineConfig(
            semantic_config=ModelRuntimeConfig(torch_dtype=torch_dtype),
            denoise_config=ModelRuntimeConfig(torch_dtype=torch_dtype),
            decode_config=ModelRuntimeConfig(torch_dtype=torch_dtype),
        )
        reference = MiniMaxMusic3ModularPipeline.from_pretrained(model_root)
        reference.load_components(
            pretrained_model_name_or_path=model_root,
            torch_dtype={
                "language_model": config.semantic_config.torch_dtype,
                "rvq_depth_decoder": config.semantic_config.torch_dtype,
                "condition_encoder": config.denoise_config.torch_dtype,
                "transformer": config.denoise_config.torch_dtype,
                "vocoder": config.decode_config.torch_dtype,
                "default": torch_dtype,
            },
        )
        for token in ("<|caption_start|>", "<|lyrics_start|>", "<|audio_start|>"):
            ids = reference.tokenizer.encode(token, add_special_tokens=False)
            if len(ids) != 1 or not 0 <= ids[0] < reference.language_model.config.vocab_size:
                raise ValueError("Incomplete or incompatible Music3 tokenizer; download the complete tokenizer folder")
        manager = ModuleManager(device="cpu", torch_dtype=torch_dtype)
        for name in ["language_model", "rvq_depth_decoder", "condition_encoder", "transformer", "vocoder"]:
            manager.add_module(getattr(reference, name), name, path=model_root)
        pipe = cls(device="cuda", torch_dtype=torch_dtype)
        pipe.init(manager, config, reference)
        return pipe

    @torch.inference_mode()
    def __call__(
        self, prompt: str, lyrics: str, audio_duration: float = 60.0, num_inference_steps: int = 30, seed: int = 7
    ) -> torch.Tensor:
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(lyrics, str) or not lyrics.strip():
            raise ValueError("prompt and lyrics must be non-empty strings")
        if not math.isfinite(audio_duration) or not 0 < audio_duration <= 360:
            raise ValueError("audio_duration must be positive and at most 360 seconds (9000 frames)")
        if not isinstance(num_inference_steps, int) or num_inference_steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        from diffusers.modular_pipelines.modular_pipeline import PipelineState

        state = PipelineState()
        for key, value in dict(
            prompt=prompt,
            lyrics=lyrics,
            audio_duration=audio_duration,
            num_inference_steps=num_inference_steps,
            output_type="pt",
            generator=torch.Generator(device="cpu").manual_seed(seed),
        ).items():
            state.set(key, value)
        for stage in self._get_stages():
            if isinstance(stage, ParallelWorker):
                payload = state.to_dict()
                if stage is self.denoise_stage and not isinstance(self.semantic_stage, ParallelWorker):
                    payload = self._semantic_handoff.send(payload)
                state = PipelineState(**stage.process(payload, sync=True))
            else:
                state = stage.process(state)
        return state.get("audios").cpu()
