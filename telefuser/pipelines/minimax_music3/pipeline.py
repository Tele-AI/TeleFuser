"""MiniMax Music3 using the upstream numerical blocks and TeleFuser stage lifecycle."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from telefuser.core.base_pipeline import BasePipeline
from telefuser.core.base_stage import BaseStage, with_model_offload
from telefuser.core.config import AttnImplType, ModelRuntimeConfig
from telefuser.core.module_manager import ModuleManager


@dataclass
class MiniMaxMusic3PipelineConfig:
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
        self.model_names = model_names
        self.runtime = block.init_pipeline()
        components = {}
        for spec in block.expected_components:
            component = manager.fetch_module(spec.name) if spec.name in model_names else getattr(reference, spec.name)
            components[spec.name] = component
            if spec.name in model_names:
                setattr(self, spec.name, component)
        self.runtime.register_components(**components)

    def _execute(self, state: Any) -> Any:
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
        return state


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
            if (
                any(
                    getattr(parallel, name) != 1
                    for name in (
                        "tp_degree",
                        "sp_ulysses_degree",
                        "sp_ring_degree",
                        "dp_degree",
                        "cfg_degree",
                        "pp_degree",
                    )
                )
                or parallel.enable_fsdp
                or len(parallel.device_ids or []) > 1
            ):
                raise NotImplementedError("Music3 supports stage device placement, not SP/TP or distributed workers")
            if runtime.quant_config.enabled:
                raise NotImplementedError("Music3 online quantization is not implemented")
            if runtime.attention_config.attn_impl != AttnImplType.TORCH_SDPA:
                raise NotImplementedError("Music3 currently uses the upstream SDPA attention backend")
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

    def _get_stages(self) -> list[BaseStage]:
        return [self.semantic_stage, self.denoise_stage, self.decode_stage]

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
            state = stage.process(state)
        return state.get("audios").cpu()
