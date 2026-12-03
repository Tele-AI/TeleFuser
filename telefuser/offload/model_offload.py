"""Low-level tensor movement utilities for CPU offloading.

Provides helper functions for moving tensors between CPU and GPU with
pinned memory optimization for faster transfers.
"""

from __future__ import annotations

import ctypes
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from telefuser.core.config import WeightOffloadType
from telefuser.utils.logging import logger

if TYPE_CHECKING:
    from telefuser.core.base_model import BaseModel
    from telefuser.core.config import ModelRuntimeConfig


class SharedWeightRegistration:
    """Own CUDA host registrations for the lifetime of one inference worker."""

    def __init__(self) -> None:
        self._storages: dict[int, torch.UntypedStorage] = {}
        self._failed = False

    def prepare(self, models: Iterable[tuple[BaseModel, ModelRuntimeConfig]]) -> None:
        """Retain shared parameters after worker sharding and optionally page-lock their storage."""
        for model, config in models:
            parallel = config.parallel_config
            if (
                config.offload_config.offload_type == WeightOffloadType.MODEL_CPU_OFFLOAD
                and not parallel.enable_fsdp
                and parallel.tp_degree == parallel.pp_degree == parallel.dp_degree == 1
            ):
                sources = model._retain_shared_cpu_parameters()
                if config.offload_config.pin_cpu_memory:
                    self.register(sources)

    def register(self, sources: Iterable[torch.Tensor]) -> None:
        """Register shared CPU storage once, including parameters that are views."""
        if self._failed:
            return
        try:
            runtime = torch.cuda.cudart()
            # PyTorch exposes cudaHostRegister but not cudaGetLastError. Resolve it
            # from the runtime linked to torch so a failed registration cannot
            # surface again on the worker's next ordinary tensor transfer.
            clear_error = ctypes.CDLL(torch._C.__file__).cudaGetLastError
            for source in sources:
                storage = source.untyped_storage()
                address = storage.data_ptr()
                if not storage.nbytes() or address in self._storages or source.is_pinned():
                    continue
                status = runtime.cudaHostRegister(address, storage.nbytes(), 0)
                if status != runtime.cudaError.success:
                    clear_error()
                    torch.cuda.check_error(status)
                self._storages[address] = storage
        except (AttributeError, OSError, RuntimeError) as error:
            # Worker initialization precedes any transfers from these storages.
            self._failed = True
            self.close()
            logger.warning(f"CUDA host registration failed, using pageable shared weights: {error}")

    def close(self) -> None:
        """Unregister owned ranges after the worker has synchronized the device."""
        for address in list(self._storages):
            torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(address))
            del self._storages[address]


def move_tensors_to_pinned_cpu(tensors: Iterable[torch.Tensor]) -> None:
    """Move tensors to pinned CPU memory for faster H2D transfer.

    Uses pre-allocation strategy to avoid memory doubling:
    1. Allocate pinned buffer first
    2. Copy data into it
    3. Replace original tensor data
    """
    for tensor in tensors:
        if tensor.device.type != "cpu":
            tensor.data = tensor.data.to("cpu").pin_memory()
        elif not tensor.data.is_pinned():
            pinned = torch.empty_like(tensor.data, pin_memory=True)
            pinned.copy_(tensor.data)
            tensor.data = pinned


def move_tensors_to_device(tensors: Iterable[torch.Tensor], device: torch.device, non_blocking: bool = True) -> None:
    """Move tensors to target device, optionally using non-blocking transfer."""
    for tensor in tensors:
        if tensor.device.type == "cpu":
            tensor.data = tensor.data.to(device, non_blocking=non_blocking)
