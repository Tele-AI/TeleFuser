from __future__ import annotations

import asyncio
from types import SimpleNamespace

from telefuser.service.core import stream_pipeline_service as stream_module
from telefuser.service.core.stream_pipeline_service import StreamPipelineService


class _FakeServerPushService:
    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    async def serve(self, request):
        if False:
            yield request


class _BurstServerPushService(_FakeServerPushService):
    async def serve(self, request):
        del request
        for index in range(8):
            yield {"index": index}
            await asyncio.sleep(0)


def test_stream_service_metadata_exposes_startup_performance(
    monkeypatch,
) -> None:
    service = _FakeServerPushService()
    module = SimpleNamespace(get_service=lambda: service)
    monkeypatch.setattr(
        stream_module,
        "load_pipeline_module",
        lambda *args, **kwargs: (module, "fake_module"),
    )
    monkeypatch.setattr(stream_module, "visible_cuda_devices", lambda: ())
    monkeypatch.setattr(
        stream_module,
        "finish_runtime_measurement",
        lambda measurement: {"seconds": 4.0, "memory": []},
    )
    monkeypatch.setattr(
        stream_module,
        "collect_runtime_environment",
        lambda *args, **kwargs: {"torch_version": "test"},
    )
    pipeline_service = StreamPipelineService()

    assert pipeline_service.start_service("fake.py", skip_validation=True) is True
    metadata = pipeline_service.server_metadata()

    assert metadata["performance"]["phases"] == [{"name": "pipeline_init", "seconds": 4.0, "memory": []}]
    assert metadata["environment"] == {"torch_version": "test"}


def test_stream_task_applies_bounded_output_backpressure() -> None:
    async def _run() -> None:
        pipeline_service = StreamPipelineService()
        pipeline_service.service = _BurstServerPushService()
        pipeline_service.stream_mode = stream_module.STREAM_MODE_SERVER_PUSH
        pipeline_service.is_running = True

        received: list[int] = []
        async for chunk in pipeline_service.stream_task({}):
            received.append(chunk["index"])
            await asyncio.sleep(0.005)

        assert received == list(range(8))

    asyncio.run(_run())
