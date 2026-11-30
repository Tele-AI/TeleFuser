"""LiveKit worker lifecycle for TeleFuser stream pipelines."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncGenerator
from typing import Any, Protocol

from telefuser.service.api.stream_schema import StreamChunkMessage, StreamDoneMessage, serialisable_chunk
from telefuser.service.core.stream_pipeline_service import STREAM_MODE_BIDIRECTIONAL, STREAM_MODE_SERVER_PUSH
from telefuser.utils.logging import logger

from .config import LiveKitServeConfig
from .data_protocol import TF_CONTROL_TOPIC, normalize_control_message
from .media_bridge import split_chunk_media
from .pipeline_adapter import LiveKitPipelineAdapter
from .room_client import LiveKitRoomClient, RoomClient
from .schemas import SessionStatus
from .session_registry import SessionRecord
from .token_service import LiveKitTokenService

_ROOM_DISCONNECT_TIMEOUT_SECONDS = 5.0
_CONTROLLER_JOIN_TIMEOUT_SECONDS = 60.0
_VIDEO_DRAIN_GRACE_SECONDS = 0.5
_DELIVERY_ACK_TIMEOUT_SECONDS = 15.0
_VIDEO_TRACK_SUBSCRIPTION_GRACE_SECONDS = 2.0
_CONTROL_QUEUE_CAPACITY = 64


class WorkerEventSink(Protocol):
    """Callbacks used by a worker to report lifecycle changes."""

    def on_worker_status(self, worker_id: str, status: str) -> None: ...
    def on_worker_capacity(self, worker_id: str, capacity: int, profile: dict[str, object] | None = None) -> None: ...
    def on_session_status(self, session_id: str, status: SessionStatus, error: str | None = None) -> None: ...
    def on_pipeline_session(self, session_id: str, pipeline_session_id: str) -> None: ...
    def on_session_finished(self, worker_id: str, session_id: str, error: str | None = None) -> None: ...
    def on_control_received(self, worker_id: str, session_id: str) -> None: ...
    def on_participant_event(self, session_id: str, event: str, identity: str, count: int) -> None: ...
    def on_chunk_published(
        self, worker_id: str, session_id: str, frames: int, first_frame_at: float | None = None
    ) -> None: ...
    def on_model_output(
        self,
        worker_id: str,
        session_id: str,
        payload: dict,
        runtime_metrics: dict | None = None,
        session_runtime_metrics: dict | None = None,
    ) -> None: ...


class NullWorkerEventSink:
    """No-op worker event sink for tests and isolated worker use."""

    def on_worker_status(self, worker_id: str, status: str) -> None:
        return None

    def on_worker_capacity(self, worker_id: str, capacity: int, profile: dict[str, object] | None = None) -> None:
        return None

    def on_session_status(self, session_id: str, status: SessionStatus, error: str | None = None) -> None:
        return None

    def on_pipeline_session(self, session_id: str, pipeline_session_id: str) -> None:
        return None

    def on_session_finished(self, worker_id: str, session_id: str, error: str | None = None) -> None:
        return None

    def on_control_received(self, worker_id: str, session_id: str) -> None:
        return None

    def on_participant_event(self, session_id: str, event: str, identity: str, count: int) -> None:
        return None

    def on_chunk_published(
        self, worker_id: str, session_id: str, frames: int, first_frame_at: float | None = None
    ) -> None:
        return None

    def on_model_output(
        self,
        worker_id: str,
        session_id: str,
        payload: dict,
        runtime_metrics: dict | None = None,
        session_runtime_metrics: dict | None = None,
    ) -> None:
        return None


class LiveKitWorker:
    """Owns one active LiveKit room and one active TeleFuser pipeline session."""

    def __init__(
        self,
        *,
        worker_id: str,
        config: LiveKitServeConfig,
        pipeline_file: str,
        token_service: LiveKitTokenService,
        event_sink: WorkerEventSink | None = None,
        pipeline_adapter: LiveKitPipelineAdapter | None = None,
        room_client: RoomClient | None = None,
        gpu_num: int = 1,
    ) -> None:
        self.worker_id = worker_id
        self.config = config
        self.pipeline_file = pipeline_file
        self.token_service = token_service
        self.event_sink = event_sink or NullWorkerEventSink()
        self.pipeline_adapter = pipeline_adapter or LiveKitPipelineAdapter()
        self.room_client = room_client or LiveKitRoomClient()
        self._publisher_frame_tracking_enabled = False
        self._publisher_progress_sequence = 0
        self.gpu_num = gpu_num
        self._active_session_id: str | None = None
        self._pipeline_session_id: str | None = None
        self._delivery_ack_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._control_queue: asyncio.Queue[tuple[dict[str, Any], float] | None] | None = None
        self._control_consumer_task: asyncio.Task[None] | None = None
        self._control_loop: asyncio.AbstractEventLoop | None = None
        self._control_received = 0
        self._control_processed = 0
        self._control_dropped = 0
        self._control_queue_max_depth = 0
        self._control_callback_seconds_total = 0.0
        self._control_callback_seconds_max = 0.0
        self._control_processing_seconds_total = 0.0
        self._control_processing_seconds_max = 0.0
        self._control_queue_wait_seconds_total = 0.0
        self._control_queue_wait_seconds_max = 0.0
        self._media_decode_seconds_total = 0.0
        self._media_decode_seconds_max = 0.0

    async def start(self, *, skip_validation: bool = False) -> None:
        """Load the stream pipeline owned by this worker."""
        self.pipeline_adapter.start(self.pipeline_file, skip_validation=skip_validation, gpu_num=self.gpu_num)
        self.event_sink.on_worker_status(self.worker_id, "idle")

    async def stop(self) -> None:
        """Stop the worker and close any active session."""
        self._stop_event.set()
        await self._close_active_session()
        await self.pipeline_adapter.aclose()
        self.event_sink.on_worker_status(self.worker_id, "stopped")

    async def run_session(self, record: SessionRecord) -> None:
        """Join a LiveKit room, create a pipeline session, and publish output chunks."""
        if self._active_session_id is not None:
            raise RuntimeError(f"Worker {self.worker_id} is already running a session")

        self._delivery_ack_event.clear()
        self._active_session_id = record.session_id
        self._stop_event.clear()
        self._control_loop = asyncio.get_running_loop()
        self._control_queue = asyncio.Queue(maxsize=_CONTROL_QUEUE_CAPACITY)
        self._control_consumer_task = asyncio.create_task(
            self._consume_control_messages(),
            name=f"control-consumer-{record.session_id}",
        )
        self._reset_transport_metrics()
        error: str | None = None
        try:
            self.event_sink.on_worker_status(self.worker_id, "joining_room")
            self.event_sink.on_session_status(record.session_id, "joining_room")
            worker_token = self.token_service.create_token(
                identity=f"telefuser-{self.worker_id}",
                room_name=record.room_name,
                role="worker",
            )
            set_participant_event_handler = getattr(self.room_client, "set_participant_event_handler", None)
            if callable(set_participant_event_handler):
                set_participant_event_handler(
                    lambda event, identity, count: self.event_sink.on_participant_event(
                        record.session_id, event, identity, count
                    )
                )
            await self.room_client.connect(
                self.config.livekit_url,
                worker_token,
                lambda message, topic, identity: self._on_data_message(record, message, topic, identity),
            )
            await self.room_client.wait_for_participant(
                record.controller_identity,
                timeout_s=_CONTROLLER_JOIN_TIMEOUT_SECONDS,
            )

            self.event_sink.on_worker_status(self.worker_id, "starting_pipeline")
            self.event_sink.on_session_status(record.session_id, "starting_pipeline")
            if self.pipeline_adapter.stream_mode == STREAM_MODE_BIDIRECTIONAL:
                self._pipeline_session_id = self.pipeline_adapter.create_session(record.config)
                self._publisher_progress_sequence = 0
                self._publisher_frame_tracking_enabled = self._enable_publisher_frame_tracking()
                self.event_sink.on_pipeline_session(record.session_id, self._pipeline_session_id)
                chunks = self.pipeline_adapter.pull_chunks(self._pipeline_session_id)
            elif self.pipeline_adapter.stream_mode == STREAM_MODE_SERVER_PUSH:
                chunks = self.pipeline_adapter.stream_task(record.config)
            else:
                raise RuntimeError(f"Unsupported stream mode: {self.pipeline_adapter.stream_mode}")

            self.event_sink.on_worker_status(self.worker_id, "running")
            self.event_sink.on_session_status(record.session_id, "running")
            await self.room_client.publish_status(
                StreamChunkMessage(
                    session_id=record.session_id,
                    data={
                        "type": "status",
                        "stage": "worker_running",
                        "worker_id": self.worker_id,
                    },
                ).model_dump(mode="json")
            )
            await self._publish_pipeline_chunks(
                record.session_id,
                chunks,
                wait_for_delivery_ack=record.config.get("delivery_mode") == "lossless",
            )
        except asyncio.CancelledError:
            error = "cancelled"
            raise
        except Exception as exc:
            error = str(exc)
            logger.exception(f"LiveKit worker failed: worker={self.worker_id} session={record.session_id}")
            self.event_sink.on_session_status(record.session_id, "failed", error=error)
            with contextlib.suppress(Exception):
                await self.room_client.publish_status(
                    StreamChunkMessage(
                        session_id=record.session_id,
                        error=error,
                        data={
                            "type": "error",
                            "error": error,
                        },
                    ).model_dump(mode="json")
                )
        finally:
            await self._stop_control_consumer()
            await self._close_active_session()
            self.event_sink.on_session_finished(self.worker_id, record.session_id, error)

    async def stop_session(self, session_id: str) -> None:
        """Request the active session to stop."""
        if self._active_session_id != session_id:
            return
        self._stop_event.set()
        if self._pipeline_session_id is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self.pipeline_adapter.push_chunk, self._pipeline_session_id, {"type": "stop"})

    def _enable_publisher_frame_tracking(self) -> bool:
        pipeline_session_id = self._pipeline_session_id
        callback = getattr(self.pipeline_adapter, "enable_publisher_frame_tracking", None)
        if pipeline_session_id is None or not callable(callback):
            return False
        try:
            return bool(callback(pipeline_session_id))
        except Exception as exc:  # pragma: no cover - feedback must never stop media publication
            logger.warning(
                "Could not enable publisher frame tracking: worker=%s session=%s error=%s",
                self.worker_id,
                pipeline_session_id,
                exc,
            )
            return False

    def _report_publisher_frame_progress(self, *, event: str, frames_delta: int) -> None:
        if not self._publisher_frame_tracking_enabled or self._pipeline_session_id is None:
            return
        callback = getattr(self.pipeline_adapter, "report_publisher_frame_progress", None)
        if not callable(callback):
            self._publisher_frame_tracking_enabled = False
            return
        self._publisher_progress_sequence += 1
        try:
            reported = callback(
                self._pipeline_session_id,
                event=event,
                frames_delta=frames_delta,
                sequence=self._publisher_progress_sequence,
                observed_monotonic_seconds=time.monotonic(),
            )
            if not reported:
                self._publisher_frame_tracking_enabled = False
        except Exception as exc:  # pragma: no cover - feedback must never stop media publication
            self._publisher_frame_tracking_enabled = False
            logger.warning(
                "Could not report publisher frame progress: worker=%s session=%s error=%s",
                self.worker_id,
                self._pipeline_session_id,
                exc,
            )

    def _abandon_publisher_frames(self, *, tracking: bool, total_frames: int, published_frames: int) -> None:
        """Release frame credit for a chunk that will not reach LiveKit."""
        if not tracking or published_frames >= total_frames:
            return
        self._report_publisher_frame_progress(
            event="abandoned",
            frames_delta=-(total_frames - published_frames),
        )

    def _on_data_message(
        self,
        record: SessionRecord,
        message: bytes | str | dict[str, Any],
        topic: str,
        sender_identity: str,
    ) -> None:
        callback_started = time.perf_counter()
        if self._pipeline_session_id is None:
            return
        try:
            chunk = normalize_control_message(
                message,
                topic=topic,
                session_id=record.session_id,
                sender_identity=sender_identity,
                controller_identity=record.controller_identity,
                max_bytes=self.config.max_data_message_bytes,
            )
        except Exception as exc:
            logger.warning(f"LiveKit control message rejected: session={record.session_id} error={exc}")
            return
        if chunk.get("type") == "delivery_ack":
            self._delivery_ack_event.set()
            return
        loop = self._control_loop
        if loop is None or self._control_queue is None:
            return
        try:
            loop.call_soon_threadsafe(self._enqueue_control_message, chunk, callback_started)
        except RuntimeError:
            return

        callback_seconds = time.perf_counter() - callback_started
        self._control_callback_seconds_total += callback_seconds
        self._control_callback_seconds_max = max(self._control_callback_seconds_max, callback_seconds)
        self._control_received += 1

    def _enqueue_control_message(self, chunk: dict[str, Any], received_at: float) -> None:
        """Enqueue a validated control message without blocking the LiveKit callback."""
        queue = self._control_queue
        if queue is None:
            return
        try:
            queue.put_nowait((chunk, received_at))
        except asyncio.QueueFull:
            self._control_dropped += 1
            if chunk.get("type") == "stop":
                while True:
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                queue.put_nowait((chunk, received_at))
            else:
                logger.warning(
                    "Control queue is full, dropping message: worker=%s session=%s type=%s",
                    self.worker_id,
                    self._active_session_id,
                    chunk.get("type"),
                )
        self._control_queue_max_depth = max(self._control_queue_max_depth, queue.qsize())

    async def _consume_control_messages(self) -> None:
        """Consume controls in order outside the LiveKit callback path."""
        queue = self._control_queue
        if queue is None:
            return
        while True:
            item = await queue.get()
            if item is None:
                return
            chunk, received_at = item
            processing_started = time.perf_counter()
            queue_wait_seconds = max(0.0, processing_started - received_at)
            try:
                control_callback = getattr(self.event_sink, "on_control_received", None)
                if callable(control_callback):
                    control_callback(self.worker_id, self._active_session_id or "")
                pipeline_session_id = self._pipeline_session_id
                if pipeline_session_id is not None:
                    await asyncio.to_thread(self.pipeline_adapter.push_chunk, pipeline_session_id, chunk)
                if chunk.get("type") == "stop":
                    self._stop_event.set()
            except Exception:
                self._stop_event.set()
                logger.exception(
                    "Control message processing failed: worker=%s session=%s type=%s",
                    self.worker_id,
                    self._active_session_id,
                    chunk.get("type"),
                )
            processing_seconds = time.perf_counter() - processing_started
            self._control_processed += 1
            self._control_processing_seconds_total += processing_seconds
            self._control_processing_seconds_max = max(self._control_processing_seconds_max, processing_seconds)
            self._control_queue_wait_seconds_total += queue_wait_seconds
            self._control_queue_wait_seconds_max = max(self._control_queue_wait_seconds_max, queue_wait_seconds)

    async def _stop_control_consumer(self) -> None:
        task = self._control_consumer_task
        queue = self._control_queue
        self._control_consumer_task = None
        self._control_queue = None
        self._control_loop = None
        if task is None:
            return
        if queue is not None:
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(None)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    def _reset_transport_metrics(self) -> None:
        self._control_received = 0
        self._control_processed = 0
        self._control_dropped = 0
        self._control_queue_max_depth = 0
        self._control_callback_seconds_total = 0.0
        self._control_callback_seconds_max = 0.0
        self._control_processing_seconds_total = 0.0
        self._control_processing_seconds_max = 0.0
        self._control_queue_wait_seconds_total = 0.0
        self._control_queue_wait_seconds_max = 0.0
        self._media_decode_seconds_total = 0.0
        self._media_decode_seconds_max = 0.0

    def _transport_metrics(self) -> dict[str, float | int]:
        return {
            "control_received": self._control_received,
            "control_processed": self._control_processed,
            "control_dropped": self._control_dropped,
            "control_queue_max_depth": self._control_queue_max_depth,
            "control_callback_seconds_total": self._control_callback_seconds_total,
            "control_callback_seconds_max": self._control_callback_seconds_max,
            "control_processing_seconds_total": self._control_processing_seconds_total,
            "control_processing_seconds_max": self._control_processing_seconds_max,
            "control_queue_wait_seconds_total": self._control_queue_wait_seconds_total,
            "control_queue_wait_seconds_max": self._control_queue_wait_seconds_max,
            "media_decode_seconds_total": self._media_decode_seconds_total,
            "media_decode_seconds_max": self._media_decode_seconds_max,
        }

    async def _publish_pipeline_chunks(
        self,
        session_id: str,
        chunks: AsyncGenerator[dict, None],
        *,
        wait_for_delivery_ack: bool,
    ) -> None:
        chunk_count = 0
        published_frames = 0
        next_frame_at: float | None = None
        async for chunk in chunks:
            track_publisher_frames = self._publisher_frame_tracking_enabled and chunk.get("type") == "chunk"
            chunk_published_frames = 0

            decode_started = time.perf_counter()
            frames, audio, metadata = split_chunk_media(chunk)
            decode_seconds = time.perf_counter() - decode_started
            self._media_decode_seconds_total += decode_seconds
            self._media_decode_seconds_max = max(self._media_decode_seconds_max, decode_seconds)
            if self._stop_event.is_set():
                self._abandon_publisher_frames(
                    tracking=track_publisher_frames,
                    total_frames=len(frames),
                    published_frames=chunk_published_frames,
                )
                break
            model_output_callback = getattr(self.event_sink, "on_model_output", None)
            if callable(model_output_callback) and self._pipeline_session_id is not None:
                chunk_data_for_metrics = chunk.get("data") if isinstance(chunk.get("data"), dict) else chunk
                scheduler = (
                    chunk_data_for_metrics.get("scheduler") if isinstance(chunk_data_for_metrics, dict) else None
                )
                model_output_callback(
                    self.worker_id,
                    self._pipeline_session_id,
                    {
                        "type": chunk.get("type"),
                        "fps": chunk_data_for_metrics.get("fps", chunk.get("fps", self.config.default_fps)),
                        "scheduler": dict(scheduler) if isinstance(scheduler, dict) else {},
                        "frame_count": len(frames),
                    },
                )
            decoded_ready_at = chunk.get("timestamp")
            publish_started_at = time.time()
            publish_started_monotonic = time.monotonic()
            chunk_data = chunk.get("data") if isinstance(chunk.get("data"), dict) else chunk
            fps_value = chunk_data.get("fps", chunk.get("fps", self.config.default_fps))
            try:
                fps = float(fps_value)
            except (TypeError, ValueError):
                fps = float(self.config.default_fps)
            if fps <= 0:
                fps = float(self.config.default_fps)
            frame_interval = 1.0 / fps
            if frames and published_frames == 0 and wait_for_delivery_ack:
                height, width = frames[0].shape[:2]
                try:
                    await self.room_client.publish_video_track("telefuser-output", width, height, fps=fps)
                    await asyncio.sleep(_VIDEO_TRACK_SUBSCRIPTION_GRACE_SECONDS)
                except (asyncio.CancelledError, Exception):
                    self._abandon_publisher_frames(
                        tracking=track_publisher_frames,
                        total_frames=len(frames),
                        published_frames=chunk_published_frames,
                    )
                    raise

            first_frame_at: float | None = None
            for frame in frames:
                if self._stop_event.is_set():
                    break
                now = time.monotonic()
                if next_frame_at is None or now - next_frame_at > frame_interval:
                    next_frame_at = now
                delay = next_frame_at - now
                try:
                    if delay > 0:
                        await asyncio.sleep(delay)
                    await self.room_client.publish_video_frame(frame, fps=fps)
                except (asyncio.CancelledError, Exception):
                    self._abandon_publisher_frames(
                        tracking=track_publisher_frames,
                        total_frames=len(frames),
                        published_frames=chunk_published_frames,
                    )
                    raise
                chunk_published_frames += 1
                if track_publisher_frames:
                    self._report_publisher_frame_progress(event="submitted", frames_delta=-1)
                if first_frame_at is None:
                    first_frame_at = time.monotonic()
                next_frame_at += frame_interval
                published_frames += 1

            self._abandon_publisher_frames(
                tracking=track_publisher_frames,
                total_frames=len(frames),
                published_frames=chunk_published_frames,
            )
            if self._stop_event.is_set():
                break
            if audio is not None:
                await self.room_client.publish_audio_frame(
                    audio.pcm,
                    sample_rate=audio.sample_rate,
                    channels=audio.channels,
                )

            if frames:
                published_callback = getattr(self.event_sink, "on_chunk_published", None)
                if callable(published_callback):
                    published_callback(self.worker_id, session_id, len(frames), first_frame_at)
                chunk_count += 1
                metadata["transport_measurement"] = {
                    "decoded_ready_at": decoded_ready_at if isinstance(decoded_ready_at, int | float) else None,
                    "publish_started_at": publish_started_at,
                    "publish_finished_at": time.time(),
                    "publish_seconds": time.monotonic() - publish_started_monotonic,
                    "decode_seconds": decode_seconds,
                    "frames": len(frames),
                    "pacing": "realtime",
                }
            if metadata:
                index = chunk.get("index")
                if index is None:
                    index = chunk_data.get("index")
                message = StreamChunkMessage(
                    session_id=session_id,
                    index=index if isinstance(index, int) else None,
                    data=serialisable_chunk(metadata),
                )
                await self.room_client.publish_status(message.model_dump(mode="json"))

        done = StreamDoneMessage(
            session_id=session_id,
            total_chunks=chunk_count,
            published_frames=published_frames,
            metrics=self._transport_metrics(),
        ).model_dump(mode="json")
        await self.room_client.publish_status(done)
        if wait_for_delivery_ack and published_frames and not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._delivery_ack_event.wait(), timeout=_DELIVERY_ACK_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                logger.warning(f"LiveKit delivery acknowledgement timed out: session={session_id}")
        elif published_frames and not self._stop_event.is_set():
            # VideoSource accepts frames before the underlying RTP sender has drained them.
            await asyncio.sleep(_VIDEO_DRAIN_GRACE_SECONDS)

    async def _close_active_session(self) -> None:
        pipeline_session_id = self._pipeline_session_id
        self._pipeline_session_id = None
        if pipeline_session_id is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self.pipeline_adapter.close_session, pipeline_session_id)
        try:
            await asyncio.wait_for(
                self.room_client.disconnect(),
                timeout=_ROOM_DISCONNECT_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"LiveKit room disconnect timed out after {_ROOM_DISCONNECT_TIMEOUT_SECONDS:g}s: "
                f"worker={self.worker_id}"
            )
        except Exception as exc:
            logger.warning(f"LiveKit room disconnect failed: worker={self.worker_id} error={exc}")
        self._active_session_id = None
