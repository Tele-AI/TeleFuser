import math

AVATAR_FPS = 24
AVATAR_INPUT_RATE = 24000
AVATAR_CHUNK_BYTES = AVATAR_INPUT_RATE
AVATAR_AUDIO_RATE = 48000
AVATAR_CONTROL_IDLE_SECONDS = 5.0


def model_resolution(width: int, height: int, preset: int) -> tuple[int, int]:
    ratio = math.sqrt((preset * preset) / float(width * height))
    return max(1, round(height * ratio / 16)) * 16, max(1, round(width * ratio / 16)) * 16
