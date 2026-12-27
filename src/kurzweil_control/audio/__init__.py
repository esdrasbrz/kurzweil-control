"""CoreAudio device enumeration, multi-channel capture, and onset alignment."""

from kurzweil_control.audio.align import (
    AlignmentResult,
    OnsetResult,
    align_to_reference,
    detect_onset,
    ensure_stereo,
    match_loudness,
    to_mono,
    trim_to_onset,
)
from kurzweil_control.audio.capture import (
    AudioCaptureEngine,
    AudioCaptureError,
    AudioPermissionError,
    CapturedAudio,
    PersistentCaptureSession,
    check_tcc_all_zero,
    compute_level_stats,
)
from kurzweil_control.audio.devices import (
    AudioDeviceInfo,
    AudioDeviceNotFoundError,
    ChannelMeterResult,
    InputProbeResult,
    list_audio_devices,
    parse_input_channels,
    probe_inputs,
    resolve_device,
)

__all__ = [
    "AlignmentResult",
    "AudioCaptureEngine",
    "AudioCaptureError",
    "AudioDeviceInfo",
    "AudioDeviceNotFoundError",
    "AudioPermissionError",
    "CapturedAudio",
    "ChannelMeterResult",
    "InputProbeResult",
    "OnsetResult",
    "PersistentCaptureSession",
    "align_to_reference",
    "check_tcc_all_zero",
    "compute_level_stats",
    "detect_onset",
    "ensure_stereo",
    "list_audio_devices",
    "match_loudness",
    "parse_input_channels",
    "probe_inputs",
    "resolve_device",
    "to_mono",
    "trim_to_onset",
]
