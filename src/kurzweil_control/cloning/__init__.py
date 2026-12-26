"""Closed-loop song-to-synth tone cloning: isolation, DSP features, metrics, visualization, and HIL loop."""

from kurzweil_control.cloning.features import (
    AmplitudeADSRFeatures,
    EngineArchetypeFeatures,
    PitchModFeatures,
    SpectralFilterFeatures,
    StereoFXFeatures,
    TimbreProfile,
    extract_timbre_profile,
)
from kurzweil_control.cloning.isolate import (
    CloningDependencyError,
    IsolationResult,
    MidiProbeStimulus,
    extract_midi_stimulus,
    load_audio,
    midi_to_note_name,
    prepare_target,
    record_from_blackhole,
    resample_audio,
    separate_stems,
)
from kurzweil_control.cloning.loop import (
    CloningSession,
    FactoryAuditionCandidate,
    FactoryAuditionResult,
    IterationRecord,
    SessionConfig,
    VerificationCell,
    VerificationSweepResult,
)
from kurzweil_control.cloning.metrics import (
    ComparisonReport,
    LossBreakdown,
    compare_audio,
    compute_mr_stft_loss,
)
from kurzweil_control.cloning.optimizer import (
    OptimizationResult,
    OptimizationTrial,
    ParameterSpec,
    optimize_continuous_params,
)
from kurzweil_control.cloning.visualize import (
    IterationArtifacts,
    generate_iteration_artifacts,
    render_comparison_plot,
    write_ab_wav,
)

__all__ = [
    "AmplitudeADSRFeatures",
    "CloningDependencyError",
    "CloningSession",
    "ComparisonReport",
    "EngineArchetypeFeatures",
    "FactoryAuditionCandidate",
    "FactoryAuditionResult",
    "IsolationResult",
    "IterationArtifacts",
    "IterationRecord",
    "LossBreakdown",
    "MidiProbeStimulus",
    "OptimizationResult",
    "OptimizationTrial",
    "ParameterSpec",
    "PitchModFeatures",
    "SessionConfig",
    "SpectralFilterFeatures",
    "StereoFXFeatures",
    "TimbreProfile",
    "VerificationCell",
    "VerificationSweepResult",
    "compare_audio",
    "compute_mr_stft_loss",
    "extract_midi_stimulus",
    "extract_timbre_profile",
    "generate_iteration_artifacts",
    "load_audio",
    "midi_to_note_name",
    "optimize_continuous_params",
    "prepare_target",
    "record_from_blackhole",
    "render_comparison_plot",
    "resample_audio",
    "separate_stems",
    "write_ab_wav",
]
