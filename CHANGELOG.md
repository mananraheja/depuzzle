# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Fixed

- Fixed `OllamaBackend._parse_ollama_ps` to select the row matching `self.model` (matching untagged names against `<name>:latest`) instead of always reading the first row, and raise a `RuntimeError` if the model is not listed.

## [0.3.2] - 2026-11-16

### Added

- Added a versioned JSON trace schema (`schema_version: 1`).
- Preserved compatibility with legacy traces that do not include a schema version.
- Added strict validation for runtime durations and token counts when loading traces.
- Added a live Ollama integration test covering warmup, measured inference, runtime statistics, backend metadata, and trace save/load round-tripping.

### Changed

- Reconstruct typed lifecycle, execution, backend metadata, and runtime statistics when loading traces.
- Improved comparison output for missing runtime measurements.

### Testing

- Added regression tests rejecting boolean schema versions, invalid or negative runtime durations, non-finite durations, and invalid token counts.
- Added end-to-end Ollama inference coverage for local environments with the `llama3.2:3b` model installed.

## [0.3.1] - 2026-09-03

### Added

- Added backend-specific CPU, GPU, and hybrid execution control for Ollama.
- Added GPU layer configuration for hybrid execution.
- Added automatic transformer layer-count detection from Ollama model metadata.
- Added repeated inference runs with the `--runs` CLI option.
- Added separate JSON trace artifacts for each profiling run.
- Added deterministic trace filenames based on model, execution configuration, lifecycle, and run number.

### Changed

- Updated Ollama execution configuration to control GPU layer offloading.
- Updated CPU execution to request zero GPU layers.
- Updated GPU execution to request all available model layers.
- Updated hybrid execution to require an explicit GPU layer count.
- Updated profiling output to display each inference run independently.

### Testing

- Added integration tests for CPU, GPU, and hybrid execution configuration.
- Added integration tests for dynamic transformer layer-count detection.
- Added validation tests for invalid hybrid GPU layer configurations.
- Added tests for repeated profiling runs and trace output.
- Verified single-run, multi-run, and invalid output configurations through the CLI.

## [0.3.0] - 2026-08-25

### Added

- Added explicit inference run lifecycle configuration:
  - `cold`
  - `warmup`
  - `hot`

- Added execution configuration:
  - `cpu`
  - `gpu`
  - `hybrid`

- Added `ProfileConfig` for grouping lifecycle and execution settings.

- Added lifecycle metadata to `InferenceTrace`.

- Added execution configuration metadata to `InferenceTrace`.

- Added backend lifecycle operations:
  - `prepare()`
  - `unload()`

- Added Ollama model lifecycle integration for preparing and unloading models.

- Added CLI options for selecting inference lifecycle and execution configuration.

- Added lifecycle-aware profiling behavior.

- Added test coverage for:
  - lifecycle configuration
  - lifecycle-aware profiling
  - trace lifecycle metadata
  - execution configuration
  - backend model preparation and unloading

### Changed

- Updated `Profiler` to accept a `ProfileConfig`.

- Updated backend interfaces to support model lifecycle management.

- Updated inference traces to record how each run was configured.

- Updated test fixtures to support lifecycle and execution configuration.

### Testing

- Added unit tests for cold, warmup, and hot profiling behavior.

- Added integration tests for Ollama model preparation and unloading.

- Updated existing profiler, metrics, model, and MCP tests for the new profiling configuration.

### Notes

- Execution device configuration is currently represented in the profiling model and trace.
- Backend-specific CPU/GPU/hybrid execution control is not yet implemented.
- Backend runtime statistics, model load time, prefill latency, and decode latency are planned for the next v0.3.x iteration.

## [0.2.4] - 2026-08-13

### Added

- Separate workflow for Release and Release-Test.
- Testing release and release-test workflows.

## [0.2.1] - 2026-08-12

### Fixed

- TestPyPI package upload and successful clean install
- PyPI package upload and successful clean install with pip install depuzzle.

## [0.2.0] - 2026-07-28

### Added

- Added runtime metadata collection for inference runs.
- Added backend runtime information to trace summaries:
  - Backend name
  - Processor utilization (CPU/GPU split)
  - Context length
- Added runtime metadata to JSON trace outputs.
- Added runtime comparison support for `depuzzle compare`.
- Added shared test fixtures using `conftest.py`.
- Added integration test coverage for Ollama backend functionality.

### Changed

- Updated trace summaries to display runtime information separately from inference metrics.
- Improved comparison output by separating runtime configuration from performance metrics.
- Refactored tests to use reusable fake backends and fake traces.
- Improved handling of missing runtime information.

### Fixed

- Fixed trace summary output formatting.
- Fixed comparison handling when runtime metadata is unavailable.
- Fixed CI failures caused by integration tests requiring Ollama.

### Testing

- Added unit tests for runtime metadata.
- Added tests for runtime comparison.
- Added Ollama integration test markers.
- Improved GitHub Actions CI workflow.

## [0.1.0] - 2026-07-24

### Added

- Initial release of depuzzle.
- CLI for profiling local LLM inference.
- Support for profiling Ollama models.
- Token-level inference trace collection.
- JSON trace export.
- Trace loading utilities.
- Inference metrics including:
  - token count
  - total latency
  - time to first token (TTFT)
  - tokens per second
- Trace comparison command.
- Rich terminal output for summaries and comparisons.
- Unit test suite.
- GitHub Actions continuous integration.
- Project documentation and installation instructions.

### Changed

- Established the initial project architecture around:
  - Backends
  - Profiler
  - Trace models
  - Metrics
  - CLI

### Fixed

- Initial public release.