# Native Operator Roadmap

## Phase 1 — Backend-neutral contract (current)

- Operator identity and semantic version.
- Thread-safe registry for backend implementations.
- Explicit backend dispatch with no silent fallback.
- Optional TensorFlow and PyTorch availability adapters.
- LMLM executor adapter through dependency injection.
- Framework-independent unit tests.

## Phase 2 — Native tensor and ABI contract

- Define dtype, shape, strides, device, layout, ownership, and lifetime.
- Specify CPU buffer and GPU device-buffer interoperability.
- Define error/status and cancellation semantics.
- Publish a versioned C ABI only after ownership and ABI rules are tested.

## Phase 3 — Backend implementations

- Adapt the existing TensorFlow `ZeroOut` and `TimeTwo` operations.
- Add equivalent PyTorch implementations and conformance vectors.
- Implement LMLM-native kernels through LMLM's own runtime interfaces.
- Preserve backend-specific optimization and execution semantics.

## Phase 4 — Build and distribution

- Separate core package from optional framework extras.
- Add reproducible CMake builds for native components.
- Add platform and compiler matrix CI.
- Build and test wheels per supported Python/ABI/platform tuple.

## Phase 5 — Performance and production hardening

- Benchmark dispatch overhead separately from kernel time.
- Add concurrency, memory-lifetime, failure, and cancellation tests.
- Add CPU/GPU parity tests and numerical tolerance policies.
- Add sanitizer and ABI compatibility jobs.

## Acceptance criteria

- Core import works with none of the ML frameworks installed.
- An absent backend implementation fails explicitly.
- Operator version conflicts and duplicate registrations are rejected.
- Each supported backend passes shared conformance vectors.
- Native ABI is not declared stable until cross-version ABI tests exist.
