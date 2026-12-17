# LMCache Tests: Structure and Contribution Rules

This document describes the current test layout under `tests/` and the baseline rules for adding new tests.

## Current Structure

Top-level test areas:

- `tests/cli/`: tests for CLI commands and user-facing CLI behavior.
- `tests/integration/`: engine integration tests, one directory per engine, next to the production code in `lmcache/integration/<engine>/`. Tests whose main subject is another LMCache package stay with that package.
- `tests/lmcache_frontend/`: frontend integration tests.
- `tests/lmcache_native/`: tests for the `lmcache.lmcache_native` Python bindings. C++-only tests are in `tests/native/`.
- `tests/native/`: native C++ tests that build without the Python extension; `tests/native/storage_backends/hf3fs/run_tests.py` runs the HF3FS connector against an SDK double.
- `tests/sdk/`: SDK-level tests.
- `tests/tools/`: utility/tooling tests.
- `tests/v1/`: core v1 unit and integration-style tests (multiprocess, distributed, platform, gpu_connector, etc.); representative v1 sub-areas include:
- Top-level files like `tests/test_*.py`: cross-cutting tests (utils, serde, telemetry, observability, and similar).

- `tests/v1/inprocess_contract/`: contracts for APIs still shipped by LMCache and used by the external in-process engine. Run with `pytest -q tests/v1/inprocess_contract/`. Device-specific and shared layout tests also live with their implementations.
- `tests/v1/platform/`: platform abstraction tests. Tests for `lmcache/v1/platform/base/` live in `tests/v1/platform/base/`. Tests for one device vendor live in `tests/v1/platform/devices/<vendor>/`, next to the production code in `lmcache/v1/platform/devices/<vendor>/`; tests outside that directory don't depend on a specific vendor. `tests/v1/platform/devices/cuda/` also covers ROCm and MACA, which build the same `lmcache.cuda_ops` extension.
- `tests/v1/multiprocess/`: multiprocess runtime behavior, IPC primitives, engine-driven transfer, and process-interaction scenarios.
- `tests/v1/transport/`: request transport code shared by clients and servers (futures, wire formats, RPC contracts, authentication). gRPC client tests live in `tests/v1/transport/grpc/` and server transport tests in `tests/v1/multiprocess/transport/`; tests that cover both sides stay in `tests/v1/multiprocess/`.
- `tests/v1/mp_coordinator/`: coordinator lifecycle, worker orchestration, and MP control-plane coordination checks.
- `tests/v1/mp_observability/`: MP observability coverage, including event recording, error surfacing, and timeout/reporting behavior.
- Other v1 areas (for example `gpu_connector`, `distributed`, etc.): specialized connector, distributed, and service-behavior tests.

## Requirements for New Tests

### 1) Local validation is mandatory

Before opening or updating a PR, new/changed tests must pass locally.

Recommended baseline checks:

```bash
pre-commit run --all-files
pytest -q tests/<target_path>
```

If your change impacts multiple modules, run a broader test selection, not only a single file.

### 2) Do not hardcode torch device APIs

Do not introduce direct hardcoded device usage patterns like:

- `torch.cuda.*`, `torch.xpu.*`, `torch.musa.*` in generic/shared logic
- `torch.device("cuda")`, `torch.device("xpu")`, `torch.device("musa")`

Prefer LMCache abstractions:

- `from lmcache import torch_dev, torch_device_type`
- platform/spec abstractions in `lmcache.v1.platform.*`

This aligns with repository policy enforced by pre-commit (`Ban direct torch device usage`).

### 3) Device-related tests must include proper marks

If a test depends on a specific device/runtime, add matching pytest marks defined in `pytest.ini`:

- `@pytest.mark.cuda`
- `@pytest.mark.xpu`
- `@pytest.mark.musa`

When the test is runtime-availability dependent, also gate with `skipif`, for example:

```python
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"Requires available {torch_device_type} runtime",
)
```

Use marks and skip conditions together where appropriate so CI and local runs remain explicit and predictable.
