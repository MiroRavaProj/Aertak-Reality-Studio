# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Shared pytest setup for CPU and GPU tests and standalone scripts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import slangpy as spy

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)


from _gpu_testkit import (  # noqa: E402
    BACKENDS,
    close_pooled_devices,
    configure_required_backends,
    get_gpu_device,
    install_kernel_cache,
    pooled_devices,
    unrequested_backends,
    use_fp32_sums,
)

_GPU_FIXTURE_NAMES = frozenset({"gpu_device", "math_module", "copy_gpu", "sh_pipeline"})


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-backends",
        action="store",
        default="",
        help="Comma-separated GPU backends (e.g. 'vulkan,d3d12') to test; they fail instead of skipping when "
        "unavailable. Without it the GPU tests run on Vulkan only (Metal on a Mac).",
    )
    parser.addoption(
        "--fp32-sums",
        action="store_true",
        help="Add up the gradients in fp32 atomics, as on Metal, on any backend (#151): the order the GPU adds "
        "them in then changes the sums, as it does on a Mac.",
    )


def pytest_configure(config: pytest.Config) -> None:
    configure_required_backends(str(config.getoption("--require-backends") or ""))
    if config.getoption("--fp32-sums"):
        use_fp32_sums()
    install_kernel_cache()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    close_pooled_devices()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    gpu_mark = pytest.mark.gpu
    kept, dropped = [], []
    for item in items:
        fixturenames = getattr(item, "fixturenames", ())
        if _GPU_FIXTURE_NAMES.intersection(fixturenames):
            item.add_marker(gpu_mark)
        callspec = getattr(item, "callspec", None)
        if callspec is not None and any(unrequested_backends(v) for v in callspec.params.values()):
            dropped.append(item)
        else:
            kept.append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


@pytest.fixture(autouse=True)
def close_test_devices():
    """Release ad-hoc per-test devices while keeping the session GPU pool alive."""
    existing = set(spy.Device.get_created_devices()) | set(pooled_devices())
    yield
    keep = existing | set(pooled_devices())
    for device in spy.Device.get_created_devices():
        if device not in keep:
            device.close()


@pytest.fixture(scope="session", params=BACKENDS)
def gpu_device(request: pytest.FixtureRequest) -> spy.Device:
    return get_gpu_device(request.param)


@pytest.fixture(scope="session")
def math_module(gpu_device):
    return spy.Module.load_from_file(gpu_device, str(Path(__file__).with_name("shaders") / "math_tests.slang"))
