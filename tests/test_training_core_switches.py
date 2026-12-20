# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Training-core switches for recipe sweeps, each off by default: --adam-eps, --alpha-cap.

CPU: the flags parse, default to today's values and reach the shader defines only when changed. GPU: the default
value written out as a define compiles to the very same step, bit for bit, and another value reaches every path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.config.config import ADAM_EPS, ALPHA_CAP, ShaderSpecialization
from engine.config.resolve import shader_specialization
from engine.frontend.cli import build_parser
from engine.frontend.factory import shader_defines

SHADERS = Path(__file__).resolve().parents[1] / "shaders"


def _parse(*flags: str):
    return build_parser().parse_args(["--scene", "unused", *flags])


def _defines(*flags: str) -> dict[str, str]:
    return shader_defines(shader_specialization(_parse(*flags))) or {}


# --- --adam-eps ---------------------------------------------------------------------------------------------------

def test_adam_eps_defaults_to_today_and_adds_no_define() -> None:
    args = _parse()
    assert args.adam_eps == ADAM_EPS == 1e-8
    assert shader_specialization(args).adam_eps == 1e-8
    assert "ADAM_EPS" not in _defines()
    assert shader_defines(ShaderSpecialization()) is None


def test_adam_eps_reaches_the_shader_define() -> None:
    assert _defines("--adam-eps", "1e-15")["ADAM_EPS"] == "1e-15"
    assert shader_specialization(_parse("--adam-eps", "1e-15")).adam_eps == 1e-15


@pytest.mark.parametrize("value", ["0", "-1e-8"])
def test_adam_eps_must_be_positive(value: str) -> None:
    with pytest.raises(SystemExit):
        _parse("--adam-eps", value)


def test_a_namespace_without_adam_eps_reads_as_the_default() -> None:
    args = _parse()
    del args.adam_eps
    assert shader_specialization(args).adam_eps == ADAM_EPS


def test_every_splat_adam_step_reads_the_one_define() -> None:
    """The split and fused steps and the SH rest share adam.slang's constant; the generic primitive Adam reads the
    same define; the per-photo ISP pins the default, so the switch moves the splats alone."""
    adam = (SHADERS / "optimizers" / "adam.slang").read_text(encoding="utf-8")
    primitive = (SHADERS / "optimizers" / "primitive_adam.slang").read_text(encoding="utf-8")
    fused = (SHADERS / "optimizers" / "fused_step.slang").read_text(encoding="utf-8")
    ppisp = (SHADERS / "losses" / "ppisp.slang").read_text(encoding="utf-8")
    for text in (adam, primitive):
        assert "static const float ADAM_EPSILON = ADAM_EPS;" in text
        assert "#ifndef ADAM_EPS\n#define ADAM_EPS 1e-8" in text
    assert '#include "adam.slang"' in fused and "adamRestSplat(" in fused
    assert "ADAM_EPSILON" not in fused
    assert ppisp.index("#undef ADAM_EPS\n#define ADAM_EPS 1e-8\n") < ppisp.index('#include "optimizers/adam.slang"')


# --- --alpha-cap ----------------------------------------------------------------------------------------------------

ALPHA_READERS = ("rasterize/tile_binned/blend_forward.slang", "rasterize/tile_binned/backward.slang",
                 "rasterize/tile_binned/backward_persplat.slang",
                 "rasterize/tile_binned/backward_bucket_portable.slang")


def test_alpha_cap_defaults_to_today_and_adds_no_define() -> None:
    args = _parse()
    assert args.alpha_cap == ALPHA_CAP == 0.99
    assert "RASTER_ALPHA_MAX" not in _defines()


def test_alpha_cap_reaches_the_shader_define() -> None:
    assert _defines("--alpha-cap", "0.999")["RASTER_ALPHA_MAX"] == "0.999"


@pytest.mark.parametrize("value", ["0", "1", "1.5"])
def test_alpha_cap_must_be_inside_zero_and_one(value: str) -> None:
    with pytest.raises(SystemExit):
        _parse("--alpha-cap", value)


def test_a_namespace_without_alpha_cap_reads_as_the_default() -> None:
    args = _parse()
    del args.alpha_cap
    assert shader_specialization(args).alpha_cap == ALPHA_CAP


def test_every_rasterizer_copy_reads_the_one_alpha_cap() -> None:
    """The forward (and through it the depth forward, the removal cost and the disk primitive) and every backward
    take the cap from the compositor's one define: no copy keeps a number of its own."""
    defined = [p for p in SHADERS.rglob("*.slang") if "#define RASTER_ALPHA_MAX" in p.read_text(encoding="utf-8")]
    assert [p.relative_to(SHADERS).as_posix() for p in defined] == ["core/compositor.slang"]
    assert "#define RASTER_ALPHA_MAX 0.99\n" in (SHADERS / "core" / "compositor.slang").read_text(encoding="utf-8")
    for name in ALPHA_READERS:
        text = (SHADERS / name).read_text(encoding="utf-8")
        assert "ALPHA_MAX = RASTER_ALPHA_MAX;" in text, name
        assert "compositor.slang" in text or "blend_forward.slang" in text, name
    for path in SHADERS.rglob("*.slang"):
        text = path.read_text(encoding="utf-8")
        assert "ALPHA_MAX = 0.99" not in text, path
        if "BLEND_ALPHA_MAX" in text and path.name != "blend_forward.slang":
            assert "blend_forward.slang" in text, path


# --- GPU: the default stays bit-identical, another value reaches every path ----------------------------------------

MOMENTS = {"fp32": {}, "bf16": {"ADAM_MOMENTS_BF16": "1"},
           "sh8": {"ADAM_MOMENTS_BF16": "1", "ADAM_MOMENTS_SH8": "1"}}
SH_DEGREE = 2


def _pipeline(device, defines: dict[str, str], fused: bool, **kwargs):
    from _gpu_testkit import get_slang_session
    from _pipeline_testkit import TestPipeline
    from engine.config.config import AppearanceConfig, LossConfig

    p = TestPipeline(device=device, width=40, height=32, max_splats=256,
                     loss_config=LossConfig(ssim_weight=0.2, alpha_weight=0.0),
                     appearance_config=AppearanceConfig(sh_degree=SH_DEGREE), fused_step=fused,
                     slang_session=get_slang_session(device, defines or None), **kwargs)
    rng = np.random.default_rng(11)
    n = 200
    p.set_primitive_from_numpy(
        means=(rng.uniform(-1.0, 1.0, (n, 3)) * [1.0, 0.8, 0.5] + [0.0, 0.0, 4.0]).astype(np.float32),
        log_scales=np.log(rng.uniform(0.05, 0.25, (n, 3))).astype(np.float32),
        rot_quats=rng.normal(size=(n, 4)).astype(np.float32),
        # A fifth of them over 0.99: they pass the alpha cap near their centre.
        opacities=np.minimum(rng.uniform(0.05, 1.04, n), 0.99999).astype(np.float32),
        color_logits=rng.uniform(-1.5, 1.5, (n, 3)).astype(np.float32))
    p.primitives.write_features_rest((rng.standard_normal((n, p.buffers.sh.rest_floats)) * 0.2).astype(np.float32))
    p.targets.set_image(rng.uniform(0.0, 1.0, (32, 40, 3)).astype(np.float32))
    return p


def _steps(p, steps: int = 3) -> dict[str, bytes]:
    from engine.config.config import AdamLRs
    from engine.data.dataset import simple_camera

    lrs = AdamLRs(mean=1e-3, scale=5e-3, rot=1e-3, opacity=2.5e-2, color=2.5e-3, sh_rest=1e-3)
    for k in range(steps):
        cam = simple_camera(40, 32, eye=(0.3 * k - 0.4, -0.2, 0.0), target=(0.0, 0.0, 4.0), fovy_degrees=55.0)
        p.train_step(cam, lrs=lrs, active_sh_degree=SH_DEGREE)
    p.device.wait_for_idle()
    return {"records": p.primitives.read().tobytes(),
            "rest": p.primitives.read_features_rest(p.primitives.count()).tobytes()}


@pytest.mark.parametrize("moments", list(MOMENTS))
@pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
def test_adam_eps_default_is_bit_identical_and_a_new_value_reaches_every_path(gpu_device, fused: bool,
                                                                              moments: str) -> None:
    base = MOMENTS[moments]
    today = _steps(_pipeline(gpu_device, base, fused))
    written_out = _steps(_pipeline(gpu_device, {**base, "ADAM_EPS": repr(ADAM_EPS)}, fused))
    assert written_out == today
    # A value far above the gradients, so the change shows even in the fp16 SH rest coefficients.
    other = _steps(_pipeline(gpu_device, {**base, **shader_defines(ShaderSpecialization(adam_eps=1e-2))}, fused))
    assert other["records"] != today["records"]
    assert other["rest"] != today["rest"]


def _render(device, defines: dict[str, str]) -> bytes:
    from engine.data.dataset import simple_camera

    p = _pipeline(device, defines, fused=True)
    p.render(simple_camera(40, 32, eye=(-0.4, -0.2, 0.0), target=(0.0, 0.0, 4.0), fovy_degrees=55.0))
    return p.read_output_image().tobytes()


BACKWARDS = {"per-bucket": {}, "per-splat": {"use_flat_bucket_backward": False},
             "per-pixel": {"use_persplat_backward": False, "use_flat_bucket_backward": False}}


def test_alpha_cap_default_renders_bit_identically_and_a_new_value_changes_the_forward(gpu_device) -> None:
    today = _render(gpu_device, {})
    assert _render(gpu_device, {"RASTER_ALPHA_MAX": repr(ALPHA_CAP)}) == today
    assert _render(gpu_device, shader_defines(ShaderSpecialization(alpha_cap=0.999))) != today


@pytest.mark.parametrize("backward", list(BACKWARDS))
def test_alpha_cap_default_is_bit_identical_and_a_new_value_reaches_every_backward(gpu_device,
                                                                                   backward: str) -> None:
    kwargs = BACKWARDS[backward]
    today = _steps(_pipeline(gpu_device, {}, False, **kwargs))
    written_out = _steps(_pipeline(gpu_device, {"RASTER_ALPHA_MAX": repr(ALPHA_CAP)}, False, **kwargs))
    assert written_out == today
    other = _steps(_pipeline(gpu_device, shader_defines(ShaderSpecialization(alpha_cap=0.999)), False, **kwargs))
    assert other["records"] != today["records"]
