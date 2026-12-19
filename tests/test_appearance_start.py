"""Where each photo's ISP begins (#75, #78): from the survey's photometric solve, the cameras' EXIF, or neutral."""
import numpy as np
import pytest
from PIL import Image

from engine.common import isp
from engine.frontend import appearance as A
from engine.survey import appearance as survey

GAINS = np.array([0.4, -0.1, -0.5])


@pytest.mark.parametrize("colour", [isp.CHROMA_MODEL, isp.WHITE_BALANCE_MODEL])
def test_the_parameters_give_the_gains_on_grey(colour):
    params = A.params_for_gains(GAINS, colour)
    grey = np.full((5, 3), 0.0)
    grey[:] = np.linspace(0.05, 0.3, 5)[:, None]
    shown = isp.decode_srgb(isp.apply_isp(isp.encode_srgb(grey), params, colour))
    np.testing.assert_allclose(shown, grey * np.exp2(GAINS), rtol=1e-6, atol=1e-9)


def test_the_chroma_parameters_keep_the_channel_ratios_of_any_colour():
    """The homography is the diagonal gain up to a scale: the ratios between channels are exact for every colour."""
    params = A.params_for_gains(GAINS, isp.CHROMA_MODEL)
    colours = np.random.default_rng(0).uniform(0.02, 0.2, (50, 3))
    shown = isp.decode_srgb(isp.apply_isp(isp.encode_srgb(colours), params, isp.CHROMA_MODEL))
    wanted = colours * np.exp2(GAINS)
    np.testing.assert_allclose(shown[:, 0] / shown[:, 1], wanted[:, 0] / wanted[:, 1], rtol=1e-6)
    np.testing.assert_allclose(shown[:, 2] / shown[:, 1], wanted[:, 2] / wanted[:, 1], rtol=1e-6)


def test_the_anchor_is_the_mean_in_the_gauge():
    start = np.zeros((3, isp.PARAMS))
    start[:, isp.EXPOSURE] = [-1.0, 0.0, 2.0]
    start[:, 3] = [0.1, 0.2, 0.6]
    assert A._anchor(start, "stops")[isp.EXPOSURE] == pytest.approx(1.0 / 3.0)
    assert A._anchor(start, "gain")[isp.EXPOSURE] == pytest.approx(np.log2((0.5 + 1.0 + 4.0) / 3.0))
    assert A._anchor(start, "gain")[3] == pytest.approx(0.3)


def _prior(path, residual: float, usable: bool) -> None:
    photos = {"a.jpg": survey.PhotoPrior((0.3, 0.2, 0.1), 100), "b.jpg": survey.PhotoPrior((-0.3, -0.2, -0.1), 100)}
    survey.Prior(photos, residual, usable, 0.0, 500).write(path / survey.PRIOR_FILE)


def _photo(path, exposure_time: float, iso: int) -> None:
    exif = Image.Exif()
    exif[0x8769] = {0x829A: exposure_time, 0x829D: 4.0, 0x8827: iso}
    Image.new("RGB", (8, 8), (90, 90, 90)).save(path, exif=exif)


def test_off_is_neutral(tmp_path):
    _prior(tmp_path, 0.1, True)
    assert A.start_params(tmp_path, tmp_path, ["a.jpg"], "off", isp.CHROMA_MODEL, "gain", log=None)[:2] == \
        (None, None)


def test_solve_starts_each_photo_at_its_gains_and_anchors_to_their_mean(tmp_path):
    _prior(tmp_path, 0.1, True)
    names = ["a.jpg", "b.jpg", "c.jpg"]
    start, anchor, how = A.start_params(tmp_path, tmp_path, names, "solve", isp.WHITE_BALANCE_MODEL, "stops",
                                        log=None)
    assert "photometric solve" in how and "2 of 3" in how
    np.testing.assert_allclose(start[0], A.params_for_gains(np.array([0.3, 0.2, 0.1]), isp.WHITE_BALANCE_MODEL))
    np.testing.assert_allclose(start[2], 0.0)  # Not in the solve: neutral.
    np.testing.assert_allclose(anchor, start.mean(axis=0))


def test_a_solve_that_is_not_good_enough_leaves_the_exif_start(tmp_path):
    _prior(tmp_path, 0.4, False)
    _photo(tmp_path / "a.jpg", 1 / 500, 100)
    _photo(tmp_path / "b.jpg", 1 / 250, 100)  # Twice the light: one stop brighter.
    _photo(tmp_path / "c.jpg", 1 / 1000, 100)
    said = []
    start, anchor, how = A.start_params(tmp_path, tmp_path, ["a.jpg", "b.jpg", "c.jpg"], "solve",
                                        isp.CHROMA_MODEL, "gain", log=said.append)
    assert anchor is None and "exposures, 3 of 3" in how
    assert any("not used" in s for s in said)
    np.testing.assert_allclose(start[:, isp.EXPOSURE], [0.0, 1.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(start[:, 1:], 0.0)


def test_exif_starts_are_clamped_around_the_median(tmp_path):
    for name, t in (("a.jpg", 1 / 500), ("b.jpg", 1 / 500), ("c.jpg", 1 / 4)):  # c: nearly 7 stops more.
        _photo(tmp_path / name, t, 100)
    start, _, _ = A.start_params(tmp_path, tmp_path, ["a.jpg", "b.jpg", "c.jpg"], "exif", isp.CHROMA_MODEL,
                                 "gain", log=None)
    np.testing.assert_allclose(start[:, isp.EXPOSURE], [0.0, 0.0, A.EXIF_REACH])


def test_no_exif_is_neutral(tmp_path):
    Image.new("RGB", (8, 8)).save(tmp_path / "a.jpg")
    assert A.start_params(tmp_path, tmp_path, ["a.jpg"], "exif", isp.CHROMA_MODEL, "gain", log=None)[0] is None


def test_anchor_starts_every_photo_at_the_mean_of_the_solve(tmp_path):
    _prior(tmp_path, 0.1, True)
    names = ["a.jpg", "b.jpg", "a.jpg"]
    start, anchor, how = A.start_params(tmp_path, tmp_path, names, "anchor", isp.CHROMA_MODEL, "gain", log=None)
    solved, wanted = A.start_params(tmp_path, tmp_path, names, "solve", isp.CHROMA_MODEL, "gain", log=None)[:2]
    np.testing.assert_allclose(anchor, wanted)
    np.testing.assert_allclose(start, np.tile(wanted, (3, 1)))
    assert "mean of" in how and anchor[isp.EXPOSURE] > 0.0  # Two of a's gains: brighter than the survey.


def test_anchor_without_a_good_solve_is_neutral(tmp_path):
    _prior(tmp_path, 0.4, False)
    _photo(tmp_path / "a.jpg", 1 / 500, 100)
    _photo(tmp_path / "b.jpg", 1 / 250, 100)
    start, anchor, how = A.start_params(tmp_path, tmp_path, ["a.jpg", "b.jpg"], "anchor", isp.CHROMA_MODEL,
                                        "gain", log=lambda _: None)
    assert start is None and anchor is None and "neutral" in how


def test_anchor_without_a_survey_solve_is_neutral_and_solves_nothing(tmp_path, monkeypatch):
    """A single training has no prior file: it starts neutral, without spending time on a solve of its own."""
    (tmp_path / "sparse").mkdir()

    def solve(*_, **__):
        raise AssertionError("solved")
    monkeypatch.setattr(survey, "solve", solve)
    start, anchor, how = A.start_params(tmp_path, tmp_path, ["a.jpg"], "anchor", isp.CHROMA_MODEL, "gain",
                                        log=None)
    assert (start, anchor) == (None, None) and how.startswith("neutral")
