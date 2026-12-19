"""Log and HDR video frames to ordinary BT.709 photos (#96).

A log or HDR video read as an ordinary one looks flat and grey, or washed out. Each curve here is the maker's
published one, from what the video holds to scene-linear light (18% grey at 0.18); then the camera's gamut to BT.709
primaries (a 3 x 3 matrix), a gentle highlight roll-off, the same for every source so that models from different
cameras look alike, and the BT.709 transfer curve (ITU-R BT.709):

    code value -> curve -> 3 x 3 -> roll-off -> BT.709 OETF -> 8 bits

What the frame holds. The decoder gives full-range RGB: a video recorded in video range (64 to 940 of 1023, nearly
every camera) is stretched to 0..1 first. HLG, PQ, Apple Log and Canon Log 3 are defined on that signal, and GoPro's
logs put 1 at the clip, so they take it as it is. The other makers define their curves on the code value the camera
wrote, 18% grey at S-Log3's 420 of 1023 for one; for those the stretch is undone first (``video_range``). An 8-bit
frame is the same picture with fewer steps: its shadows band where a 10-bit one does not.

HDR. HLG (ITU-R BT.2100): the inverse OETF gives scene light 0..1, scaled so that HLG's reference white (75% signal,
ITU-R BT.2408) is 1.0; BT.2408's 18% grey card (38%) then lands at 0.181. PQ (SMPTE ST 2084) is display light in
cd/m^2: divided by BT.2408's diffuse white (203 cd/m^2), then to the power 1 / 1.2 to take off the system gamma a
display adds, which puts diffuse white at 1.0 and BT.2408's grey card (26 cd/m^2) at 0.180. Both are BT.2020 and go to
BT.709 like a camera's gamut.

The roll-off is per channel: identity up to ``KNEE``, then a curve with slope 1 at the knee that reaches 1.0 exactly at
the brightest light the curve can hold (its peak, a sky at the camera's clip). A channel-mixing roll-off (on the
largest channel or on luminance) keeps hue in clipped highlights, but it ties the three channels together after the
matrix and would need a 3D table; per channel, saturated highlights go a little towards white, as film does. That
keeps the whole conversion 1D, 3 x 3, 1D, which is what :class:`Conversion` applies.

DJI D-Log M has no published formula, only DJI's LUTs, and DJI's newer cameras have a second one. Each is a fitted
table: D-Log and D-Gamut (DJI's white paper), then six mixes of linear BT.709 each through its own monotone curve
(15 knots one stop apart, Fritsch-Butland slopes, SciPy's PCHIP) and mixed back to RGB. It is DJI's own rendering to
BT.709, roll-off included, so it skips the shared roll-off and OETF. It still is 1D, matrix, 1D, matrix.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

KNEE = 0.6  # Scene light that the roll-off leaves alone: 18% grey and skin tones pass through.
GREY = 0.18
LIGHT_STEPS = 65535 / 8.0  # The second table: linear light 0..8 in 16 bits; the roll-off is at 1.0 well before.
SQRT_STEPS = 65535 / 4.0  # D-Log M's curves: the square root of light 0..16, finer near black where they are steep.


# The makers' published curves: the maker's value (0..1) to scene-linear light, 18% grey at 0.18.

def slog3(x: np.ndarray) -> np.ndarray:
    """Sony S-Log3, on the code value / 1023 (Sony's S-Gamut3.Cine/S-Log3 technical summary)."""
    v = x * 1023.0
    return np.where(v >= 171.2102946929, 10.0 ** ((v - 420.0) / 261.5) * 0.19 - 0.01,
                    (v - 95.0) * 0.01125 / (171.2102946929 - 95.0))


def vlog(x: np.ndarray) -> np.ndarray:
    """Panasonic V-Log, on the code value / 1023 (Panasonic's V-Log/V-Gamut reference manual)."""
    return np.where(x < 0.181, (x - 0.125) / 5.6, 10.0 ** ((x - 0.598206) / 0.241514) - 0.00873)


def flog(x: np.ndarray) -> np.ndarray:
    """Fujifilm F-Log, on the code value / 1023 (Fujifilm's F-Log data sheet)."""
    return np.where(x < 0.100537775223865, (x - 0.092864) / 8.735631,
                    (10.0 ** ((x - 0.790453) / 0.344676) - 0.009468) / 0.555556)


def flog2(x: np.ndarray) -> np.ndarray:
    """Fujifilm F-Log2, on the code value / 1023 (Fujifilm's F-Log2 data sheet)."""
    return np.where(x < 0.100686685370811, (x - 0.092864) / 8.799461,
                    (10.0 ** ((x - 0.384316) / 0.245281) - 0.064829) / 5.555556)


def dlog(x: np.ndarray) -> np.ndarray:
    """DJI D-Log, on the code value / 1023 (DJI's white paper on D-Log and D-Gamut). Not D-Log M."""
    return np.where(x <= 0.14, (x - 0.0929) / 6.025, (10.0 ** (3.89616 * x - 2.27752) - 0.0108) / 0.9892)


def ilog(x: np.ndarray) -> np.ndarray:
    """Insta360 I-Log, on the code value / 1023 (Insta360's I-Log white paper, 10 bits)."""
    return np.where(x < 0.154402, (x - 0.09055934) / 5.77837328, 10.0 ** ((x - 0.623992) / 0.280055) - 0.01)


def canon_log3(t: np.ndarray) -> np.ndarray:
    """Canon Log 3, on the video-range signal (0 at code 64, 1 at 940); Canon's x is light / 0.9."""
    v = np.where(t < 0.04076162, -(10.0 ** ((0.07623209 - t) / 0.42889912) - 1.0) / 14.98325,
                 np.where(t <= 0.105357102, (t - 0.073059361) / 2.3069815,
                          (10.0 ** ((t - 0.069886632) / 0.42889912) - 1.0) / 14.98325))
    return 0.9 * v


def nlog(x: np.ndarray) -> np.ndarray:
    """Nikon N-Log, on the code value / 1023 (Nikon's N-Log specification)."""
    t = np.maximum(x, 0.0) / (650.0 / 1023.0)
    return np.where(x < 452.0 / 1023.0, t ** 3 - 0.0075, np.exp((x - 619.0 / 1023.0) / (150.0 / 1023.0)))


def gplog(x: np.ndarray) -> np.ndarray:
    """GoPro GP-Log, log base 400, 1 at clip (GoPro Labs). GoPro's technical LUT is the BT.709 OETF of this."""
    return (400.0 ** x - 1.0) / 399.0


def gplog2(x: np.ndarray) -> np.ndarray:
    """GoPro GP-Log2, log base 600, 1 at clip, at GoPro Labs' default exposure of +1.8 EV."""
    return (600.0 ** x - 1.0) / 599.0 * 2.0 ** 1.8


APPLE_LOG = dict(r0=-0.05641088, rt=0.01, c=47.28711236, beta=0.00964052, gamma=0.08550479, delta=0.69336945)


def apple_log(p: np.ndarray) -> np.ndarray:
    """Apple Log, on the signal (Apple's Apple Log profile white paper): a square near black, log above."""
    a = APPLE_LOG
    pt = a["c"] * (a["rt"] - a["r0"]) ** 2
    return np.where(p >= pt, 2.0 ** ((p - a["delta"]) / a["gamma"]) - a["beta"],
                    np.where(p > 0.0, np.sqrt(np.maximum(p, 0.0) / a["c"]) + a["r0"], a["r0"]))


HLG_A, HLG_B, HLG_C = 0.17883277, 0.28466892, 0.55991073


def hlg_scene(e: np.ndarray) -> np.ndarray:
    """ITU-R BT.2100 HLG inverse OETF: scene light 0..1."""
    e = np.maximum(e, 0.0)
    return np.where(e <= 0.5, e * e / 3.0, (np.exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0)


HLG_WHITE = float(hlg_scene(np.float64(0.75)))  # BT.2408's reference white, 75% signal.


def hlg(e: np.ndarray) -> np.ndarray:
    """HLG with its reference white at 1.0."""
    return hlg_scene(e) / HLG_WHITE


PQ_M1, PQ_M2 = 2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0
PQ_C1, PQ_C2, PQ_C3 = 3424.0 / 4096.0, 2413.0 / 4096.0 * 32.0, 2392.0 / 4096.0 * 32.0
PQ_WHITE = 203.0  # cd/m^2, BT.2408's diffuse white.


def pq_nits(e: np.ndarray) -> np.ndarray:
    """SMPTE ST 2084 (BT.2100 PQ) EOTF: display light in cd/m^2."""
    p = np.clip(e, 0.0, 1.0) ** (1.0 / PQ_M2)
    return 10000.0 * (np.maximum(p - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * p)) ** (1.0 / PQ_M1)


def pq(e: np.ndarray) -> np.ndarray:
    """PQ with diffuse white at 1.0, the display's system gamma of 1.2 taken off."""
    return (pq_nits(e) / PQ_WHITE) ** (1.0 / 1.2)


# Gamuts: the makers' primaries (x, y), white D65.
PRIMARIES = {
    "bt709": ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)),
    "bt2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),  # Also F-Gamut, N-Gamut, Apple Log, I-Log.
    "s-gamut3.cine": ((0.766, 0.275), (0.225, 0.800), (0.089, -0.087)),
    "v-gamut": ((0.730, 0.280), (0.165, 0.840), (0.100, -0.030)),
    "d-gamut": ((0.71, 0.31), (0.21, 0.88), (0.09, -0.08)),
    "cinema-gamut": ((0.74, 0.27), (0.17, 1.14), (0.08, -0.10)),
}
D65 = (0.3127, 0.3290)


def _to_xyz(primaries) -> np.ndarray:
    p = np.array([[x / y, 1.0, (1.0 - x - y) / y] for x, y in primaries]).T
    w = np.array([D65[0] / D65[1], 1.0, (1.0 - D65[0] - D65[1]) / D65[1]])
    return p * np.linalg.solve(p, w)


def to_709_matrix(gamut: str) -> np.ndarray:
    """3 x 3, linear RGB in ``gamut`` to linear BT.709 (RGB order)."""
    return np.linalg.inv(_to_xyz(PRIMARIES["bt709"])) @ _to_xyz(PRIMARIES[gamut])


# D-Log M, fitted to DJI's LUTs: six mixes of linear BT.709 (6 x 3), each through a curve of 15 knots one stop apart
# from 2^-8 x 18% grey, mixed back (3 x 6), plus a black offset. Out: BT.709 code values.
LOOK_KNOT0, LOOK_KNOTS = -8, 15
LOOKS = {
    "dji-dlog-m": dict(
        m1=[0.4261794763950679, 0.04984243635977905, 0.04131378163449521, 0.008269821709873696, 0.27930983909491763,
            0.03754684873934872, 0.0017996762573011629, 0.01870969755030906, 0.2803897013328365, 0.1996689159103977,
            0.0812975689266478, 0.029632619252713308, 0.06277477092179883, 0.9903077560299786, 0.18191569369268568,
            0.02639842851662063, 0.13270084179974256, 0.7538982442818224],
        m2=[0.4755256154827522, 0.009066726252440392, -0.015763824349388195, 0.5547868638233387, -0.10948485881058971,
            0.002882749365617913, -0.05599136386570725, 0.5716255917060471, -0.004676465548959701,
            -0.018475148951747025, 0.5116900379520075, -0.006530813808231748, -0.0594553541206831,
            -0.03919307969413304, 0.6187440699914675, -0.021931544398686973, -0.1002808541244172, 0.5212677136274516],
        knots=[0.013326683286247731, 0.013326683286247731, 0.013326683286247731, 0.017673046230969956,
               0.030387438297667636, 0.054355407212391016, 0.08366094288598397, 0.12224681442130425,
               0.17419535191707927, 0.2577874115362856, 0.3822839110552142, 0.5216247655032283, 0.6700685580079893,
               0.8380095369121696, 0.9927928530591382,
               0.016346045851589445, 0.016346045851589445, 0.01873071752835964, 0.02239397229595838,
               0.045595169459838575, 0.08143384344523671, 0.13214987506280126, 0.18069316066334953,
               0.19887007788036523, 0.2701417857218427, 0.3543036935399562, 0.4102656276650294, 0.498826373363397,
               0.645361661509612, 0.7611556576220144,
               0.0, 6.891862957720282e-23, 6.891862957720282e-23, 6.891862957720282e-23, 0.00458370259820476,
               0.01480351840820574, 0.044122579739925255, 0.10786193096553386, 0.20059870235424704,
               0.33637166368832205, 0.5201112160329102, 0.6957906604056943, 0.8600619181028177, 1.0072028286605335,
               1.1136765279304228,
               0.05592383118212826, 0.07666580080505754, 0.13139105811434038, 0.22032095128904805,
               0.3353343413074229, 0.47393079551140893, 0.6277238720826634, 0.769362548910444, 0.8723691321751811,
               0.9541209738846748, 1.0312443308819064, 1.0876406362597413, 1.1128537385785846, 1.1128537385785846,
               1.1907503253788043,
               0.04079041079920129, 0.041666307940000716, 0.04756982450014719, 0.06936050092047696,
               0.12103569468617614, 0.20978255402829335, 0.31418303549738075, 0.43531978904899726,
               0.5629470837558975, 0.6930913376323616, 0.8340374944957474, 0.9377911590357546, 1.050142871350023,
               1.1734829768434494, 1.250021687992403,
               0.059647518851531266, 0.0659434232508139, 0.08314285283467443, 0.12361361062575035,
               0.20696307772695183, 0.3314061688066815, 0.48982799538526334, 0.66851069999214, 0.8313372098910125,
               0.9354752520959507, 0.9991274903955734, 1.034619871907449, 1.034619871907449, 1.037426844783753,
               1.037426844783753],
        black=[0.008016893890451317, 0.007732849293979803, 0.0076276986574013075]),
    "dji-dlog-m-2025": dict(
        m1=[0.9316934972187655, 0.05849646720896476, 0.08307903936525138, 0.015119186726534931, 0.6061367475680974,
            0.05682472135089194, 0.002425051567113065, 0.0287237735905595, 0.26269075701763833, 0.19632993715859373,
            0.08702045169659887, 0.030457395923192025, 0.01629341248526868, 0.2607782702468315, 0.05099973758961826,
            0.025619062147002495, 0.13910968191094353, 0.6999114122562866],
        m2=[0.501671309210949, -0.15167170009876846, -0.019907777471995295, 0.771868661550892, -0.0686137608162765,
            0.008678766642859837, -0.02780469490872595, 0.5314042105856398, 0.0013542962049065699,
            -0.051013086615871506, 0.6120035732467115, -0.008796489274487333, -0.040834429074249855,
            -0.16159896373813196, 0.6842466326211755, -0.0423386097755507, -0.08879110467012609, 0.529094891141392],
        knots=[2.4171962387825363e-25, 0.042257429135541605, 0.042257429135541605, 0.042257429135541605,
               0.04881677204611946, 0.06566921133909237, 0.09446248679706634, 0.1281970059492447, 0.16693752397657904,
               0.20815309327939277, 0.2619636418801593, 0.3368856057131876, 0.39889355000684584, 0.43168602761191416,
               0.43168602761191416,
               0.0, 0.027744237836120744, 0.027744237836120744, 0.027744237836120744, 0.035431440806404146,
               0.05663099743794342, 0.08278241298387809, 0.11329511349548482, 0.14955195192049003,
               0.2227362378967096, 0.27360885773405647, 0.3502607106187702, 0.47753767322175633, 0.5686337455514535,
               0.6325358474750309,
               3.968407226162862e-22, 3.968407226162862e-22, 0.00794912710203264, 0.018889174054552284,
               0.033121950074209094, 0.054709910120515653, 0.09789377143998433, 0.1783898214815558,
               0.28864314124971413, 0.43214777727683007, 0.6106372045404298, 0.7818613193681113, 0.9397027104655573,
               1.0828786133966828, 1.1853822011073416,
               1.685526549336118e-26, 0.022107043260049114, 0.05351528383100067, 0.10766083359506046,
               0.18290957048028916, 0.2768453521643346, 0.3856433328917549, 0.4955305828989236, 0.5863393161535376,
               0.6749235741764835, 0.7846090349062358, 0.9035340664847605, 1.0361674635307856, 1.1585736962423097,
               1.2499798222730232,
               0.0, 0.0241344348137226, 0.06386252481691648, 0.13200610475237895, 0.22275480324714678,
               0.33699188837916505, 0.46839837602941, 0.5964458838640886, 0.6710136283171462, 0.7778577491290176,
               0.8783950260501678, 0.9233543340904075, 0.9893423826197283, 1.0774281487841377, 1.1903267272058544,
               0.04086574546825549, 0.05080132955206375, 0.06946320500814548, 0.10058356559697887,
               0.16921033714368014, 0.2816875330151457, 0.4292965781473695, 0.5934799172816051, 0.7363970399788776,
               0.8146358928032331, 0.8497042716169697, 0.8709619302973975, 0.8709619302973975, 0.8709619302973975,
               0.8709619302973975],
        black=[0.006297854571709249, 0.011755485718274863, 0.00461312794164683]),
}


@dataclass(frozen=True)
class Curve:
    label: str
    linear: Callable[[np.ndarray], np.ndarray]  # The maker's value 0..1 -> scene light, 18% grey at 0.18.
    gamut: str
    on_code: bool  # The maker's value is the code value written / 1023, not the video-range signal.
    look: str | None = None  # A fitted maker's rendering (D-Log M) in place of roll-off and OETF.


CURVES: dict[str, Curve] = {
    "hlg": Curve("HLG", hlg, "bt2020", False),
    "pq": Curve("PQ", pq, "bt2020", False),
    "dji-dlog-m": Curve("DJI D-Log M", dlog, "d-gamut", True, "dji-dlog-m"),
    "dji-dlog": Curve("DJI D-Log", dlog, "d-gamut", True),
    "apple-log": Curve("Apple Log", apple_log, "bt2020", False),
    "gopro-gplog": Curve("GoPro GP-Log", gplog, "bt709", False),
    "sony-slog3": Curve("Sony S-Log3", slog3, "s-gamut3.cine", True),
    "panasonic-vlog": Curve("Panasonic V-Log", vlog, "v-gamut", True),
    "dji-dlog-m-2025": Curve("DJI D-Log M (Mavic 4 Pro, Mini 5 Pro, Avata 360)", dlog, "d-gamut", True,
                             "dji-dlog-m-2025"),
    "gopro-gplog2": Curve("GoPro GP-Log2", gplog2, "bt2020", False),
    "fujifilm-flog": Curve("Fujifilm F-Log", flog, "bt2020", True),
    "fujifilm-flog2": Curve("Fujifilm F-Log2", flog2, "bt2020", True),
    "canon-clog3": Curve("Canon Log 3", canon_log3, "cinema-gamut", False),
    "nikon-nlog": Curve("Nikon N-Log", nlog, "bt2020", True),
    "insta360-ilog": Curve("Insta360 I-Log", ilog, "bt2020", True),
}
CHOICES: dict[str, str] = {"as-is": "As it is", **{name: c.label for name, c in CURVES.items()}}


def from_label(transfer: int | None, primaries: int | None) -> str:
    """The choice a file's colour description (ISO/IEC 23091-2 code points) makes: transfer 18 is HLG, 16 is PQ.
    Log is not labelled; everything else is as it is."""
    if transfer == 18:
        return "hlg"
    if transfer == 16:
        return "pq"
    return "as-is"


def maker_value(v: np.ndarray, curve: Curve, video_range: bool = True) -> np.ndarray:
    """The decoder's full-range value 0..1 to what the maker's formula takes: the code value written / 1023 for a
    video recorded in video range, the value itself otherwise."""
    if curve.on_code and video_range:
        return (64.0 + 876.0 * v) / 1023.0
    return v


def peak(curve: Curve, video_range: bool = True) -> float:
    """The brightest scene light the curve holds, at the top of the frame's range."""
    return float(curve.linear(maker_value(np.float64(1.0), curve, video_range)))


def roll_off(x: np.ndarray, top: float) -> np.ndarray:
    """Scene light to 0..1: identity to ``KNEE``, then 1 - (1 - t)^n with slope 1 at the knee and 1.0 at ``top``.
    A curve whose top is 1 or less needs none."""
    x = np.clip(x, 0.0, None)
    if top <= 1.0:
        return np.minimum(x, 1.0)
    n = (top - KNEE) / (1.0 - KNEE)
    t = np.clip((x - KNEE) / (top - KNEE), 0.0, 1.0)
    return np.where(x <= KNEE, x, KNEE + (1.0 - KNEE) * (1.0 - (1.0 - t) ** n))


def bt709_oetf(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(np.maximum(x, 0.018), 0.45) - 0.099)


def _pchip_slopes(y: np.ndarray) -> np.ndarray:
    """Fritsch-Butland slopes on unit-spaced knots [W, K], as SciPy's PchipInterpolator."""
    d = np.diff(y, axis=1)
    d0, d1 = d[:, :-1], d[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = np.where(d0 * d1 > 0, 2.0 * d0 * d1 / (d0 + d1 + 1e-300), 0.0)

    def edge(a, b):
        e = (3.0 * a - b) / 2.0
        return np.where(e * a <= 0, 0.0, np.where((a * b <= 0) & (np.abs(e) > 3.0 * np.abs(a)), 3.0 * a, e))

    return np.concatenate([edge(d[:, 0], d[:, 1])[:, None], inner, edge(d[:, -1], d[:, -2])[:, None]], 1)


def _look_curves(knots: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Column w of x [N, W] through the curve on knot row w: Hermite between knots on a log2 axis, a straight line
    to 0 below the first, flat past the last."""
    m = _pchip_slopes(knots)
    last = knots.shape[1] - 1
    with np.errstate(divide="ignore"):
        u = np.log2(np.maximum(x, 1e-30) / GREY) - LOOK_KNOT0
    k = np.clip(np.floor(u), 0, last - 1).astype(np.int64)
    t = np.clip(u - k, 0.0, 1.0)
    w = np.arange(knots.shape[0])[None, :]
    y0, y1, m0, m1 = knots[w, k], knots[w, k + 1], m[w, k], m[w, k + 1]
    t2, t3 = t * t, t * t * t
    v = (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * m0 + (3 * t2 - 2 * t3) * y1 + (t3 - t2) * m1
    toe = knots[:, 0] * np.maximum(x, 0.0) / (GREY * 2.0 ** LOOK_KNOT0)
    return np.where(u <= 0, toe, np.where(u >= last, knots[:, -1], v))


def _look(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = LOOKS[name]
    return (np.array(p["m1"]).reshape(6, 3), np.array(p["m2"]).reshape(3, 6),
            np.array(p["knots"]).reshape(6, LOOK_KNOTS), np.array(p["black"]))


def to_709(rgb: np.ndarray, name: str, video_range: bool = True) -> np.ndarray:
    """The exact conversion in float64: full-range RGB code values 0..1 (..., 3, RGB order) to BT.709 code values
    0..1. :class:`Conversion` applies the same through tables."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if name == "as-is":
        return rgb.copy()
    curve = CURVES[name]
    lin = curve.linear(maker_value(rgb, curve, video_range)) @ to_709_matrix(curve.gamut).T
    if curve.look:
        m1, m2, knots, black = _look(curve.look)
        shape = lin.shape
        y = _look_curves(knots, lin.reshape(-1, 3) @ m1.T) @ m2.T + black
        return np.clip(y, 0.0, 1.0).reshape(shape)
    return bt709_oetf(roll_off(lin, peak(curve, video_range)))


def _bgr(m: np.ndarray) -> np.ndarray:
    """An RGB-order matrix for BGR images, as float32 for cv2.transform."""
    return np.ascontiguousarray(m[::-1, ::-1], dtype=np.float32)


class Conversion:
    """One curve's conversion, its tables baked once per video.

    :meth:`apply` is a per-channel table (the curve, from the 256 or 1024 code values), the 3 x 3 matrix
    (cv2.transform), and a second per-channel table indexed by linear light in 16 bits (roll-off and OETF, straight to
    8 bits): the roll-off is per channel, so nothing needs all three channels at once. It is within one code value of
    :func:`to_709` on a dense grid of 10-bit codes. On a 3840 x 2160 frame (Ryzen 9 7950X) it took 112 ms from 10 bits
    and 84 ms from 8, most of it in the two NumPy lookups; a 33^3 table with trilinear interpolation in NumPy took
    2.2 s and was up to 142 code values off (0.8 on average) where a lattice cell spans a curve's black or clip.
    D-Log M's look mixes channels, but as matrix, six curves, matrix, so it stays 1D: 350 ms.
    """

    def __init__(self, name: str, video_range: bool = True):
        """``video_range``: the video was recorded in video range (ISO/IEC 23091-2 full_range_flag 0, nearly every
        camera) and the decoder stretched it to full range."""
        if name not in CHOICES:
            raise ValueError(f"unknown video colour {name!r}; one of {', '.join(CHOICES)}")
        self.name = name
        self.video_range = video_range
        if name == "as-is":
            return
        curve = CURVES[name]
        # 10 bits: 65536 entries, so that a stray code above 1023 reads the last one instead of failing.
        self._first = {bits: curve.linear(maker_value(np.minimum(np.arange(size), top) / top, curve, video_range))
                       .astype(np.float32) for bits, top, size in ((8, 255, 256), (10, 1023, 65536))}
        gamut = to_709_matrix(curve.gamut)
        if curve.look:
            m1, m2, knots, black = _look(curve.look)
            mixes = m1 @ gamut  # Camera linear to the six mixes.
            self._mix = tuple(np.ascontiguousarray(mixes[h:h + 3, ::-1], dtype=np.float32) for h in (0, 3))
            light = (np.arange(65536) / SQRT_STEPS) ** 2
            curves = _look_curves(knots, np.repeat(light[:, None], 6, 1)).astype(np.float32)
            self._curves = [np.ascontiguousarray(curves[:, w]) for w in range(6)]
            # Back to BGR, in 8-bit units, the black offset through the transform's last column.
            back = m2[::-1] * 255.0
            self._back = (np.hstack([back[:, :3], black[::-1, None] * 255.0]).astype(np.float32),
                          np.hstack([back[:, 3:], np.zeros((3, 1))]).astype(np.float32))
        else:
            self._matrix = _bgr(gamut)
            out = bt709_oetf(roll_off(np.arange(65536) / LIGHT_STEPS, peak(curve, video_range)))
            self._second = np.round(out * 255.0).astype(np.uint8)

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        """H x W x 3 BGR, uint8 (0..255) or uint16 holding 10-bit full-range code values (0..1023), to BGR uint8
        BT.709."""
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"expected H x W x 3, got {bgr.shape}")
        if bgr.dtype == np.uint8:
            if self.name == "as-is":
                return bgr
            camera = cv2.LUT(bgr, self._first[8])
        elif bgr.dtype == np.uint16:
            if self.name == "as-is":
                return cv2.convertScaleAbs(bgr, alpha=255.0 / 1023.0)
            camera = self._first[10][bgr]
        else:
            raise ValueError(f"expected uint8 or uint16, got {bgr.dtype}")
        if self.name in CURVES and CURVES[self.name].look:
            return self._apply_look(camera)
        index = cv2.transform(camera, self._matrix, dst=camera)
        return self._second[cv2.addWeighted(index, LIGHT_STEPS, index, 0.0, 0.0, dtype=cv2.CV_16U)]

    def _apply_look(self, camera: np.ndarray) -> np.ndarray:
        halves = []
        for mix, back in zip(self._mix, self._back):
            index = cv2.split(_sqrt_index(cv2.transform(camera, mix)))
            w0 = len(halves) * 3
            y = cv2.merge([self._curves[w0 + j][index[j]] for j in range(3)])
            halves.append(cv2.transform(y, back))
        return cv2.addWeighted(halves[0], 1.0, halves[1], 1.0, 0.0, dtype=cv2.CV_8U)


def _sqrt_index(linear: np.ndarray) -> np.ndarray:
    """uint16 index of sqrt(light), negative light at 0, light past 16 at the last."""
    cv2.max(linear, 0.0, dst=linear)
    root = cv2.sqrt(linear)
    return cv2.addWeighted(root, SQRT_STEPS, root, 0.0, 0.0, dtype=cv2.CV_16U)


def looks_flat(greys: list[np.ndarray]) -> bool:
    """Whether a few frames' brightness looks like log: at least 80% of it between 25% and 75%, at most 1% below 3%
    (a log curve's black is at 3.5% or above once the decoder stretched video range) and at most 1% above 95%. A hint
    for the user to check the video's colour, not a decision. uint8, or uint16 holding 10 bits."""
    counts = np.zeros(1024, dtype=np.int64)
    for grey in greys:
        levels = grey.astype(np.uint16) * 4 if grey.dtype == np.uint8 else np.minimum(grey, 1023)
        counts += np.bincount(levels.ravel(), minlength=1024)[:1024]
    total = counts.sum()
    if total == 0:
        return False
    at = np.cumsum(counts) / total  # Share at or below each level.
    mid = at[767] - at[255]  # Levels 256..767 of 1023: 25% to 75%.
    dark = at[30]  # Below 3%.
    bright = 1.0 - at[971]  # Above 95%.
    return bool(mid >= 0.8 and dark <= 0.01 and bright <= 0.01)
