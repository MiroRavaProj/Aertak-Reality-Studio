"""Orthophoto, and surface model, of a trained model."""
from aertak.tools.base import DSM, ORTHO, Setting, Tool


def _ortho(job) -> None:
    from aertak.work.ortho import ortho
    ortho(job)


def _surface(job) -> None:
    from aertak.work.ortho import surface
    surface(job)


DETAIL = ("draft", "standard", "full"), ("Draft", "Standard", "Full")

TOOLS = [
    Tool(name="ortho", title="Orthophoto", step=ORTHO, run=_ortho,
         about="Orthophoto in colour (GeoTIFF). Georeferenced when the photos have GPS.",
         licence="BSD-3-Clause (Electronic Arts)", gpu_gb=lambda facts: 8.0,
         settings=(
             Setting("detail", "Detail", "standard", *DETAIL,
                     about="Full is as sharp as the photos, with no size limit."),
             Setting("pixel_cm", "Pixel size (cm)", 0.0, minimum=0.0, maximum=1000.0, advanced=True,
                     about="0 follows the detail, as do photos without GPS."),
         )),
    Tool(name="dsm", title="Surface model", step=DSM, run=_surface,
         about="Heights of the ground, trees and roofs (GeoTIFF). Georeferenced when the photos have GPS.",
         licence="BSD-3-Clause (Electronic Arts)", gpu_gb=lambda facts: 8.0,
         settings=(
             Setting("detail", "Detail", "standard", *DETAIL),
             Setting("source", "Heights from", "rendered", choices=("rendered", "centres"), advanced=True,
                     names=("The rendered model", "Splat centres (as before)"),
                     about="The rendered model: the height at which the model hides half the light from "
                           "above, as the orthophoto shows it; no height where nothing does (water, glass, "
                           "gaps). Splat centres: the highest tenth of the splat centres in each cell."),
             Setting("cell_cm", "Cell size (cm)", 0.0, minimum=0.0, maximum=1000.0, advanced=True,
                     about="0 follows the detail, as do photos without GPS."),
         )),
]
