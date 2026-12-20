"""The mesh of a trained model: 2.5D from the surface model, or 3D fused from its depth."""
from aertak.tools.base import MESH, Setting, Tool


def _mesh(job) -> None:
    from aertak.work.mesh import mesh
    mesh(job)


TOOLS = [
    Tool(name="mesh", title="Mesh", step=MESH, run=_mesh,
         about="A textured mesh of the model (GLB, OBJ, PLY, STL). Surface: the ground and roofs seen from above, "
               "textured by the orthophoto. Volume: walls, arches and overhangs too, fused from the model's "
               "depth, with a texture baked from the model. Placed like the orthophoto when the photos have GPS.",
         licence="BSD-3-Clause (Electronic Arts)", gpu_gb=lambda facts: 8.0,
         settings=(
             Setting("method", "Method", "surface", ("surface", "volume"), ("Surface (2.5D)", "Volume (3D)"),
                     about="Surface for surveys seen from above; volume for buildings and objects seen around."),
             Setting("detail", "Detail", "standard", ("draft", "standard", "full"), ("Draft", "Standard", "Full")),
             Setting("colour", "Colour", "texture", ("texture", "vertex", "none"),
                     ("Texture", "Per vertex", "None"),
                     about="Texture: an image over the mesh (the orthophoto for surface, baked from the model for "
                           "volume). Per vertex: one colour per vertex, smaller, for point tools. None: shape only."),
             Setting("formats", "Files", "all", ("all", "glb", "obj", "ply", "stl"),
                     ("GLB, OBJ and PLY", "GLB", "OBJ", "PLY", "STL (3D printing, no colour)")),
             Setting("max_triangles", "Most triangles (millions)", 0.0, minimum=0.0, maximum=1000.0, advanced=True,
                     about="0: the detail decides. Otherwise the mesh is simplified further until it has no more."),
             Setting("coordinates", "Coordinates", "relative", ("relative", "absolute"),
                     ("Relative to the site origin", "Absolute (UTM)"), advanced=True,
                     about="Relative keeps millimetres in every file; the origin is beside them. Absolute writes "
                           "UTM coordinates into OBJ and PLY (not GLB, which holds float32 only) for tools that "
                           "shift large coordinates themselves. Only with GPS."),
             Setting("tolerance_cm", "Tolerance (cm)", 0.0, minimum=0.0, maximum=1000.0, advanced=True,
                     about="How far the simplified mesh may stray from the measured surface. 0 follows the "
                           "detail, as do photos without GPS."),
             Setting("source", "Heights from", "centres", choices=("centres", "rendered"), advanced=True,
                     names=("Splat centres", "The rendered model"),
                     about="Surface only: the heights of the surface model to mesh. The rendered model fills "
                           "more cells; it needs a version that renders depth."),
             Setting("cell_cm", "Surface cell (cm)", 0.0, minimum=0.0, maximum=1000.0, advanced=True,
                     about="Surface only: the spacing of the heights. 0 follows the detail."),
             Setting("voxel_cm", "Voxel (cm)", 0.0, minimum=0.0, maximum=1000.0, advanced=True,
                     about="Volume only: the size of the fusion's cells. 0 follows the photos' resolution."),
         )),
]
