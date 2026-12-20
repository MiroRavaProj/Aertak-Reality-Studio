# Meshes

Aertak makes a triangle mesh of a trained model with the **Mesh** step, after training, like the orthophoto and
the surface model. The plan is [#58](https://github.com/MiroRavaProj/Aertak-Reality-Studio/issues/58); this page
says what is there now.

## Two methods

**Surface (2.5D)**, the default (#59). The surface model as a mesh: one height per ground cell, triangulated
adaptively, so flat ground takes few large triangles and the edges of roofs and kerbs many small ones. No point
of the mesh is further than the tolerance (by default one cell) above or below the heights it was made from.
The texture is the orthophoto. It is what drone surveys seen from above need, and takes seconds after the
heights. Walls between a roof and the ground are steep triangles with a stretched texture: the photos from
above did not see them.

**Volume (3D)** (#60, #61). The model's depth, seen from every training camera, fused into a volume and cut
into triangles: walls, arches and overhangs come out as well. The volume is made in bricks that each fit on
the graphics card, so a large survey needs more time, not more memory; the bricks join without seams. Each
brick is then finished in its own process: small pieces of noise removed, vertices where two surfaces touch
split, small holes filled, and the triangles simplified within the tolerance. The mesh is coloured per vertex
from the camera that saw each point most squarely.

The volume method needs the model's depth, rendered by the graphics card (#50).

**Depth held to the alignment** (#52). The trainer's `--depth-points WEIGHT` pulls the rendered depth (the
median) toward the alignment's 3D points in every training photo. It is off by default. The weight that does
something is **1000**: lower weights change nothing you can measure, because each step moves a splat by
about the same amount whatever the weight, and the weight only decides which way. On Charlie at 1000, the
colour of held-out photos stays the same (23.912 dB against 23.917), and the depth they render is closer to
the alignment's points (median error 0.23% of the distance against 0.38%). The surface model and the 2.5D
mesh from rendered heights get only slightly closer to the reference survey's tie points, which the
training never saw (median 0.40 m against 0.41, 95th percentile the same): it tightens surfaces that were
already close, and does not remove large errors.

## Files

In the model's folder, under `mesh`:

| File | What |
|---|---|
| `mesh.glb` | glTF 2.0, one file with its texture; Y up, as glTF requires. Opens in Blender, Cesium, three.js, game engines. |
| `mesh.obj`, `.mtl`, `.jpg` | OBJ with its material and texture; Z up. |
| `mesh.ply` | binary PLY, with normals, texture coordinates or colours; Z up. Opens in CloudCompare and MeshLab. |
| `mesh.prj` | the coordinate system, only when the photos have GPS. |
| `mesh.json` | the index: files, method, origin, EPSG, units, triangle counts and the mesh check. |

A large surface mesh is cut into tiles of at most 1024 by 1024 cells, one file set each
(`mesh_r0_c1.glb`, ...); neighbouring tiles share their border vertices exactly. With several sites, each has
its own name (`mesh_site_2...`).

**Where it lies.** Positions are east, north and up in metres, **relative to the site origin** given in
`mesh.json` and the GLB's `asset.extras`, exactly like the splat model: float32 keeps millimetres that way. Add
the origin to get UTM coordinates in the EPSG given. Photos without GPS give a mesh in the model's own units,
with no coordinate system and a note saying so.

## Seeing it

The browser's 3D view (a project's page and its shared link) draws the mesh over the splats, in the same place:
both are relative to the site origin. **Splats and mesh**, **Mesh** or **Splats** choose what is drawn,
**Wireframe** shows the triangles, and **Height** stretches a surface mesh up to five times, keeping the
ground where it is. The tiles nearest the camera are loaded first, at most 24 at once; far ones are let go.
In Studio, the model's **Mesh** row opens the folder or the browser. Presets, Studio, the command line and the
REST API are in the [Studio guide](studio.md#meshes).

## Settings

| Setting | Default | |
|---|---|---|
| Method | Surface | Surface (2.5D) or Volume (3D). |
| Detail | Standard | Draft, Standard or Full: the cell or voxel size. |
| Files | all | GLB, OBJ and PLY, or one of them. |
| Heights from | Splat centres | Surface only: splat centres, or the rendered model (fills more cells; needs depth rendering). |
| Tolerance (cm) | 0 | How far the simplified mesh may stray. 0: one cell (surface), half a voxel (volume). |
| Surface cell (cm) | 0 | Surface only. 0 follows the detail. |
| Voxel (cm) | 0 | Volume only. 0: two pixels of the photos at Standard. |

Sizes in cm need GPS; without it the detail sets them.

## Checks

Every mesh is checked before it is written (`src/engine/mesh/check.py`): indices in range, no repeated or
degenerate or duplicate faces, every edge on at most two faces, no vertex where two fans touch, consistent
winding, no NaN. The result is in `mesh.json`.
