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
split, small holes filled, the triangles simplified within the tolerance, and thin slivers flipped or collapsed
away. The tolerance follows the photos: a point seen only from far away may move further than one seen up close,
so the mesh is detailed where the photos are.

The volume mesh is textured from the model itself: the model is rendered from every training camera, and each
texel takes the colour of the (up to) three views that see it most squarely and closest, never from a view where
something stands in front of it. The renders agree from view to view, so there are no seams where the chosen
photo changes, and the colours are those of the orthophoto and the 3D view. A large mesh is cut into tiles, each
with one texture.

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

**More geometry losses** (#52), all off by default, for surface work such as meshing. They did not improve
every scene, so plain training does not use them.

- `--depth-distortion WEIGHT` gathers each ray's weight in depth: it penalises the spread of the depths the
  splats along a ray contribute (in the logarithm of the depth, so near and far count alike). On Charlie,
  weight 1 brings the held-out photos' depth closer to the alignment's points (median error 0.37% of the
  distance against 0.38%) at the same colour (23.96 dB against 23.92), but on Paestum the colour drops by
  0.8 dB. At 0.1 Papi gains 0.3 dB and Paestum loses 0.2 dB.
- `--flatness-reg WEIGHT` shrinks each splat's shortest axis, so splats become flat discs that have a
  normal. On Charlie, 10,000,000 makes a third of the splats flat (shortest axis under a tenth of the middle
  one) at about the same colour (23.90 dB); 100,000,000 makes almost all of them flat but costs 0.1 dB and
  doubles the depth error.
- `--normal-consistency WEIGHT` holds the normal the splats render (their shortest axes, turned toward the
  camera) to the normal of the depth they render, in each pixel that is covered. Use it with flat splats.
  On Charlie with `--flatness-reg 10000000`, weight 0.04 brings the depth error from 0.38% to 0.29% at the
  same colour (23.94 dB against 23.92, SSIM 0.712 against 0.720); 0.1 brings it to 0.27% at 23.87 dB.

## Files

In the model's folder, under `mesh`:

| File | What |
|---|---|
| `mesh.glb` | glTF 2.0, one file with its texture; Y up, as glTF requires. Opens in Blender, Cesium, three.js, game engines. |
| `mesh.obj`, `.mtl`, `.jpg` | OBJ with its material and texture; Z up. |
| `mesh.ply` | binary PLY, with normals, texture coordinates or colours; Z up. Opens in CloudCompare and MeshLab. |
| `mesh.stl` | binary STL for 3D printing, no colour; only when chosen. |
| `mesh.prj` | the coordinate system, only when the photos have GPS. |
| `mesh.origin.json` | the site origin, as beside the splat model (only with GPS, for files relative to it). |
| `mesh.json` | the index: files, tiles with their boxes (relative and UTM), method, origin, EPSG, units, the vertical reference, triangle counts, the settings and the mesh check. |

A large mesh is cut into tiles, one file set each (`mesh_r0_c1.glb`, ..., row 0 in the north): a surface
mesh in tiles of at most 1024 by 1024 cells, a volume mesh in squares of at most a million triangles and one
texture page each. Neighbouring tiles share their border vertices exactly. With several sites, each has
its own name (`mesh_site_2...`).

**Where it lies.** Positions are east, north and up in metres, **relative to the site origin** given in
`mesh.json` and the GLB's `asset.extras`, exactly like the splat model: float32 keeps millimetres that way. Add
the origin to get UTM coordinates in the EPSG given. Heights are those of the surface model: the photos' GPS
heights, not converted to another datum. With **Coordinates: absolute** (advanced), OBJ and PLY hold UTM
coordinates instead (OBJ to the millimetre, PLY in double precision), for tools that shift large coordinates
themselves; GLB stays relative, since it holds single precision only. Photos without GPS give a mesh in the
model's own units, with no coordinate system and a note saying so, whatever the setting.

Surface meshes are double-sided in GLB, so they show from below too. GLB materials are unlit (the colours already
hold the light), with a plain matte material for viewers that ignore that.
Colours per vertex are stored linear in GLB, as glTF asks (16 bits, so dark tones do not band), and as the
photos' sRGB bytes in PLY.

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
| Colour | Texture | Texture, per vertex, or none. |
| Files | all | GLB, OBJ and PLY, or one of them, or STL. |
| Most triangles (millions) | 0 | 0: the detail decides; otherwise simplified further until it has no more. |
| Coordinates | Relative | Relative to the site origin, or absolute UTM in OBJ and PLY (needs GPS). |
| Heights from | Splat centres | Surface only: splat centres, or the rendered model (fills more cells; needs depth rendering). |
| Tolerance (cm) | 0 | How far the simplified mesh may stray. 0: one cell (surface); half a voxel where the photos are as sharp as usual, from a quarter to twice a voxel where they are sharper or coarser (volume). |
| Surface cell (cm) | 0 | Surface only. 0 follows the detail. |
| Voxel (cm) | 0 | Volume only. 0: two pixels of the photos at Standard. |

Sizes in cm need GPS; without it the detail sets them.

## Checks

Every mesh is checked before it is written (`src/engine/mesh/check.py`): indices in range, no repeated or
degenerate or duplicate faces, every edge on at most two faces, no vertex where two fans touch, consistent
winding, no NaN. The result is in `mesh.json`.

**How close it is** (#65). `scripts/mesh_accuracy.py MESH_FOLDER ALIGNMENT REFERENCE` measures a mesh against
another program's model of the same photos: the two frames are fitted from the cameras, as in
`scripts/baseline.py`, and each of the reference's points is measured to the nearest triangle (median, 90th
percentile, and the share within 5 and 10 cm). On Charlie the reference is the Metashape alignment of the
baseline, whose tie points are sparse but independent of the training. With `--dense CLOUD.ply`, a dense cloud
from an independent program, it also gives the precision (points sampled on the mesh within the threshold of the
cloud) and the F-score.
