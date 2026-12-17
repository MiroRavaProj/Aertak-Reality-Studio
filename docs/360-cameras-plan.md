# Proposal: 360° cameras as input

Status: feature request, nothing is implemented yet. The numbers below come from experiments outside the
repository.

**Goal.** Add a folder of 360° photos (equirectangular JPEG, PNG or TIFF, twice as wide as high) like any other
photo folder, alone or next to normal photos, and get aligned cameras and a Gaussian splat model.

**Answer.** It is possible, and most of the pipeline can stay as it is. Cut each panorama into six ordinary
views for features and training, but let the alignment solve **one position and one rotation per panorama**.
Training needs no new shader. The alignment needs a small change in many places.

## What happens today

A panorama is read as an ordinary photo with a guessed focal length. The lens model cannot describe it, so it is
left out or placed wrongly, without a warning that says why.

## What our two sources offer

**PERF-GS.** Its renderer draws pinhole views only, as ours does.
[Pull request 21](https://github.com/electronicarts/perf-gs/pull/21) (open, not merged, read on 17 December 2026)
adds panoramas and fisheye photos by cutting them into pinhole views, with one training step per view. The authors
also tried one step per panorama: at equal training time it was not better. The pull request leaves the alignment
to COLMAP, with the views of a panorama held together as a rig. Its author still lists a crash of the GPU tests
and missing speed checks.

**Keystone** ([paper](https://arxiv.org/abs/2611.39121)). It refines rough cameras by rounds of triangulation and
bundle adjustment. Its camera is a pinhole with radial distortion, and its error is measured in pixels. In the
parts we could read we found nothing on panoramas or rigs. The method itself does not depend on the lens: new points are
accepted by the angle between rays, which works in every direction. So the rounds can stay, and only the step from
a 3D point to a pixel has to learn about panoramas.

## Experiment

Three scenes of 50 synthetic panoramas (2048 x 1024) with exact cameras, from the
[TartanAir V2 subset of COLMAP](https://github.com/colmap/colmap/releases/tag/datasets-tartanair-v2-v1) (CC BY 4.0).
RTX 4090, Vulkan, today's alignment without changes, no GPS. Errors are against the true positions, after a robust
similarity fit. The cut views are 95° wide.

| Scene | Input | Placed | Median error | Worst error |
|---|---|---|---|---|
| House | panoramas as they are | 28 of 50 | 14.5 cm | 42 cm, rotations about 40° off |
| | 6 cube views each | 287 of 300 views | 0.08 cm | 278 cm |
| | 12 overlapping views each | 586 of 600 views | 19.7 cm | 247 cm |
| | **6 cube views, one pose per panorama** | **50 of 50** | **0.07 cm** | **0.8 cm** |
| Diner | panoramas as they are | failed | | |
| | 6 cube views each | 261 of 300 views | 0.42 cm | 158 cm |
| | 12 overlapping views each | 589 of 600 views | 7.2 cm | 591 cm |
| | **6 cube views, one pose per panorama** | **50 of 50** | **0.41 cm** | **0.6 cm** |
| Sewer | panoramas as they are | 26 of 50 | 119 cm | 852 cm |
| | 6 cube views each | 300 of 300 views | 0.96 cm | 3.5 cm |
| | 12 overlapping views each | 600 of 600 views | 0.51 cm | 67 cm |
| | **6 cube views, one pose per panorama** | **50 of 50** | **0.43 cm** | **1.0 cm** |

- **Cutting alone nearly works.** Most views land within a centimetre. But views of one panorama, which share one
  point in space, drift up to metres apart, and views that show little (floor, ceiling) are lost.
- **More views do not help.** Twelve took longer and were worse in two of the three scenes.
- **One pose per panorama fixes it**, on the same matches. This was a NumPy prototype, about 35 s a scene on the
  CPU. It started from the six-view result, so finding the first poses with panoramas is still to be proven.
- Direct3D 12 shows the same for six views: House 286 of 300 placed, worst 336 cm; Diner 258 of 300, worst 24 m.
- Training runs on the cut views without changes: 27.6 dB on held-out views for House, 20.5 dB for Diner, with the
  prototype's poses and default settings. Why Diner is low was not looked into.

## Proposed design

**A panorama stays one photo.** It has one pose, one entry in the pair list and one camera in the viewer. Each
feature also stores the cube face it was measured on. With `F` the fixed rotation of that face:

```
x_face = F (R X + t)         pixel = focal * x_face.xy / x_face.z + centre
```

The derivatives are today's, with `F` put in between (checked against finite differences: 2e-10). The unknowns stay
six per panorama, so the sizes, gauge and both solvers of the bundle adjustment keep their layout. With `F` the
identity it is exactly today's camera, so ordinary photos must give the same results as before.

| Part | Change |
|---|---|
| `survey/photos.py` | recognise panoramas: the `GPano` tag, or twice as wide as high plus the user's choice |
| `survey/shrink.py` | cut the faces from the **original**. Today's 2000 px copy would leave faces of only 500 px |
| `sfm/features.py`, `correspondences.py` | features per face, with a margin; each kept only on the face that owns its direction, so none is found twice |
| `sfm/matching.py`, `match.slang` | matches per pair of panoramas; verification on rays, as a fundamental matrix or homography does not exist for a whole sphere |
| `sfm/mapper.py` | first relative poses from rays. `cv2.findEssentialMat` accepts pinhole points only. Later steps already use rays |
| `sfm/camera.slang`, `tracks.slang`, `triangulate.slang`, `bundle.slang`, `state.py`, `reference.py` | the face of each observation; "in front of the camera" is asked of the face |
| `sfm/refine.py`, `survey.py` | a panorama's camera is known exactly: no focal length search, lens always fixed, also next to normal photos |
| `sfm/undistort.py` | write each panorama as pinhole views with the poses `F R`, as a normal COLMAP scene |
| `survey/tiles.py` | count and split by panorama, not by view |
| training | none in the shaders. Hold out whole panoramas in evaluation, and switch the lens falloff fit off |
| Studio | one camera marker per panorama; choice of views; mask for the person or tripod below |

Masks need no new training code: pixels with alpha 0 are already ignored by the losses.

### Alternatives

- **Cut into views, change nothing else.** Cheapest, but see the table: some views end metres away.
- **An equirectangular camera in the solver.** As exact as the faces, but needs new derivatives, with a seam and two
  poles. No gain over faces in accuracy that we know of.
- **Draw splats directly as a panorama.** Needs a second rasterizer and different densification. A large change to
  the fastest part of the program. Not proposed.

## Steps

1. **Cut and train.** Recognise panoramas, cut them, and train on panoramas that already have poses. Say clearly
   when a panorama is found in a project and not supported yet.
2. **One pose per panorama in the adjustment.** Vulkan and Direct3D 12, dense and iterative solver.
3. **Start from the matches** with rays, then GPS.
4. **Studio, command line, masks, guide.** Mixed projects of panoramas and normal photos.

Later, each as its own proposal: 360° video, and raw two-lens files (`.insp`, `.insv`, `.360`).

When PERF-GS merges its pull request, take its cutting and view export from there, with its notice. Until then do
not copy from it.

## Done when

- The three scenes above: every panorama placed, worst error below 2 cm, on both graphics APIs.
- Views of one panorama share one centre exactly.
- Ordinary photos: the [baseline dataset](baseline.md) gives the same numbers and speed as before.
- At least one real capture per camera type we say we support.
- Peak memory and time measured for 50 and 500 panoramas, also on an 8 GB card.

## Risks

- **Stitching.** Real cameras have two lenses a few centimetres apart, so a stitched panorama has no single centre.
  Close to the seam this can be many pixels: 1.5 cm at 2 m is about 10 px in an 8192 px wide panorama. The
  synthetic scenes do not have this. Expect worse numbers indoors and near objects.
- **Matching cost.** Six faces hold up to six times the features, and brute force grows with the square. The limit
  per face must be chosen by measurement.
- **The person holding the camera** is in every panorama. Without a mask they end up in the model.
- **Maps.** Panoramas from the ground see little from above. Orthophotos from them are not a goal.

## Questions for the maintainer

1. Which cameras matter first: drone panoramas, or handheld cameras such as Insta360, Ricoh Theta and GoPro Max?
2. Is there a real capture we may use for testing?
3. Is step 1 useful on its own in a release, or only together with step 2?
