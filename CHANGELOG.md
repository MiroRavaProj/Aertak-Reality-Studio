# Changelog

Each release's section here is the top of its release page on GitHub.

## 0.5.41

This version is for Windows. The Mac app stays at 0.5.40 for now.

**New**
- **A planned house on the real site** (part of #160). A 3D model from another program can be brought into a project and seen among the splats in the browser's 3D view and in shared links, with its colours, textures and glass. It reads GLB, glTF, DAE, OBJ, STL, PLY, 3MF and OFF. `aertak import-model` brings it in and prints its size in metres; `aertak place` moves, turns, scales, hides and shows it; `aertak models` lists and `aertak remove-model` removes. The REST API can do the same. With GPS in the photos, its place is in the project's coordinate system, so it stays right after a new alignment. See [Placed models](docs/studio.md#placed-models).
- **Placing it in the Studio window** (part of #160). **3D models** under Viewer tools adds a model, sets it on the ground and takes exact numbers. Trees and buildings in front of it hide it, softly where they are soft. It also shows how far the model is from a line or area you drew, against a least distance such as 4.5 m; this is for planning, not a legal survey. The measuring tools pick points on the model too, and tour and camera path videos show it. A project without placed models looks and runs as before. See [In the Studio window](docs/studio.md#in-the-studio-window).
- **Move, turn and resize it in the view** (part of #160). Click a placed model and drag it over the ground, which it follows. Arrows move it along one side or straight up, a ring turns it and its corners resize it, with the numbers beside the mouse. **Esc** lets go, **Ctrl+Z** undoes.
- **Light and shadows from the sky** (part of #160). In the Studio window a placed model is lit by the sun and the soft light of the chosen sky, and throws its shadow on the scene, on other models and on itself. Turning the sky turns the sun and the shadows with it. The height of the sun, the brightness and the shadows can be set by hand.
- **Save picture of the view...** in the File menu saves the 3D view with its background and the placed models, up to 7680 pixels wide.

**Good to know:** the sun comes from the sky picture, not from the date and place, so this is no study of sun and shade. Trees and buildings of the scene throw no shadow on a placed model. The browser's 3D view shows the models in plain light, without shadows. The new drawing has not been tried on a Mac or on Linux yet.

Alignment and training do not change. Against 0.5.37, Papi and Paestum give the same numbers, and Charlie scores within 0.02 dB, in the same time.

## 0.5.40

This version is for Windows and Mac. It is the first Mac app since 0.5.2: everything from 0.5.3 to 0.5.37 below now reaches the Mac too. There is no 0.5.38 or 0.5.39.

**For the Mac, since 0.5.2:**
- **The view no longer goes black or flashes** (#150). On a Mac the live preview of a training, and some saved models seen from inside, showed a black or flashing view. It now shows the model throughout, tested on an M5 Max from the first step of a training and on saved models of 3 to 4 million splats. The cause and the fix are below; they hold on Windows too.
- **Training no longer loses splats, and a training in four tiles finishes** (#151, in 0.5.37). Versions 0.5.19 to 0.5.36, run from source on a Mac, could lose their first splats at the start of a training, and a training in four tiles stopped with a GPU fault on an M5 Max. The 0.5.2 app never had the first fault; this app has the fixes for both.
- **Alignment no longer puts a few points in the wrong place** (#151). On an M5 Max, some of the points between the photos came out slightly wrong, different ones each time. Tested there: the old code got points wrong in the first second of the test, the new code in none of three full rounds of the alignment tests. The Mac app 0.5.2 has the same code for this step, so its alignments may have such points too; I did not test the app itself. If an alignment made on a Mac matters to you, align again. Why the Mac got it wrong I do not know: I changed how the numbers are kept while the graphics card shares them, and with that it does not happen.

**Fixed**, on Windows:
- **Photos in folders with any letters are read** (#159). With å, ä, ö or other letters outside the system's own in the path of a project, alignment stopped with "cannot read".

**Fixed**, the view of a model (#150):
- **The live preview and saved models no longer go black or flash.** A view that needed more sort room than the viewer may take drew only part of the splats, and that part swung on every other frame: first the most visible 2 %, which were the few giant splats right in front of the camera, then every splat, which did not fit. Now the viewer settles on the most splats that fit, and when even that is not enough, it hides the big splats, as Scene tools > Big splats > "Hide big splats" does, and says so. It was first seen on a Mac, but Windows did the same.
- **The sort buffer grows in steps of at least 10 %**, rather than being made again on every frame as the free memory crept up.

**Fixed**, everywhere: **the live preview no longer flickers.** Every few seconds, with each new preview of a training, the view went grey under a spinner. Now the new preview takes the place of the old one.

**Changed**
- **The view leaves out splats longer than half the camera span.** By default the viewer and the live preview no longer draw a splat longer than half the distance between the two cameras farthest apart: no real surface is that large, and such splats only cover the view. A splat's length here is its extent along its longest axis to 3 standard deviations each side, the bound the renderer uses for its footprint on screen. The span comes from the photos, the alignment's cameras or the training's cameras. With no cameras, as with a PLY opened alone, or all of them at one spot, nothing is left out. Scene tools > Big splats > "Show all splats" draws them again, and the line that counts invisible and floating splats counts these too. Exports and products keep every splat.

Tested on an M5 Max with a trial build of the Mac app: 658 photos from alignment to orthophoto and surface model, a training in four tiles with the live preview on, without a fault. That build did not yet have the fixes for the alignment, for the preview's flicker and for folder names.

## 0.5.37

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Fixed**, for anyone who runs Aertak from source on a Mac (#151):
- **Training no longer loses splats at the start.** Setting up a training cleared ten small buffers as if they were full size. On a Mac the zeros could land on the first splats, which were then lost, or covered the whole picture. Versions 0.5.19 to 0.5.36 have this fault, and 0.5.12 to 0.5.18 only with `--fused-step on`. **If you trained on a Mac with one of them, train again: the model may have lost splats.** The Mac app, 0.5.2, does not have it.
- **A training in four tiles finishes on an M5 Max.** Before, it stopped with a GPU fault. It now runs through without one, in 30 minutes.
- **`--survey-lens keep` and `--normal-consistency` work on Metal.** Their shaders did not build there.

**Fixed**, on every system: showing or rendering a very small model in a large picture wrote past the end of a buffer. It happened in the compare view, and in the mesh and orthophoto steps with models of up to 15,360 splats. On Windows the graphics card ignores such writes, and in my tests the pictures were the same.

**Still open** (#151): on an M5 Max, alignment now and then puts a few points in the wrong place. I have not found the cause yet.

On Windows training does not change. Charlie and Papi give the same model byte for byte, and Paestum scores within 0.01 dB, in the same time.

## 0.5.36

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Better**, photos whose exposure and colour differ, by default:
- **Local photo corrections** (#76). Each photo now has a small bilateral grid on top of its exposure and colour: the correction can vary across the image and with brightness, as when the sky is exposed apart from the ground, a cloud shadow passes, or the camera tone-maps locally. It starts at step 1000. Evaluation and export never use it. It costs 147 KiB of graphics memory per training photo. Studio: **Local photo corrections**; `--no-ppisp-grid` turns it off.
- **Calibration warp** (#77). Each photo may shift by up to 3 pixels, smoothly across the image, to sit exactly on the model: rolling shutter, gimbal motion, focus breathing, a pose a little off. It starts at step 1000, and the run report lists each photo's shift. `--no-calibration-warp` turns it off.

On Papi, held-out PSNR rises by 0.47 dB and SSIM by 0.024. Charlie gains 0.09 dB, Paestum loses 0.21 dB. Training takes 5 to 10% longer.

The per-photo colour fit keeps its tone response and its chroma rate. Without the response and with chroma at exposure's rate (`--no-ppisp-response --ppisp-chroma-lr 0.04`), training at a hundredth of a scene's size grows 2% more splats than at full size. They become the default once that is fixed (#149).

## 0.5.35

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Better**, fewer floaters by default (#110):
- **No more opacity resets.** Training now removes faint splats with a small opacity penalty on every splat that fades out over training (#70), and prunes splats whose largest contribution to any photo is too small (#68). Resets are still there: `--opacity-control reset`, or **Faint splats > Opacity resets** in Studio.
- **Unseen splats go.** A splat that no photo has rendered for 2 epochs is removed (#68). `--dead-after-epochs 0` keeps them.
- **No splat larger than 0.3 of a photo** (#71). A splat that grows past it is shrunk, and made more opaque so it still covers what it covered. `--max-view-size 0` turns the limit off.
- **Colours stay in range** (#74). A colour above white or below black is pulled back while training. `--no-colour-range` turns it off.
- Splats can now be a little more opaque: at most 0.999, before 0.99 (`--alpha-cap 0.99` for the old value).

On Charlie, Papi and Paestum, large faint floaters drop 5 to 8 times, and training is 8 to 14% faster. Papi has less haze and fewer blotches on the floor. Charlie loses 0.25 dB PSNR; Papi and Paestum stay the same. The sky band over Paestum is still there.

Old projects train as before: a project saved without the new settings keeps opacity resets.

**New** options, off by default: `--adam-eps` (Adam's epsilon, 1e-8) and `--scale-lr-final-ratio` (an extra decay of the scales' learning rate).

## 0.5.34

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Fixed**, for training that gives the same model every time from the same seed (#107):
- **New graphics memory is cleared.** Training and the viewer now clear every buffer they make, also the ones made when the tile pairs grow during training. Before, a buffer read before anything wrote to it held what an earlier program had left there: the 3D filter of the splats was one, for the first 100 steps. Training on memory filled with garbage now gives the same model as on clean memory.
- **The last free slots go in a fixed order.** With the quality presets, when the splats to split are more than the free slots, the last ones go to the splats in index order, not to whichever the graphics card reached first.

The same seed can still give a slightly different model now and then: about one run in six on Papi. What I found about it is in #107, which stays open. Clearing costs no graphics memory and is done only when the memory is made, not at every step.

## 0.5.33

This version is for Windows. The Mac app stays at 0.5.2 for now.

Nothing changes unless you turn something on. The three new options are off by default, and with them off the models come out as with 0.5.32.

**New**, geometry options for the trainer (#52), for surface work such as meshing:
- `--depth-distortion WEIGHT` gathers each ray's weight at one depth. On Charlie, weight 1 brings the held-out photos' depth slightly closer to the alignment's points, at the same colour. It costs Paestum 0.8 dB, and at 0.1 Papi gains 0.3 dB while Paestum loses 0.2 dB.
- `--flatness-reg WEIGHT` turns splats into flat discs, each with a normal. At 10,000,000, a third of Charlie's splats become flat at about the same colour.
- `--normal-consistency WEIGHT` holds the normal the splats render to the normal of the depth they render. Use it together with flat splats. On Charlie with `--flatness-reg 10000000`, weight 0.04 brings the median depth error from 0.38% to 0.29% of the distance, at the same PSNR (23.94 dB against 23.92) and a slightly lower SSIM.
- None of the three helped every scene, so plain training does not use them. See [meshes](docs/meshes.md).

## 0.5.32

This version is for Windows. The Mac app stays at 0.5.2 for now.

Nothing changes in alignment or training: on Charlie, Papi and Paestum the models come out the same as with 0.5.30. Everything new is in the **Mesh** step, which runs only when you ask for it.

**New**, meshes (#61 to #64):
- **Mesh presets.** **Fast mesh** (quick alignment and training, then a draft surface mesh), **Survey mesh** (orthophoto, surface model and a surface mesh) and **3D mesh** (quality training, then a volume mesh). Balanced and Maximum are as before: a mesh is a tick away in their steps. Right-click a model > **Make the mesh** adds one to a finished model.
- **Seeing the mesh.** In the web pages and in shared links, the 3D view shows the mesh over the splats, or alone: **Wireframe**, and **Height** to stretch a surface mesh. Studio lists **Mesh** under a model's products, with **Open folder** and **Open in browser**. Downloads and **Export...** include the mesh files.
- **Textured 3D meshes.** A volume mesh now has a texture, baked on the graphics card from the model seen from every training photo: each texel takes the views that see it most squarely and closest, never one where something stands in front. A large mesh is cut into tiles of at most a million triangles, each with its own texture. **Colour** chooses texture, per vertex, or none. On Charlie, the whole textured mesh takes about 9 minutes.
- **Cleaner triangles.** Thin slivers are flipped or collapsed away, and the simplification follows the photos: a part seen only from far away is simplified more than one seen up close.
- **More files.** STL for 3D printing. **Coordinates: absolute** (advanced) writes UTM coordinates into OBJ (to the millimetre) and PLY (double precision); GLB stays relative to the site origin, which is written beside each file. **Most triangles** (advanced) caps the size. Vertex colours in GLB now look as in the photos in every viewer. Photos without GPS give a mesh in the model's own units, with no coordinate system, as before.
- `scripts/mesh_accuracy.py` measures a mesh against another program's model of the same photos (#65).

## 0.5.31

This version is for Windows. The Mac app stays at 0.5.2 for now.

On the benchmark against 0.5.28, ordinary photos train as before: Charlie and Paestum are identical, and Papi is 0.03 dB lower, within the limits. On Big Sur, 100 real 360° panoramas, training is 0.17 dB better for 2.9 % more time, alignment is 8.6 % faster, and graphics memory is the same.

**Better**, for 360° panoramas (#57):
- **Two cubes of faces.** Training also uses a second cube of six faces, turned so that its corners fall on the middles of the first cube's faces. Every direction is then close to the middle of a face, so a 360° model looks as sharp when you turn around in it as straight ahead. On Big Sur, scored on the turned cube, the model is 1.9 dB better than with one cube. It costs about 8 % more training time on scenes with panoramas, and the same graphics memory. **360° face sets** (training, advanced) or `--face-sets 1` trains one cube, as before. When the pictures of the second cube would take more than half the free memory, training uses one cube and says so.
- **Panoramas that don't cover the whole sphere are aligned and trained.** Their place on the sphere comes from their GPano tags, or from the black rows at their top and bottom. What they don't show is left out of the matching and of training. One showing less than a quarter of the sphere's height is still left out, with a line in the log.
- **Videos from Insta360 and Antigravity 360° cameras bring their GPS.** These cameras write it at the end of the `.insv` file, after the video. The frames taken from such a video are now placed by it.

**Faster**
- **No face pictures on disk.** An alignment no longer writes six JPEGs per panorama: training cuts the faces from the panorama itself when it reads it. **Write 360° faces as pictures** (alignment, advanced, off by default) still writes them, for other programs. Projects with face pictures open as before.

## 0.5.30

This version is for Windows. The Mac app stays at 0.5.2 for now.

On the benchmark against 0.5.26, training gives the same results: Charlie, Paestum and Frana are identical, and Papi, which aligns its own photos, is 0.02 dB higher. Alignment and training times are within 2 %, and graphics memory is the same.

**Better**, for the splat recycling options, still off by default:
- **Recycling works with structure-aware densification.** `--densify-growth recycle` and `budget` now also run with `--densify-mode structure`, on the steps between its structure passes. A splat that is moved keeps no score from the slot it fills (#69).
- **Recycling keeps the splat count of ordinary growth.** `--densify-growth recycle` splits as many busy splats as are over the gradient threshold, no more. The second halves fill the slots of splats that never show first, and the empty slots left over are pruned at every step, as ordinary growth prunes them. Before, the model grew past the usual count, so recycling did not compare fairly with plain growth (#69).

Recycling and `--split-rule long-axis` stay off. On the four benchmark scenes, both together are the best on Charlie, Papi and the Campogalliano farm, by 0.35 to 0.6 dB. But on Campogalliano they leave more splats under the ground: the area covered by splats more than 2 m below the surface grows from 0.145 to 0.228. Recycling alone is 0.13 dB lower on Paestum. On a scene without floater trouble, `--densify-growth recycle --split-rule long-axis` is worth trying.

## 0.5.29

This version is for Windows. The Mac app stays at 0.5.2 for now.

On the benchmark against 0.5.26, training uses about 120 MB less graphics memory, and alignment and training times are within 1 %. The scores are the same within 0.01 dB on Charlie, Paestum and Frana. Papi's held-out PSNR is 0.1 dB lower, but after fitting each render's colour to its photo it is 0.03 dB higher: the change is a slight shift in colour, not lost detail.

**Better**
- **Training keeps the optimizer state of the colour detail in 8 bits.** The spherical harmonics that give each splat its view-dependent colour are most of a splat's numbers, and Adam keeps two moments for each. These moments are now stored in 8 bits, while every other parameter keeps its moments in 16 bits. Peak memory goes from 4,290 to 4,170 MB on Charlie, from 3,338 to 3,219 MB on Papi, from 4,271 to 4,152 MB on Paestum and from 13,023 to 12,900 MB on Frana. Steps in the Studio and the service train this way from now on; a project in the trainer keeps the precision it was saved with, and `--adam-moments bf16` gives the 16-bit moments back (#98).

## 0.5.28

This version is for Windows. The Mac app stays at 0.5.2 for now.

On the benchmark against 0.5.26 the scores are the same to the last digit on Charlie and Paestum, and alignment and training are within 1 %. One run on Papi trains slightly differently, 0.04 dB better, because the photo's exposure and colour corrections now add up their sums in a different order on the graphics card.

**Faster**
- **Local photo corrections and the calibration warp now cost little to turn on.** Both stay off by default, but they no longer slow training much. On an RTX 4090, Charlie trains at 4.8 ms per step:

| | 0.5.22 | 0.5.28 |
|---|---|---|
| Local corrections (`--ppisp-grid`) | +25 % | +4.8 % |
| Calibration warp (`--calibration-warp`) | +8 % | +2.5 % |
| Both | +33 % | +9.3 % |

  The local corrections now add each group of 64 pixels up on the chip before writing to the grid, instead of every pixel walking through the grid's cells; the warp spreads its sums over 32 copies, so the whole photo no longer waits on the same 81 points. The results are the same, and so is the graphics memory. When to turn each on is in 0.5.22's notes (#76 #77).

## 0.5.27

This version is for Windows. The Mac app stays at 0.5.2 for now.

On the benchmark against 0.5.25 the results are the same to the last digit: the same photos aligned, the same matches, the same scores. Alignment and training are within 1.1 %.

**Better**
- **The alignment matches photos the same way every time.** Before matching, the aligner times its two ways of finding each feature's nearest neighbour on the graphics card: DP4A (the card's instruction that multiplies four bytes at once) and the bytes multiplied one by one. On an RTX 4090 the two came out close in that quick test, and about one alignment in ten took the slower way. The test now times enough work to tell them apart, and DP4A is left only for a way that takes under half its time, as on drivers that emulate DP4A (about ten times slower). The slower way matches in 2.6–2.8 s instead of 1.5 s on Charlie, 0.9 s instead of 0.6 s on Papi and 3.4 s instead of 2.0 s on Paestum, with the same matches, so alignment times are now steadier. The alignment log gives the test's times beside the way it picked (#135).

## 0.5.26

This version is for Windows. The Mac app stays at 0.5.2 for now.

With the settings left as they are, the results are the same as before: on the benchmark against 0.5.24, the same scores to the last digit, and alignment and training within 2 %.

**Changed**
- A scene whose cameras have different sizes trains each view at its own size, instead of stretching them all to the most common size. `--common-size` keeps the old way (#53).
- The sharper photos for refining a model are made in one step from each photo, at their full resolution, and kept with full colour resolution (#53).

**New**
- **Fisheye photos.** Set **Lens** to **Fisheye** in the alignment step: photos taken through a fisheye lens, up to 200 degrees across, a full frame or an image circle, are aligned as they are, the lens's focal length and distortion found from the photos, and trained through that lens on every pixel inside the circle, beside and behind the lens's plane too. On fisheye pictures rendered from panoramas with known poses the photos are placed within 0.1° (#55).

**New, off by default**
- **Training pictures: From the original photos** in the alignment's advanced settings (`--survey-pictures originals`): each training picture is made once from the photo itself, at its full resolution: the lens is removed there with a sharper filter, the picture is reduced to the training size in one step and stored with full colour resolution, a lossless photo losslessly. On Charlie the pictures are 7.8 dB closer to an exact reduction of the photos; the alignment takes 16 to 25 % longer on the benchmark (1 to 5 s), as every photo is read again at its full resolution. The default, From the working copies, makes the same pictures as before (#53).
- **Lens in training** in the alignment's advanced settings (`--survey-lens keep`): each camera keeps the distortion the alignment measured, and training draws every splat through it, on every pixel the photo has, with no undistortion and no crop. Pinhole cameras train exactly as before. On Charlie the held-out pictures come 0.07 dB closer, and training takes 4 % longer (#54).

**Fixed**
- A COLMAP model in binary form with OPENCV or fisheye cameras was read wrong from the first such camera on. Scenes with SIMPLE_RADIAL, RADIAL, OPENCV and FULL_OPENCV cameras now load, text or binary, and train through their lens (#54).

## 0.5.25

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Better**
- **Training needs about 140 MB less graphics memory on every scene,** with the same quality and the same speed. The scratch space that densification uses between steps now lives inside the rasterizer's per-tile buffer, which is free between steps: about 53 bytes less per splat. Peak graphics memory against 0.5.24: Charlie 4,428 to 4,289 MB, Papi 3,477 to 3,338 MB, Paestum 4,408 to 4,271 MB, Frana 13,164 to 13,027 MB (#121).
- **A view that needs more tile pairs than there is room for no longer loses splats for the rest of the run.** Training checks after every step, without waiting for the graphics card, how many pairs of splat and screen tile the views needed. When a view used more than 90 % of the room, the buffers grow before the next views need it. With the room forced down to a third of what Papi needs, 5 renders in the whole run missed splats instead of 168. On the benchmark scenes the room is already enough, so nothing changes there (#120).
- The memory report at the end of training also gives the most splats any view saw against the capacity: 72 % on Charlie and 78 % on Frana (#119).

## 0.5.24

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**
- **Training can hold the surface to the alignment's points.** The trainer's `--depth-points WEIGHT` pulls the depth each photo renders toward the 3D points the alignment saw in that photo (#52). It is off by default, and with it off training is the same as in 0.5.23. The weight that does something is 1000. On Charlie it keeps the colour of the held-out photos the same (23.91 dB) and brings their rendered depth closer to the alignment's points: the median error goes from 0.38% to 0.23% of the distance. The surface model and the mesh get only slightly closer to the reference survey's points (median 0.41 m to 0.40 m), so it tightens surfaces that were already close and does not remove large errors. See [meshes](docs/meshes.md).
- The rendered depth now has a gradient, the groundwork for more geometry losses (#50).

## 0.5.23

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Better**
- **Training sees the whole scene.** The reconstruction region no longer limits training. Photos that missed it were dropped, the start points were cut to it, the photos were masked outside it and only splats inside it could grow. Kept out of training, the surroundings were imitated by splats inside the region, as floaters. Now every photo and every point train, and the region cuts only what comes out: the finished model, the orthophoto, the surface model and the views. Survey tiles that miss the region are still not trained, and refining a cut model starts its surroundings from the aligned points. Old projects and their regions open as before.

  PSNR on the held-out photos inside the region, as Studio draws it by default and with a region half its size, against 0.5.16:

  | Dataset | Default region | Half the size |
  |---|---|---|
  | Charlie | +0.08 dB | +2.25 dB |
  | Paestum | +3.26 dB | +3.49 dB |
  | Frana | +0.41 dB | +0.79 dB |

  The smaller the region, the more it gains. Studio's interactive refine of a region, with its clip box, is unchanged.
- Without a region, alignment, training and their results are unchanged from 0.5.22.

## 0.5.22

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**, both off by default:
- **Local photo corrections** (`--ppisp-grid`, in Settings). Each photo gets a small grid of corrections over its own area and brightness, on top of its exposure and colour: a sky exposed differently from the ground, a cloud shadow on one photo and not the next, a camera that treats shadows and highlights differently from photo to photo. The model no longer has to explain those with floaters or view-dependent colour (#76).
- **Calibration warp** (`--calibration-warp`). Each photo may move onto the render by a small smooth warp, at most 3 pixels: rolling shutter, gimbal motion, a camera that the alignment left half a pixel off. Edges stay sharp instead of splitting the difference between photos. A larger shift is a pose error and stays visible in the run's report (#77).
- **Held-out scores with each photo aligned** (`--eval-align`): each test photo is first warped onto its render, so a run with the calibration warp is not judged on misalignment that the training photos no longer have. On by itself when the warp trained.

**When to turn them on.** On the balanced preset, 3000 steps, against both off (mean of two seeds):

| Dataset | Local corrections | Calibration warp | Both |
|---|---|---|---|
| Charlie | −0.01 dB | +0.07 dB | +0.05 dB |
| Papi | +0.20 dB | +0.29 dB | +0.47 dB |
| Paestum | −0.07 dB | −0.15 dB | −0.23 dB |

The warp helps where photos disagree with the calibration by a fraction of a pixel, drone flights like Charlie and Papi; with each test photo aligned it gains on all three (+0.30, +0.41, +0.16 dB). The local corrections helped on Papi only; try them where the light changes across a photo, and check the held-out scores. Neither helps everywhere yet, so both stay off.

**Cost.** On an RTX 4090, Charlie trains at 4.8 ms per step; the local corrections add 25% to that, the warp 8%, and a few tens of MB of graphics memory. With both off, training and its results are the same as 0.5.21.

## 0.5.21

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**
- **Meshes.** A new step, **Mesh**, makes a triangle mesh of a trained model, as GLB, OBJ and PLY, placed like the orthophoto when the photos have GPS (a `.prj` beside it), in the model's own units when they have none. See [Meshes](docs/meshes.md).
  - *Surface* (the default) is the surface model as an adaptive mesh, with the orthophoto as its texture, for surveys seen from above. No point of it is further from the heights than its tolerance, and tiles join without cracks (#59). **Heights from** takes the splat centres, as the surface model does, or the rendered model, which covers more ground with fewer holes.
  - *Volume* fuses the model's depth from every training camera into a 3D mesh with walls and overhangs, in bricks of bounded memory that join without seams, then cleans and simplifies it: small pieces, holes, non-manifold edges and vertices, and a simplification that keeps the joins (#60, #61).
  - On Charlie (88 photos): a surface mesh in 18 to 27 s (556,000 triangles from the splat centres, 385,000 from the rendered model), a volume mesh of 1.29 million triangles in 13 minutes on an RTX 4090. Every mesh passes its own check: no non-manifold edges, no flipped faces, no triangles of no area.
- Alignment, training and their results are unchanged from 0.5.20.

## 0.5.20

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Changed**
- Videos are decoded on the processor again. While other work kept the graphics card busy, a training for example, its video decoder gave frames whose lower part was wrong, and the frames after them too, which also changed which photos were kept. On an idle card it is exact.
- The processor is as fast: two 4K drone videos took 11.0 s and 13.6 s on the processor against 11.6 s and 14.7 s on an RTX 4090, with the same photos.
- **Video on the graphics card** in Settings still decodes videos larger than 1080p on the card, which leaves a slow processor free. Leave it off while a model trains or a game runs.

## 0.5.19

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Changed**
- Training is faster and needs less graphics memory: each splat's backward pass, its regularizers and its optimizer step now run as one step, without the intermediate gradient buffers. That is 80 bytes per splat less (#94). Against 0.5.17, with the same quality and the same number of splats:

  | Dataset | PSNR | Training time | Peak VRAM |
  |---|---|---|---|
  | Charlie | +0.019 dB | −6.1% | −199 MB |
  | Papi | +0.033 dB | −5.4% | −198 MB |
  | Paestum | +0.012 dB | −8.4% | −205 MB |
  | Frana | +0.013 dB | −7.6% | −200 MB |

- `--fused-step off` keeps the separate steps of before.

## 0.5.18

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Fixed**
- The surface model (DSM) no longer has cells far under the ground. Floaters below the surface, or a rendered height taken far behind it, gave some cells heights hundreds of metres too low: on Charlie up to 2.7 km under the ground with *Heights from: The rendered model*, and a few hundred cells with the splat centres too. A cell whose height lies far outside the heights the alignment saw is now left empty, for both height sources, and the job's log says how many there were (#51).

## 0.5.17

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**
- Videos from an Insta360 or Antigravity 360° camera carry their GPS: the fixes the camera writes at the end of its .insv are read, so the model is placed and scaled in metres.

**Changed**
- A video with a GPS track also keeps a photo every 20 m the camera went, however little the picture moved: flying high and fast, the gaps between photos stay short enough to join (#125).
- When photos end up far from their GPS after the alignment, as a loosely joined piece of a flight can, they are aligned again with each photo held softly to its GPS, and those still far off are left out instead of kept in the wrong place (#125).
- No change to alignment, training or the held-out scores on photos without GPS: the benchmark against 0.5.16 is within noise on Charlie, Papi, Paestum and Frana.

## 0.5.16

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**
- The viewer can show the model's depth: tick **Depth** in the viewport settings. Near and far are coloured on a scale around the point you orbit, and shaded by the surface's slope, so you can see shapes, gaps and floaters that the colours hide (#50).
- The surface model has a new advanced setting, **Heights from**: *Splat centres*, as before and still the default, or *The rendered model*. Rendered heights come from the model as the orthophoto sees it, the highest of 3 × 3 pixels per cell; where the model hides less than half of the ground (water, glass, gaps) the cell has no height. On Charlie they fill more cells than the centres (48% against 46%; 74% against 55% inside Campogalliano's region) and are as close to Metashape's tie points (median 0.39 m both), at about five times the job time (#51).
- `scripts/dsm_check.py` checks a surface model against reference points, such as an alignment's 3D points: how many cells have a height, the shift between the two, and the height error that remains (#51).

**Changed**
- The surface model from splat centres no longer reserves the graphics card in the queue; only rendered heights do, as much as the orthophoto.
- No change to alignment, training or the held-out scores: the benchmark against 0.5.15 is within noise on Charlie, Papi and Paestum.

## 0.5.15

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**
- Each photo's colours are learned more fully: besides its exposure, every photo gets a white balance and colour shift of its own and a tone curve per channel, while the model keeps one set of true colours. Photos taken with different settings or in changing light leave fewer colour patches in the model. On the benchmark Paestum gains 0.8 dB of held-out PSNR (#75).
- The model can be shown **In this photo's colours** in the viewer: the colours each photo was trained with are kept next to the model as `<model>.appearance.json` (#75).
- The held-out scores now also come with the colour taken out: `PSNR cc` and `SSIM cc` after the colour fit Mip-NeRF 360 uses, and `PSNR isp` after Aertak's own photo colours fitted on one half of the photo and scored on the other. They show how much of the error is only colour. The usual scores stay as they were, so they still compare with earlier versions (#73).
- Large surveys trained in tiles share one appearance: the alignment solves every photo's exposure and white balance for the whole survey, and each tile starts from it. After training, the photos two tiles share show whether their colours still differ, and if they do, each tile's colours are matched to the largest tile's before the join, so the orthophoto and the model have no colour step along the tiles' edges (#78).

**Changed**
- Held-out PSNR on the benchmark, mean of two seeds: Charlie 23.88 dB (+0.05), Paestum 28.11 (+0.81), Papi 19.94 (−0.09, within the spread of its seeds).
- `--ppisp-colour chroma`, `--ppisp-gauge gain` and `--ppisp-optimizer adagrad` are the new defaults; `white_balance`, `stops` and `adam` remain available (#75).

## 0.5.14

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Fixed**
- The extra starting points from stereo now come out the same whatever the model's size. Cameras spaced exactly evenly made two neighbours equally good stereo partners, and rounding chose between them, so the same photos could start from a different set of points at another size. Now the first of the two is always taken. On the benchmark scenes the points are the same as before (#114).

## 0.5.13

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**
- **About N photos** when adding videos in Studio, next to Let Aertak choose and One every N frames: say how many photos you want from all the videos together, and they are spread along the walk. On the command line `--video-photos N` (#90).
- Photos from a video now carry what the video knows: make, model and the time of each frame, and from a DJI `.SRT` beside the video, GoPro GPS or a CAMM track, each photo's position at its own frame. The `.SRT` is found by itself, and taken with its video when both are dropped on Studio (#93, #95).
- HLG and PQ (HDR) videos are turned into ordinary photos, from 10 bits. Log videos (DJI D-Log and D-Log M, Apple Log, GoPro GP-Log, Sony S-Log3, Panasonic V-Log, Fujifilm F-Log, Canon Log 3, Nikon N-Log, Insta360 I-Log) are converted when you choose the curve under **Colour** when adding the video, or `--video-colour` (#96).
- GoPro `.360` files are read directly, without exporting them with GoPro Player first (#97).

**Changed**
- An HD video that does not say which colour matrix it uses is now read as BT.709, as such videos are made, instead of BT.601. Photos from some drone videos have slightly different colours than before (#96).

**New, off by default**
- `--video-spacing view` spaces the photos by how much of the picture is new, not by time. On the walks measured so far it placed as many photos, not more, so it stays an option (#90).

GPS from a video, log curves and `.360` files are checked on files made to the published descriptions; checks on real clips follow.

## 0.5.12

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Changed**
- Training needs less graphics memory: the gradient of each splat's colour detail is no longer stored, but formed where the optimizer uses it. That is 48 bytes less per splat at colour degree 2 and 90 at degree 3, about 120 MB on the benchmark scenes, with the same quality (#88).

**New, off by default**
- `--fused-step on` runs the backward pass and the optimizer in one step per splat, without the buffers for the 3D gradients: 80 bytes less per splat and about 6 % faster training. It stays off until the shift at very large scales is fixed (#94, #114).
- `--adam-moments sh8` keeps the optimizer's memory of the colour detail in 8 bits: 48 bytes less per splat at degree 2 and 88 at degree 3, with the same quality and speed on the benchmark scene. It stays off until it is checked on a large scene at degree 3 (#98).

## 0.5.11

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New, off by default**
- **Faint splats** in Studio's advanced training settings chooses how splats that are not needed fade and get removed. Automatic keeps the presets' opacity resets. Opacity regularizer drops the resets for a gentle pull on every splat's opacity plus a test that removes splats that never show in any photo; One reset, then the regularizer, does both. On a drone survey the regularizer gave a sharper model, 0.65 dB higher, with a fifth less floater area below the ground and a third less in oversized splats. On a walking video it lost 0.15 dB, so it is not the default yet (#110).
- The choice is kept in the project. A project or queued step from before keeps the resets.
- On the command line, `--opacity-control`, `--opacity-reg` and `--dead-weight` are now stored settings. A value given on the command line is kept with `--scene-size large`, also when it equals the standard one.
- `--split-rule long-axis` splits a splat along its longest axis. `--densify-growth recycle` or `budget`, with `--densify-mode simple`, moves splats that never show onto splits of busy ones instead of removing them. Both stay off: neither was better on every benchmark scene (#69).
- `--mean-noise` gives faint splats small random steps, so a splat in a poor place can find a better one. It made no difference on the benchmark scenes (#72).

## 0.5.10

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Better**
- Photos without GPS start sturdier. When two parts of a survey are aligned apart and then joined, the joined poses must now fit the photo pairs across the seam about as well as the pairs inside each part; a part joined on a few pairs that agree by chance stays apart, and its photos are placed one by one against the rest. A phone video places 99 of its 127 photos instead of 98 (#86).
- Where a camera records no focal length and the photo pairs do not agree on one by themselves, it is now found from all the camera's pairs fitted at once, and kept when random halves of the photos agree on it. Before, the start fell back to 1.2 image widths (#86).

**New, off by default**
- **Pair poses without GPS** in Studio's advanced alignment settings: From the rays (graphics card) finds the pose of every pair of photos on the graphics card. It is faster and as close on most sets, but on video frames of flat ground more pairs come out wrong, so five points on the processor stay the default (#86).

## 0.5.9

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Better**
- Photos are taken from a video about twice as fast, and up to six times on a long 1080p video: only the photos kept are written, frames are judged on their brightness alone, and a video larger than 1080p is decoded by the graphics card where it can. Frana's 5-minute walk takes 11 s instead of 62 s. The photos are the same as before, byte for byte, with a fixed rate or a part of the video (#91, #92).
- The import uses less memory: 1.2 GB instead of 2.3 GB on a 4K video.

**New, off by default**
- **Leave out blurred photos** in Studio, or `--video-blur PX`, leaves out a photo smeared by a fast turn or a bump and keeps the sharp one nearest to it. It is off because on a hand-held walk the blurred photos of a turn may be the ones that tie it to the rest (#87).
- **Leave out repeated photos** in Studio, or `--video-repeat BITS`, gives one photo where the camera stands still, for a tripod or a drone that hovers. It is off because on a slow walk it left out photos that held the model together (#89).

## 0.5.8

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Fixed**
- Training gives the same model at any scale of the scene. Lengths that were fixed in world units, such as the near plane, the smallest depth of the anti-aliasing filter and the closest-neighbour floor of new splats, now follow the scene's size, and the anti-aliasing filter no longer loses very small splats to rounding. A model without GPS trains as it did; a very small or very large scene no longer loses splats or quality (#105).

**New, off by default**

These controls against floaters are on the command line of the training. The benchmarks did not show them better on every scene, so they stay off until they do:
- `--sh-smoothness` and `--colour-range` keep the colours of splats seen from few views within range (#74).
- `--max-view-size` and `--view-size-penalty` limit how large a splat may look in a photo (#71).
- `--dead-weight` removes splats that never contribute enough to any photo (#68).
- `--opacity-control reg|both` and `--opacity-reg` replace the periodic opacity resets with a regularizer on the mean opacity (#70). `--opacity-reg` now weighs the mean opacity, so a value that was given before is about the number of splats times stronger than it was.

## 0.5.7

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Fixed**
- The alignment no longer stops with "index ... is out of bounds" when some photos give no features, such as the dark or blurred frames of a video without GPS. Those photos are now left out, and the others align as before. A project that failed this way aligns again without clearing anything (#111).
- When an alignment stops on an error, the log now shows where it stopped, so a report tells us what went wrong.

## 0.5.6

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**
- **Pairs of photos without GPS** is a new advanced setting of the alignment step. **By what they show** (the default) compares a sample of each photo's features with every other photo's and matches each photo with the 24 that share the most. **Look-alike** pairs them as before, and stays for one release (#79).

**Better**
- Photos without GPS are matched with the photos that really overlap them, so there are 35–76 % fewer pairs to match. The sets we test align as well as before or better, and most of them faster: Charlie without GPS in 9.2 s instead of 11.9 s on an RTX 4090 (#79).
- Frames of a video without GPS are matched along the video, and where the video comes back to a place it saw before. This works when the frames' names keep their order (#80).
- Photos the first placement leaves out are now placed from the points they see, when enough of them agree. A phone video now places 98 of its 127 frames instead of 88, and all 648 frames of Frana are placed instead of 640. These two take a little longer, 25 s instead of 21 s and 192 s instead of 179 s, because there are more photos to adjust (#85).
- A pair of photos whose turn does not fit with the pairs around it no longer bends the placement of the others. Pairs of photos taken from the same spot are used only for how the camera turned (#86).

## 0.5.5

This version is for Windows. The Mac app stays at 0.5.2 for now.

**New**
- **Alignment quality** on the alignment step. **Fast** keeps exactly 4,096 features a photo, found at 1,600 px. **Balanced** (the default) finds the same features as before. **High** keeps exactly 8,192, found at 2,400 px. On the command line: `--step gps:align_quality=fast` (#84).

**Better**
- Finding the features of the photos takes about a third less time, and the features are exactly the same as before: 1.5 s instead of 2.1–2.6 s for 88 photos, and 18 s instead of 27 s for 928 photos of 20 megapixels, on an RTX 4090 (#83).
- Photos without GPS keep their focal length close to the one in their EXIF, unless the photos clearly show otherwise. The log and `alignment.json` list each camera's focal length against its start, with a warning when it moved more than 10 % (#81).
- A model of photos without GPS now always comes out at the same size, 100 units across as the training measures it. Before, its size was whatever the alignment drifted to (on some sets 100 million units), and training on the same photos could give different results. On the Paestum set the trained model is now sharper: 2.4 dB higher PSNR on the photos it did not train on.
- The focal length is also read from cameras that do not give a 35 mm equivalent, and from photos that were resized. The camera's maker is now part of its name (#81).

**Fixed**
- Alignments with working copies larger than 2,000 px used pixel tolerances meant for a different image size, and found fewer points with a larger error. They now align as well as the default size (#82).

## 0.5.4

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Better**
- A training with the same photos, settings and seed now gives the same model again in nearly every case, so you can tell whether a change of setting made a difference. Before, every run came out a little different: the new splats a training adds took their places in a different order each time. A few sets without GPS still differ now and then by a hair (#107).

## 0.5.3

This version is for Windows. The Mac app stays at 0.5.2 for now.

**Better**
- The Large scene presets now refine their splats along the edges and fine detail of the photos, as the standard presets do. Before, the steps of a large scene never fell on that pass, so it never ran (#66).
- The Large scene presets keep removing splats that hardly change any photo. Before, they switched that off for every scene (#67).
- A training takes about 110 MB less video memory on the baseline survey: the sort of tile pairs keeps the extra key words it needs for one key per splat, not one per pair (#100).

**Fixed**
- Very large trainings could read and write the wrong data without an error: one graphics buffer may not pass 4 GiB, which happened at about 12 million splats with full-precision optimizer moments and SH degree 3. A training now keeps the number of splats below that and says which buffer limited it. The sort of tile pairs no longer reserves more pairs than the graphics card can sort at once (#99).

## 0.5.2

**Fixed**
- With "Show the model while it trains" on, a training no longer stops when too little memory is free for a preview of the model, as happened on a Mac (#34): that preview is skipped and the next one tried. A preview now reads only the splats there are, not the room for all the splats the training may make.

## 0.5.1

**New**
- A new project asks for its photos or videos at once, in a window you can drop them on. Adding a video: the window shows it, to play and seek, and takes only the part between **Start here** and **End here**; photos can be one every N frames, 1 for all, and it says about how many that gives. The command line has `--video-every`, `--video-start` and `--video-end`.

**Better**
- A training holds its photos in a quarter of the memory it took.

**Fixed**
- The "RUNNING" label at the top right no longer shakes while the frame rate next to it changes.
- A model of photos or a video without GPS opens upright in the 3D view, from above: it takes "up" from the alignment, as the orthophoto does, instead of guessing it again from the cameras.
- On a Mac, Studio no longer closes by itself when the graphics memory runs out, such as when a finished project is opened (#34). It stays open and says so in plain words; open the project again once more memory is free. An alignment or a training that runs out of memory stops with a message. Continuing a training keeps the tiles that were finished and starts the unfinished one again.
- On a Mac, a training or an alignment takes into account how much memory macOS and the other programs leave. Before, it planned with nearly all of it and could run out in the middle (#34). It still plans with at least half of what Metal recommends, also when less is free, so close large programs first.
- On a Mac, a training with little memory keeps every splat it was asked for, so its model is as good as with more memory; it only takes longer, while macOS pages the memory.
- A training on a small graphics card that is continued keeps its finished tiles, also when more or less memory is free than before.
- A project whose model could not be loaded keeps it: before, the project could be saved without its model.

## 0.5.0

**New**
- Text size: make the whole of Studio larger or smaller, from 80% to 200%, under **File > Preferences**, under **View > Text size**, or with Ctrl (Cmd on a Mac) and +, - and 0. It comes on top of the display scale of the system, applies at once and is remembered.
- A light theme: the sun or moon button after **Feedback** switches between dark and light, and **File > Preferences** can also follow the system, on Windows and Mac. The window's title bar follows too. The 3D view, maps and photos keep their dark surround, on which models are easier to judge.
- 360° videos: add one like any other video, and its photos are 360° photos. Stitched videos (twice as wide as high) of any camera work, and so do `.insv` files with two lenses, without the maker's software: tried with the Insta360 X3 and the Antigravity A1. Files of other Insta360 cameras are read the same way, but none was tried yet. Aertak checks that the two lenses fit together, and says how to export the video when they do not. New photos are taken as the camera moves on, not while it stands or turns on the spot.

**Better**
- Grey and red text in the dark theme is a little lighter, so that it reads better. The labels on the 3D view have a less transparent background, and the list of the weakest photos shows each score's colour as a dot.
- In small windows the top bar, the tools over the 3D view and the camera path's timeline use more than one row or fewer words, instead of being cut off.

**Fixed**
- Photos with wrong GPS, such as phone photos taken indoors, no longer stop the alignment. When the photos do not fit their GPS, Aertak says so and aligns them again without it; the model then has no coordinates and no real size. A GPS position of exactly 0, 0 counts as none.
- The alignment of videos, and of photos that do not record their focal length, no longer starts from a wrong one, which could stretch the model (#34). When the photos do not tell it, the log says so.
- On slower Macs, macOS could stop the photo matching because it kept the graphics chip busy for too long. Aertak now gives it smaller pieces of work there.

**Known problem**
- On a Mac, training a large project or opening some models made from videos can still stop with "Insufficient Memory" (#34). The fix is being tested.

## 0.4.0

**New**
- Start from a video: drop one on Studio, or a folder of them, and the photos are taken from it by themselves, the sharpest frame of each moment: more where the camera moves fast, fewer where it is slow. Or choose how many per second. `aertak add` takes videos too.
- A first Mac app, for Apple chips and macOS 26 or later: alignment, training and Studio, without Xcode or Python. It is not signed by Apple, so allow it once under System Settings > Privacy & Security > Open Anyway.
- Choose a group of photos, not only whole folders: **Choose photos or videos...** when making a project or adding photos, or drop them on Studio. On a Mac one window takes files and folders.
- **File > Run in the background**, on Windows and Mac: Studio closes and Aertak goes on for the web pages. On a Mac an icon at the right of the menu bar shows what runs, opens the web page or Studio, and stops Aertak.

**Fixed**
- Adding folders of the same name (such as `DCIM`) to two chunks of one project at the same moment could overwrite original photos. Each chunk now always gets a folder of its own, and a file that is there is never written over.
- Photos that are being added count as work: Aertak does not end by itself meanwhile. When it is stopped, the next start says that photos are missing, and an alignment that was waiting does not run with only a part of them.
- Deleting a project could take another one to the Recycle Bin with it, when that one had been saved inside its folder. Aertak now says so and deletes nothing, and no longer saves a project inside another one.
- Photos that were all taken from the same place stop the alignment with a plain message, not with one from inside a library.
- Saving a project no longer fails when two parts of Aertak save it at the same moment.
- On Mac and Linux, **Delete** moves projects, alignments and models to the trash. Before, they were deleted for good. Where a drive has no trash that can be used, nothing is deleted and a message says so.

**Better**
- On Macs, newly trained models come out sharper: the trainer now adds up the tiny per-photo corrections in floating point, using a feature of Apple graphics chips, instead of rounding each one to a coarse grid. A bit over a third of a decibel of image quality on the test scene.

## 0.3.0

**New**
- Photos from 360° cameras: add stitched panoramas (equirectangular, twice as wide as high) like any other photos, alone or mixed with them. They are recognized by themselves and aligned as one photo each, and the model trains on all they see. The alignment step's advanced settings can hide the person or pole below the camera.
- A sky behind the model in the 3D view: choose one of five 360° skies or your own panorama, and turn it. Click the statistics at the top left of the view, or use the **View** menu. It is only shown in the view: training, exports and saved frames do not contain it.

**Fixed**
- When only some of the photos have GPS, the others are no longer left out. They are placed by what they share with the rest, and the result is georeferenced as before.
- Black and very dark surfaces become solid in newly trained models, not see-through holes.
- Newly trained models no longer have a haze of a few hundred giant splats over them.
- **Hide floaters** keeps the ground under trees, roofs and cables, and is off until you turn it on.

**Better**
- On Macs with Retina displays the 3D view and the Studio interface now render at full resolution, with a dock icon and the application name in the menu bar.

## 0.2.18

**Fixed**
- Training no longer needs almost twice its memory for a moment while it starts. Graphics cards with 8 GB could stop there with an error.
- A region drawn tightly around one subject no longer fills the air around it with floating copies of the room behind. Training now also models what the photos show around the region, and leaves it out of the result. Refining does the same and adds far fewer such copies than before, but still some. The new detail goes into the region only, so training takes about as long as before.
- The training log no longer shows false warnings about uninitialized variables.

**Better**
- Further work towards a Mac version, by paki81: a photo matching shader now fits the limits of Apple graphics.

## 0.2.17

**New**
- A short tour the first time Studio opens. Replay it with **Help > Start guided tour**.
- The guide is online, with every menu, panel and setting: **Help > Open Studio documentation**.

**Fixed**
- Studio dims the page behind a dialog again; 0.2.16 did not.
- Resizing Studio's window on Vulkan no longer reports a failed frame.

## 0.2.16

**Better**
- The graphics library behind every step, SlangPy, is updated to 0.43.1. Results and speed stay about the same. This update downloads the full installer, once.
- First work towards a Mac version, by paki81: training and Studio run on Apple Silicon from the source code. There is no Mac installer yet, and photos cannot be aligned there.

## 0.2.15

**Fixed**
- Photos without GPS: the orthophoto and the surface model are made too; until now both steps were skipped. They are level, but not georeferenced: no coordinate system is written, and their units are the model's own, not metres.

## 0.2.14

**Better**
- Balanced trains about 5% faster on graphics cards with plenty of free memory: the photos stay in it. Other cards work as before.

## 0.2.13

**Fixed**
- Large pictures and 4K videos of big models: the farthest parts could be missing, without a warning. The live view was not affected.
- Photos without GPS that do not record their focal length: it is found from the matches in more surveys. A wrong guess could leave out a whole flight.

**Better**
- Quality and Quality+ show more fine detail: splats divide into finer ones sooner, and a tile may hold more of them, up to what the graphics card holds. Training takes longer and the models are about twice as large; Balanced and Ultrafast are unchanged.

## 0.2.12

**New**
- Photo locations: the 3D view shows where each photo was taken, as a small cone. Click one to look from there and compare the photo with the model, with the divider. The camera button in the toolbar hides them.
- Click the statistics in the top left of the 3D view for a slider of how many splats are drawn, from 100 thousand to 10 million: fewer is faster.

**Fixed**
- Graphics cards with 8 GB or less: projects of more than 250 photos stopped with a "VRAM budget" error, or trained every tile after the first with far fewer splats. Each tile's video memory is now given back before the next one starts.
- Fast presets: when the photos do not fit in video memory beside the splats, they are streamed from the computer's memory, with the same result.
- After training fails or is stopped, the 3D view goes back to the last finished model or alignment by itself.

**Better**
- Large projects: photos are given to training tiles by the ground they show and the air they look through, not only by where they point, and each tile starts from the surroundings its photos show. Angled photos gain most; straight-down surveys train as before.
- Graphics cards with 8 GB or less: tiles get smaller with the memory there is, from 250 down to 50 photos, so each has room for its detail.
- Memory errors say in plain words what happened and what to do.
- When a training starts on a graphics card with less than 7.5 GB to use (most 8 GB ones), Studio suggests turning off "Show the model while it trains", which takes memory the training needs. The choice is remembered.
- A report sent with logs now has the log of the step that failed, how the last runs went, and the graphics card's memory and driver.

## 0.2.11

**New**
- Feedback takes pictures: paste a screenshot with Ctrl+V or choose a file, up to four, in Studio and on the web pages. They are converted to WebP, without a photo's GPS position, and shown on the GitHub issue.
- The GitHub issue now holds everything you include: the pictures, the logs and the computer's description, so others can see the problem and help. Only your email stays private. Your account's name, share links and keys are taken out of the logs first.
- Each computer has a short code, such as PC-1A2B3C4D. It is in every log and on every report from that computer, to keep them together, and tells nothing else about you.

## 0.2.10

**Fixed**
- Smaller downloads: 0.2.9 carried the website's films by mistake, 57 MB the program never used. Nothing else changed.

## 0.2.9

**Fixed**
- Photo over model: on some projects without GPS the model was shown shifted from its cameras, so a photo laid over it did not line up. Only the display was wrong: there is no need to align or train again.
- Photo over model: the photo is now placed by the lens's true centre. It was a few pixels off on every project.

## 0.2.8

**Changed**
- Camera path: a keyframe dragged in the 3D view now moves across the view, never nearer or further. Turn the view and drag again to place it in the other direction. The handles, the yellow ring and the point looked at move the same way; Shift still moves straight up and down.

**Fixed**
- Alignment: a clip that only a few photos tie to the rest could end up in the wrong place, as one block, and show its subject twice in the model, while the log reported a good error. The adjustment stopped before such a clip had reached its place. It now goes on until no camera moves any more. On the 372-photo test every camera is now where Metashape puts it, for a few seconds more. Align again the projects without GPS where something shows twice, then train again.
- Camera path: seen from right behind a camera, a click on it could turn it instead of moving it.

## 0.2.7

**Fixed**
- Photos that do not record their focal length (video frames, edited photos): it is now found from the matches instead of guessed. With a wrong guess most links between photos were wrong, so a whole clip could be placed crooked and the model showed everything twice. On a 372-photo test from seven clips, all photos now align (340 before, 118 of them in the wrong place), in half the time. Align such projects again to get the better result.
- Clips left without any match to the rest are now matched against all the others, so they join up more often.
- A part that only a few links tie to the rest is left out instead of being placed wrongly.

## 0.2.6

**New**
- Camera path: fly the camera through a model along a smooth curve. Press K at each view to add a keyframe, then edit the path in 3D: drag keyframes, bend the curve with its handles, turn the camera. Time it on a timeline, play it, and record it as a video.
- Orbit: click a point of the model and the camera circles it. The orbit is a path like any other and can be edited.
- Sky masking, on by default in alignment, training and refinement (**Mask out the sky**): the sky is found in each photo and left out, so clouds neither mislead the alignment nor become floating splats, and the skyline comes out cleaner. It runs on any DirectX 12 GPU, else on the CPU; thermal and other grey photos are used whole. The first use downloads a 50 MB network, whose licence chain includes a non-commercial one (see NOTICE.md): turn the mask off where that matters.
- Updates: Aertak looks for a newer version each time it opens (it was once a day) and shows what is new in it, and in any version you skipped, with a button to update now. This one update is a full download (over 200 MB), because a package was added; most are about 5 MB. "Later" asks again the next day; **File > Preferences** turns the check off.

**Fixed**
- Photos without GPS: whether a weakly linked clip was placed could hang on chance, and a whole clip could be left out. Several starts are now tried when the first does not place every photo.

## 0.2.5

**Fixed**
- 3D models trained on Intel graphics came out blurred and broken. Training assumed the GPU works on 32 values at a time; Intel graphics often work on 16, so most of what the model learned from the photos was wrong. Models now train correctly there, on DirectX 12 and Vulkan: on a test scene, the detail kept from the photos went from 9% to 86%. Train such models again to get the better result; the alignment can be kept. NVIDIA and AMD cards were not affected.
- Sorting on Intel graphics with Vulkan gave wrong results, which also affected the 3D view.

**Changed**
- Feedback includes only the latest session's logs.

## 0.2.4

**New**
- A Feedback button at the top of Studio and of the web pages. Write a title and what happened; tick whether to include the recent logs (with the crash report, if any) and this computer's description. The title and description become an issue on GitHub; the email, logs and computer description reach only the developer.
- Photos without GPS: photos that look alike are matched too, wherever they are in the folder, so separate flights and clips of the same place join up.
- Sequential matching by clip, an advanced alignment setting (off by default): for video frames, matches frames within each clip, as told by the file names.

**Fixed**
- Photos without GPS align far more often. Where the old way stopped with "the photos do not fit together", the cameras are now placed step by step from a consistent core, and parts that could only be placed on their own are joined to the rest. On a 372-photo test from three drone clips, 344 photos align, where none did before.

## 0.2.3

**New**
- Aertak looks for a newer version once a day and offers to install it, from the start window or Studio. It is on by default; turn it off in Preferences.

**Faster**
- Photo matching during alignment picks the fastest way on each computer: at the start of an alignment it times the GPU with its built-in byte dot products, the GPU with them done by hand, and the CPU, and keeps the fastest. The matches are the same either way. On Intel integrated graphics with DirectX 12, matching is about 10 times faster.

## 0.2.2

**New**
- Photos without GPS are processed. They are aligned from the matches alone into a level model in local units, with no coordinate system. The 3D model is made as usual; the orthophoto and surface model need GPS: those steps are skipped with a note.
- Studio shows the Aertak logo on its taskbar button and title bar, and has its own taskbar group.

**Fixed**
- Studio no longer redraws 30 times a second when nothing happens: after 2 s with no input it draws 5 frames a second and wakes at once on the mouse or keyboard.

## 0.2.1

**New**
- On first start (and after a driver or GPU change) the program tests Vulkan and DirectX 12 on this computer in a few seconds and uses one that works. Nothing has to crash first. The choice stays in Settings (Automatic, Vulkan, DirectX 12).

## 0.2.0

**New**
- Installs for all users in Program Files, so the installer asks for admin rights. An older per-user install is removed.
- When the program stops unexpectedly, a window says why, shows the error code and the end of the log, and can copy the details or open the logs folder. After a graphics crash it retries once with the other graphics API.
- Works on integrated graphics, including DirectX 12 only. With more than one GPU the most powerful is used by default, and Settings can pick another.
- A spinner shows while a model, map or photo loads, and the interface stays responsive.
- PNG, TIFF, WebP and BMP photos, besides JPEG.

**Fixed**
- Logs are in a `logs` folder (in `%USERPROFILE%\.aertak` for installed copies) and are named `aertak_<date>.log`.
