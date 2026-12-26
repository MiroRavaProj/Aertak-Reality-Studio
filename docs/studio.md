# Aertak Reality Studio

For a control-by-control reference to the desktop and browser interface, see the [Studio UI guide](ui-guide.md).

Photos to Gaussian splat models and orthophotos: in a window, from the command line, or from
another program or browser on the local network. All three share the same projects and queue.

## Start

Double-click `start-aertak.bat` and choose:

- **Open Studio**: the full program, in a window. (`start-studio.bat` opens it directly.)
- **Run in the background**: no window. Use it from a browser, here or on another computer of the
  network. An icon by the clock shows that it runs: click it for the web page, right-click it to open
  Studio or to stop.

In Studio, **File > Run in the background** does the same. On a Mac, where the app opens Studio directly, the icon is
at the right of the menu bar.

Only one Aertak window opens: starting it again brings the open one to the front.

In Studio, **New project** asks where to save it, then for the photos: drop them on the window, or choose whole
folders, a group of photos, or videos. It lists what was added before you press **Add**. Dropping photos or videos on
the projects page makes a project of them at once.

<img src="images/studio-add.jpg" alt="Add photos or videos, on a new project" width="420">

Choose a preset and press **Start**. Work goes on if you close the window; open it again to see it.

| Preset | Makes |
|---|---|
| Fast ortho, High-res ortho | the orthophoto, quickly or at full detail |
| Fast DSM, High-res DSM | the surface model (heights), quickly or at full detail |
| Fast GS, Medium GS, High-res GS | the 3D model only |
| Balanced | 3D model, orthophoto and surface model |
| Maximum | everything, at the highest quality |
| Fast mesh | a surface mesh of the ground and roofs, quickly |
| Survey mesh | 3D model, orthophoto, surface model and the surface mesh |
| 3D mesh | a mesh with walls and overhangs, for photos taken all around |
| Align only | camera positions |

Balanced and Maximum make no mesh: tick the Mesh step to add one. See [Meshes](#meshes).

A preset is only a batch: it runs its ticked steps one after another. Every step also has its own
**Run** button, so that after, say, Fast GS you can make the orthophoto of that model, then the surface
model, without changing the preset. A step can be pressed while another runs; it waits for it.

The buttons above the view choose what is shown, in Studio and in the browser:

- **3D**: the model.
- **Orthophoto** and **Surface model**: from above, over a background map (OpenStreetMap, another one or
  none, chosen at the top right). Its pictures come from the internet and are kept on this PC. There is no
  map behind when the photos have no GPS.
- **Photos**: one at a time. Arrow keys or the strip below for another, scroll to zoom.

**Big splats** (viewer tools) hides splats much larger than the model's typical one: haze, blobs and
floaters. The slider sets how much larger, from 3 to 100 times; the default, 20, hides about one splat
in 1,700 on a typical model, and works for small and large models alike. Only the view changes.

## From a video

Film slowly, walk around rather than turning on the spot, and drop the video on Studio. It is cut into short
stretches, and the sharpest frame of each becomes a photo.

<img src="images/studio-video.jpg" alt="The New project dialog with a video: preview, part to use and how many photos" width="420">

- With one video the dialog shows it: play it or drag the slider, and press **Start here** and **End here** to use only
  that part of it. **Whole video** uses all of it again.
- **Let Aertak choose** takes about 2 photos a second where the camera is slow, up to 8 where it moves or turns
  fast, so that each still shows much of what the one before did. **One every N frames** takes the sharpest of each
  run of N frames; 1 takes every frame. The dialog says about how many photos that gives. **About N photos** spaces
  them as **Let Aertak choose** does, more where the camera moves fast, but so that all the videos added together give
  about N: the videos are read once to measure them and once more for the photos chosen. 360° videos share their part
  of N evenly in time.
- **Leave out blurred photos** (off by default) leaves out a photo whose edges are smeared by more than 8 pixels
  beyond what the camera always leaves, by a fast turn or a bump, and keeps the sharp one nearest to it if there is
  one. Never three in a row. It is off because in a fast turn the blurred photos may be the only ones that tie the
  two sides of the turn together: on a hand-held walk, leaving them out cut a third of the photos off the rest.
- **Leave out repeated photos** (off by default) gives one photo where the camera stands still, instead of the same
  view again and again. A photo is a repeat only if it looks the same and the picture moved less than 1%, so a pan
  along a plain wall still gives its photos. It is off because on a slow walk round a building the steady stretches
  it left out cost the model a seventh of its photos and a decibel of quality; tick it for a video that stands still
  for long.
- Only the photos kept are written. The processor decodes the video. **Video on the graphics card** (Settings) decodes
  a video larger than 1080p with the graphics card's decoder instead, which leaves the processor free; with a 16-core
  processor it is no faster. Its pictures are exact only while nothing else uses the graphics card, so leave it off
  while a model trains.
- If parts of a walk are left out of the alignment, film it again more slowly, or take more photos.
- The photos are saved in the project, also with **Leave the photos where they are**. The video is only read.
- A folder of videos adds them all, each with a lens of its own. In a folder that also holds photos the videos are
  left out, unless you tick **Also use the videos**.
- MP4, MOV, M4V, MKV, WebM, AVI, MTS, M2TS, 3GP, WMV and INSV are taken, if the video inside is of a common kind.
- **GPS**: a DJI drone's subtitle file (`DJI_0001.SRT`, beside `DJI_0001.MP4`, any DJI version), a GoPro's GPS
  (GPMF), a CAMM track and the GPS an Insta360 or Antigravity camera writes at the end of its `.insv` (the A1 does,
  once a second) are read, and each photo gets the position of its own frame, so the model has scale and
  place as from drone photos. A track is not used when it has fewer than 10 good fixes or all of them within 2 m of
  each other (a hover, a tripod): the log says why. Without one the model has no scale or place until you measure a
  known distance. A phone's single starting point is not used. Gimbal angles are not used yet.
  Following the camera along a GPS track, a photo is also kept every 20 m the camera went, however little the
  picture moved: high up at speed it hardly does, and the gaps would grow too wide to join.
- Each photo also carries the camera's make and model and the time, when the file states them.
- **Colour**: an HDR video (HLG or PQ, as phones film) says so, and its photos are turned into normal ones without
  asking. A video in a log profile (DJI D-Log M or D-Log, Apple Log, GoPro GP-Log, Sony S-Log3, Panasonic V-Log, and
  a few more) looks flat and grey, and seldom says so: choose its curve under **Colour** (`--video-colour` on the
  command line). The photos are turned from 10 bits where the video has them; the frames are still judged on their
  brightness as it is. A video that says nothing of its colour matrix is read as BT.709 from 720 lines up.
- Videos are added in Studio or with the command line, not yet through the web pages.

## From a 360° video

Add it like any other video; its photos are [360° photos](#360-photos). Walk or fly slowly: what counts is where the
camera goes, not where it looks.

- **Stitched videos**, twice as wide as high, work from any camera. Export them from the camera's software as 360°
  video, not reframed, and as large as it offers: 8K, or 5.7K for older cameras. 3D videos (one picture for each
  eye) are not taken.
- **`.insv` files** work as the camera wrote them: the X3, and the Antigravity A1 drone, were tested. Other
  Insta360 cameras may work, but none was tried. If the camera wrote two files (`_00_` and `_10_`), keep both in one
  folder. Aertak puts the two lenses together with the calibration in the file, checks that they agree where they
  meet, and otherwise asks for an export. For that it has to see something there that is not right beside the camera:
  a dark place or a narrow corridor can be refused.
- What is within about a metre of the camera can be cut or doubled where the two lenses meet. `.insv` files are not
  steadied, and their GPS and motion sensors are not read.
- **GoPro `.360` files** (MAX, 5.6K and 3K) are read as the camera wrote them: the two tracks of the cube are put
  together into a panorama, after a check that the faces agree where they meet; otherwise Aertak asks for an export
  with GoPro Player. No `.360` file was at hand when this was written, so the layout is checked on a real file only by
  that check. MAX 2 files and DJI's `.osv` have to be exported first.
- **Let Aertak choose** takes a photo each time the surroundings have shifted by about 4 degrees, at most 4 a second
  and at least one in 4 seconds. Standing still or turning on the spot adds hardly any.
- To leave out who or what carries the camera, set **Hide below a 360° camera** in the alignment step's advanced settings.

## Camera path

The camera button above the view opens a timeline for flying the camera through a model.

- **Make a path**: go to a view and press **K**, go on and press **K** again. Or start from your saved views.
- **Orbit**: press the orbit button and click a point of the model. The camera circles it at its present
  distance and height; radius, height, time and direction are in the **Camera path** panel.
- **Edit it in 3D**: drag a keyframe to move it, its white handles to bend the curve, and the
  yellow ring to turn the camera. They move across your view, never nearer or further: turn the view and drag
  again for the other direction (Shift: straight up and down). The panel has the view angle, the tilt and **Set from view**.
- **Time it**: drag the diamonds on the timeline. The speed is even by default, with a soft start and stop.
- **Keep looking at a point**: the camera faces the point you click, all along the path.
- **Play**: Space. Moving the view stops it where it is; **Stop** goes back to the view from before. With the
  eye button off, you watch the camera move along the path instead.
- **Record**: an MP4 of exactly what plays, up to 4K and 60 frames a second.

The path is saved with the project.

Aligning, training and refining **mask out the sky** (a setting of each step, on by default): features in the
sky are not used, and the model stays empty there instead of filling with floating clouds. The network that
finds the sky (50 MB) is downloaded at its first use into `~/.aertak/models`; without it, or offline, the
step runs unmasked and its log says so. It runs through DirectML on any DirectX 12 GPU, else on the CPU. Grey (thermal) photos are used whole,
as are photos looking steeply down when aligning.

The alignment's **Alignment quality** chooses how closely the photos are searched for the points they share.
**Balanced**, the default, finds 6,000 to 9,000 points a photo at 2,000 pixels. **Fast** keeps exactly 4,096 at
1,600 pixels, for large surveys and videos with plenty of texture: features and matching take about half the time.
**High** keeps 8,192 at 2,400 pixels, for sets with little texture or overlap; it is slower, and no more exact where
Balanced already aligns every photo. Each quality keeps its own features, so going back to one reuses them.

On Studio's first page, **GPU API** chooses Vulkan or Direct3D 12 for every step. The alignment's
advanced **Large-survey solver precision** (Fast, Balanced, Precise) matters only for surveys too large
for an exact solve on the GPU: higher is slower and places weakly linked photos more exactly.

Training again adds a model (GS 2, GS 3...) to the chunk and never replaces one.
Older `.perfgs` projects and survey folders open with **Open...**.

## 360° photos

Photos from 360° cameras work like any others, alone or mixed with ordinary ones, with or without GPS. Export
them from the camera's software as stitched equirectangular pictures, twice as wide as high. They are
recognized by themselves; if yours are not, set **360° panoramas** to **Every 2:1 photo** in the alignment
step's advanced settings. Photos of two raw fisheye circles side by side are not
supported yet: stitch them first.

## Fisheye photos

Photos taken through a fisheye lens (one that sees 120 to 200 degrees across, its picture bent more the further
from the middle) are aligned as they are: set **Lens** to **Fisheye** in the alignment step. The whole picture
is used, a full frame or an image circle with dark corners, and the lens's focal length and distortion are found
from the photos themselves; a focal length in EXIF is the start. Every photo of the set must be a fisheye: align
ordinary photos and 360° panoramas apart. When the photos' EXIF names a fisheye lens and **Lens** is
**Ordinary**, the log says so. Training uses the fisheye pictures as they are, every pixel inside the image
circle, through the lens the alignment found.

**Hide below a 360° camera** leaves out the person, pole or drone under the camera: 30 degrees hides a person who
holds it overhead. The ground there comes from the other panoramas; where none shows it from the side, as under a
drone that hardly moved, the model and the orthophoto have a hole.

Training cuts the faces it learns from straight from each panorama's file, with nothing written in between; turn
on **Write 360° faces as pictures** to have them in the project's folder for another program. **360° face sets**
in the training step's advanced settings trains on a second, turned cube of faces as well (on by default), so
that no part of the view always falls at the edge of a face. It doubles the memory the panoramas' pictures take;
when that would be more than half the RAM free, training uses one cube and says so.

## Photos without GPS

**When only some lack it**, nothing needs to be set. The photos with GPS (at least 3) place the survey on the map,
and the others are placed by what they share with them, so the results are georeferenced as usual. A photo without
GPS that shows nothing the others show cannot be placed.

**When none has it**, they are aligned from the matches alone, and the orthophoto and the surface model are made
as usual, but **not georeferenced**:

- Up comes from the cameras, taken as held level (not rolled to one side). North is not known: the top of the
  picture is an arbitrary direction.
- The scale is not known. Lengths, pixel sizes and heights are in the model's own units, not metres; height 0 is
  about the ground. **Pixel size** and **Cell size** in cm do nothing: choose the detail.
- The GeoTIFFs name no coordinate system and have no `.prj`. A GIS opens them with plain x and y around 0, the
  two on top of each other.
- The views have no background map, and **Share** gives no map tile links, as there is no place to show them.

## Reconstruction region

Each alignment has a region: a turned box that the finished model, the orthophoto, the surface model and the
views are cut to. At first it is the smallest
box around all the cameras, with its four sides moved out until it holds 90 % of the aligned points (**File > Preferences** in Studio,
**Preferences** in the browser, or the API sets
how many, for new alignments: the regions there are already stay as they are). It has
no fixed distance in it, so that it suits a high flight and a close-up alike.

To change it, open a result, press the crop button above the view, and drag the handles in the view or on
the map; the **Region** panel has the exact numbers. It is saved at once and used by the next step that
starts. **Automatic** makes it anew, with the percentage set now. **Hide everything outside** only changes what you see.

A smaller region needs no training: make the orthophoto and the surface model again. A larger one needs a
new model, as nothing was trained out there.

Training does not keep to the region: every photo trains on all it shows, so that what lies around and behind
the region is modelled too. Kept out of training, it was imitated by splats inside the region: floaters, and the
walls behind a person painted onto the air in front of them. Only the tiles of a large survey that miss the region
are not trained. Refining starts outside the region from the aligned points, as the model was cut to it.

## Photo colours

Photos of one place seldom agree on brightness and colour: the camera picks its exposure and white balance
for every shot, and the light changes during a flight. Training learns, for every photo, how its camera made
that picture of the scene (exposure, colour, tone curve), and keeps the model itself free of it, with the
colours of the average photo. In **Settings**, under appearance:

- **Photo colour model**: `chroma` (default) lets each photo move hue and saturation, never brightness;
  `white_balance` only red and blue gains.
- **Keep the model as bright as**: `gain` (default) the average photo in linear light; `stops` the average
  exposure in stops, which leaves the model darker when the exposures differ.

The training command line also has `--ppisp-optimizer` (`adagrad`, default, or `adam`), `--no-ppisp-response`,
and `--appearance-start`: where each photo begins, `anchor` (default), `solve`, `exif` or `off`.

What each photo's camera did is kept beside the model, `model.appearance.json`, and the viewer can show the
model as any one photo saw it.

**Large surveys.** The alignment solves every photo's exposure and white balance from the points the photos
share ([alignment](alignment.md#appearance)), and each tile starts from it and keeps its average, so the tiles
share one brightness. When the photos disagree too much for that (median residual above 0.25 stops), tiles
start from neutral. After training, the photos two tiles both trained on show how far their models differ:
the `[seams]` line of the log. Above 1% in brightness or 0.002 in chromaticity, every tile's colours are
mapped to those of the tile with the most photos before the join.

**Scores.** Besides PSNR and SSIM on held-out photos, the run report gives `psnr_cc` and `ssim_cc`, after the
best quadratic colour fit of each render to its photo, and `psnr_isp`, after the photo's own ISP fitted on its
left half, scored on the right half. A held-out photo's exposure cannot be learned, so these show the model's
quality apart from how well it guesses that.

## Command line

```
.\aertak new "Golf"
.\aertak add "Golf" "E:\photos\golf"
.\aertak add "Golf" "E:\videos\golf.mp4" --video-rate 3
.\aertak add "Golf" "E:\videos\golf.mp4" --video-every 10 --video-start 12 --video-end 95
.\aertak add "Golf" "E:\videos\golf.mp4" --video-blur 8 --video-repeat 6
.\aertak add "Golf" "E:\videos" --video-photos 400 --video-spacing view
.\aertak run "Golf" --preset balanced --wait
.\aertak run "Golf" --step perfgs:quality=quality --step ortho --step dsm
.\aertak run "Golf" --step mesh                       # 2.5D, textured by the orthophoto
.\aertak run "Golf" --step mesh:method=volume         # 3D, see docs/meshes.md
.\aertak queue | list | show "Golf" | logs "Golf" -f | stop "Golf" | resume "Golf"
.\aertak export "Golf" D:\out
.\aertak import-model "Golf" D:\plans\house.glb        # see Placed models
.\aertak presets | tools
```

`--video-spacing view` spaces the photos by what each adds, not by how far the picture slid: a wobble that comes back
adds none, and the depth seen walking past near things counts twice. It is not the default yet: it has to show on more
videos that it places at least as many photos.

Projects made this way, or over the web, go to `D:\Aertak Projects` (changeable in Studio).

## Local network

Off until you turn it on: `.\aertak server password`, then `.\aertak server on` (or **Local network** on
Studio's first page). Other computers then open the address it prints. Traffic is not encrypted:
do not open the port to the internet.

### Users

The **Admin** page, seen by administrators only, makes users. Give each a name, a password, a role
(Viewer, Operator, Manager, Administrator) or single permissions, and all projects or only some.

| Permission | Allows |
|---|---|
| (always) | look at the projects they may see |
| Download files | models, orthophotos |
| Create projects and add photos | new projects, uploads |
| Start and stop processing | runs, the queue, presets, preferences |
| Rename and star | models and alignments |
| Make share links | links that need no login |
| Delete | projects, models and photos, to the Recycle Bin |
| Administrator | everything, users and access keys |

An access key may do everything in every project, but not manage users or keys.

Programs use a key, made on the **Programs** page. Every request is listed at `/api/docs`.

```
curl -H "Authorization: Bearer KEY" -H "Content-Type: application/json" -d '{"name":"Golf"}' http://PC:8870/api/v1/projects
curl -H "Authorization: Bearer KEY" -F files=@DJI_0001.JPG http://PC:8870/api/v1/projects/ID/chunks/chunk-1/photos
curl -H "Authorization: Bearer KEY" -H "Content-Type: application/json" -d '{"project":"ID","preset":"fast-ortho"}' http://PC:8870/api/v1/runs
curl -H "Authorization: Bearer KEY" http://PC:8870/api/v1/runs/RUN
curl -X PATCH -H "Authorization: Bearer KEY" -H "Content-Type: application/json" -d '{"region_points":85}' http://PC:8870/api/v1/preferences
```

### 3D and maps in the browser

A project's page has the same Process and Objects panels as Studio, and the
same views. A shared link shows the model and its maps, not the photos. Objects > a model > **Share** gives links that need no login:

| Link | For |
|---|---|
| `/s/TOKEN` | a page with the 3D model and the maps |
| `/s/TOKEN/scene.rad` | the 3D model, for Spark and other programs that read `.rad` |
| `/s/TOKEN/orthophoto/tiles/{z}/{x}/{y}.png` | QGIS (XYZ Tiles), Leaflet, Cesium, MapLibre |
| `/s/TOKEN/surface/tiles/{z}/{x}/{y}.png` | the surface model, coloured by height |
| `/s/TOKEN/orthophoto/tiles.json` | the area and the zoom levels of the tiles |

Anyone on the network who has a link can look; **Stop sharing** ends it. The `.rad` copy is made the first
time a model is viewed or shared, next to the model, which is not changed. A model with a mesh shows it in the
3D view of the page and of the shared link alike, and so does a model with [placed models](#placed-models).

## Meshes

The **Mesh** step makes a triangle mesh of a model: **Surface** (2.5D, the ground and roofs seen from above,
textured by the orthophoto) or **Volume** (3D, walls and overhangs too). [Meshes](meshes.md) says what each can
and cannot show, and what the files are.

- **Presets**: Fast mesh, Survey mesh, 3D mesh. Any other preset gets one by ticking the step; on a finished
  model, its **Run** button, or right-click the model > **Make the mesh**.
- **Photos taken straight down.** When nearly all the photos (90 %) look within 10 degrees of straight down, the
  Mesh step's settings say so for the Volume method: it would look like the surface mesh and take longer.
- **In Studio** the model's row lists **Mesh** under its products: **Open folder**, or **Open in browser**, which
  opens the model's shared link in the web viewer (with the web pages on). Studio's own 3D view shows the splats.
- **In the browser** the 3D view loads the mesh over the splats: **Splats and mesh**, **Mesh** or **Splats**;
  **Wireframe** shows the triangles; **Height** stretches a surface mesh up to five times. A large mesh comes in
  tiles: the ones nearest the camera are loaded first, at most 24 at a time.
- **Downloads**: the model's files list the mesh files; **Export...** copies them into a folder of their own.
- **Command line**: `--step mesh:method=volume,detail=full`, like any other step.
- **REST**: the model's `.../view` lists `meshes`, each with its method, triangles, formats, files and sizes,
  and its tiles with a link to each GLB (`.../view/mesh/NAME.glb`, `/s/TOKEN/mesh/NAME.glb` when shared). Only
  the GLBs that `mesh.json` lists are served there; all the files download through `/projects/ID/files/...`.

## Placed models

A 3D model from another program, for example a planned house, can be brought into a project and shown on the real site
in Studio's 3D view and the browser's. This works in the [Studio window](#in-the-studio-window), from the command line
and from the REST API.

```powershell
.\aertak import-model "Golf" D:\plans\house.glb --at 645810 4950320 78.4 --heading 30
.\aertak models "Golf"                                  # size, unit, place
.\aertak place "Golf" house --at 645812 4950320 78.4    # also --heading, --scale, --name, --hide, --show
.\aertak place "Golf" house --units mm --up z           # when they were guessed wrong
.\aertak remove-model "Golf" house                      # to the Recycle Bin
```

| Format | Colours | Textures | Glass | Unit | Up axis |
|---|---|---|---|---|---|
| GLB, glTF | yes | yes | yes | metres | y |
| DAE (COLLADA) | yes | yes | yes | in the file | in the file |
| OBJ with its MTL | yes | yes | yes | guessed, unless a comment says it | guessed: y, or z from FreeCAD |
| PLY (a mesh, not points or splats) | of its points | one | no | guessed | guessed: z |
| 3MF | yes | no | yes | in the file | z |
| STL, OFF | no | no | no | guessed | guessed: z |

- **Other formats.** SketchUp's `.skp` files are closed: export GLB, DAE or OBJ from SketchUp. STEP and IFC files hold
  exact shapes instead of triangles: open them in a CAD program and export GLB, DAE or OBJ. The same goes for FBX, 3DS,
  DXF and the rest. A GLB must be exported without Draco or meshopt compression.
- **Check the size.** `import-model` and `models` print the size in metres, and whether the unit and the up axis came
  from the file or were guessed. A longest side below 200 is taken for metres, below 4000 for centimetres, and above
  for millimetres. Correct them with `--units` (`m`, `cm`, `mm`, `in`, `ft`, or the metres in one unit) and `--up`.
- **Where it stands.** `--at` is the middle of the model's base: easting, northing and height in the project's
  coordinate system. Without it, the model stands in the middle of the site at about the height of the ground, so set
  the height yourself. `--heading` turns it clockwise, seen from above.
- **Photos without GPS** make a scene with units of its own, not metres. The place is then in those units and belongs
  to one alignment, and you set `--scale` until a length you know is right.
- **Textures** are looked for only next to the model's file and in the folders below it. What is missing is said.
- **Limits**: 2 million triangles, and 300 MB for the model's files together. Textures are kept at up to 4096 pixels.
- **In the browser**, the **Placed models** button of the 3D view hides and shows them. Splats in front of a placed
  model cover it, and it covers those behind it; the splats that stand where the model stands are not removed.
  A shared link shows the visible ones too, never the file they came from. Hide or remove a model to take it off the
  link.
- **REST**: `GET` and `POST .../chunks/CHUNK/placed` (a file on this PC), `POST .../placed/files` (an upload: the model
  with its materials and textures in one request), `PATCH` and `DELETE .../placed/ID`. A model's `.../view` lists
  `placed` with a link to each GLB.
- **On disk**: `chunks/CHUNK/placed/ID/` holds the untouched `original/`, the converted `model.glb` and `placed.json`.

The distances you see are as exact as the model of the site. For a rule about a boundary, let a surveyor check them.

### In the Studio window

**3D models** under Viewer tools, or the house in the view's toolbar, puts a 3D model from another program, for example a planned house, among the splats. Trees and buildings in front of it hide it, and it hides what is behind it.

1. **Add 3D model...** takes a GLB, glTF, OBJ, DAE, STL, PLY, 3MF or OFF file. Studio copies it into the project and sets it on the ground in the middle of the view.
2. Click the model and drag it over the ground (**Shift**: up or down). Drag an arrow to move it along one of its sides or straight up, the yellow ring to turn it (**Ctrl**: 15° steps) and a white corner to resize it (**Ctrl**: 10 % steps). A label beside the mouse shows how far, the heading or the size. **Esc** lets go and puts it back, **Ctrl+Z** undoes, and a click beside the model hides the handles. **Keep it on the ground** makes it follow the ground while you move it, at the middle height of the ground under it: on a slope one side then stands in the ground and the other above it. East, North, Height, Heading and Scale take exact numbers.
3. Check **Size**. Many files do not say their unit. Correct **File unit** when the house is a hundred times too large or small, and **File up axis** when it lies on its side.

The eye next to a name hides a model, and **Remove from the project** moves the project's copy to the Recycle Bin.

**Distance to a boundary.** Draw the edge of the plot with the polyline, distance or area tool, choose it under **Boundary** and set **At least**, for example 4.5 m. The view shows the shortest level distance from the model's outline, seen from above with its roof overhangs, while you move it: green when it is far enough, red when it is too close. Everything in the file counts, so a terrace or a flat garden plate around the house is measured too: to measure from the walls or the roof, export the house without it. This is for planning, not a legal survey: it is only as good as the photos' GPS, the line you drew and the place you gave the model.

**Without GPS** the numbers are in the scene's own units, not in metres. Measure a length you know, press **Set as true length**, then **True size** in the 3D models section. The same button undoes a resize. The model then belongs to that alignment only.

**Pictures and videos.** **File > Save picture of the view...** saves what the 3D view shows, with the background, up to 7680 pixels wide; the width is under **Export & compare**. Tour and camera path videos show the models too. Orthophotos, surface models, meshes and the photo check never do: they show what was photographed.

**Light and shadows.** The sky you choose lights the models: its sun, found in the picture, and the soft light of the rest. The models throw shadows on the scene, on each other and on themselves. **Turn the sun** turns the sky with its sun: match it to the shadows in the photos. **Sun height**, **Brightness** and **Shadows** change the light by hand, and **Light as in the sky** sets these three back. An overcast sky gives soft light and hardly a shadow. Without a sky the sun stands in the south-west.

This sun is not worked out from the date and place, so it is no study of sun and shade. The photos keep the shadows they were taken with, and trees and buildings of the scene throw none on the models. Glass throws no shadow, and on falling ground a shadow ends two model heights below the model. The browser's 3D view keeps its plain light, without these shadows.

Behind one pane of glass a second one is not seen, and the depth view leaves the models out.

## Adding a tool

Put one file in `src/aertak/tools/`, or in `~/.aertak/tools/`. Its settings appear in the window, the
web page and the command line.

```python
from aertak.tools import ALIGN, Setting, Tool

def run(job):
    job.progress(0.5, "working")
    ...

TOOL = Tool(name="mytool", title="My tool", step=ALIGN, run=run, licence="MIT",
            settings=(Setting("detail", "Detail", "high", ("low", "high")),))
```

A tool does one of the five steps: align, train, refine, orthophoto, surface model. Each runs in a process of its
own; `job` gives the folders to read and write.

## Licences

`.\aertak tools` shows each tool's. The Ultrafast quality uses an NVIDIA noise file that is for
non-commercial use only; tick **Free noise pattern only** on Studio's first page for paid work.

The browser's 3D view is Spark and three.js (both MIT), in `src/aertak/web/static/vendor`.
