# Studio UI guide

This guide describes the desktop Studio window and the matching project pages in the local browser. The exact tools and settings shown depend on installed tools, project data, and the result currently open. Keep this guide in step with changes to user-visible controls.

## Desktop window

### Top menu bar

- **File**: open the project explorer, create a project, open an existing project or result, and open Preferences when the service is ready. It also exports measurements, an orthophoto, pictures and videos of the open scene, compares it with another model, saves the current frame as a PNG, and quits.
- **Workflow** (not shown in a project): **Add photo folders...**, **Align photos**, **Train model** and **Orthophoto + DSM**, for photos or a survey opened directly in the viewer.
- **View**: show or hide the inspector, statistics, axis gizmo, orbit pivot, navigation hints, adaptive resolution, and change the **Text size**, and choose the background: a color, one of five skies, or your own 360-degree image (equirectangular, twice as wide as high; JPG, PNG or HDR). A click on the statistics at the view's top left has the same choice, with a slider that turns the sky. Only the view shows it, not the exports.
- **Camera**: frame the scene, orbit around its centre, reset the view, level the horizon, step through dataset cameras, or switch to free-fly navigation.
- **Tools**: viewer tools supplied by the open scene, such as measurements, saved views, camera paths, and reconstruction-region controls when applicable.
- **Help**: start or replay the guided tour, open this documentation, check for updates, show controls and shortcuts, open error logs, and read About.
- **Feedback**: send a report or idea. **It is posted publicly on GitHub**, with the pictures, logs and computer description you include. Only your email stays private. Untick what you do not want to send, and leave out photos and places you do not want to share.
- **Sun or moon**: switch between the dark and the light theme. The 3D view, maps and photos keep a dark surround in both, because soft edges and stray splats of a model show better on it.

The top bar also shows the current run status and frame rate. The viewer's inspector can be toggled from View or with **F1**.

### Projects page

The explorer is the starting page. **New project** asks for a project name and folder, then opens **Add photos or videos**: drop them there, or **Choose folders...** takes whole folders, **Choose photos or videos...** a group of files (on a Mac both windows take either). **Open...** opens an Aertak project, older `.perfgs` survey, or supported 3D model. The page lists projects and their activity; use the project menu for open, process, show in folder, remove from the list, or delete actions. Dragging a photo folder, some photos, a video, or a folder of videos into Studio is another way to start.

When videos are chosen, photos are taken from them, each the sharpest frame of its moment. With one video, a preview with a play button and a slider shows it; **Start here**, **End here** and **Whole video** choose the part to use, and a bar under the slider marks it. **Let Aertak choose** (the default) takes more where the camera moves fast, about 2 to 8 a second. **One every N frames** takes the sharpest of each run of N frames, and 1 every frame; the line below then says about how many photos that gives. From 360° videos (stitched, or `.insv` files) it takes 360° photos, at most 4 a second. **Leave out repeated photos** (off) leaves out the same view again where the camera stands still; **Leave out blurred photos** (off) leaves out photos smeared by motion. **Also use the videos in the photo folder** appears when a folder holds both; it is off by default.

The side panel shows the **Queue** and **Local network** sections. Queue lists running and waiting work, lets you change the order of queued runs or stop them, and offers a resume action for stopped or failed runs. Local network controls whether browser pages are available, displays the address, sets the admin password, and makes access keys for programs. It also contains the network projects folder, GPU API and GPU selection, and the **Free noise pattern only** licensing option.

### Project panel: Process

The left panel has **Process** and **Objects** tabs. Process is the workbench for the selected project and chunk:

- Select a chunk if the project has more than one, add photos or videos, and choose a preset.
- Each processing step has a checkbox to include it in the batch, an expandable row for its tool and settings, and a **Run** button to run that step alone.
- Tool settings are supplied by the selected tool. Advanced settings appear below the basic settings. A custom combination can be saved as a preset.
- **Start the ticked steps** queues the selected steps. While a run is active, its progress and log are shown here; use **Stop** to stop the run. Copy the log when reporting a problem.
- **Align again** asks the run to align photos even when the chunk already has an alignment. The previous alignment remains available.

The built-in presets:

| Preset | What it makes |
|---|---|
| Fast ortho | Orthophoto, quickly. |
| Fast DSM | Surface model (heights), quickly. |
| High-res ortho | Orthophoto as sharp as the photos. |
| High-res DSM | Surface model as fine as the photos allow. |
| Fast GS | A 3D model in minutes. |
| Medium GS | A 3D model with more detail. |
| Balanced | 3D model, orthophoto and surface model. |
| High-res GS | A detailed 3D model, refined on sharper photos. |
| Maximum | Everything, as detailed as possible. Slow. |
| Fast mesh | A surface mesh of the ground and roofs, quickly. |
| Survey mesh | 3D model, orthophoto, surface model and the surface mesh. |
| 3D mesh | A mesh with walls and overhangs, for photos taken all around. |
| Align only | Finds where every photo was taken from. |

Presets are batches of steps. They do not prevent running a single step separately. Refining, orthophoto, and surface-model steps use the selected or best available model as their source.

#### Built-in processing tools and settings

The tool drop-down appears when more than one tool is available for a step. Each setting shows its description on hover. **Advanced** settings are lower in the expanded row.

| Step and tool | Main settings | Advanced settings |
|---|---|---|
| Align photos: GPS-guided alignment or Alignment from the matches | **Alignment quality** (Fast, Balanced, High; default Balanced); **Mask out the sky** (on by default) | Lens (Ordinary, Fisheye; default Ordinary: Fisheye for photos from a fisheye lens, one round picture or a frame filled past 120°); Training photo size (800–6,000 px, default 1,600); Use every Nth video frame (default every 2nd); sequential matching by clip (off by default); Pairs of photos without GPS (By what they show, Look-alike; default By what they show); Pair poses without GPS (Five points (processor), From the rays (graphics card); default Five points); Large-survey solver precision (Fast, Balanced, Precise); 360° panoramas (Recognize them, Every 2:1 photo, None); Hide below a 360° camera (degrees) (0–60, default 0); Lens in training (Remove it (undistort), Keep it; default Remove it); Training pictures (From the working copies, From the original photos; default From the working copies); Write 360° faces as pictures (off by default) |
| Train model: Gaussian splatting | Quality (Ultrafast, Balanced, Quality, Quality+; default Balanced); **Mask out the sky** | Steps (0 follows quality); Most splats (0 follows quality); Faint splats (Automatic: opacity regularizer and dead-splat test; or Opacity resets, Opacity regularizer, One reset then the regularizer); 360° face sets (1 or 2, default 2) |
| Refine details: Detail refinement | Photo size (3,200 px or largest that fits; default 3,200 px); **Mask out the sky** | Steps per tile (default 4,000); Splat growth (default 1.6×); Base quality (default Balanced) |
| Orthophoto | Detail (Draft, Standard, Full; default Standard) | Pixel size in cm (0 follows detail) |
| Surface model | Detail (Draft, Standard, Full; default Standard) | Cell size in cm (0 follows detail); Heights from (Splat centres, The rendered model; default Splat centres) |
| Mesh | Method (Surface (2.5D), Volume (3D); default Surface); Detail (Draft, Standard, Full; default Standard); Colour (Texture, Per vertex, None; default Texture); Files (GLB, OBJ and PLY; or one of them; or STL) | Most triangles (millions) (0: the detail decides); Coordinates (Relative, Absolute in OBJ and PLY; default Relative); Tolerance in cm (0: one surface cell, or half a voxel); Heights from (Splat centres, The rendered model; default Splat centres; surface only); Surface cell in cm (0 follows detail); Voxel in cm (0 follows the photos' resolution and the detail) |

Sky masking uses a 50 MB model downloaded on first use. If it is unavailable, the step continues without masking and records that in its log. Its SegFormer model is licensed for non-commercial use; disable masking for commercial work. On photos without GPS, the pixel and cell size values do not establish a real-world scale.

### Project panel: Objects

Objects is a tree of chunks, photo folders, alignments, and models. Select a completed alignment or model to display it. Expand a row to inspect its children and project details. Add a chunk to keep a separate flight or date of photos together.

Right-click an object for the actions available for that result. Depending on its type and state, these include showing or comparing results, marking a model as best, refining details, making an orthophoto, surface model or mesh, training a model from an alignment, exporting, renaming, opening its folder, or deleting it to the Recycle Bin. Completed results show details such as preset, photo coverage, coordinate system, and step times. A model with a mesh lists **Mesh** under its products: click it for **Open folder** or **Open in browser** (the web viewer, through the model's shared link; the web pages must be on).

### View bar and viewer

The bar above the main view selects **3D**, **Orthophoto**, **Surface model**, or **Photos**. A mode is unavailable until its source result exists.

- **3D** displays the selected model. Use the Camera menu and the viewer controls for navigation; **F** frames the scene, **G** orbits its centre, **Home** resets the view, and **Y** levels the horizon.
- **Orthophoto** and **Surface model** show map products from above. Use the on-view zoom buttons and **Fit**. When coordinates are available, choose a background map or turn it off. Map tiles come from the internet and are cached locally. Without GPS, products use local coordinates and have no background map.
- **Photos** displays source photos one at a time. Use the left and right arrow keys or the thumbnail strip, and scroll to zoom.

The **Viewer tools** section below the project panel contains sections that appear when relevant to the open result:

- **Measure** adds points or notes, distances, polylines, areas, height differences, cut/fill volumes, and cross-sections. Measurements use metres when the model is georeferenced or calibrated; otherwise they use scene units. Export them with **Export...** in this section, or **File > Export measurements...**
- **Photos** lets you click the model to find source photos that see that spot, inspect those photos, compare the model against its source images, and check model quality across photos.
- **3D models** places models from other programs, for example a planned house, among the splats: **Add 3D model...**, the sky, its sun and the shadows, show or hide, name, handles to move, turn and resize it in the view, exact position, heading and scale, **Drop to ground**, the file's unit and up axis, and **Remove from the project**. **Distance to a boundary** shows how far the chosen model is from a line or area you drew, against a least distance. The house button in the view's toolbar adds the first model, then turns the handles on and off. See [Placed models](studio.md#in-the-studio-window).
- **Export & compare** saves a picture of the view, exports orthophotos and optional elevation models, records a video fly-through from saved views, compares two models or before and after refinement, and adjusts display detail for large models. **Hide floaters**, off by default, hides lone splats, see-through haze and strays below the ground; it changes the view only.
- **Saved views** saves camera positions and plays a fly-through between them. Use **B** in the viewport to bookmark a view.
- **Camera path** edits a detailed camera animation and can record its playback.
- **Region** controls the turned box used to crop processing, display, and exports. Handles, exact coordinates, height, and rotation are available; **Hide everything outside** only affects display.
- **Big splats** hides splats much larger than the typical splat, to reduce haze and floaters. It changes the view only.
- **Georeference & map** chooses the coordinate reference system, shows the scene's offset, and controls the minimap and map source. Only assign a coordinate system when you know the correct one.

## Preferences and settings

**File > Preferences** has two settings for reading comfortably. Both apply at once and are remembered:

- **Text size**, from 80% to 200%, scales the whole interface: text, buttons, panels and dialogs. It multiplies the display scale of the system. **Ctrl** and **+** or **-** change it anywhere, **Ctrl+0** goes back to 100% (**Cmd** on a Mac). In a small window a large size is limited so that everything stays in reach; 200% needs a window of about 1280 x 720 at a display scale of 100%.
- **Theme**: Dark, Light, or Same as the system (Windows and Mac).

The same page changes the reconstruction-region percentage used for new alignments and automatic update checks. Existing project regions are not changed by the percentage preference.

The explorer's **Local network** section holds shared server settings: the projects folder for network-created projects, processing API (**Automatic**, **Vulkan**, or **Direct3D 12**), GPU selection, and **Free noise pattern only**. The server can be turned on after creating the admin password. The background map selector is shown in map view when GPS coordinates are available.

Processing tools have their own settings in the expanded Process rows. Presets store step selections and tool settings. Project-level regions and camera paths are saved with the project.

## Browser project pages

When the local network service is enabled, open its address in a browser on this PC or another device on the network. A project page has the same **Process** and **Objects** panels and result views as the desktop app. Use the browser page for project processing and review; the administrator pages are separate.

The browser adds pages for **Admin** and **Programs** for authorized users. Administrators can create users, assign roles or individual permissions, and limit access to projects. Programs manages access keys for API clients. Shared result links can show a model and map products without requiring a login; stop sharing to revoke a link. When the project has [placed models](studio.md#placed-models), for example a planned house, the 3D view shows them and its **Placed models** button hides them. See the [Studio guide](studio.md) for roles, permissions, API examples, and network setup.

## Keeping the guide current

When a change adds, removes, or changes a user-visible Studio control, update this guide and the relevant how-to in [the Studio guide](studio.md) in the same change. The published guide deploys automatically from the repository's `main` branch.
