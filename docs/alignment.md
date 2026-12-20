# GPU alignment

Photos to aligned cameras entirely on the GPU, in Slang over Vulkan or Direct3D 12: any recent
NVIDIA, AMD or Intel GPU, no CUDA. Code: `src/engine/sfm` and `shaders/sfm`; the survey around it
is `src/engine/survey`.

| Part | Where |
|---|---|
| SIFT features | `shaders/sfm/sift.slang`, `src/engine/sfm/features.py` |
| matching and geometric verification | `shaders/sfm/match.slang`, `src/engine/sfm/matching.py` |
| match database (COLMAP format) | `src/engine/sfm/database.py`, `correspondences.py` |
| start from GPS and gimbal angles | `src/engine/survey/aligner.py` |
| start from the matches alone | `src/engine/sfm/mapper.py` |
| focal length where photos do not record it | `src/engine/sfm/focal.py` |
| cameras, residuals, Jacobians | `shaders/sfm/camera.slang`, `src/engine/sfm/state.py` |
| triangulation and tracks | `shaders/sfm/triangulate.slang`, `tracks.slang`, `src/engine/sfm/tracks.py` |
| 360° panoramas | `src/engine/sfm/cube.py`, `cutting.py`, `rays.py`, `shaders/sfm/panorama.slang`, `pose.slang` |
| fisheye lenses | `src/engine/sfm/fisheye.py`, `shaders/sfm/camera.slang` |
| bundle adjustment | `shaders/sfm/bundle.slang`, `src/engine/sfm/bundle.py` |
| sky mask (optional) | `src/engine/data/sky.py` |
| refinement rounds, large surveys | `src/engine/sfm/refine.py`, `survey.py`, `align.py` |
| undistortion | `src/engine/sfm/undistort.py` |

`src/engine/sfm/reference.py` is a float64 numpy version of the camera models, used by the tests.

## Features and matches

- SIFT: image doubled, 3 levels per octave, σ 1.6, up to two orientations, 128-byte L1-root
  descriptors. **Alignment quality** sets the size and the number: Balanced (the default) searches
  2,000 px on the longest side and keeps whole levels from the coarsest until 6,000 features, at most
  9,000 (SiftGPU's rule); Fast keeps exactly 4,096 at 1,600 px, High exactly 8,192 at 2,400 px, those of
  largest scale (equal scales by place and angle, so they repeat exactly), as COLMAP's
  `max_num_features`. The GPU decides which keypoints to describe from a histogram of their scales:
  one submission and one wait a photo. The pyramid, detection and descriptors stay on the GPU;
  descriptors stay there for matching. Sixteen threads describe a keypoint, one cell each. The next
  photo's pyramid is queued behind this one's descriptors. Only the keypoints come back before the
  next photo; the database writer reads the descriptor bytes. On an RTX 4090 Charlie's 88 photos
  take 1.5 s and 928 photos of 20 MP take 18 s. Each quality has its own database, and High, which needs
  larger working copies, its own copies.
- Every pixel tolerance (verification, start, adjustment, filters) and the reported error count
  pixels of the image the features were found in, not of the stored working copy, whose size follows
  **Training photo size**: the database records each camera's pixel scale, verification widens its
  4 px by it, and the adjustment works on keypoints and lenses divided by it. A larger Training photo
  size, or photos of several sizes, then align with the same tolerances.
- Matching: brute force on 8-bit dot products, ratio 0.8, cross-check. Each pair is verified by
  RANSAC on the fundamental matrix and a homography (adaptive trials, 4 px), seeded by the pair,
  so results repeat exactly whatever the batching.
- Pairs come from the photos' GPS look points (and video neighbours), not from all pairs.
- Without GPS: pairs by what the photos show. Each photo's 512 features of largest scale are counted
  against all of another's features (ratio test only), both ways, and each photo keeps its 24 best
  partners with at least 4. From 200 photos every pair is first counted on 256 against 256, one way,
  and only each photo's 128 best get the full count. All of it runs on the GPU, many pairs to one
  dispatch. The log says how many pairs were chosen of how many there are.
- Frames of a video: a clip read from the file names is a sequence when 70 % of its next-frame pairs
  verify with 15 inliers (a folder of unrelated photos sorted by name never is). Along it each frame
  pairs with the next 8 and those 16 and 32 ahead, and its loops come from content: each frame's 8 best
  partners at least 32 frames away.
- Groups of photos the matches still leave apart get each photo's 8 best-scoring partners outside its
  group, never every pair between them.
- The pairs of before (a window along the order, and photos that look alike) are still there with
  `pairs_by = "look-alike"`, for one release.
- When only some have GPS: those pair as ever, and the photos without it pair as above with all of
  them.
- Any number of photos: at most 2 GiB of descriptors stay on the GPU; the rest is reloaded from
  the database when a pair needs it. The database grows: photos and pairs already done are kept.

## Start

With GPS and gimbal angles (DJI XMP), each photo starts where it says it was and looked. Without
them, or if that start fails, `mapper.py` finds one from the matches: relative poses per pair,
rotations averaged over the pair graph (spanning tree, then reweighted least squares), centres from
GPS, or without GPS from the tracks (LiGT). The rounds only use pixel and angle thresholds, so a
rough start converges.

Before the tree, a pair whose rotation fails to close more than half of the triangles it is in (three
pairs' rotations composed, 5°) is set aside, so a look-alike pair with many inliers cannot become a
tree edge or pull the averaging. The tree prefers pairs whose triangles close. A pair set aside comes
back for the positions if it agrees with the averaged rotations: a right pair beside two wrong ones
fails its triangles too, and dropping it cost a phone video 27 of its 88 placed photos. Pairs taken from one place (their matched rays,
turned, under 1° apart) give a rotation at half weight and no direction. Along a video, the tree takes
neighbouring frames first, and a pair of farther frames that disagrees with that chain by more than 5°
is dropped before it bends the rest.

A photo the start leaves out (its pairs failed the rotation check, or it lies outside the largest group)
is tried again once the others are adjusted: PnP against the points its features see, kept when 15
agree and a quarter of those it could see do (in front of the camera, inside the frame). Counting only
those it could see keeps a wall seen from behind from failing a right pose, while a pose in a
look-alike room still sees its rival's points and is refused. Between rounds the points are only
triangulated again with the new photos, and a round is undone if they then fit worse than 1.5 times
the adjusted error; the photos placed are adjusted with the others once at the end, undone as a whole
if that fits worse. Adjusting after every round took Frana (648 frames) from 179 s to 313 s.

When only some photos have GPS, `place_among` places all from the tracks, then moves the result as one
onto the GPS there is. Photos that also know their gimbal angles still start from those, and only the
others take their start from the matches. At the end the model is fitted to the GPS of those that have it.

The adjustment places the photos by their matches alone. A piece the matches join to the rest only loosely (the
start of a fast flight, frames far apart, the points it shares far away) can then keep a wrong place, its GPS all
against it. So when the fit leaves photos more than twice its tolerance from their GPS, the photos are adjusted
again from the same start, each held softly to its GPS: the GPS is brought into the model by the similarity that
fits it best (the photos that fit it badly set aside), before every adjustment, and each centre is held to it with
a Huber loss at twice the fit's residual (at least 0.6 of its tolerance). Where the matches hold a photo firmly a
wrong fix gives way; where they leave it loose the GPS places it. Photos still that far off after that are left
out. Sets whose photos all agree with their GPS are adjusted once, as before.

Without any GPS the model has no scale of its own. It starts levelled with neighbouring photos 5 units
apart (the median); the refinement leaves the scale free, and it can drift by orders of magnitude. So
the placed model is set to one size as the training measures it: 1.1 times the farthest photo from
their mean is 100 units, about what a survey in metres gives. Training is not indifferent to it.

Relative poses need the focal length. Where EXIF lacks it (video frames), it is the length at which
most pairs' fundamental matrices make valid essential matrices. It counts only when random halves
of the photos agree on it, and not below 0.35 image widths (wider than 110 degrees). Where that vote
abstains, all the camera's pairs are fitted at once (view-graph calibration: each pair's F with the two
focal lengths must give an essential matrix with two equal singular values, Cauchy-weighted, Levenberg-
Marquardt in log focal from ten starts), and the result counts when four of six random halves of the
photos land within 1.2 times of it (Charlie without EXIF: 0.717 widths against 0.695 after adjustment,
where the vote abstains). Else (flat ground seen straight down, too little motion) the start is 1.2
image widths, and the log says so.

Parts placed apart are joined only when at least a fifth of the pairs between them agree, and then
only if the joined poses fit the pairs across the seam at least half as often as the pairs inside the
two parts (rotation within 5°, direction within 3°). A part that joins on a few pairs that agree by
chance fails the seam; its photos are left for PnP. On a phone video, a 13-photo part joined on 41
pairs of which 12 % fit, against 50 % inside; it was 0.7 of the model's spread from where the final
model put it.

The pairs' poses come from OpenCV's five-point RANSAC. The advanced setting `pair_poses = "rays"` finds them
on the graphics card from the matched rays, as for panoramas: several times faster and closer on
ordinary sets, but on video frames of flat ground more pairs fall into a wrong pose (200 frames of a
landslide: start error p90 5.05 against 0.98), so it is not the default.

## 360° panoramas

A stitched 360° photo (equirectangular, twice as wide as high) is one photo with one pose, also when the
survey mixes panoramas with ordinary photos.

- A photo is a panorama when its file says so (GPano). Without that: when it is exactly twice as wide as
  high, records no focal length, and its left and right edges continue each other.
- A panorama that shows only a part of the sphere is used too (#57): where its GPano block says it lies, or
  between black rows at its top and bottom. It is put in its place on the whole sphere, black around it;
  features there are left out, faces that show less than 5% of it are not trained, and training ignores the
  pixels of the others that fall there. One that shows less than a quarter of the sphere's height, or
  whose block does not say which part, is left out, with a line in the log.
- Photos from 360° videos carry that mark. Files with two lenses are stitched first (`src/engine/survey/insta360.py`).
- Features are found on the six faces of a cube, each with a margin of a sixteenth so that none is lost at
  an edge; each face is an ideal 90° pinhole camera. A feature belongs to the face its direction falls on.
  Up to 2,000 features a face, at most 3,000.
- Matches are verified on directions instead of pixels, all around at once. Without poses in the files, the
  first pose of each pair also comes from directions, for all pairs at once on the GPU.
- In the adjustment a face is a fixed turn of its panorama: six faces share one pose, and there is no lens
  to refine. A point may be seen on two faces of one panorama.
- Training gets the faces as six photos at one place, cut from the original when training reads them
  (`src/engine/data/panoramas.py`): one area filter and one cubic resample, no JPEG in between. The scene
  lists each panorama's file and face size in `images/panoramas.json` instead of writing the faces;
  **Write 360° faces as pictures** writes them too, for other programs. Projects from before keep their files.
- Training also uses a second cube, turned 45° about the vertical and 35.26° about the horizontal, so that its
  corners fall on the middles of the first cube's faces: every direction is within 47° of a face's middle in
  one of the two, against 55° in one cube (**360° face sets**, 2 by default; `--face-sets`). Held-out scores use
  the first cube only, as before; `--eval-face-set 1` scores them on the turned one, whose directions no face of a
  trained panorama starts from.
- Memory: training keeps every picture decoded, files or not, so the turned cube doubles a panorama's share
  (Big Sur at full size: 10.7 GB of pictures with one cube, 21.5 GB with two). When the pictures with the turned
  cube would take more than half the RAM free, training leaves it out and says so. A cut needs about 1 GB beyond its
  faces for a 7680 × 3840 panorama; two are cut at a time (OpenCV already uses every core for one), one when the
  RAM free is short.
- A panorama is held out of training whole, and counts as two photos when a survey is split into tiles.
- The feature sheet is cut on the GPU, on Windows always over Direct3D 12 (reading back over Vulkan is many times
  slower there). Where the GPU cannot do a step, all processor cores do it, in processes.

RTX 4090, alignment from the matches alone, all panoramas placed:

| | Panoramas | Time | Camera position, median (worst) |
|---|---|---|---|
| TinyHouseDay, 2048 × 1024, Vulkan | 50 | 14 s | 0.27 (0.80) cm |
| TinyHouseDay, Direct3D 12 | 50 | 15 s | 0.05 (0.42) cm |
| House, 2048 × 1024, Vulkan | 50 | 13 s | 0.18 (0.39) cm |
| House, Direct3D 12 | 50 | 9 s | 0.27 (0.73) cm |
| Sewerage, 2048 × 1024, Vulkan | 50 | 16 s | 0.78 (1.67) cm |
| Sewerage, Direct3D 12 | 50 | 11 s | 0.81 (1.66) cm |
| AmericanDiner, 2048 × 1024, Vulkan | 50 | 15 s | 1.21 (2.08) cm |
| AmericanDiner, Direct3D 12 | 50 | 10 s | 1.19 (2.88) cm |
| Big Sur, 7680 × 3840, Vulkan | 100 | 49 s | 0.17 (0.33) |
| Big Sur, Direct3D 12 | 100 | 46 s | 0.13 (0.28) |

TartanAir scenes have exact positions. Big Sur (real photos, CC BY 4.0, by Jamesbass) is compared with its
COLMAP alignment, in hundredths of a unit; the cameras span 5.4 units.

## Fisheye lenses

With **Lens** set to Fisheye every photo of the set is a fisheye, one photo with one pose and a lens of its own:
COLMAP's `OPENCV_FISHEYE` camera (Kannala–Brandt: fx, fy, cx, cy and k1 to k4 of the angle θ from the axis,
r = f θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)), valid past 90° up to 175°. A point is in front of the lens when
its angle from the axis is, not its depth: a 190° lens sees points slightly behind it.

- **Start.** The focal length is EXIF's (an equidistant lens's focal length is its r / θ), else 180° across the
  image circle when the corners are dark, else across the diagonal (f = r / (π / 2)), distortion nought. The
  adjustment finds the lens: matches are verified with a fundamental matrix on the directions, which takes up a
  wrong focal length, so the start need not be close (a search on the matches of a few pairs, tried, moved it by
  noise only).
- **Features** are found on five pinhole faces cut from the photo through the start's lens (the front and the
  four sides of a cube, 90° each with a margin, as sharp as the photo's middle), where SIFT sees ordinary
  perspective instead of a picture bent more toward its edge. What the lens does not show is filled smoothly so
  that the circle's edge gives no features; a feature is kept on the face its direction falls on, and taken back
  through the same lens to the photo's own pixels, shape and all. That is the exact inverse of the cut however
  wrong the start's lens: the keypoints are where SIFT found them in the photo, and the adjustment refines the
  lens from them.
- **Matches** are verified on directions, as a panorama's.
- **Adjustment.** Each keypoint keeps the face of its start direction: the triangulation sees the faces as
  views of their own, in front of which a point must lie, and the residuals are in the photo's pixels. The rough
  stage refines f, k1 and k2 of each camera; the last, with 20 photos or more per camera, the centre and k3, k4
  too.
- Photos the start leaves out are placed by PnP on the keypoints within 70° of the axis.
- `cameras.bin` has the `OPENCV_FISHEYE` cameras; `fisheye.json` beside it gives, per camera, the widest angle
  from its axis that its photos show (`theta_max`, radians): where its circle or farthest corner is, or where the
  lens stops widening outward. Its image circle is in the database (`aertak_circles`).

Measured on fisheye photos rendered from panoramas with known poses (`tests/fisheye_synth.py`), 50 photos each,
from the matches alone (no EXIF, no GPS), after a similarity fit to the truth:

| Set | Placed | Rotation (median) | Position (median, of the scene's size) | Focal length | Widest angle found |
|---|---|---|---|---|---|
| TartanAir Sewerage, 190° equidistant, 1200² | 50 | 0.097° | 0.26 % | +2.0 % | 94.6° (95.0°) |
| TartanAir Sewerage, 150° Kannala–Brandt, 960×720 | 50 | 0.10° | 0.28 % | +1.1 % | 75.1° (75.0°) |
| Big Sur (real panoramas; truth: their COLMAP model), 190° equidistant, 1200² | 50 | 0.077° | 1.3 % | +7.2 % | 96.0° (95.0°) |
| TartanAir Sewerage, ordinary 100° lens, 960×720 (for comparison) | 50 | 0.14° | 0.69 % | +1.4 % | |

The focal length and the distortion trade against each other: the image circle's radius they give is within
4 to 5 px of the true one on the TartanAir sets, 12 px on Big Sur. Two fisheyes back to back on one panorama
share only a thin rim: aligned as separate photos they join loosely (about 1.7° between the two halves), which a
two-lens rig will fix.

Training keeps the fisheye: its pictures are the photos only reduced, and the rasterizer projects every splat
by its angle from the axis through the same Kannala–Brandt lens, with the footprint from the lens's Jacobian at
the splat's centre (EWA). Splats are sorted by their distance from the camera, not their depth, so that those
beside and behind the lens's plane are drawn; splats past `theta_max` are left out, the clusters are culled by a
cone of that angle, and the pixels outside the image circle are not part of the loss.

Not yet: fisheyes mixed with ordinary photos or panoramas in one set, and two-lens rigs.

## Refinement

Rounds of triangulation, track completion and merging, filtering and bundle adjustment, on a share
of the tracks chosen to fit the GPU's free memory, then every point triangulated at the end.

- Per-observation work in float32, with points and centres stored as float pairs about the cameras'
  mean, so precision holds at any distance; the camera system in float64 where the GPU has it.
- Levenberg–Marquardt on the Schur complement. Up to `direct_max` camera parameters (from free
  memory, about 13k on 24 GB) it is solved exactly (dense Cholesky). Above, by conjugate gradients
  on the implicit Schur complement with a block-Jacobi preconditioner: memory grows with the
  observations, not with the square of the photos.
- The whole survey's last stage stops at a relative change of 1e-6 (the rough stage 1e-3), and runs
  up to three more rounds while any camera still moves by more than a thousandth of the survey's
  size. A clip that few matches tie to the rest can be far off while the mean error hardly shows it.
- Surveys past `chunk_photos` photos are adjusted whole on few tracks, then in overlapping chunks
  on many, each laid back onto the whole by the photos they share.

**Focal guard.** A camera's focal length is read from EXIF by the 35 mm equivalent, else by
FocalLength × FocalPlaneXResolution (in the unit the photo states, rescaled when the file was resized);
a value outside 0.1× to 100× the long side is not believed. The log says where each camera's came from.
Without GPS nothing else pins the focal length: on flat ground seen from above, focal, height and
distortion trade against each other while the error hardly changes. So for a set aligned without GPS
the EXIF value is a measurement in the adjustment, `(ln f − ln f_exif) / 0.05` (0.15 for a focal found
from the matches): the data can move it a few percent, and a change of 28 % costs as much as about
50 residuals of one pixel. If it still moves more than 20 %, the whole adjustment runs again with it
held, and that result is kept unless its error is more than 1.1 times the free one's. Every camera's
focal against its start is in the log (a warning past 10 %) and in `alignment.json` (`focal`). Sets with
GPS adjust as before: their geometry pins the focal (Charlie: 2,804 px against 2,795 from EXIF).

The **Large-survey solver precision** setting (alignment step, advanced) sets how far the
conjugate gradients solve each step: Fast (relative residual 0.1, at most 200 iterations) is the
default; Balanced and Precise solve further and take longer. Surveys small enough for the exact
solve are not affected.

## Undistortion

The same pinhole camera as COLMAP's undistorter (largest view with no blank pixels). Each training
picture is made once from the photo itself: decoded at full resolution, the lens removed there with
a cubic remap (one table per camera, run in threads), then reduced to the training size with an
area filter in one step and stored as JPEG quality 95 with full colour resolution (4:4:4). A camera
with no distortion is only reduced. Photos that are no longer on disk fall back to the working
copies of the alignment.

With **Lens in training: Keep it** (`--survey-lens keep`) nothing is undistorted: each camera keeps its
distortion, written as FULL_OPENCV at the picture's size, and its pictures are the photos reduced with
the area filter. Training projects every splat through the lens: the mean through the distortion, the
footprint through its Jacobian (EWA), with splats past the radius where the polynomial folds back left
out. Panorama faces stay pinholes.

## Appearance

When a survey is split into tiles, each photo's exposure and white balance are solved for the whole survey
while the tiles are planned (#78, `engine/survey/appearance.py`). A survey trained in one piece has no tiles
to match and skips it: a neutral start trains as well there, and the alignment saves the solve's time.
One point has one colour, so in linear light the colours one point has in the photos that show it differ only by each photo's gain per channel and the
lens's cos⁴ falloff. Up to 300 points per photo, spread over the picture and shown by at least three photos,
are sampled (3 × 3 binomial, sRGB values between 0.06 and 0.93), and the gains are fitted by robust (Huber)
least squares in stops. The mean over photos of 2^gain is 1 in every channel. The scene keeps no 2D
observations, so the points a photo shows are found by projecting them, leaving out those more than 2%
farther than the nearest point in their part of the picture. Photos with fewer than 50 samples take
their EXIF exposure, scaled by the solved photos taken nearest in time, or no gain, and are flagged.

The result is `appearance-prior.json` beside the scene's `sparse` folder, copied into every tile's scene, and
one `[appearance]` line in the log with the median residual in stops. Above 0.25 stops the prior is marked
as not usable. It needs no GPS. If it cannot be solved, the alignment still finishes, without the file.

Solve times on a 32-thread CPU, photos read in up to 16 processes:

| survey | photos | solve | median residual |
|---|---|---|---|
| Charlie | 88 | 0.6 s | 0.15 stops |
| Frana (video) | 648 | 5.5 s | 0.16 stops |
| Campogalliano (three cameras, dawn to noon) | 928 | 3.8 s | 0.21 stops |

## Results

RTX 4090, through the Aertak service, photos from DJI drones.

Charlie (88 photos), Balanced preset:

| | Vulkan | Direct3D 12 |
|---|---|---|
| alignment | 8.6 s | 8.3 s |
| of which features, matching | 2.3 s, 1.7 s | 1.8 s, 1.4 s |
| photos aligned | 88 / 88 | 88 / 88 |
| reprojection error | 0.70 px | 0.70 px |
| whole preset (align, train, orthophoto, DSM) | 50.8 s | 47.9 s |

Campogalliano (928 photos, five areas), alignment only, Direct3D 12: 67 s in all (features 15 s,
matching 12 s, adjustment 26 s, undistortion 4 s), 928 / 928 photos, 0.55 px adjusted, 414,827
points, 4.5 GB peak GPU memory for the whole card. Against a Metashape alignment of the same
photos, after a similarity fit per area, camera centres agree to 0.11–0.17 m (median).

| solver | adjustment | photos in the GPS fit | worst photo vs exact |
|---|---|---|---|
| exact (dense) | 19 s | 928 | |
| conjugate gradients, Fast | 35 s | 926 | 6.6 m |
| conjugate gradients, Precise | 53 s | 928 | 0.33 m |

The exact solve is chosen whenever it fits in memory, so on this GPU the 928 photos took it; the
rows below it force the iterative solve, which larger surveys or smaller GPUs need.
