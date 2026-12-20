"""The photo aligners: from the photos' GPS and angles, or from the matches alone."""
from aertak import sky
from aertak.tools.base import ALIGN, Setting, Tool

SETTINGS = (
    Setting("align_quality", "Alignment quality", "balanced", choices=("fast", "balanced", "high"),
            names=("Fast", "Balanced", "High"),
            about="How closely the photos are searched for the points they share. Fast: 4,096 points a "
                  "photo at 1,600 pixels, features and matching in about half the time, for large surveys "
                  "and videos with plenty of texture. Balanced: 6,000 to 9,000 at 2,000 pixels. High: "
                  "8,192 at 2,400 pixels, for sets with little texture or overlap; slower."),
    Setting("lens", "Lens", "ordinary", choices=("ordinary", "fisheye"), names=("Ordinary", "Fisheye"),
            about="The lens the photos were taken through. Fisheye: a lens that sees 120 to 200 degrees "
                  "across, its picture bent more the further from the middle, whole or as an image circle "
                  "with dark corners; the photos are aligned as they are, the lens's own focal length and "
                  "distortion found from them. 360 degree panoramas are recognized either way, but cannot "
                  "be aligned together with fisheye photos yet."),
    Setting("image_size", "Training photo size", 1600, minimum=800, maximum=6000, advanced=True,
            about="Longest side, in pixels, of the photos the model trains on."),
    Setting("video_stride", "Use every Nth video frame", 2, minimum=1, maximum=50, advanced=True),
    Setting("clips", "Sequential matching by clip", False, advanced=True,
            about="For video frames without GPS or capture time, from several clips in one folder: "
                  "match each frame with the next ones of its own clip, read from the file names (the "
                  "longest number is the frame, the rest names the clip: out_0012 (2).png is frame 12 "
                  "of out_# (2)). Off: the photos are matched in file-name order. Turn it on only when "
                  "the names follow such a pattern."),
    Setting("pairs_by", "Pairs of photos without GPS", "content", choices=("content", "look-alike"), advanced=True,
            names=("By what they show", "Look-alike (as before)"),
            about="Which photos without GPS are matched with each other. By what they show: each photo with "
                  "the 24 whose largest features match most of its own, and video frames along their clip. "
                  "Look-alike: the window along the file order and the photos that look alike, as before; "
                  "kept for one release."),
    Setting("pair_poses", "Pair poses without GPS", "opencv", choices=("opencv", "rays"), advanced=True,
            names=("Five points (processor)", "From the rays (graphics card)"),
            about="How the start finds the pose between two matched photos without GPS. Five points: "
                  "OpenCV's essential matrix with RANSAC, on the processor. From the rays: all pairs at "
                  "once on the graphics card, faster, but on video frames of flat ground more pairs "
                  "come out wrong."),
    Setting("training_lens", "Lens in training", "remove", choices=("remove", "keep"), advanced=True,
            names=("Remove it (undistort)", "Keep it"),
            about="Remove it: the photos are undistorted to a pinhole camera, cropped to the largest "
                  "rectangle without blank pixels. Keep it: each camera keeps the distortion the alignment "
                  "measured and training draws every splat through it, on every pixel the photo has."),
    Setting("training_pictures", "Training pictures", "copies", choices=("copies", "originals"), advanced=True,
            names=("From the working copies", "From the original photos"),
            about="From the working copies: the reduced copies the alignment works on are undistorted to the "
                  "training size. From the original photos: each picture is made once from the photo at its "
                  "full resolution, sharper and closer to the photo, but the alignment takes about a fifth "
                  "longer, as every photo is read again."),
    Setting("panoramas", "360° panoramas", "auto", choices=("auto", "all", "never"), advanced=True,
            names=("Recognize them", "Every 2:1 photo", "None"),
            about="Photos from 360° cameras, stitched to one picture twice as wide as high "
                  "(equirectangular), are recognized by what their file says, or by their edges "
                  "continuing each other. Choose Every 2:1 photo if yours are not recognized."),
    Setting("hide_below", "Hide below a 360° camera (degrees)", 0, minimum=0, maximum=60, advanced=True,
            about="Only for 360° panoramas: how much around straight down is not used, in degrees from "
                  "the vertical, to leave out the person, pole or drone that carries the camera. 0 uses "
                  "everything; 30 hides a person holding it overhead. What no other photo shows "
                  "from the side stays empty in the model."),
    Setting("face_files", "Write 360° faces as pictures", False, advanced=True,
            about="Only for 360° panoramas: training cuts the six faces from each panorama's own file when it "
                  "reads them, with no JPEG in between. Turn this on to also write them as pictures, for "
                  "opening the aligned scene in another program."),
    sky.SETTING,
    Setting("cg_precision", "Large-survey solver precision", 1, minimum=1, maximum=3, advanced=True, slider=True,
            names=("Fast", "Balanced", "Precise"),
            about="Only for surveys too large to adjust in one exact solve (thousands of photos, or "
                  "little GPU memory), which then solve iteratively. 1 (Fast) "
                  "stops early: quickest, but a few weakly linked photos can be left metres off. "
                  "3 solves more fully: about 1.5x the adjustment time, every photo where an exact "
                  "solve puts it. 2 is in between. Smaller surveys are solved exactly either way."),
)


def _run(name: str):
    def run(job) -> None:
        from aertak.work.alignment import align
        align(job, name)
    return run


TOOLS = (
    Tool(name="gps", title="GPS-guided alignment", step=ALIGN, run=_run("gps"), settings=SETTINGS,
         about="Fastest: starts from the photos' GPS and camera angles and adjusts them on the GPU.",
         licence="MIT (Keystone), BSD-3-Clause (COLMAP). " + sky.LICENCE, gpu_gb=lambda facts: 8.0),
    Tool(name="global", title="Alignment from the matches", step=ALIGN, run=_run("global"), settings=SETTINGS,
         about="For photos that do not record the camera's angles: starts from the matches and GPS.",
         licence="MIT (Keystone), BSD-3-Clause (COLMAP). " + sky.LICENCE, gpu_gb=lambda facts: 8.0),
)
