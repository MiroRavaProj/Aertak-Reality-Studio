# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""COLMAP 4.2's database, written as its feature extractor and matcher write it: one camera
and rig per group of photos, one frame per photo, keypoints, descriptors, raw matches and
two-view geometries. COLMAP's own tools (mapper, undistorter) read it unchanged."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from engine.sfm.cube import CUBE

MAX_IMAGE_ID = 2147483647
USER_VERSION = 4020100
OPENCV = 4
OPENCV_FISHEYE = 5
CAMERA_SENSOR = 0
SIFT = 0

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS rigs (rig_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, "
    "ref_sensor_id INTEGER NOT NULL, ref_sensor_type INTEGER NOT NULL)",
    "CREATE UNIQUE INDEX IF NOT EXISTS rig_ref_sensor_assignment ON rigs(ref_sensor_id, ref_sensor_type)",
    "CREATE TABLE IF NOT EXISTS rig_sensors (rig_id INTEGER NOT NULL, sensor_id INTEGER NOT NULL, "
    "sensor_type INTEGER NOT NULL, sensor_from_rig BLOB, "
    "FOREIGN KEY(rig_id) REFERENCES rigs(rig_id) ON DELETE CASCADE)",
    "CREATE UNIQUE INDEX IF NOT EXISTS rig_sensor_assignment ON rig_sensors(sensor_id, sensor_type)",
    "CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, "
    "model INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB, "
    "prior_focal_length INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS frames (frame_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, "
    "rig_id INTEGER NOT NULL, FOREIGN KEY(rig_id) REFERENCES rigs(rig_id) ON DELETE CASCADE)",
    "CREATE TABLE IF NOT EXISTS frame_data (frame_id INTEGER NOT NULL, data_id INTEGER NOT NULL, "
    "sensor_id INTEGER NOT NULL, sensor_type INTEGER NOT NULL, "
    "FOREIGN KEY(frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE)",
    "CREATE UNIQUE INDEX IF NOT EXISTS frame_sensor_assignment ON frame_data(data_id, sensor_type)",
    "CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, "
    "name TEXT NOT NULL UNIQUE, camera_id INTEGER NOT NULL, "
    "CONSTRAINT image_id_check CHECK(image_id >= 0 and image_id < 2147483647), "
    "FOREIGN KEY(camera_id) REFERENCES cameras(camera_id))",
    "CREATE UNIQUE INDEX IF NOT EXISTS index_name ON images(name)",
    "CREATE TABLE IF NOT EXISTS pose_priors (pose_prior_id INTEGER PRIMARY KEY NOT NULL, "
    "corr_data_id INTEGER NOT NULL, corr_sensor_id INTEGER NOT NULL, corr_sensor_type INTEGER NOT NULL, "
    "position BLOB, position_covariance BLOB, gravity BLOB, coordinate_system INTEGER NOT NULL)",
    "CREATE UNIQUE INDEX IF NOT EXISTS pose_prior_data_assignment ON "
    "pose_priors(corr_data_id, corr_sensor_id, corr_sensor_type)",
    "CREATE TABLE IF NOT EXISTS keypoints (image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL, "
    "cols INTEGER NOT NULL, data BLOB, FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE)",
    "CREATE TABLE IF NOT EXISTS descriptors (image_id INTEGER PRIMARY KEY NOT NULL, type INTEGER NOT NULL, "
    "rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB, "
    "FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE)",
    "CREATE TABLE IF NOT EXISTS matches (pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL, "
    "cols INTEGER NOT NULL, data BLOB)",
    "CREATE TABLE IF NOT EXISTS two_view_geometries (pair_id INTEGER PRIMARY KEY NOT NULL, "
    "rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB, config INTEGER NOT NULL, F BLOB, E BLOB, "
    "H BLOB, qvec BLOB, tvec BLOB, camera1 BLOB, camera2 BLOB)",
    # Ours, which COLMAP ignores: how many stored pixels a pixel of the image the features were
    # found in is (1 when they were found at the stored size), per camera; photos of a camera share a size.
    "CREATE TABLE IF NOT EXISTS aertak_extraction (camera_id INTEGER PRIMARY KEY NOT NULL, "
    "pixel_scale REAL NOT NULL)",
    # Ours too: the image circle of a fisheye camera that shows one, in stored pixels (#55).
    "CREATE TABLE IF NOT EXISTS aertak_circles (camera_id INTEGER PRIMARY KEY NOT NULL, "
    "cx REAL NOT NULL, cy REAL NOT NULL, radius REAL NOT NULL)",
)
OLD_FEATURE_SIZE = 2000  # Databases without aertak_extraction found every photo's features at this size at most.


def pair_id(a: int, b: int) -> int:
    return min(a, b) * MAX_IMAGE_ID + max(a, b)


class Database:
    def __init__(self, path: Path, threads: bool = False) -> None:
        """``threads``: used from more than one thread, one at a time."""
        self.path = Path(path)
        self.db = sqlite3.connect(self.path, check_same_thread=not threads)
        self.db.execute("PRAGMA journal_mode=WAL")
        if not self.db.execute("PRAGMA user_version").fetchone()[0]:
            self.db.execute(f"PRAGMA user_version={USER_VERSION}")
        for statement in SCHEMA:
            self.db.execute(statement)
        self.db.commit()

    def close(self) -> None:
        self.db.commit()
        self.db.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def image_ids(self) -> dict[str, int]:
        return {name: i for i, name in self.db.execute("select image_id, name from images")}

    def camera_of(self) -> dict[str, int]:
        return {name: c for name, c in self.db.execute("select name, camera_id from images")}

    def with_features(self) -> set[str]:
        return {row[0] for row in self.db.execute(
            "select name from images join keypoints using (image_id) where rows > 0")}

    def add_camera(self, width: int, height: int, params: np.ndarray, prior_focal: bool,
                   model: int = OPENCV) -> int:
        """An OPENCV camera with its rig, as COLMAP's extractor makes one per group of photos."""
        cur = self.db.execute("insert into cameras (model, width, height, params, prior_focal_length) "
                              "values (?, ?, ?, ?, ?)", (int(model), int(width), int(height),
                                                         np.asarray(params, np.float64).tobytes(), int(prior_focal)))
        camera = int(cur.lastrowid)
        self.db.execute("insert into rigs (ref_sensor_id, ref_sensor_type) values (?, ?)", (camera, CAMERA_SENSOR))
        return camera

    def add_image(self, name: str, camera: int, position: np.ndarray | None = None) -> int:
        """A photo in its own frame of its camera's rig; ``position`` (lat, lon, alt) its GPS prior."""
        (rig,) = self.db.execute("select rig_id from rigs where ref_sensor_id = ? and ref_sensor_type = ?",
                                 (camera, CAMERA_SENSOR)).fetchone()
        image = int(self.db.execute("insert into images (name, camera_id) values (?, ?)",
                                    (name, camera)).lastrowid)
        frame = int(self.db.execute("insert into frames (rig_id) values (?)", (rig,)).lastrowid)
        self.db.execute("insert into frame_data (frame_id, data_id, sensor_id, sensor_type) values (?, ?, ?, ?)",
                        (frame, image, camera, CAMERA_SENSOR))
        if position is not None:
            self.db.execute("insert into pose_priors (pose_prior_id, corr_data_id, corr_sensor_id, corr_sensor_type, "
                            "position, position_covariance, gravity, coordinate_system) values (?, ?, ?, ?, ?, ?, ?, 0)",
                            (image, image, camera, CAMERA_SENSOR, np.asarray(position, np.float64).tobytes(),
                             np.full(9, np.nan).tobytes(), np.array([0.0, 1.0, 0.0]).tobytes()))
        return image

    def write_features(self, image: int, keypoints: np.ndarray, descriptors: np.ndarray) -> None:
        keypoints = np.ascontiguousarray(keypoints, np.float32)
        descriptors = np.ascontiguousarray(descriptors, np.uint8)
        self.db.execute("insert or replace into keypoints values (?, ?, ?, ?)",
                        (image, len(keypoints), keypoints.shape[1] if keypoints.ndim == 2 else 6, keypoints.tobytes()))
        self.db.execute("insert or replace into descriptors values (?, ?, ?, ?, ?)",
                        (image, SIFT, len(descriptors), 128, descriptors.tobytes()))

    def read_features(self, image: int) -> tuple[np.ndarray, np.ndarray]:
        r, c, blob = self.db.execute("select rows, cols, data from keypoints where image_id = ?", (image,)).fetchone()
        keypoints = np.frombuffer(blob, np.float32).reshape(r, c) if r else np.zeros((0, 6), np.float32)
        row = self.db.execute("select rows, data from descriptors where image_id = ?", (image,)).fetchone()
        descriptors = np.frombuffer(row[1], np.uint8).reshape(row[0], 128) if row and row[0] else \
            np.zeros((0, 128), np.uint8)
        return keypoints, descriptors

    def verified_pairs(self) -> set[int]:
        return {row[0] for row in self.db.execute("select pair_id from two_view_geometries")}

    def write_pair(self, a: int, b: int, matches: np.ndarray, inliers: np.ndarray, config: int,
                   F: np.ndarray, H: np.ndarray) -> None:
        """Matches of image a's keypoints to image b's, stored with the smaller image id first."""
        matches = np.asarray(matches, np.uint32).reshape(-1, 2)
        F, H = np.asarray(F, np.float64), np.asarray(H, np.float64)
        if a > b:
            matches = matches[:, ::-1]
            F = F.T
            H = np.linalg.inv(H) if np.linalg.matrix_rank(H) == 3 else np.zeros((3, 3))
        verified = np.ascontiguousarray(matches[inliers])
        pid = pair_id(a, b)
        self.db.execute("insert or replace into matches values (?, ?, ?, ?)",
                        (pid, len(matches), 2, np.ascontiguousarray(matches).tobytes()))
        self.db.execute("insert or replace into two_view_geometries (pair_id, rows, cols, data, config, F, E, H) "
                        "values (?, ?, ?, ?, ?, ?, ?, ?)",
                        (pid, len(verified), 2, verified.tobytes(), int(config), F.tobytes(),
                         np.zeros((3, 3)).tobytes(), H.tobytes()))

    def pixel_scales(self) -> dict[int, float]:
        """Each camera's pixel scale; 1 for those not written (old databases, see :meth:`settle_scales`)."""
        stored = dict(self.db.execute("select camera_id, pixel_scale from aertak_extraction"))
        return {c: float(stored.get(c, 1.0)) for (c,) in self.db.execute("select camera_id from cameras")}

    def set_circle(self, camera: int, circle) -> None:
        """A fisheye camera's image circle (cx, cy, radius in stored pixels; None: it fills the frame)."""
        if circle is not None:
            self.db.execute("insert or replace into aertak_circles values (?, ?, ?, ?)",
                            (int(camera), float(circle.cx), float(circle.cy), float(circle.radius)))

    def circles(self) -> dict[int, tuple[float, float, float]]:
        return {int(c): (x, y, r) for c, x, y, r in self.db.execute("select camera_id, cx, cy, radius from aertak_circles")}

    def set_pixel_scale(self, camera: int, scale: float) -> None:
        self.db.execute("insert or replace into aertak_extraction values (?, ?)", (int(camera), float(scale)))

    def settle_scales(self) -> int:
        """Writes the pixel scale of cameras whose photos have features from before it was recorded: by
        the rule of then (at most OLD_FEATURE_SIZE pixels, a panorama's faces as stored). Their pairs
        were verified with tolerances in stored pixels: those with a scale other than 1 are forgotten,
        to be verified again. How many pairs were forgotten."""
        old = self.db.execute(
            "select camera_id, model, width, height from cameras where camera_id not in "
            "(select camera_id from aertak_extraction) and camera_id in "
            "(select camera_id from images join keypoints using (image_id) where rows > 0)").fetchall()
        again = []
        for camera, model, width, height in old:
            scale = 1.0 if model == CUBE else max(1.0, max(width, height) / OLD_FEATURE_SIZE)
            self.set_pixel_scale(camera, scale)
            if scale != 1.0:
                again.append(camera)
        if not again:
            return 0
        images = {i for (i,) in self.db.execute(
            f"select image_id from images where camera_id in ({','.join('?' * len(again))})", again)}
        pairs = [pid for (pid,) in self.db.execute("select pair_id from two_view_geometries")
                 if pid // MAX_IMAGE_ID in images or pid % MAX_IMAGE_ID in images]
        self.db.executemany("delete from two_view_geometries where pair_id = ?", [(p,) for p in pairs])
        return len(pairs)

    def commit(self) -> None:
        self.db.commit()
