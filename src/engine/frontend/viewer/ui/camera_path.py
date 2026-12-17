"""The camera path on screen: its curve and handles in the 3D view, the timeline, the panel."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from engine.frontend.viewer import campath as C

if TYPE_CHECKING:
    from engine.frontend.viewer.ui.scene_tools import SceneToolsUI

LINE = (0.33, 0.78, 1.0)
PICKED = (1.0, 0.8, 0.3)
HEAD = (1.0, 0.42, 0.42)
SIZES = ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))
PICK_HINTS = {"orbit": "Click the point to orbit around (Esc cancels)",
              "target": "Click the point to keep looking at (Esc cancels)"}


def _clock(seconds: float) -> str:
    tenths = int(round(max(0.0, seconds) * 10))
    return f"{tenths // 600}:{tenths // 10 % 60:02d}.{tenths % 10}"


class CameraPathUI:
    def __init__(self, tools: SceneToolsUI) -> None:
        self.tools = tools
        self.st, self.ws = tools.st, tools.ws
        self._grabbed = -1  # The keyframe dragged on the timeline; -2: the playhead.
        self._moved = False

    @property
    def editor(self) -> C.PathEditor:
        return self.ws.path

    def toggle(self) -> None:
        e = self.editor
        if e.shown:
            e.stop()
            e.picking = ""
            e.shown = False
        else:
            e.shown = True

    def request_video(self) -> None:
        self.editor.stop()
        self.tools._request("export_path")

    # ---- the 3D view ----

    def _screen(self, vp):
        """Points (N, 3) -> window pixels (N, 2) and whether each is in front of the camera."""
        cam = self.ws.rig.cam
        eye = np.asarray(cam.eye, dtype=np.float64)
        axes = np.stack([np.asarray(v, dtype=np.float64) for v in (cam.right, cam.up, cam.forward)])
        half = math.tan(math.radians(self.ws.rig.fovy) * 0.5)

        def project(points):
            d = (np.asarray(points, dtype=np.float64) - eye) @ axes.T
            ok = d[:, 2] > 1e-4
            z = np.where(ok, d[:, 2], 1.0)
            x = vp.x + vp.w * 0.5 + d[:, 0] / (z * half) * vp.h * 0.5
            y = vp.y + vp.h * 0.5 + d[:, 1] / (z * half) * vp.h * 0.5
            ok &= (np.abs(x) < 1e5) & (np.abs(y) < 1e5)
            return np.stack([x, y], 1), ok
        return project

    def overlay(self, draw, vp) -> None:
        from imgui_bundle import imgui
        e, ws = self.editor, self.ws
        if not e.editing:
            return
        sc = self.st.scale
        u32, P = self.tools._u32, imgui.ImVec2
        project = self._screen(vp)
        path, up = e.path, ws.vertical()
        here = np.asarray(ws.rig.cam.eye, dtype=np.float64)
        sampler = e.sampler()

        def lines(points, pairs, colour, width) -> None:
            q, ok = project(points)
            for i, j in pairs:
                if ok[i] and ok[j]:
                    draw.add_line(P(*q[i]), P(*q[j]), colour, width)

        def camera(eye, forward, down, fovy, colour, size, width) -> None:
            if np.linalg.norm(eye - here) < 2 * size:
                return  # It would only be lines across the view.
            h = size * math.tan(math.radians(min(fovy, 100.0)) / 2)
            right = np.cross(down, forward)
            tip = eye + forward * size
            w = h * 16 / 9
            corners = [tip + right * w * a + down * h * b for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            roof = tip - down * h * 1.5
            lines(np.array([eye, *corners, roof]),
                  ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1), (1, 5), (2, 5)), colour, width)

        if sampler is not None:
            for points in sampler.points:
                pairs = [(i, i + 1) for i in range(len(points) - 1)]
                lines(points, pairs, u32(0, 0, 0, 0.45), 5 * sc)
                lines(points, pairs, u32(*LINE, 0.95), 2.4 * sc)
        size = e.aim_length(path.keys[0]) * 0.22 if path.keys else 0.0
        for i, k in enumerate(path.keys):
            hot = i == e.selected
            forward, down = k.forward, k.up
            if path.target is not None:
                aimed = C.tilted(path.target - k.eye, up, 0.0)
                if aimed is not None:
                    forward, down = C._unit(path.target - k.eye), aimed
            camera(k.eye, forward, down, k.fovy, u32(*(PICKED if hot else LINE), 0.95 if hot else 0.6),
                   size, (1.8 if hot else 1.2) * sc)
        if sampler is not None:
            eye, forward, down, fovy, _ = sampler.pose(e.time)
            camera(eye, forward, down, fovy, u32(*HEAD, 1.0), size * 1.3, 2.0 * sc)

        positions = e.positions()
        if not positions:
            return
        q, ok = project(np.array([p for _, p in positions]))
        at = {h: (q[n] if ok[n] else None) for n, (h, _) in enumerate(positions)}
        base = at.get((C.KEY, e.selected))
        for kind in (C.IN, C.OUT, C.AIM):
            tip = at.get((kind, e.selected))
            if base is not None and tip is not None:
                draw.add_line(P(*base), P(*tip), u32(*PICKED, 0.4 if kind == C.AIM else 0.8), 1.5 * sc)
        hot = e.active or e.hover
        imgui.push_font(self.st.font_bold, self.st.font_size * 0.8)
        for handle, _p in reversed(positions):  # The preferred ones on top.
            place = at[handle]
            if place is None:
                continue
            kind, i = handle
            p = P(*place)
            r = (7.5 if handle == hot else 5.5) * sc
            if kind == C.KEY:
                draw.add_circle_filled(p, r + 1.5 * sc, u32(0, 0, 0, 0.6))
                draw.add_circle_filled(p, r, u32(*(PICKED if i == e.selected else LINE), 1.0))
                draw.add_text(P(p.x + 10 * sc, p.y - 18 * sc), u32(1, 1, 1, 0.95), str(i + 1))
            elif kind in (C.OUT, C.IN):
                draw.add_circle_filled(p, r * 0.8 + 1.2 * sc, u32(0, 0, 0, 0.6))
                draw.add_circle_filled(p, r * 0.8, u32(1, 1, 1, 1.0))
            else:
                draw.add_circle(p, r + 2 * sc, u32(*PICKED, 1.0), 20, 2 * sc)
                draw.add_circle_filled(p, 2 * sc, u32(*PICKED, 1.0))
        imgui.pop_font()
        if hot is not None:
            text = {C.KEY: f"Keyframe {hot[1] + 1}: drag to move", C.OUT: "Bend the path", C.IN: "Bend the path",
                    C.AIM: "Turn the camera", C.TARGET: "The point looked at"}[hot[0]] + "   (Shift: up / down)"
            self._label(draw, text)

    def _label(self, draw, text: str) -> None:
        from imgui_bundle import imgui
        sc, u32 = self.st.scale, self.tools._u32
        m = imgui.get_mouse_pos()
        size = imgui.calc_text_size(text)
        x, y = m.x + 16 * sc, m.y + 14 * sc
        draw.add_rect_filled(imgui.ImVec2(x - 6 * sc, y - 3 * sc),
                             imgui.ImVec2(x + size.x + 6 * sc, y + size.y + 3 * sc),
                             u32(0.08, 0.08, 0.1, 0.85), 5 * sc)
        draw.add_text(imgui.ImVec2(x, y), u32(1, 1, 1, 0.96), text)

    # ---- the timeline ----

    def bar(self, draw, vp) -> None:
        from imgui_bundle import imgui
        from engine.frontend.viewer.ui.studio import filled, wrapped_line
        e, st = self.editor, self.st
        if e.picking:
            self._label(draw, PICK_HINTS[e.picking])
        if not e.shown:
            return
        sc = st.scale
        width = min(vp.w - 24 * sc, 860 * sc)
        W, V = imgui.WindowFlags_, imgui.ImVec2
        flags = (W.no_decoration.value | W.no_move.value | W.no_saved_settings.value
                 | W.always_auto_resize.value | W.no_focus_on_appearing.value | W.no_nav.value)
        imgui.set_next_window_pos(V(vp.x + vp.w * 0.5, vp.y + vp.h - (44 if vp.h > 360 * sc else 8) * sc), 0, V(0.5, 1.0))
        imgui.set_next_window_size_constraints(V(width, 0), V(width, 1e6))
        imgui.set_next_window_bg_alpha(0.86)
        imgui.push_style_var(imgui.StyleVar_.window_rounding.value, 8 * sc)
        imgui.push_style_var(imgui.StyleVar_.window_padding.value, V(8 * sc, 7 * sc))
        imgui.push_style_var(imgui.StyleVar_.item_spacing.value, V(4 * sc, 5 * sc))
        if imgui.begin("##camera_path", None, flags)[0]:
            size = V(30 * sc, 28 * sc)
            able = e.path.segments > 0
            editing = e.editing

            def button(icon: str, tip: str, action, *, on: bool = False, enabled: bool = True) -> None:
                if icon not in ("PLAY", "PAUSE"):   # The first one.
                    wrapped_line(size.x)
                imgui.begin_disabled(not enabled)
                with filled(on=on):
                    clicked = imgui.button(f"{self.tools._icon(icon)}##path{icon}", size)
                if clicked:
                    action()
                imgui.end_disabled()
                if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled.value):
                    imgui.set_tooltip(tip)

            button("PAUSE" if e.playing else "PLAY", "Play / pause (Space)",
                   e.pause if e.playing else e.play, enabled=able)
            button("STOP", "Stop: back to the start and to the editing view", e.stop,
                   enabled=e.playing or not editing or e.time > 0)
            button("REPEAT", "Play again and again", lambda: setattr(e, "repeat", not e.repeat),
                   on=e.repeat or e.path.looped, enabled=not e.path.looped)
            button("EYE", "Look through the path's camera while playing. Off: watch it move along the path",
                   lambda: e.set_through(not e.through), on=e.through)
            clock = f" {_clock(e.time)} / {_clock(e.duration)} "
            wrapped_line(imgui.calc_text_size(clock).x)
            imgui.align_text_to_frame_padding()
            imgui.text_unformatted(clock)
            button("PLUS", "Add the current view as a keyframe (K)", e.add_view)
            button("DIAMOND", "Add a keyframe at the playhead", e.add_at_playhead, enabled=able)
            button("TRASH", "Remove the selected keyframe (Delete)", lambda: e.remove(e.selected),
                   enabled=e.selected >= 0)
            button("ROTATE_LEFT", "Undo the last change to the path", e.undo, enabled=e.can_undo)
            button("ARROWS_SPIN", "Orbit: click a point of the model to circle around it",
                   lambda: setattr(e, "picking", "orbit"), on=e.picking == "orbit")
            button("EXPAND", "Show the whole path", e.show_all, enabled=bool(e.path.keys))
            button("FILM", "Record the path as a video...", self.request_video,
                   enabled=able and self._idle)
            button("XMARK", "Close the camera path (it is kept)", self.toggle)
            self._track(width - 16 * sc)
        imgui.end()
        imgui.pop_style_var(3)

    _idle = True

    def _track(self, width: float) -> None:
        from imgui_bundle import imgui
        e, sc, u32, V = self.editor, self.st.scale, self.tools._u32, imgui.ImVec2
        sampler = e.sampler()
        if sampler is None:
            imgui.push_text_wrap_pos(0.0)
            imgui.text_disabled("Move to the start and press K, move on and press K again. "
                                "Or click the orbit button and then a point of the model."
                                if not e.path.keys else "One keyframe. Move the view and press K to add the next.")
            imgui.pop_text_wrap_pos()
            return
        p0 = imgui.get_cursor_screen_pos()
        height, pad = 26 * sc, 9 * sc
        imgui.invisible_button("##track", V(width, height))
        over, mouse = imgui.is_item_hovered(), imgui.get_mouse_pos()
        span = max(width - 2 * pad, 1.0)

        def x_of(t: float) -> float:
            return p0.x + pad + span * t / e.duration

        at = (mouse.x - p0.x - pad) / span * e.duration
        times = sampler.key_times
        near = -1
        if over:
            gaps = [abs(x_of(t) - mouse.x) for t in times]
            if min(gaps) < 8 * sc:
                near = int(np.argmin(gaps))
        n = len(e.path.keys)
        if imgui.is_item_activated():
            self._grabbed, self._moved = (near if near >= 0 else -2), False
            if near >= 0:
                e.selected = near % n
        if imgui.is_item_active():
            dragged = imgui.is_mouse_dragging(0, 4 * sc)
            if self._grabbed == -2:
                e.pause()
                e.seek(at)
            elif dragged and 0 < self._grabbed < len(times) - 1:
                if not self._moved:
                    e.remember()
                    self._moved = True
                e.retime(self._grabbed, at)
        elif self._grabbed != -1:
            if self._grabbed >= 0 and not self._moved:
                e.pause()
                e.seek(times[min(self._grabbed, len(times) - 1)])
            self._grabbed = -1
        draw = imgui.get_window_draw_list()
        y = p0.y + height / 2
        draw.add_rect_filled(V(p0.x + pad, y - 2 * sc), V(p0.x + width - pad, y + 2 * sc),
                             u32(1, 1, 1, 0.22), 2 * sc)
        draw.add_rect_filled(V(p0.x + pad, y - 2 * sc), V(x_of(e.time), y + 2 * sc), u32(*LINE, 0.9), 2 * sc)
        for i, t in enumerate(times):
            r = (7.5 if i == near or i == self._grabbed else 6) * sc
            x = x_of(t)
            col = u32(*(PICKED if i % n == e.selected else (0.9, 0.93, 0.97)), 1.0)
            draw.add_quad_filled(V(x, y - r), V(x + r, y), V(x, y + r), V(x - r, y), col)
        x = x_of(e.time)
        draw.add_line(V(x, p0.y), V(x, p0.y + height), u32(*HEAD, 1.0), 2 * sc)
        draw.add_triangle_filled(V(x - 5 * sc, p0.y), V(x + 5 * sc, p0.y), V(x, p0.y + 6 * sc), u32(*HEAD, 1.0))
        if near >= 0 and not imgui.is_item_active():
            inner = 0 < near < len(times) - 1
            imgui.set_tooltip(f"Keyframe {near % n + 1}, {_clock(times[near])}"
                              + ("\nDrag to change when the camera gets there" if inner else ""))

    # ---- the side panel ----

    def section(self, view) -> None:
        from imgui_bundle import imgui
        from engine.frontend.viewer.ui.studio import _label
        st, ws, e = self.st, self.ws, self.editor
        icon = self.tools._icon
        path = e.path
        self._idle = (getattr(view, "has_result", False) and not getattr(view, "training_live", False)
                      and not getattr(view, "busy", False))
        summary = f"{len(path.keys)} keyframes, {_clock(e.duration)}" if path.segments else ""
        if not st._section("Camera path", icon("VIDEO"), default_open=False, summary=summary):
            return
        label_w = 92.0 * st.scale

        def row(caption: str) -> None:
            imgui.align_text_to_frame_padding()
            imgui.text_unformatted(caption)
            imgui.same_line(label_w)
            imgui.set_next_item_width(-1)

        def slider(caption: str, ident: str, value: float, lo: float, hi: float, text: str, *, log=False):
            row(caption)
            flags = imgui.SliderFlags_.logarithmic.value if log else 0
            changed, new = imgui.slider_float(ident, float(value), lo, hi, text, flags)
            if imgui.is_item_activated():
                e.remember()
            return changed, new

        if not e.shown:
            if st._button(_label(icon("VIDEO"), "Show the path and its timeline")):
                e.shown = True
        st._buttons_row([
            (_label(icon("PLUS"), "Add view (K)"), True, e.add_view),
            (_label(icon("BOOKMARK"), "From saved views"), len(ws.views) >= 2, lambda: e.from_views(ws.views)),
        ])

        imgui.separator_text("Orbit")
        if st._button(_label(icon("ARROWS_SPIN"), "Click a point to orbit...")):
            e.picking, e.shown = "orbit", True
        scale, unit = max(ws.scale(), 1e-12), ws.unit()
        if e.orbit_center is not None:
            top = max(e.orbit_radius, abs(e.orbit_height), 1e-3) * scale * 4
            changed = False
            for caption, name, lo in (("Radius", "orbit_radius", top * 0.001), ("Height", "orbit_height", -top / 4)):
                row(caption)
                moved, v = imgui.drag_float(f"##{name}", getattr(e, name) * scale, top * 0.002, lo, top * 10,
                                            f"%.2f {unit}")
                if moved:
                    setattr(e, name, v / scale)
                changed |= imgui.is_item_deactivated_after_edit()
            row("One turn")
            _, e.orbit_seconds = imgui.slider_float("##oturn", e.orbit_seconds, 3.0, 120.0, "%.0f s")
            changed |= imgui.is_item_deactivated_after_edit()
            turned, e.orbit_clockwise = imgui.checkbox("Clockwise", e.orbit_clockwise)
            if changed or turned:
                e.make_orbit()
            self.tools._tip("Changing these makes the orbit anew. Once made, its keyframes can be moved "
                            "like any others; Undo brings back the path from before.")
        if not path.keys:
            return

        if path.segments:
            imgui.separator_text("Timing")
            changed, v = slider("Length", "##plen", path.duration, 1.0, 300.0, "%.1f s", log=True)
            if changed:
                share = e.time / max(e.duration, 1e-9)
                path.set_duration(v)
                e.changed()
                e.time = share * e.duration
            changed, on = imgui.checkbox("Same speed all along", path.constant)
            if changed:
                e.remember()
                path.constant = on
                e.changed()
            self.tools._tip("Off: each keyframe has its own time. Dragging a keyframe on the timeline turns "
                            "this off.")
            if not path.looped:
                changed, v = slider("Soft start", "##pease", path.ease, 0.0, 5.0, "%.1f s, and stop")
                if changed:
                    path.ease = v
                    e.changed()
            if len(path.keys) >= 3:
                changed, on = imgui.checkbox("Close the loop", path.closed)
                if changed:
                    e.remember()
                    path.closed = on
                    e.changed()
                self.tools._tip("The path goes on from the last keyframe to the first, without a seam.")

        imgui.separator_text("Look at")
        if path.target is None:
            if st._button(_label(icon("CROSSHAIRS"), "Keep looking at a point...")):
                e.picking, e.shown = "target", True
            self.tools._tip("Click a point of the model: the camera faces it all along, in place of the "
                            "keyframes' own rotations.")
        else:
            st._buttons_row([
                (_label(icon("CROSSHAIRS"), "Another point..."), True, lambda: setattr(e, "picking", "target")),
                (_label(icon("XMARK"), "Free rotation"), True, self._free),
            ])
        self._keys(row, slider)
        if path.segments:
            self._video(row)

    def _free(self) -> None:
        e = self.editor
        e.remember()
        target, e.path.target = e.path.target, None
        for k in e.path.keys:
            e.aim_at(k, target)
        e.changed()

    def _keys(self, row, slider) -> None:
        from imgui_bundle import imgui
        from engine.frontend.viewer.ui.studio import _label
        st, ws, e, icon = self.st, self.ws, self.editor, self.tools._icon
        path = e.path
        imgui.separator_text("Keyframes")
        order = remove = None
        for i, k in enumerate(path.keys):
            imgui.push_id(f"pathkey{i}")
            if imgui.selectable(f"Keyframe {i + 1}", i == e.selected, 0,
                                imgui.ImVec2(imgui.get_content_region_avail().x - 140 * st.scale, 0))[0]:
                e.selected = i
            for name, able, what in (("ARROW_UP", i > 0, i - 1), ("ARROW_DOWN", i + 1 < len(path.keys), i + 1),
                                     ("TRASH", True, None)):
                imgui.same_line()
                imgui.begin_disabled(not able)
                if imgui.small_button(icon(name) or name[:4]):
                    if what is None:
                        remove = i
                    else:
                        order = (i, what)
                imgui.end_disabled()
            imgui.pop_id()
        if order:
            e.move(*order)
        if remove is not None:
            e.remove(remove)
        i = e.selected
        if not 0 <= i < len(path.keys):
            st._dim("Select a keyframe, here or in the view, for its settings and handles.")
            return
        k = path.keys[i]
        imgui.separator_text(f"Keyframe {i + 1}")
        st._buttons_row([
            (_label(icon("EYE"), "Go to"), True, lambda: self._go(i)),
            (_label(icon("CAMERA"), "Set from view"), True, lambda: e.set_from_view(i)),
        ])
        if not path.constant and i < path.segments:
            changed, v = slider("To the next", "##kdur", k.seconds, 0.1, 60.0, "%.1f s", log=True)
            if changed:
                k.seconds = v
                e.changed()
        changed, v = slider("View angle", "##kfov", k.fovy, 10.0, 110.0, "%.0f°")
        if changed:
            k.fovy = v
            e.changed()
        if path.target is None:
            tilt = math.degrees(C.tilt_of(k.forward, k.up, ws.vertical()))
            changed, v = slider("Tilt", "##ktilt", tilt, -90.0, 90.0, "%.0f°")
            if changed:
                e.set_tilt(k, v)
        if k.out is not None:
            if st._button(_label(icon("WAND_MAGIC_SPARKLES"), "Smooth handles again")):
                e.remember()
                k.out = k.into = None
                e.changed()

    def _go(self, i: int) -> None:
        from engine.frontend.project import SavedView
        e = self.editor
        sampler = e.sampler()
        k = e.path.keys[i]
        if sampler is not None:
            eye, forward, up, fovy, pivot = sampler.pose(float(sampler.key_times[i]))
        else:
            eye, forward, up, fovy, pivot = k.eye, k.forward, k.up, k.fovy, k.pivot_dist
        self.ws.go_to(SavedView(f"Keyframe {i + 1}", tuple(eye), tuple(forward), tuple(up), pivot, fovy))

    def _video(self, row) -> None:
        from imgui_bundle import imgui
        from engine.frontend.viewer.ui.studio import _label
        o = self.ws.products
        imgui.separator_text("Video")
        row("Resolution")
        if imgui.begin_combo("##pvsize", f"{o.video_size[0]} x {o.video_size[1]}"):
            for size in SIZES:
                if imgui.selectable(f"{size[0]} x {size[1]}", size == tuple(o.video_size))[0]:
                    o.video_size = size
            imgui.end_combo()
        row("Frame rate")
        _, fps = imgui.slider_int("##pvfps", int(o.video_fps), 15, 60, "%d fps")
        o.video_fps = float(fps)
        if self.st._button(_label(self.tools._icon("FILM"), "Record video..."), enabled=self._idle):
            self.request_video()
