"""Studio's part for the 3D models placed in a project (#160): the "3D models" section, and in the view the handles
of the chosen one, its outline on the ground, and its distance to a line or area that was drawn.

Owned by :class:`~engine.frontend.viewer.ui.scene_tools.SceneToolsUI`; the state is the workspace's
:class:`~engine.frontend.viewer.placed.PlacedModels`."""
from __future__ import annotations

import math

import numpy as np

from engine.frontend.viewer import measure as M
from engine.frontend.viewer.placed import BOUNDARIES, UP, outline

NOT_METRES = ("The photos have no GPS and no length was calibrated: the numbers are in the scene's own units, not in "
              "metres. Measure a length you know, press Set as true length, then Match the scene.")
NO_SURVEY = ("For planning only, not a legal survey: the distance is as good as the photos' GPS, the line you drew and "
             "the place you gave the model.")


class PlacedUI:
    def __init__(self, tools) -> None:
        self.tools, self.st, self.ws = tools, tools.st, tools.ws
        self._typed = "", 0.0            # The number being typed, and in which field.

    def toggle(self) -> None:
        """The toolbar's button: the handles on or off; the first time, a model."""
        placed = self.ws.placed
        if placed.items:
            placed.edit = not placed.edit
        else:
            placed.add()

    # ---- in the view ----

    def overlay(self, draw, vp) -> None:
        from imgui_bundle import imgui
        ws, placed, sc = self.ws, self.ws.placed, self.st.scale
        if placed is None:
            return
        project, u32 = ws.projector(vp), self.tools._u32

        def line(points, color, width: float) -> None:
            places = [project(p) for p in points]
            for a, b in zip(places, places[1:]):
                if a is not None and b is not None:
                    draw.add_line(imgui.ImVec2(a[0], a[1]), imgui.ImVec2(b[0], b[1]), color, width * sc)

        item = placed.item
        handles = placed.handles(vp)
        if handles:
            hull = outline(item.model.vertices @ item.matrix()[:3, :3].T) + item.xyz[:2]
            base = np.c_[hull, np.full(len(hull), item.xyz[2])]
            line([*base, base[0]], u32(1.0, 0.8, 0.3, 0.85), 1.4)
            self.tools._clip_handles(draw, handles, project, sc, placed.gizmo, UP,
                                     f"Turn: {item.heading:.0f}°   (Ctrl: 15° steps)")
        for item in placed.shown():
            found = placed.to_boundary(item)
            if found is None:
                continue
            gap, on_model, on_line = found
            near = gap * ws.scale() < placed.limit
            color = (0.98, 0.40, 0.34) if near else (0.42, 0.85, 0.42)
            above = np.array([on_line[0], on_line[1], on_model[2]])
            line([on_model, above], u32(0, 0, 0, 0.55), 4.5)
            line([on_model, above], u32(*color, 1.0), 2.5)
            line([above, on_line], u32(*color, 0.6), 1.2)       # The distance is level; the line drawn may not be.
            middle = project((on_model + above) / 2)
            if middle is not None:
                self._label(draw, middle, self._length(gap), color)

    def _label(self, draw, at, text: str, color) -> None:
        from imgui_bundle import imgui
        st, sc, u32 = self.st, self.st.scale, self.tools._u32
        imgui.push_font(st.font_bold, st.font_size * 0.85)
        size = imgui.calc_text_size(text)
        x, y = at[0] - size.x / 2, at[1] - size.y - 8 * sc
        box = imgui.ImVec2(x - 6 * sc, y - 3 * sc), imgui.ImVec2(x + size.x + 6 * sc, y + size.y + 3 * sc)
        draw.add_rect_filled(*box, u32(0.06, 0.065, 0.08, 0.82), 5 * sc)
        draw.add_rect(*box, u32(*color, 0.8), 5 * sc)
        draw.add_text(imgui.ImVec2(x, y), u32(1, 1, 1, 0.96), text)
        imgui.pop_font()

    def _length(self, value: float) -> str:
        """A length of the scene, in its unit."""
        return M.format_length(value * self.ws.scale(), self.ws.unit())

    # ---- the section ----

    def section(self) -> None:
        from imgui_bundle import imgui
        from engine.frontend.viewer.ui.studio import _label
        st, placed, icon = self.st, self.ws.placed, self.tools._icon
        if placed is None:
            return
        count = len(placed.items)
        if not st._section("3D models", icon("HOUSE"), default_open=False,
                           summary=f"{count} placed" if count else ""):
            return
        if st._button(_label(icon("PLUS"), "Add 3D model..."), enabled=not placed.adding,
                      tooltip="A planned house or another model from a file: GLB, glTF, OBJ, DAE, STL, PLY, 3MF or "
                      "OFF. It is copied into the project and set down in the middle of the view."):
            placed.add()
        if placed.adding:
            st._dim(placed.adding)
        if placed.elsewhere:
            st._dim(f"{placed.elsewhere} more: placed on another alignment, which without GPS has units of its own.")
        for item in placed.items:
            imgui.push_id(item.placed.id)
            seen = item.placed.visible
            if imgui.small_button(icon("EYE") if seen else icon("EYE_SLASH")):
                item.placed.visible = not seen
                placed.changed(item)
            self.tools._tip("Hide it" if seen else "Show it")
            imgui.same_line()
            if imgui.selectable(f"{item.placed.name}##name", item is placed.item)[0]:
                placed.selected = item.placed.id
            imgui.pop_id()
        item = placed.item
        if item is not None:
            imgui.push_id(item.placed.id)
            self._chosen(placed, item)
            self._distance(placed, item)
            imgui.pop_id()

    def _row(self, caption: str) -> None:
        from imgui_bundle import imgui
        imgui.align_text_to_frame_padding()
        self.st._dim(caption, wrap=False)
        imgui.same_line(92.0 * self.st.scale)
        imgui.set_next_item_width(-1)

    def _number(self, caption: str, value: float, step: float, text: str) -> float | None:
        """A number with a - and a + button; the new one once it is typed to the end, so that a model does not jump
        about with every digit."""
        from imgui_bundle import imgui
        self._row(caption)
        changed, new = imgui.input_double(f"##{caption}", float(value), step, step * 10, text)
        if changed:
            self._typed = caption, new
        if imgui.is_item_deactivated_after_edit() and self._typed[0] == caption:
            new, self._typed = self._typed[1], ("", 0.0)
            return new if math.isfinite(new) else None
        return None

    def _chosen(self, placed, item) -> None:
        from imgui_bundle import imgui
        from engine.frontend.viewer.ui.studio import _label
        from engine.mesh.models import UNITS
        st, ws, icon = self.st, self.ws, self.tools._icon
        p = item.placed
        imgui.separator_text(p.name)
        self._row("Name")
        changed, name = imgui.input_text("##name", p.name)
        if changed and name.strip():
            p.name = name
            placed.changed(item)
        _, placed.edit = imgui.checkbox("Move with handles in the view", placed.edit)
        if placed.edit:
            st._dim("Drag the centre to move it (Shift: up/down), the yellow knob to turn it (Ctrl: 15° steps).")
        on, placed.on_ground = imgui.checkbox("Keep it on the ground", placed.on_ground)
        if on and placed.on_ground:
            placed.drop(item)
        self.tools._tip("After a move, the base goes to the middle height of the ground under the model. On a slope one "
                        "side then stands in the ground and the other above it.")
        st._buttons_row([
            (_label(icon("ARROWS_DOWN_TO_LINE"), "Drop to ground"), True, lambda: self._drop(placed, item)),
            (_label(icon("CROSSHAIRS"), "Fly to"), True, lambda: placed.fly_to(item)),
        ])
        world = np.array(placed.world(item))
        mapped = any(placed.frame.get("origin") or ())
        step = 0.1 / ws.scale()
        for k, caption in enumerate(("East", "North", "Height") if mapped else ("X", "Y", "Height ")):
            new = self._number(caption, world[k], step, "%.2f" if mapped else "%.3f")
            if new is not None:
                item.xyz[k] += new - world[k]
                placed.on_ground = placed.on_ground and k < 2
                placed.changed(item)
        new = self._number("Heading", item.heading, 1.0, "%.1f°")
        if new is not None:
            item.heading = new % 360.0
            placed.changed(item)
        new = self._number("Scale", p.scale, 0.01, "%.4f")
        if new is not None and 1e-6 <= new <= 1e6:
            p.scale = new
            placed.changed(item)
        size = item.size() * ws.scale()
        unit = ws.unit()
        st._kv_table("size", [("Size", " x ".join(f"{v:,.2f}" for v in size) + f" {unit}"),
                              ("", f"{p.triangles:,} triangles")])
        if not ws.metric:
            st._colored(self._amber(), NOT_METRES)
        elif ws.measures.calibrated and st._button(
                "Match the scene", tooltip="Set the scale so that the model's metres are the metres of the calibration"):
            p.scale = 1.0 / ws.scale()
            placed.changed(item)
        self._row("File unit")
        units = p.units if p.units in UNITS else f"{p.units} m"
        if imgui.begin_combo("##unit", f"{units}{' (a guess)' if p.units_from == 'guess' else ''}"):
            for unit in UNITS:
                if imgui.selectable(unit, unit == p.units)[0] and unit != p.units:
                    placed.read_as(item, units=unit)
            imgui.end_combo()
        self.tools._tip("The unit the file was made in. Correct it here when the size above is wrong.")
        self._row("File up axis")
        if imgui.begin_combo("##up", f"{p.up.upper()}{' (a guess)' if p.up_from == 'guess' else ''}"):
            for up in ("y", "z"):
                if imgui.selectable(up.upper(), up == p.up)[0] and up != p.up:
                    placed.read_as(item, up=up)
            imgui.end_combo()
        self.tools._tip("Correct it here when the model lies on its side.")
        if st._button(_label(icon("TRASH"), "Remove from the project"),
                      tooltip="Moves the project's copy to the Recycle Bin. Your own file stays."):
            placed.remove(item)

    def _drop(self, placed, item) -> None:
        if not placed.drop(item):
            self.ws._notify("There is no ground under the model here")

    @staticmethod
    def _amber():
        from engine.frontend.viewer.ui.studio import AMBER
        return AMBER

    def _distance(self, placed, item) -> None:
        from imgui_bundle import imgui
        from engine.frontend.viewer.ui.studio import GREEN, RED, _label
        st, ws = self.st, self.ws
        imgui.separator_text("Distance to a boundary")
        lines = [m for m in ws.measures.items if m.kind in BOUNDARIES]
        if not lines:
            st._dim("Draw the boundary on the ground, for example the edge of the plot. Then choose it here.")
            if st._button(_label(self.tools._icon("ROUTE"), "Draw a line")):
                ws.measures.set_tool(M.POLYLINE)
            return
        chosen = placed.boundary()
        title = lambda m: f"#{m.ident} {m.label or M.LABELS[m.kind]}"     # noqa: E731
        self._row("Boundary")
        if imgui.begin_combo("##boundary", title(chosen) if chosen else "None"):
            if imgui.selectable("None", chosen is None)[0]:
                placed.set_boundary(None)
            for m in lines:
                if imgui.selectable(title(m), m is chosen)[0]:
                    placed.set_boundary(m)
            imgui.end_combo()
        if chosen is None:
            return
        new = self._number("At least", placed.limit, 0.1, f"%.2f {ws.unit()}")
        if new is not None:
            placed.limit = max(0.0, new)
        gap = placed.to_boundary(item)[0]
        short = placed.limit - gap * ws.scale()
        if gap == 0:
            st._colored(RED, "The model reaches the boundary")
        elif short > 0:
            st._colored(RED, f"{self._length(gap)}: {M.format_length(short, ws.unit())} too close")
        else:
            st._colored(GREEN, f"{self._length(gap)}: far enough")
        st._dim("The shortest level distance from everything in the file, seen from above: roof overhangs, terraces, "
                "and a garden or ground plate too. "
                + (NO_SURVEY if ws.metric else NOT_METRES))
