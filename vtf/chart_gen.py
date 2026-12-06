"""Deterministic Matplotlib Agg chart rendering, styling, and pixel calibration."""

from __future__ import annotations

import hashlib
import math
import os
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

# Four curated 12-color high-contrast palettes. Every color is kept well away
# from light backgrounds, gridline grays, spine charcoal, and distractor slate,
# and colors within each palette are well-separated in RGB for exact pie lookup.
PALETTES: dict[str, tuple[str, ...]] = {
    "vibrant": (
        "#E11D48",  # crimson
        "#2563EB",  # royal blue
        "#16A34A",  # emerald
        "#F59E0B",  # amber
        "#9333EA",  # purple
        "#06B6D4",  # cyan
        "#EA580C",  # orange
        "#4338CA",  # indigo
        "#84CC16",  # lime
        "#EC4899",  # pink
        "#0F766E",  # deep teal
        "#92400E",  # warm brown
    ),
    "editorial": (
        "#1D4ED8",  # cobalt
        "#DC2626",  # red
        "#047857",  # emerald
        "#7C3AED",  # violet
        "#EAB308",  # gold
        "#0284C7",  # sky
        "#F97316",  # bright orange
        "#DB2777",  # rose
        "#14B8A6",  # teal
        "#4F46E5",  # indigo
        "#65A30D",  # lime olive
        "#92400E",  # bronze
    ),
    "vivid_contrast": (
        "#B91C1C",  # dark red
        "#15803D",  # forest
        "#1D4ED8",  # royal blue
        "#F59E0B",  # marigold
        "#7E22CE",  # deep purple
        "#0284C7",  # ocean cyan
        "#FB7185",  # coral
        "#4ADE80",  # bright green
        "#38BDF8",  # light blue
        "#C026D3",  # magenta
        "#EA580C",  # tangerine
        "#A16207",  # ochre
    ),
    "classic": (
        "#0072B2",  # blue
        "#D55E00",  # vermilion
        "#009E73",  # bluish green
        "#CC79A7",  # reddish purple
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
        "#9F1239",  # burgundy
        "#15803D",  # green
        "#6D28D9",  # plum
        "#F43F5E",  # coral red
        "#84CC16",  # chartreuse
        "#1D4ED8",  # cobalt blue
    ),
}

BACKGROUNDS: tuple[str, ...] = ("#FFFFFF", "#F8FAFC", "#FFFDF7", "#F4F6F9")
FONTS: tuple[str, ...] = ("DejaVu Sans", "Arial", "Verdana", "Tahoma")
DISTRACTOR_COLOR = "#64748B"
GRID_COLOR = "#CBD5E1"
TEXT_COLOR = "#111827"
SPINE_COLOR = "#334155"


def hex_to_rgb(hex_color: str) -> list[int]:
    """Convert '#RRGGBB' to [R, G, B] integer list."""
    h = hex_color.lstrip("#")
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]


def random_style(
    rng: random.Random,
    chart_type: str,
    difficulty: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sample deterministic chart visual styling from the seeded RNG."""
    palette_name = rng.choice(sorted(PALETTES.keys()))
    palette_colors = list(PALETTES[palette_name])
    # Shuffle a copy deterministically so colors vary across charts while staying distinct
    rng.shuffle(palette_colors)

    multicolor = True if chart_type == "pie" else (False if chart_type == "line" else rng.choice([True, False]))
    gridlines = rng.choice([True, True, True, False]) if chart_type != "pie" else False

    if chart_type in ("bar", "line"):
        rot_choices = [0, 30, 45] if difficulty != "hard" else [0, 30, 45, 60]
        label_rotation = rng.choice(rot_choices)
    else:
        label_rotation = 0

    font = rng.choice(FONTS)
    bar_width = round(rng.uniform(0.50, 0.72), 2)
    background = rng.choice(BACKGROUNDS)
    value_labels = difficulty == "easy"

    is_hard = difficulty == "hard"
    legend_outside = bool(is_hard and (chart_type == "pie" or rng.random() < 0.75))
    pie_legend = bool(chart_type == "pie" and is_hard)
    if pie_legend:
        legend_outside = True

    distractor_line = bool(chart_type != "pie" and is_hard and rng.random() < 0.75)
    distractor_value = None
    if distractor_line:
        axis_max = data["axis_max"] if data is not None else 100
        distractor_value = int(round(rng.uniform(0.28, 0.72) * axis_max))

    return {
        "palette_name": palette_name,
        "palette": palette_colors,
        "multicolor": multicolor,
        "gridlines": gridlines,
        "label_rotation": label_rotation,
        "font": font,
        "bar_width": bar_width,
        "background": background,
        "legend_outside": legend_outside,
        "distractor_line": distractor_line,
        "distractor_value": distractor_value,
        "pie_legend": pie_legend,
        "value_labels": value_labels,
    }


def _check_geometry(
    chart_type: str,
    values: list[int | float],
    artists: Any,
) -> dict[str, Any]:
    """Compare rendered Matplotlib artist geometry against underlying data values."""
    if chart_type == "bar":
        drawn = [float(p.get_height()) for p in artists]
        tol = 1e-6
    elif chart_type == "hbar":
        drawn = [float(p.get_width()) for p in artists]
        tol = 1e-6
    elif chart_type == "line":
        drawn = [float(y) for y in artists.get_ydata()]
        tol = 1e-6
    elif chart_type == "pie":
        drawn = []
        for wedge in artists:
            sweep = (float(wedge.theta2) - float(wedge.theta1)) % 360.0
            if sweep == 0.0 and float(wedge.theta2) > float(wedge.theta1):
                sweep = 360.0
            drawn.append(100.0 * sweep / 360.0)
        tol = 1e-3
    else:
        raise ValueError(f"Unsupported chart_type: {chart_type}")

    if len(drawn) != len(values):
        return {"ok": False, "max_err": float("inf"), "checked": len(drawn)}

    errs = [abs(d - float(v)) for d, v in zip(drawn, values)]
    max_err = max(errs) if errs else 0.0
    return {
        "ok": max_err <= tol,
        "max_err": round(max_err, 8),
        "checked": len(drawn),
    }


def _compute_calibration(
    fig: Figure,
    ax: Any,
    chart_type: str,
    n: int,
    axis_max: int,
    colors_rgb: list[list[int]],
) -> dict[str, Any]:
    """Compute exact axis-to-pixel calibration after tight_layout and canvas.draw."""
    w, h = fig.canvas.get_width_height()

    def to_px(x_data: float, y_data: float) -> tuple[float, float]:
        xd, yd = ax.transData.transform((x_data, y_data))
        return float(xd), float(h - yd)

    if chart_type == "bar":
        x_centers = [to_px(float(i), 0.0)[0] for i in range(n)]
        _, y_base = to_px(0.0, 0.0)
        _, y_top = to_px(0.0, float(axis_max))
        return {
            "chart_type": "bar",
            "width": int(w),
            "height": int(h),
            "axis_max": int(axis_max),
            "x_centers_px": [round(x, 3) for x in x_centers],
            "y_baseline_px": round(y_base, 3),
            "y_top_px": round(y_top, 3),
            "colors_rgb": colors_rgb,
        }
    if chart_type == "hbar":
        y_centers = [to_px(0.0, float(i))[1] for i in range(n)]
        x_base, _ = to_px(0.0, 0.0)
        x_top, _ = to_px(float(axis_max), 0.0)
        return {
            "chart_type": "hbar",
            "width": int(w),
            "height": int(h),
            "axis_max": int(axis_max),
            "y_centers_px": [round(y, 3) for y in y_centers],
            "x_baseline_px": round(x_base, 3),
            "x_top_px": round(x_top, 3),
            "colors_rgb": colors_rgb,
        }
    if chart_type == "line":
        x_cols = [to_px(float(i), 0.0)[0] for i in range(n)]
        _, y_base = to_px(0.0, 0.0)
        _, y_top = to_px(0.0, float(axis_max))
        return {
            "chart_type": "line",
            "width": int(w),
            "height": int(h),
            "axis_max": int(axis_max),
            "x_cols_px": [round(x, 3) for x in x_cols],
            "y_baseline_px": round(y_base, 3),
            "y_top_px": round(y_top, 3),
            "line_rgb": colors_rgb[0],
        }
    if chart_type == "pie":
        cx, cy = to_px(0.0, 0.0)
        rx, _ = to_px(1.0, 0.0)
        _, ry = to_px(0.0, 1.0)
        radius_px = (abs(rx - cx) + abs(cy - ry)) / 2.0
        return {
            "chart_type": "pie",
            "width": int(w),
            "height": int(h),
            "axis_max": 100,
            "cx_px": round(cx, 3),
            "cy_px": round(cy, 3),
            "radius_px": round(radius_px, 3),
            "colors_rgb": colors_rgb,
        }
    raise ValueError(f"Unsupported chart_type: {chart_type}")


def render(task: dict[str, Any], path: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Render a task chart to PNG at `path` and return (pixel_hash, render_check, calibration)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    chart_type = task["chart_type"]
    data = task["data"]
    style = task["style"]
    labels: list[str] = data["labels"]
    values: list[int | float] = data["values"]
    axis_max: int = int(data["axis_max"])
    n = len(values)
    font = style["font"]
    bg = style["background"]
    palette = style["palette"]

    fig = Figure(figsize=(8, 5), dpi=100, facecolor=bg)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor=bg)

    if chart_type == "bar":
        if style["multicolor"]:
            bar_hex = [palette[i % len(palette)] for i in range(n)]
        else:
            bar_hex = [palette[0]] * n
        colors_rgb = [hex_to_rgb(c) for c in bar_hex]
        x_pos = np.arange(n, dtype=float)
        bars = ax.bar(
            x_pos,
            values,
            width=float(style["bar_width"]),
            color=bar_hex,
            edgecolor="none",
            zorder=3,
        )
        ax.set_ylim(0, axis_max)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_yticks(np.linspace(0, axis_max, 6))
        ax.set_xticks(x_pos)
        rot = int(style["label_rotation"])
        ax.set_xticklabels(
            labels,
            rotation=rot,
            ha="right" if rot > 0 else "center",
            fontsize=9,
            fontfamily=font,
            color=TEXT_COLOR,
        )
        ax.tick_params(axis="y", labelsize=9, colors=TEXT_COLOR)
        for t in ax.get_yticklabels():
            t.set_fontfamily(font)
        ax.set_xlabel(data["x_label"], fontsize=10, fontfamily=font, color=TEXT_COLOR, labelpad=6)
        ax.set_ylabel(data["y_label"], fontsize=10, fontfamily=font, color=TEXT_COLOR, labelpad=6)
        if style["gridlines"]:
            ax.yaxis.grid(True, linestyle=":", linewidth=0.9, color=GRID_COLOR, alpha=0.95, zorder=1)
            ax.set_axisbelow(True)
        if style["value_labels"]:
            offset = 0.015 * axis_max
            for idx, v in enumerate(values):
                ax.text(
                    x_pos[idx],
                    v + offset,
                    f"{v}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    fontfamily=font,
                    color=TEXT_COLOR,
                    zorder=6,
                )
        if style["distractor_line"] and style.get("distractor_value") is not None:
            dv = style["distractor_value"]
            ax.axhline(
                dv,
                color=DISTRACTOR_COLOR,
                linestyle="--",
                linewidth=1.6,
                zorder=4,
                label=f"Benchmark ({dv})",
            )
        if style["legend_outside"]:
            if style["multicolor"]:
                ax.legend(
                    bars,
                    labels,
                    title=data["x_label"],
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.0),
                    fontsize=8,
                    title_fontsize=8.5,
                    frameon=True,
                )
            else:
                handles, leg_labels = ax.get_legend_handles_labels()
                if not handles:
                    handles = [Patch(facecolor=bar_hex[0], label=data["y_label"])]
                ax.legend(
                    handles=handles,
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.0),
                    fontsize=8.5,
                    frameon=True,
                )
        elif style["distractor_line"]:
            ax.legend(loc="upper right", fontsize=8, frameon=True)
        artists = bars

    elif chart_type == "hbar":
        if style["multicolor"]:
            bar_hex = [palette[i % len(palette)] for i in range(n)]
        else:
            bar_hex = [palette[0]] * n
        colors_rgb = [hex_to_rgb(c) for c in bar_hex]
        y_pos = np.arange(n, dtype=float)
        bars = ax.barh(
            y_pos,
            values,
            height=float(style["bar_width"]),
            color=bar_hex,
            edgecolor="none",
            zorder=3,
        )
        ax.invert_yaxis()
        ax.set_xlim(0, axis_max)
        ax.set_ylim(n - 0.4, -0.6)
        ax.set_xticks(np.linspace(0, axis_max, 6))
        ax.set_yticks(y_pos)
        rot = int(style["label_rotation"])
        ax.set_yticklabels(
            labels,
            rotation=rot,
            va="center",
            fontsize=9,
            fontfamily=font,
            color=TEXT_COLOR,
        )
        ax.tick_params(axis="x", labelsize=9, colors=TEXT_COLOR)
        for t in ax.get_xticklabels():
            t.set_fontfamily(font)
        ax.set_xlabel(data["y_label"], fontsize=10, fontfamily=font, color=TEXT_COLOR, labelpad=6)
        ax.set_ylabel(data["x_label"], fontsize=10, fontfamily=font, color=TEXT_COLOR, labelpad=6)
        if style["gridlines"]:
            ax.xaxis.grid(True, linestyle=":", linewidth=0.9, color=GRID_COLOR, alpha=0.95, zorder=1)
            ax.set_axisbelow(True)
        if style["value_labels"]:
            offset = 0.015 * axis_max
            for idx, v in enumerate(values):
                ax.text(
                    v + offset,
                    y_pos[idx],
                    f"{v}",
                    ha="left",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    fontfamily=font,
                    color=TEXT_COLOR,
                    zorder=6,
                )
        if style["distractor_line"] and style.get("distractor_value") is not None:
            dv = style["distractor_value"]
            ax.axvline(
                dv,
                color=DISTRACTOR_COLOR,
                linestyle="--",
                linewidth=1.6,
                zorder=4,
                label=f"Benchmark ({dv})",
            )
        if style["legend_outside"]:
            if style["multicolor"]:
                ax.legend(
                    bars,
                    labels,
                    title=data["x_label"],
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.0),
                    fontsize=8,
                    title_fontsize=8.5,
                    frameon=True,
                )
            else:
                handles, _ = ax.get_legend_handles_labels()
                if not handles:
                    handles = [Patch(facecolor=bar_hex[0], label=data["y_label"])]
                ax.legend(
                    handles=handles,
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.0),
                    fontsize=8.5,
                    frameon=True,
                )
        elif style["distractor_line"]:
            ax.legend(loc="lower right", fontsize=8, frameon=True)
        artists = bars

    elif chart_type == "line":
        line_hex = palette[0]
        colors_rgb = [hex_to_rgb(line_hex)]
        x_pos = np.arange(n, dtype=float)
        (line_obj,) = ax.plot(
            x_pos,
            values,
            color=line_hex,
            linewidth=2.4,
            marker="o",
            markersize=7.5,
            markerfacecolor=line_hex,
            markeredgecolor=line_hex,
            zorder=5,
            label=data["y_label"],
        )
        ax.set_ylim(0, axis_max)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_yticks(np.linspace(0, axis_max, 6))
        ax.set_xticks(x_pos)
        rot = int(style["label_rotation"])
        ax.set_xticklabels(
            labels,
            rotation=rot,
            ha="right" if rot > 0 else "center",
            fontsize=9,
            fontfamily=font,
            color=TEXT_COLOR,
        )
        ax.tick_params(axis="y", labelsize=9, colors=TEXT_COLOR)
        for t in ax.get_yticklabels():
            t.set_fontfamily(font)
        ax.set_xlabel(data["x_label"], fontsize=10, fontfamily=font, color=TEXT_COLOR, labelpad=6)
        ax.set_ylabel(data["y_label"], fontsize=10, fontfamily=font, color=TEXT_COLOR, labelpad=6)
        if style["gridlines"]:
            ax.yaxis.grid(True, linestyle=":", linewidth=0.9, color=GRID_COLOR, alpha=0.95, zorder=1)
            ax.set_axisbelow(True)
        if style["value_labels"]:
            offset = 0.025 * axis_max
            for idx, v in enumerate(values):
                ax.text(
                    x_pos[idx],
                    v + offset,
                    f"{v}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    fontfamily=font,
                    color=TEXT_COLOR,
                    zorder=6,
                )
        if style["distractor_line"] and style.get("distractor_value") is not None:
            dv = style["distractor_value"]
            ax.axhline(
                dv,
                color=DISTRACTOR_COLOR,
                linestyle="--",
                linewidth=1.6,
                zorder=3,
                label=f"Benchmark ({dv})",
            )
        if style["legend_outside"]:
            ax.legend(
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                fontsize=8.5,
                frameon=True,
            )
        elif style["distractor_line"]:
            ax.legend(loc="upper left", fontsize=8, frameon=True)
        artists = line_obj

    elif chart_type == "pie":
        slice_hex = [palette[i % len(palette)] for i in range(n)]
        colors_rgb = [hex_to_rgb(c) for c in slice_hex]
        pie_kwargs: dict[str, Any] = {
            "x": values,
            "labels": None if style["pie_legend"] else labels,
            "colors": slice_hex,
            "startangle": 90,
            "counterclock": False,
            "radius": 1.0,
            "labeldistance": 1.12,
            "wedgeprops": {"linewidth": 0.8, "edgecolor": bg},
            "textprops": {"fontsize": 8.5, "fontfamily": font, "color": TEXT_COLOR},
        }
        if style["value_labels"]:
            pie_kwargs["autopct"] = lambda pct: f"{int(round(pct))}%"
            pie_kwargs["pctdistance"] = 0.74
        res = ax.pie(**pie_kwargs)
        wedges = list(getattr(res, "wedges", res[0]))
        autotexts = []
        if hasattr(res, "texts") and len(res.texts) >= 2:
            autotexts = res.texts[1]
        elif isinstance(res, tuple) and len(res) >= 3:
            autotexts = res[2]
        if style["value_labels"] and autotexts:
            for autotext in autotexts:
                autotext.set_color("#FFFFFF")
                autotext.set_fontweight("bold")
                autotext.set_fontsize(8.5)
                autotext.set_fontfamily(font)
        ax.set_aspect("equal")
        if style["pie_legend"] or style["legend_outside"]:
            ax.legend(
                wedges,
                labels,
                title=data["x_label"],
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                fontsize=8,
                title_fontsize=8.5,
                frameon=True,
            )
        artists = wedges
    else:
        raise ValueError(f"Unsupported chart_type: {chart_type}")

    ax.set_title(data["title"], fontsize=12, fontweight="bold", fontfamily=font, color=TEXT_COLOR, pad=10)
    if chart_type != "pie":
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE_COLOR)
        ax.spines["bottom"].set_color(SPINE_COLOR)

    fig.tight_layout(pad=1.2)
    canvas.draw()

    render_check = _check_geometry(chart_type, values, artists)
    calibration = _compute_calibration(fig, ax, chart_type, n, axis_max, colors_rgb)

    fig.savefig(path, dpi=100, facecolor=bg)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()

    return pixel_hash, render_check, calibration
