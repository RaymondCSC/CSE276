"""Plot the HW5 sweep, AprilTag position fixes, and estimated coverage."""

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np

from hw5_plan import ARENA_FT, FT, HIGH_FT, LOW_FT, TAGS, arguments, plan_from_args

GRID_CELLS = 400


def read_track(path):
    with path.open(newline="") as track:
        rows = list(csv.DictReader(track))
    if not rows:
        return None, []
    settings = (float(rows[0]["diameter_cm"]), int(rows[0]["intermediate"]))
    samples = [(float(row["x_m"]) / FT, float(row["y_m"]) / FT, row["phase"])
               for row in rows]
    return settings, samples


def coverage_mask(segments, radius_ft):
    """Sample the union of swept circular footprints at cell centers."""
    cell = (HIGH_FT - LOW_FT) / GRID_CELLS
    axis = LOW_FT + (np.arange(GRID_CELLS) + 0.5) * cell
    covered = np.zeros((GRID_CELLS, GRID_CELLS), dtype=bool)
    for (ax, ay), (bx, by) in segments:
        x0, x1 = axis.searchsorted([min(ax, bx) - radius_ft, max(ax, bx) + radius_ft])
        y0, y1 = axis.searchsorted([min(ay, by) - radius_ft, max(ay, by) + radius_ft])
        x = axis[None, x0:x1] - ax
        y = axis[y0:y1, None] - ay
        dx, dy = bx - ax, by - ay
        length_squared = dx * dx + dy * dy
        fraction = (np.clip((x * dx + y * dy) / length_squared, 0, 1)
                    if length_squared else 0)
        covered[y0:y1, x0:x1] |= (x - fraction * dx)**2 + (y - fraction * dy)**2 <= radius_ft**2
    return covered


def draw(sweep, samples=(), output=Path("hw5_coverage.png")):
    route = sweep.waypoints_ft
    planned = coverage_mask(zip(route, route[1:]), sweep.guaranteed_radius_m / FT)
    show_track = bool(samples)
    if show_track:
        # Each row labels the drive ending at that fix. Approach and recovery
        # drives remain visible in the track but do not count as sweep coverage.
        segments = [(a[:2], b[:2]) for a, b in zip(samples, samples[1:])
                    if b[2] in ("sweep", "shift")]
        estimated = coverage_mask(segments, sweep.diameter_m / (2 * FT))
    else:
        estimated = np.zeros_like(planned)

    fig, ax = plt.subplots(figsize=(8.2, 8.6), layout="constrained")
    color_plan = "#dcebd9"
    color_estimate = "#77bd89"
    display = planned.astype(int)
    display[estimated] = 2
    ax.imshow(display, origin="lower", interpolation="nearest", vmin=0, vmax=2,
              extent=(LOW_FT, HIGH_FT, LOW_FT, HIGH_FT),
              cmap=ListedColormap(["white", color_plan, color_estimate]))
    ax.add_patch(Rectangle((0, 0), ARENA_FT, ARENA_FT, fill=False, edgecolor="#46505c"))
    ax.add_patch(Rectangle((LOW_FT, LOW_FT), HIGH_FT - LOW_FT, HIGH_FT - LOW_FT,
                           fill=False, edgecolor="#506957", linestyle="--"))

    route_line, = ax.plot(*zip(*route), "o--", ms=2.7, lw=1.0, color="#275278",
                          label="Planned path")
    handles = [route_line, Patch(facecolor=color_plan, label=f"Planned coverage {planned.mean():.1%}")]
    if show_track:
        xs, ys, _ = zip(*samples)
        track_line, = ax.plot(xs, ys, ".-", ms=3.7, lw=1.2, color="#ac4242",
                              label="AprilTag position fixes")
        handles.extend([track_line, Patch(facecolor=color_estimate,
                                         label=f"Estimated run coverage {estimated.mean():.1%}")])

    for tag_id, (x, y, heading) in TAGS.items():
        angle = math.radians(heading)
        ax.quiver(x, y, 0.22 * math.cos(angle), 0.22 * math.sin(angle),
                  angles="xy", scale_units="xy", scale=1, width=0.003, color="#424955")
        x_offset = 4 if x < ARENA_FT else -5
        ax.annotate(str(tag_id), (x, y), xytext=(x_offset, 5), textcoords="offset points",
                    ha="left" if x < ARENA_FT else "right", fontsize=9)
    ax.scatter(*route[0], marker="s", s=37, color="#193e61", zorder=4)
    ax.annotate("Start", route[0], xytext=(5, -13), textcoords="offset points", fontsize=9)
    ax.scatter(*route[-1], marker="*", s=80, color="#193e61", zorder=4)

    ax.set(xlim=(-0.4, ARENA_FT + 0.4), ylim=(-0.35, ARENA_FT + 0.45), aspect="equal",
           xticks=range(9), yticks=range(9), xlabel="World x (ft)", ylabel="World y (ft)",
           title="HW5 coverage sweep")
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08),
              ncol=2, frameon=False)
    fig.savefig(output, dpi=170)
    plt.close(fig)
    return float(planned.mean()), float(estimated.mean()) if show_track else None


def main():
    parser = arguments(__doc__)
    parser.add_argument("--track", type=Path, help="CSV written by hw5_control.py")
    parser.add_argument("--output", type=Path, default=Path("hw5_coverage.png"))
    args = parser.parse_args()
    try:
        settings, samples = read_track(args.track) if args.track else (None, [])
        if args.track and settings is None:
            raise ValueError("The run log contains no position fixes.")
        sweep = plan_from_args(args, *settings) if settings else plan_from_args(args)
        if settings and (not math.isclose(sweep.diameter_m * 100, settings[0])
                         or sweep.intermediate != settings[1]):
            raise ValueError("Plot settings must match the run log.")
        planned, estimated = draw(sweep, samples, args.output)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(f"Planned target coverage {planned:.1%}")
    if estimated is not None:
        print(f"Estimated run coverage {estimated:.1%}")
    print(args.output)


if __name__ == "__main__":
    main()
