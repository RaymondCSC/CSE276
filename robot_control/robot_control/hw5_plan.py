"""Plan a boustrophedon sweep in world feet. Robot dimensions are in meters."""

import argparse
import math
from dataclasses import dataclass

FT = 0.3048
ARENA_FT = 8.0
LOW_FT, HIGH_FT = 1.5, 6.5
DRIFT_LIMIT_M = 0.077
DEFAULT_DIAMETER_CM = 30.0
DEFAULT_INTERMEDIATE = 1

# Detection ID: (x in ft, y in ft, direction the tag face points in degrees).
TAGS = {
    0: (6, 0, 90),
    1: (4, 0, 90),
    2: (2, 0, 90),
    3: (0, 2, 0),
    4: (0, 4, 0),
    5: (0, 6, 0),
    7: (2, 8, -90),
    8: (4, 8, -90),
    9: (6, 8, -90),
    10: (8, 6, 180),
    11: (8, 4, 180),
    12: (8, 2, 180),
}


@dataclass(frozen=True)
class SweepPlan:
    diameter_m: float
    intermediate: int
    lane_count: int
    lane_spacing_m: float
    waypoints_ft: tuple[tuple[float, float], ...]

    @property
    def guaranteed_radius_m(self):
        """Footprint radius reduced by the assumed continuous tracking bound."""
        return self.diameter_m / 2 - DRIFT_LIMIT_M


def plan(diameter_cm=DEFAULT_DIAMETER_CM, intermediate=DEFAULT_INTERMEDIATE):
    diameter_m = diameter_cm / 100
    max_spacing_m = diameter_m - 2 * DRIFT_LIMIT_M
    if not math.isfinite(diameter_m) or max_spacing_m <= 0:
        raise ValueError("Sweeping with ±7.5 cm drift requires a diameter greater than 15 cm.")
    if diameter_m / 2 + DRIFT_LIMIT_M > LOW_FT * FT:
        raise ValueError("The robot footprint plus the drift allowance exceeds the wall margin.")
    if intermediate not in (1, 2, 3):
        raise ValueError("Use one, two, or three intermediate waypoints per lane.")

    width_ft = HIGH_FT - LOW_FT
    shifts = math.ceil(width_ft * FT / max_spacing_m)
    spacing_ft = width_ft / shifts
    legs_per_lane = intermediate + 1
    y_values = tuple(LOW_FT + width_ft * i / legs_per_lane
                     for i in range(legs_per_lane + 1))
    waypoints = []
    for lane in range(shifts + 1):
        x = HIGH_FT if lane == shifts else LOW_FT + lane * spacing_ft
        lane_y = y_values if lane % 2 == 0 else reversed(y_values)
        waypoints.extend((x, y) for y in lane_y)
    return SweepPlan(diameter_m, intermediate, shifts + 1, spacing_ft * FT, tuple(waypoints))


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--diameter-cm", type=float,
                        help="Effective circular cleaning diameter (default: 30 cm)")
    parser.add_argument("--intermediate", type=int, choices=(1, 2, 3),
                        help="Intermediate waypoints on each vertical pass (default: 1)")
    return parser


def plan_from_args(args, diameter_cm=DEFAULT_DIAMETER_CM, intermediate=DEFAULT_INTERMEDIATE):
    return plan(
        diameter_cm if args.diameter_cm is None else args.diameter_cm,
        intermediate if args.intermediate is None else args.intermediate,
    )


def main():
    parser = arguments(__doc__)
    try:
        sweep = plan_from_args(parser.parse_args())
    except ValueError as exc:
        parser.error(str(exc))
    route = sweep.waypoints_ft
    length_m = FT * sum(math.dist(a, b) for a, b in zip(route, route[1:]))
    print(f"{sweep.lane_count} lanes, {100 * sweep.lane_spacing_m:.2f} cm spacing, "
          f"{len(route)} waypoints, {length_m:.2f} m planned path")
    for index, (x, y) in enumerate(route, start=1):
        print(f"{index:3d}  ({x:.4f}, {y:.4f}) ft")


if __name__ == "__main__":
    main()
