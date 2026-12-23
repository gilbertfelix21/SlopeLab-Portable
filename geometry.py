"""Dry slope geometry. Metres, kN, degrees. Toe at (0,0), x uphill."""
from dataclasses import dataclass
from math import atan, degrees, hypot, isfinite, radians, sqrt, tan
import numpy as np


@dataclass(frozen=True)
class Slope:
    height: float = 10.0
    angle: float = degrees(atan(0.5))
    depth: float = 5.0  # below toe
    gamma: float = 20.0
    cohesion: float = 3.0
    phi: float = 19.6

    def __post_init__(self):
        for key, low, high in [('height', 0.1, 500), ('angle', 5, 80),
                               ('depth', 0.01, 1000), ('gamma', 1, 40),
                               ('cohesion', 0, 5000), ('phi', 0, 60)]:
            value = getattr(self, key)
            if not isfinite(value) or not low <= value <= high:
                raise ValueError(f'{key} must be finite and in [{low}, {high}]')
        if self.cohesion == self.phi == 0:
            raise ValueError('Specify at least one nonzero strength parameter')

    @property
    def run(self):
        return self.height / tan(radians(self.angle))

    def ground(self, x):
        return np.clip(x * (self.height / self.run), 0, self.height)

    @property
    def segments(self):
        h, b = self.height, self.run
        return ((-h, 0, 0, 0), (0, 0, b, h), (b, h, b + 2*h, h))


@dataclass(frozen=True)
class Arc:
    xc: float
    yc: float
    radius: float
    left: float
    right: float

    def base(self, x):
        return self.yc - np.sqrt(np.maximum(0., self.radius**2 - (x-self.xc)**2))


def intersections(slope, xc, yc, radius):
    """Intersect line segments analytically. Yield connected buried lower arcs."""
    eps = slope.height * 1e-9
    if radius <= 0 or yc < slope.height:
        return
    roots = []
    for x, y, end_x, end_y in slope.segments:
        dx, dy = end_x - x, end_y - y
        length = hypot(dx, dy)
        ux, uy = dx / length, dy / length
        foot = (xc-x)*ux + (yc-y)*uy
        offset = (yc-y)*ux - (xc-x)*uy
        if abs(offset) > radius + eps:
            continue
        half = sqrt(max(0., radius**2 - offset**2))
        for t in (foot-half, foot+half):
            if -eps <= t <= length + eps:
                px = x + ux * min(length, max(t, 0.))
                if not roots or px > roots[-1] + eps:
                    roots.append(px)
    for left, right in zip(roots, roots[1:]):
        if right-left < 0.25*slope.height:
            continue
        arc = Arc(xc, yc, radius, left, right)
        low = min(right, max(left, xc))
        if arc.base(low) < -slope.depth - eps:
            continue
        mid = 0.5*(left+right)
        if slope.ground(mid) - arc.base(mid) > eps and slope.ground(right) > slope.ground(left)+eps:
            yield arc


def default_bounds(slope):
    h = slope.height
    return (-0.72*h, 0.685*slope.run, 1.73*h, 3.76*h)


def grid(slope, centers=21, radii=11, bounds=None):
    """Return trial circle count and all eligible arcs. Bounds are in metres."""
    if not (2 <= centers <= 81 and 2 <= radii <= 81):
        raise ValueError('centers and radii must each be between 2 and 81')
    h = slope.height
    if bounds is None:
        bounds = default_bounds(slope)
    x0, x1, y0, y1 = bounds
    if not (all(map(isfinite, bounds)) and x0 < x1 and h <= y0 < y1):
        raise ValueError('Invalid centre bounds, require x0 < x1, H <= y0 < y1')
    arcs, trials = [], 0
    for xc in np.linspace(x0, x1, centers):
        for yc in np.linspace(y0, y1, centers):
            nearest = float('inf')
            for x, y, xx, yy in slope.segments:
                dx, dy = xx-x, yy-y
                t = min(1., max(0., ((xc-x)*dx + (yc-y)*dy)/(dx*dx+dy*dy)))
                nearest = min(nearest, hypot(x+t*dx-xc, y+t*dy-yc))
            largest = min(yc+slope.depth, hypot(xc+h, yc),
                          hypot(xc-slope.run-2*h, yc-h))
            if largest <= nearest:
                continue
            # Exclude tangency and add the exact toe radius when feasible.
            values = list(np.linspace(nearest, largest, radii+1)[1:])
            toe = hypot(xc, yc)
            if nearest < toe <= largest and min(abs(r-toe) for r in values) > h*1e-9:
                values.append(toe)
            trials += len(values)
            for radius in values:
                arcs.extend(intersections(slope, xc, yc, radius))
    return trials, arcs


@dataclass
class Slices:
    x: np.ndarray
    width: np.ndarray
    weight: np.ndarray
    sin: np.ndarray
    cos: np.ndarray
    ratio: np.ndarray
    intercept: np.ndarray = None  # kPa, optional suction/pressure-adjusted cohesion


def discretize(slope, arcs, count):
    if not isinstance(count, int) or not 10 <= count <= 1000:
        raise ValueError('slices must be an integer in [10, 1000]')
    if not arcs:
        raise ValueError('No eligible slip arcs')
    cx, cy, r, a, b = np.array([(v.xc, v.yc, v.radius, v.left, v.right)
                                for v in arcs], dtype=float).T[:, :, None]
    width = (b-a)/count
    x = a + width*(np.arange(count)+0.5)
    sin = (x-cx)/r
    cos = np.sqrt(1-sin**2)
    thickness = slope.ground(x)-(cy-r*cos)
    if not (np.all(thickness > 0) and np.all(cos > 0)):
        raise ValueError('Invalid or unburied slice base')
    weight = slope.gamma * thickness * width
    chord = np.hypot(b-a, slope.ground(b)-slope.ground(a))
    ratio = chord/(4*(r+np.sqrt(np.maximum(0., r*r-chord**2/4))))
    return Slices(x, width, weight, sin, cos, ratio[:, 0])
