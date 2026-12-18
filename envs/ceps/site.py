"""CEPS primary facility map (numpy reference implementation).

Zones are defined as geometry in metres, traced from docs/site_layout.jpg
(x = metres east of the west fence, y = metres south of the north fence),
and rasterised by testing each cell centre. Because the geometry is metric,
changing CEPSConfig.cell_size_m re-rasterises the same facility at another
resolution without editing this file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CEPSConfig

# Zone ids, stored in an int8 grid.
BUFFER, CORRIDOR, PERIMETER, GATE, SUBSTATION, HOME, NO_FLY = range(7)
ZONE_NAMES = ("buffer", "corridor", "perimeter", "gate", "substation", "home", "no_fly")

# Which CEPSConfig zone weight each map zone uses. Home is flyable and watched
# like the buffer field; no-fly cells cannot be overflown and carry no weight.
_WEIGHT_KEY = {
    BUFFER: "buffer",
    CORRIDOR: "corridor",
    PERIMETER: "perimeter",
    GATE: "gate_substation",
    SUBSTATION: "gate_substation",
    HOME: "buffer",
}

# --- geometry in metres (traced from the site image) -------------------------
HOME_BOX = (19.0, 60.0, 13.0, 56.0)            # x0, x1, y0, y1
GATE_BOX = (0.0, 32.0, 161.0, 246.0)
SUBSTATION_BOX = (85.0, 200.0, 133.0, 267.0)
RING_OUTER = (30.0, 370.0, 30.0, 370.0)        # perimeter ring outer edge
RING_WIDTH = 20.0
RING_CHAMFER = 143.0                           # top-left corner cut: ring keeps x + y >= this
NO_FLY_BOXES = (
    (267.0, 342.0, 49.0, 118.0),               # north-east tower
    (47.0, 99.0, 306.0, 350.0),                # south-west building (ends at the ring)
    (300.0, 352.0, 306.0, 350.0),              # south-east tower (ends at the ring)
)
# Energy corridor: straight band from the substation's east side to the east fence.
CORRIDOR_START = (200.0, 204.0)                # (x, y) of the centreline start
CORRIDOR_END = (400.0, 282.0)
CORRIDOR_HALF_WIDTH = 20.0                     # metres, measured perpendicular to the line


@dataclass(frozen=True)
class SiteMap:
    zone: np.ndarray        # (n, n) int8 zone ids; row = south from north fence, col = east
    weight: np.ndarray      # (n, n) float32 priority weights w_c (0 on no-fly cells)
    flyable: np.ndarray     # (n, n) bool, False on no-fly cells
    home_cell: tuple[int, int]
    cell_size_m: float

    @property
    def n(self) -> int:
        return self.zone.shape[0]

    def cell_of(self, x_m: float, y_m: float) -> tuple[int, int]:
        """(row, col) of the cell containing a point given in site metres."""
        col = min(int(x_m // self.cell_size_m), self.n - 1)
        row = min(int(y_m // self.cell_size_m), self.n - 1)
        return row, col


def _in_box(x: np.ndarray, y: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = box
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


def _in_corridor(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    (ax, ay), (bx, by) = CORRIDOR_START, CORRIDOR_END
    dx, dy = bx - ax, by - ay
    length = np.hypot(dx, dy)
    # projection onto the centreline (0..length) and perpendicular distance
    along = ((x - ax) * dx + (y - ay) * dy) / length
    across = np.abs((x - ax) * dy - (y - ay) * dx) / length
    return (along >= 0.0) & (along <= length) & (across <= CORRIDOR_HALF_WIDTH)


def build_primary_site(cfg: CEPSConfig | None = None) -> SiteMap:
    """Rasterise the primary CEPS facility at cfg.cell_size_m resolution."""
    cfg = cfg or CEPSConfig()
    n, s = cfg.grid_n, cfg.cell_size_m
    centres = (np.arange(n) + 0.5) * s
    x, y = np.meshgrid(centres, centres)   # x varies along columns, y along rows

    x0, x1, y0, y1 = RING_OUTER
    inner = (x0 + RING_WIDTH, x1 - RING_WIDTH, y0 + RING_WIDTH, y1 - RING_WIDTH)
    # The ring's top-left corner is cut diagonally (home sits in the cut), so the
    # outer and inner outlines are boxes with that corner chamfered off.
    outer_region = _in_box(x, y, RING_OUTER) & (x + y >= RING_CHAMFER)
    inner_region = _in_box(x, y, inner) & (x + y >= RING_CHAMFER + RING_WIDTH * np.sqrt(2.0))
    ring = outer_region & ~inner_region

    zone = np.full((n, n), BUFFER, dtype=np.int8)
    # Paint from lowest to highest precedence: later layers overwrite earlier ones.
    zone[_in_corridor(x, y)] = CORRIDOR
    zone[ring] = PERIMETER                  # ring outranks the corridor where they cross
    zone[_in_box(x, y, SUBSTATION_BOX)] = SUBSTATION
    zone[_in_box(x, y, GATE_BOX)] = GATE
    zone[_in_box(x, y, HOME_BOX)] = HOME
    for box in NO_FLY_BOXES:
        zone[_in_box(x, y, box)] = NO_FLY

    zone_weight = {z.name: z.weight for z in cfg.zones}
    weight = np.zeros((n, n), dtype=np.float32)
    for zid, key in _WEIGHT_KEY.items():
        weight[zone == zid] = zone_weight[key]

    flyable = zone != NO_FLY
    home_rows, home_cols = np.nonzero(zone == HOME)
    home_cell = (int(np.round(home_rows.mean())), int(np.round(home_cols.mean())))

    return SiteMap(zone=zone, weight=weight, flyable=flyable, home_cell=home_cell, cell_size_m=s)


# Colours for rendering (RGB), matching the site image legend.
ZONE_COLOURS = np.array([
    (214, 232, 196),   # buffer: light green
    (243, 205, 150),   # corridor: orange
    (160, 176, 200),   # perimeter: blue-grey
    (232, 150, 150),   # gate: red
    (220, 120, 120),   # substation: darker red
    (200, 200, 200),   # home: grey
    (90, 90, 90),      # no-fly: dark grey
], dtype=np.uint8)


def site_to_rgb(site: SiteMap, pixels_per_cell: int = 12) -> np.ndarray:
    """Render the zone grid as an RGB image (uint8), one block per cell, with grid lines."""
    img = ZONE_COLOURS[site.zone]
    img = np.repeat(np.repeat(img, pixels_per_cell, axis=0), pixels_per_cell, axis=1)
    img[::pixels_per_cell, :, :] = (img[::pixels_per_cell, :, :] * 0.85).astype(np.uint8)
    img[:, ::pixels_per_cell, :] = (img[:, ::pixels_per_cell, :] * 0.85).astype(np.uint8)
    return img
