"""Render the CEPS primary site grid to a PNG for visual checking.

Usage (from the repo root):
    python -m experiments.render_site [out.png]
"""

import sys

from PIL import Image

from envs.ceps.config import CEPSConfig
from envs.ceps.site import ZONE_NAMES, build_primary_site, site_to_rgb


def main(out: str = "docs/ceps_site_grid.png") -> None:
    cfg = CEPSConfig()
    site = build_primary_site(cfg)
    Image.fromarray(site_to_rgb(site)).save(out)
    counts = {name: int((site.zone == i).sum()) for i, name in enumerate(ZONE_NAMES)}
    print(f"{cfg.grid_n}x{cfg.grid_n} grid at {cfg.cell_size_m} m; home cell {site.home_cell}")
    print("cells per zone:", counts)
    print(f"saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
