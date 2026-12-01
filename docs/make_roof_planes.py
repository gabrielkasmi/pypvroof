"""
Draws docs/assets/roof_planes.png: a polygon drawn over a whole roof (the
Halle de Crémieu, France) split into its roof planes.
Needs network (IGN services). Run from the repository root:

    python docs/make_roof_planes.py
"""
import sys

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from shapely.geometry import Polygon

from pypvroof import characterize_roofs
from pypvroof.viz import fetch_ortho

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/assets/roof_planes.png"
INK, MUTED = "#1a1a1a", "#6b6b6b"
PLANES = ["#1f6fd1", "#e07b24"]
HALO = [pe.withStroke(linewidth=3, foreground="white")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})

# the whole roof of the Halle de Crémieu (Isère), drawn by hand
ROOF = Polygon([(5.253415, 45.723671), (5.252835, 45.723712),
                (5.252881, 45.723965), (5.253455, 45.723931)])
PAD = 8.0  # metres around the roof


def compass(a):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((a % 360) + 22.5) // 45) % 8]


def main():
    whole = characterize_roofs([ROOF], "fr-lidar")
    parts = characterize_roofs([ROOF], "fr-lidar", split=True)
    l93 = "EPSG:2154"
    roof = gpd.GeoSeries([ROOF], crs=4326).to_crs(l93)
    parts = parts.to_crs(l93)

    minx, miny, maxx, maxy = roof.total_bounds
    side = max(maxx - minx, maxy - miny) + 2 * PAD
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    bounds = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    ortho = fetch_ortho(bounds, resolution=0.15)
    ext = (bounds[0], bounds[2], bounds[1], bounds[3])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.9), facecolor="white")
    for ax in axes:
        ax.imshow(ortho, extent=ext)
        ax.set_xlim(bounds[0], bounds[2]); ax.set_ylim(bounds[1], bounds[3])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#bdbdbd")

    ax = axes[0]
    roof.boundary.plot(ax=ax, color="white", lw=2.4)
    roof.boundary.plot(ax=ax, color=INK, lw=1.0, ls="--")
    st = whole.iloc[0]
    ax.set_title("One polygon over the whole roof", loc="left", fontsize=10, color=INK)
    ax.text(0.02, 0.03, "status = {}  ({} roof planes)".format(st.status, st.n_modes),
            transform=ax.transAxes, fontsize=9, family="DejaVu Sans Mono", path_effects=HALO)

    ax = axes[1]
    for (_, r), col in zip(parts.iterrows(), PLANES):
        g = gpd.GeoSeries([r.geometry], crs=l93)
        g.plot(ax=ax, color=col, alpha=0.38, edgecolor="none")
        g.boundary.plot(ax=ax, color=col, lw=1.6)
        c = r.geometry.representative_point()
        ax.text(c.x, c.y, "{:.0f}° · {:.0f}° {}\n{:.0f} m²".format(r.tilt, r.azimuth, compass(r.azimuth), r.surface),
                ha="center", va="center", fontsize=9.5, weight="bold", color=col, path_effects=HALO)
    ax.set_title("split=True: one row per roof plane", loc="left", fontsize=10, color=INK)
    ax.text(0.02, 0.03, "tilt · azimuth, surface", transform=ax.transAxes, fontsize=8.5,
            color=MUTED, path_effects=HALO)

    for ax in axes:
        ax.set_xlabel(""); ax.set_ylabel("")
    fig.text(0.01, 0.01, "Halle de Crémieu (France) · orthophoto © IGN BD ORTHO · surface model IGN LiDAR HD",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT, dpi=150)
    print(OUT)


if __name__ == "__main__":
    main()
