"""
Basic usage of pypvroof: tilt, azimuth and installed capacity of PV polygons.
"""
from pypvroof import characterize_roofs


def main():
    path = "path/to/your/detections.geojson"  # or .gpkg, .parquet, a GeoDataFrame...

    # measured on a surface model (here IGN LiDAR HD, France)
    out = characterize_roofs(path, "fr-lidar", workers=8, capacity="clustered")
    print(out[["tilt", "azimuth", "surface", "installed_capacity", "status"]])

    # polygons covering several roof planes: one row per plane
    planes = characterize_roofs(path, "fr-lidar", split=True)
    print(planes[["parent_id", "part", "tilt", "azimuth", "surface"]])

    # without a surface model: constant tilt, azimuth from the polygon's rectangle
    heur = characterize_roofs(path, None, tilt=30, capacity="constant")
    print(heur[["tilt", "azimuth", "elongation", "installed_capacity"]])


if __name__ == "__main__":
    main()
