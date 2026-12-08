"""Shaded relief for the rainfall maps, in longitude and latitude.

The rainfall maps are drawn in geographic coordinates at aspect 1/0.75; the
database map is in Albers and shades its own copy of the same DEM
(``scripts/checks/record_comparability_map.hillshade_albers``). This module
shades the ETOPO 2022 60-arcsecond DEM in geographic coordinates, with the same
light (azimuth 315, altitude 45) and vertical exaggeration (12), so the
rainfall maps sit on the same relief without reprojecting them.

Two ways to put it on a map:

``base(ax)``   under point data: the grey hillshade of the database map.
``drape(ax)``  over a colored raster: darkens slopes facing away from the
               light and lightens slopes facing it. Level ground keeps its
               true color, so the map colors still match their legend.

Both draw nothing over the ocean. The ocean is ground at or below sea level
connected to the edge of the DEM, so Death Valley and the Salton Sink, which
lie below sea level but inland, are kept.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .paths import AUX

__all__ = ["DEM", "shaded_relief", "base", "drape"]

DEM = AUX / "etopo2022_60s_west.tif"
AZIMUTH, ALTITUDE, VERT_EXAG = 315.0, 45.0, 12.0
M_PER_DEG_LAT = 110_574.0
M_PER_DEG_LON_EQUATOR = 111_320.0


@lru_cache(maxsize=1)
def shaded_relief():
    """Illumination of the DEM, ocean mask and imshow extent.

    Returns ``(light, ocean, extent)``. ``light`` is the cosine of the angle
    between the surface normal and the sun, unscaled, so level ground is
    sin(altitude) everywhere. Negative values are slopes in their own shadow.
    """
    import rasterio
    from scipy import ndimage

    with rasterio.open(DEM) as src:
        dem = src.read(1).astype("float64")
        tr, nodata = src.transform, src.nodata
    if nodata is not None:
        dem[dem == nodata] = np.nan
    h, w = dem.shape
    extent = (tr.c, tr.c + tr.a * w, tr.f + tr.e * h, tr.f)

    lat0 = np.deg2rad(0.5 * (extent[2] + extent[3]))
    dx = abs(tr.a) * M_PER_DEG_LON_EQUATOR * np.cos(lat0)
    dy = abs(tr.e) * M_PER_DEG_LAT
    z = VERT_EXAG * np.nan_to_num(dem, nan=0.0)
    gy, gx = np.gradient(z, dy, dx)
    gy = -gy                                        # row 0 is the north edge
    norm = np.sqrt(gx ** 2 + gy ** 2 + 1.0)
    az, alt = np.deg2rad(90.0 - AZIMUTH), np.deg2rad(ALTITUDE)
    sun = np.array([np.cos(az) * np.cos(alt), np.sin(az) * np.cos(alt), np.sin(alt)])
    light = (-gx * sun[0] - gy * sun[1] + sun[2]) / norm

    below, _ = ndimage.label(~(dem > 0))
    edge = np.unique(np.concatenate([below[0], below[-1], below[:, 0], below[:, -1]]))
    ocean = np.isin(below, edge[edge > 0]) | np.isnan(dem)
    return light, ocean, extent


def base(ax, alpha=0.85, zorder=0):
    """Grey hillshade under point data, as on the database map."""
    light, ocean, extent = shaded_relief()
    hs = (light - light.min()) / (light.max() - light.min())
    hs = np.where(ocean, np.nan, hs)
    return ax.imshow(hs, cmap="Greys_r", vmin=0.05, vmax=1.05, alpha=alpha,
                     extent=extent, origin="upper", interpolation="bilinear",
                     aspect=ax.get_aspect(), zorder=zorder)


def drape(ax, shadow=0.55, highlight=0.35, zorder=2):
    """Relief over whatever is already drawn on the map, keeping its colors.

    A black layer whose opacity grows with shadow and a white layer whose
    opacity grows with illumination, in one RGBA image. Level ground gets
    neither. ``shadow`` and ``highlight`` are the opacities at full shadow
    and full sun.
    """
    light, ocean, extent = shaded_relief()
    flat = np.sin(np.deg2rad(ALTITUDE))
    d = light - flat
    dark = d < 0
    rgba = np.zeros(light.shape + (4,))
    rgba[..., :3] = np.where(dark, 0.0, 1.0)[..., None]
    rgba[..., 3] = np.where(dark, shadow * np.clip(-d / flat, 0, 1),
                            highlight * np.clip(d / (1 - flat), 0, 1))
    rgba[ocean, 3] = 0.0
    return ax.imshow(rgba, extent=extent, origin="upper", interpolation="bilinear",
                     aspect=ax.get_aspect(), zorder=zorder)
