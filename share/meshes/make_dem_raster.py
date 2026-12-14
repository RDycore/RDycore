#!/usr/bin/env python3
"""Write a PETSc binary DEM raster for RDycore's -rdy_amr_dem_file option.

Format:
  5 big-endian float64 header values: [ncols, nrows, xlc, ylc, cellsize]
  followed by nrows * ncols big-endian float64 elevations (row-major from ylc).

Supported modes:
  make_dem_raster.py ramp <output.bin>
      Linear ramp z(x, y) = 1.0 * (x / 50.0) over [-1, 51] x [-1, 3].

  make_dem_raster.py bump <output.bin>
      Nonlinear ramp + submerged Gaussian sill over [-1, 51] x [-1, 3]:
      z(x, y) = 0.4 * (x / 50.0) + 0.2 * exp(-((x - 15.0) / 3.5)**2)
      Because z(x, y) is nonlinear, newly bisected vertices take elevations
      that differ from the linear midpoint of their parent edge, exercising
      both RDyAMRSnapToDEM() and the Berger et al. (2011) / Popinet (2011)
      additive water-level volume conservation across AMR adapts.

  make_dem_raster.py exo <input.exo> <cellsize> <output.bin>
      Interpolates the vertex elevations (coordz) of an ExodusII mesh (such as
      Houston1km_with_z.exo, four_mounds_60x24.exo, or Turning_30m_with_z.exo)
      onto a regular DEM grid of spacing <cellsize>.
"""

import math
import struct
import sys


def write_dem(path, xlc, ylc, cellsize, z_rows):
    nrows = len(z_rows)
    ncols = len(z_rows[0])
    header = [float(ncols), float(nrows), float(xlc), float(ylc), float(cellsize)]
    flat = [val for row in z_rows for val in row]
    with open(path, "wb") as f:
        f.write(struct.pack(">5d", *header))
        f.write(struct.pack(f">{len(flat)}d", *flat))
    print(
        f"{path}: {ncols}x{nrows} DEM (cellsize={cellsize} m, "
        f"x=[{xlc}, {xlc + (ncols - 1) * cellsize}], "
        f"y=[{ylc}, {ylc + (nrows - 1) * cellsize}], "
        f"z=[{min(flat):.6g}, {max(flat):.6g}])"
    )


def build_analytic(mode, out_path):
    xlc, ylc = -1.0, -1.0
    cellsize = 0.25
    ncols = int(round(52.0 / cellsize)) + 1
    nrows = int(round(4.0 / cellsize)) + 1
    rows = []
    for j in range(nrows):
        y = ylc + j * cellsize
        row = []
        for i in range(ncols):
            x = xlc + i * cellsize
            xc = max(0.0, min(50.0, x))
            if mode == "ramp":
                z = 1.0 * (xc / 50.0)
            elif mode == "bump":
                z = 0.4 * (xc / 50.0) + 0.2 * math.exp(-(((xc - 15.0) / 3.5) ** 2))
            else:
                raise SystemExit(f"unknown analytic mode: {mode}")
            row.append(z)
        rows.append(row)
    write_dem(out_path, xlc, ylc, cellsize, rows)


def build_from_exo(exo_path, cellsize, out_path):
    from netCDF4 import Dataset
    import numpy as np
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    with Dataset(exo_path) as nc:
        x = np.array(nc.variables["coordx"][:], dtype=float)
        y = np.array(nc.variables["coordy"][:], dtype=float)
        z = (
            np.array(nc.variables["coordz"][:], dtype=float)
            if "coordz" in nc.variables
            else np.zeros_like(x)
        )
    xlc, ylc = float(x.min()), float(y.min())
    ncols = max(2, int(math.ceil((float(x.max()) - xlc) / cellsize)) + 1)
    nrows = max(2, int(math.ceil((float(y.max()) - ylc) / cellsize)) + 1)
    gx = xlc + np.arange(ncols) * cellsize
    gy = ylc + np.arange(nrows) * cellsize
    GX, GY = np.meshgrid(gx, gy)
    pts = np.column_stack([x, y])
    lin = LinearNDInterpolator(pts, z)
    near = NearestNDInterpolator(pts, z)
    GZ = lin(GX, GY)
    mask = np.isnan(GZ)
    if np.any(mask):
        GZ[mask] = near(GX[mask], GY[mask])
    write_dem(out_path, xlc, ylc, cellsize, GZ.tolist())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("ramp", "bump"):
        build_analytic(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "exo":
        build_from_exo(sys.argv[2], float(sys.argv[3]), sys.argv[4])
    else:
        raise SystemExit(__doc__)
