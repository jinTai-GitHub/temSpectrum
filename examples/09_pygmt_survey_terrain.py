#!/usr/bin/env python
"""PyGMT survey / terrain / selected-station figure (paper version).

(a) full survey area, terrain hillshade built from the station elevations,
    the selected-station box and the selected stations;
(b) local DEM and the selected stations.
The name of the local box is intentionally not written on the figure.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pygmt
import xarray as xr
from pygmt.params import Box, Position
from pyproj import Transformer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--survey", required=True)
    p.add_argument("--t6b", required=True)
    p.add_argument("--terrain", required=True)
    p.add_argument("--origin", nargs=2, type=float, required=True)
    p.add_argument("--bbox", nargs=4, type=float, required=True,
                   metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--easting-offset", type=float, default=536000.0,
                   help="constant easting offset (m) added to the local UTMX column")
    p.add_argument("--northing-offset", type=float, default=-9900.0,
                   help="constant northing offset (m) added to the local UTMY column")
    p.add_argument("--rotation-deg", type=float, default=3.0,
                   help="counter-clockwise rotation (deg) about the survey centroid")
    p.add_argument("--basemap", choices=("coast", "terrain"), default="coast",
                   help="coast: land/water/shorelines; terrain: SRTM earth relief")
    p.add_argument("--relief", choices=("01s", "03s", "15s"), default="03s",
                   help="GMT earth-relief resolution for the terrain basemap")
    p.add_argument("--river", default=r"D:\Documents\codes\octreeEM\experiments\t6b_salinas\tools\salinas_river.geojson",
                   help="optional river GeoJSON; empty hides the river")
    p.add_argument("--roads", default=r"D:\Documents\codes\octreeEM\experiments\t6b_salinas\tools\salinas_roads.geojson",
                   help="optional roads GeoJSON; empty hides roads")
    p.add_argument("--outdir", required=True)
    p.add_argument("--name", default="fig1_survey_terrain_pygmt")
    p.add_argument("--dpi", type=int, default=600)
    return p.parse_args()


def read_terrain(path: Path, origin: tuple[float, float]):
    lines = path.read_text().splitlines()
    if not lines[0].startswith("# vfem-terrain"):
        raise SystemExit(f"{path} is not a vfem-terrain grid")
    nx, ny, x0, y0, dx, dy = lines[1].split()
    nx, ny = int(nx), int(ny)
    x0, y0, dx, dy = float(x0), float(y0), float(dx), float(dy)
    z = np.array([float(v) for v in " ".join(lines[2:]).split()]).reshape(ny, nx)
    x = origin[0] + x0 + dx * (np.arange(nx) + 0.5)
    y = origin[1] + y0 + dy * (np.arange(ny) + 0.5)
    return x, y, -z


def main() -> None:
    args = parse_args()
    survey = pd.read_csv(args.survey)
    t6b = pd.read_csv(args.t6b)
    sel = t6b.iloc[:: max(int(args.stride), 1)].copy()
    xmin, xmax, ymin, ymax = args.bbox
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    pygmt.config(
        FONT="Times-Roman",
        FONT_ANNOT_PRIMARY="11p",
        FONT_LABEL="11p",
        FONT_TITLE="12p",
        FONT_HEADING="12p",
        PS_CHAR_ENCODING="Standard+",
        MAP_FRAME_TYPE="plain",
        MAP_TICK_PEN_PRIMARY="0.4p,black",
        MAP_FRAME_PEN="0.6p,black",
        COLOR_BACKGROUND="white",
        COLOR_NAN="white",
    )

    to_geo = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True)
    theta = np.deg2rad(args.rotation_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cx = float(np.mean(survey["UTMX"].to_numpy(float)))
    cy = float(np.mean(survey["UTMY"].to_numpy(float)))

    def rotate(x, y):
        dx = np.asarray(x, float) - cx
        dy = np.asarray(y, float) - cy
        return cx + dx * cos_t - dy * sin_t, cy + dx * sin_t + dy * cos_t

    x_full, y_full = rotate(survey["UTMX"].to_numpy(float),
                            survey["UTMY"].to_numpy(float))
    x_sel, y_sel = rotate(sel["UTMX"].to_numpy(float),
                          sel["UTMY"].to_numpy(float))
    x_box, y_box = rotate(
        np.array([xmin, xmax, xmax, xmin, xmin], float),
        np.array([ymin, ymin, ymax, ymax, ymin], float),
    )
    lon, lat = to_geo.transform(
        x_full + args.easting_offset,
        y_full + args.northing_offset,
    )
    lon_sel, lat_sel = to_geo.transform(
        x_sel + args.easting_offset,
        y_sel + args.northing_offset,
    )
    lon_box, lat_box = to_geo.transform(
        x_box + args.easting_offset,
        y_box + args.northing_offset,
    )
    pad = 0.008
    full_reg = [float(lon.min() - pad), float(lon.max() + pad),
                float(lat.min() - pad), float(lat.max() + pad)]
    local_reg = [xmin / 1000.0, xmax / 1000.0,
                 ymin / 1000.0, ymax / 1000.0]

    river_segments = []
    river_path = Path(args.river) if args.river else None
    if river_path is not None and river_path.exists():
        data = json.loads(river_path.read_text(encoding="utf-8"))
        for feature in data.get("features", []):
            geom = feature.get("geometry") or {}
            typ = geom.get("type")
            coords = geom.get("coordinates") or []
            if typ == "LineString":
                coords = [coords]
            elif typ != "MultiLineString":
                continue
            for seg in coords:
                arr = np.asarray(seg, dtype=float)
                if arr.ndim == 2 and len(arr) >= 2:
                    river_segments.append(arr)

    road_segments = []
    road_path = Path(args.roads) if args.roads else None
    if road_path is not None and road_path.exists():
        data = json.loads(road_path.read_text(encoding="utf-8"))
        for feature in data.get("features", []):
            geom = feature.get("geometry") or {}
            typ = geom.get("type")
            coords = geom.get("coordinates") or []
            if typ == "LineString":
                coords = [coords]
            elif typ != "MultiLineString":
                continue
            for seg in coords:
                arr = np.asarray(seg, dtype=float)
                if arr.ndim == 2 and len(arr) >= 2:
                    road_segments.append(arr)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        # local DEM
        tx, ty, tz = read_terrain(Path(args.terrain), tuple(args.origin))
        local_grid = td / "local.nc"
        xr.Dataset({"z": (("y", "x"), tz)},
                   coords={"y": ty / 1000.0, "x": tx / 1000.0}).to_netcdf(local_grid)
        local_cpt = td / "local.cpt"
        pygmt.makecpt(cmap="geo", series=[float(np.nanmin(tz)),
                                        float(np.nanmax(tz))], output=local_cpt)

        # no station-elevation raster: PyGMT's built-in SRTM15 relief
        fig = pygmt.Figure()
        w, h = 9.4, 11.5

        # ---- (a) geographic context: coast or PyGMT earth relief ----------
        fig.shift_origin(xshift="3.5c", yshift="3.0c")
        if args.basemap == "terrain":
            fig.grdimage(
                grid=f"@earth_relief_{args.relief}", region=full_reg, projection="M9.0c",
                cmap="geo", shading=True,
                frame=["WSne", "xaf+lLongitude", "yaf+lLatitude"],
            )
            fig.coast(
                region=full_reg, projection="M9.0c",
                water="lightblue@30", shorelines="0.5p,black", frame="none",
            )
        else:
            fig.coast(
                region=full_reg,
                projection="M9.0c",
                land="gray95",
                water="lightblue",
                shorelines="0.5p,black",
                frame=["WSne", "xaf+lLongitude", "yaf+lLatitude"],
            )
        for seg in road_segments:
            fig.plot(x=seg[:, 0], y=seg[:, 1], pen="2.6p,gray35")
            fig.plot(x=seg[:, 0], y=seg[:, 1], pen="1.5p,white")
        for seg in river_segments:
            fig.plot(x=seg[:, 0], y=seg[:, 1], pen="1.2p,royalblue")
        fig.scalebar(length="5k", position=Position("BR", offset=(0.25, 0.55)),
                     label="km", unit=False)
        # Fancy, 1.5 cm wide rose of level 1 with only one label indicating the North direction.
        # Colors of the rose and labels are defined via MAP_DEFAULT_PEN, MAP_TICK_PEN_PRIMARY
        # and FONT_TITLE, respectively.
        # fig.directional_rose(
        #     labels=["", "", "", "N"],
        #     position=Position("TR", offset=(0, "0c")),
        #     box=Box(fill="white@100%", pen="0.4p,black", clearance=0.06, cstype="mapcoords"),
        #     fancy=True,
        # )
        with pygmt.config(
            MAP_DEFAULT_PEN="default,pink",
            MAP_TICK_PEN_PRIMARY="red3",
            FONT_TITLE="50p,Bookman-Light,red3",
        ):
            fig.directional_rose(
                width="1.5c",
                labels=["", "", "", ""],
                position=Position("TR", offset=(0, "0.2c")),
                fancy=True,
            )
        fig.text(text="N", position="TR", offset=("-0.95c", "-0.2c"),
                 font="12p,Times-Roman,red3", justify="MC", no_clip=True)


        fig.plot(x=lon, y=lat, style="c0.020c", fill="black@45", pen=None)
        fig.plot(x=lon_sel, y=lat_sel, style="c0.075c", fill="red",
                 pen="0.15p,black")
        fig.plot(x=lon_box, y=lat_box, pen="1.0p,red")
        fig.text(x=-121.65, y=36.68, text="Salinas",
                 font="11p,Times-Italic,black", justify="LM")
        if river_segments:
            fig.text(x=-121.705, y=36.65, text="Salinas River",
                     font="10.5p,Times-Italic,royalblue", justify="LM")
        fig.text(text="(a)", position="TL", offset=("0.25c", "-0.25c"),
                 font="12p,Times-Bold,black", justify="TL",
                 fill="white@0%", pen="0.2p,black")
        legend_file = td / "legend.txt"
        legend_file.write_text(
            "S 0.12c - 0.5c - 2.6p,gray25 0.55c Major roads\n"
            "S 0.12c - 0.5c - 1.2p,royalblue 0.55c Salinas River\n"
            f"S 0.12c c 0.12c black 0.2p,black 0.55c Survey stations (n={len(survey)})\n"
            f"S 0.12c s 0.12c red 0.2p,black 0.55c Selected stations (n={len(sel)})\n",
            encoding="utf-8",
        )
        fig.legend(
            spec=legend_file,
            position=Position("BL", offset=(0, "0c")),
            box=Box(fill="white@10%", pen="1.0p,black", clearance=0.08),
            line_spacing=1.2,
        )

        # ---- (b) local DEM --------------------------------------------------
        fig.shift_origin(xshift="10.5c")
        fig.grdimage(
            grid=local_grid, region=local_reg, projection="X5.2c/11.5c",
            cmap=local_cpt, shading=False,
            frame=["WSne", "xaf+lEasting (km)", "yaf+lNorthing (km)"],
        )
        fig.grdcontour(grid=local_grid, levels=10, pen="0.18p,gray30")
        fig.plot(
            x=t6b["UTMX"].to_numpy(float) / 1000.0,
            y=t6b["UTMY"].to_numpy(float) / 1000.0,
            style="c0.028c", fill="gray15", pen=None,
        )
        fig.plot(
            x=sel["UTMX"].to_numpy(float) / 1000.0,
            y=sel["UTMY"].to_numpy(float) / 1000.0,
            style="c0.075c", fill="red", pen="0.15p,black",
        )
        with pygmt.config(FONT_ANNOT_PRIMARY="16p", FONT_LABEL="20p"):
            fig.colorbar(
                cmap=local_cpt,
                position=Position("MR", cstype="outside", offset=(0.3, 0)),
                length="6.0c", width="0.25c", orientation="vertical",
                frame="af+lElevation (m)",
            )
        fig.text(text="(b)", position="TL", offset=("0.25c", "-0.25c"),
                 font="12p,Times-Bold,black", justify="TL",
                 fill="white@0%", pen="0.2p,black")

        fig.savefig(outdir / f"{args.name}.png", dpi=args.dpi)
        fig.savefig(outdir / f"{args.name}.pdf")

    print(f"full={len(survey)} t6b={len(t6b)} selected={len(sel)}")
    print(f"offset easting={args.easting_offset:.1f} m  northing={args.northing_offset:.1f} m")
    print(f"rotation={args.rotation_deg:.2f} deg about survey centroid")
    print(f"wrote {outdir / (args.name + '.png')}")
    print(f"wrote {outdir / (args.name + '.pdf')}")


if __name__ == "__main__":
    main()




