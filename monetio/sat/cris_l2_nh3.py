# sat/cris_l2_nh3.py
from __future__ import annotations

from glob import glob
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset
import gc



def _decode_str_array(a) -> np.ndarray:
    """
    Decode netCDF string/char arrays into a numpy array of Python strings.
    Handles: bytes arrays, char arrays, object arrays.
    """
    a = np.asarray(a)

    # netCDF4 sometimes returns numpy bytes_ or object
    if a.dtype.kind in ("S", "O"):
        return np.array([x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in a.ravel()]).reshape(a.shape)

    # char array: (..., strlen) -> join along last axis
    if a.dtype.kind == "U":
        return a
    if a.dtype.kind == "i" or a.dtype.kind == "u":
        # unlikely for time
        return a.astype(str)

    # char arrays often appear as dtype('S1')
    if a.dtype.kind == "S" and a.ndim >= 1 and a.dtype.itemsize == 1:
        # join last dimension
        return np.apply_along_axis(lambda row: b"".join(row).decode(errors="ignore"), -1, a)

    return a.astype(str)
def _parse_time_utc_ccsda(datetime_utc_a):

    arr = np.asarray(datetime_utc_a)

    # expected shape: (time, 6)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"Expected shape (n, 6), got {arr.shape}")

    # replace fill values like -999 with NaN-safe handling
    arr = arr.astype(float)
    arr[arr < 0] = np.nan

    df = pd.DataFrame({
        "year": arr[:, 0],
        "month": arr[:, 1],
        "day": arr[:, 2],
        "hour": arr[:, 3],
        "minute": arr[:, 4],
        "second": arr[:, 5],
    })

    t = pd.to_datetime(df, utc=True, errors="coerce")

    return t.to_numpy(dtype="datetime64[ns]")


def open_cris_l2_nh3(files: str | list[str],control_dict: dict | None = None) -> xr.Dataset:

    """
    Read OMPS-N20 NMNO2 L2 files and return an xarray.Dataset with standardized coords:
      - time (datetime64[ns])
      - latitude, longitude (2D on time,xtrack)
    and a key variable:
      - no2_totalcolumn (molec/cm2) derived from ColumnAmountNO2 (DU)

    Also includes fields needed later for AK/apriori pairing:
      - PressureLevel, NO2_ShapeFactor, AveragingKernel
      - PixelQualityFlags, CloudFraction
    """
    flist = sorted(glob(files)) if isinstance(files, str) else list(files)
    if len(flist) == 0:
        raise FileNotFoundError(f"No CRIS files matched: {files}")

    dsets = []
    for fn in flist:
        with Dataset(fn, mode="r") as f:
            geo = f.groups["geophysical"]

            # Pull arrays
            utc = f.variables["datetime_utc"][:]      # (time, xtrack) strings
            lat = f.variables["latitude"][:]                # (time, xtrack)
            lon = f.variables["longitude"][:]               # (time, xtrack)

            col_nh3 = f.variables["col"][:]  # (time, xtrack) DU #total NH3
            col_dry_air = f.variables["col_dry_air"][:]
            col_nh3_apriori = f.variables["xa"][:]
            ak = f.variables["ak_col"][:]
            pressure = f.variables["pressure"][:]
            pwf_col = f.variables["pwf_col"][:]
            day_night_flag = geo.variables['day_night_flag'][:]
            land_flag = geo.variables['land_flag'][:]

        # time 1D
        time = _parse_time_utc_ccsda(utc)
        #time = utc
        utc_hour = (time.astype("datetime64[h]").astype(int) % 24).astype(np.int16)
        col_nh3 = col_nh3.astype(np.float32,copy=False)
        col_dry_air = col_dry_air.astype(np.float32,copy=False)
        ak  = ak.astype(np.float32,copy=False)
        col_nh3_apriori = col_nh3_apriori.astype(np.float32,copy=False)
        pressure = pressure.astype(np.float32,copy=False)
        pwf_col = pwf_col.astype(np.float32,copy=False)
        lat = lat.astype(np.float32,copy=False)
        lon = lon.astype(np.float32,copy=False)
        day_night_flag = day_night_flag.astype(np.float32,copy=False)
        land_flag = land_flag.astype(np.float32,copy=False)
    
        nh3_positive = col_nh3 > 0
        fill_value = np.nan
        col_nh3 = np.where(nh3_positive, col_nh3, fill_value)

        # Apply day/night filters
        day_land_mask = np.where((day_night_flag == 1) & (land_flag == 1))
        col_nh3 = col_nh3[day_land_mask]
        col_dry_air = col_dry_air[day_land_mask]
        col_nh3_apriori = col_nh3_apriori[day_land_mask]
        pressure = pressure[day_land_mask]
        pwf_col = pwf_col[day_land_mask]
        ak = ak[day_land_mask]
        lat = lat[day_land_mask]
        lon = lon[day_land_mask]
        time = time[day_land_mask]
        utc_hour = utc_hour[day_land_mask]


        ds = xr.Dataset(
            data_vars=dict(
                nh3_totalcolumn=(("time"), col_nh3),
                col_DRY_air=(("time"),col_dry_air),
                nh3_apriori=(("time","layer"),col_nh3_apriori),
                PressureLevel=(("time",  "layer"), pressure),
                PWF_col=(("time", "layer"), pwf_col),
                AveragingKernel=(("time", "layer"), ak),
                utc_hour=(("time"),utc_hour)
            ),
            coords=dict(
                time=(("time",), time),
                latitude=(("time"), lat.astype("float32")),
                longitude=(("time"), lon.astype("float32")),
            ),
            attrs=dict(
                source="TROPESS CrIS-JPSS1 L2 Ammonia for Forward Stream, Summary Product",
            ),
        )


        dsets.append(ds)
        del utc, lat, lon, col_nh3, col_nh3_apriori, ak, pressure, ds, pwf_col, col_dry_air
        gc.collect()

    # concat along time and sort
    out = xr.concat(dsets, dim="time").sortby("time")

    return out
