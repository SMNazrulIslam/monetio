# models/ufschem_nh3.py
from glob import glob
import numpy as np
import xarray as xr

grav = 9.80665         # m/s2
avogan = 6.02214076e23 # molec/mol
# mixing ratio conversion:
mixing_ratio_factor = 1e-6
# ==========================================================
# CONSTANTS
# ==========================================================
grav = 9.80665 # m s-2
mwtair = 28.97e-3 # kg mol-1

def open_ufschem_nh3(files: str | list[str], keep_layers: bool = True) -> xr.Dataset:
    flist = sorted(glob(files)) if isinstance(files, str) else list(files)
    if not flist:
        raise FileNotFoundError(f"No UFS files matched: {files}")

    ds = xr.open_mfdataset(
        flist,
        combine="by_coords",
        decode_times=True,
        data_vars="minimal",
        coords="minimal",
        compat="override",
    )

    # Required variables
    for v in ["dpres", "pressfc", "nh3", "lat", "lon"]:
        if v not in ds:
            raise KeyError(f"Missing required variable '{v}' in UFS output")

    ak = np.array(ds.attrs["ak"])
    bk = np.array(ds.attrs["bk"])

    dp = ds["dpres"].values        # Pa
    ps = ds["pressfc"].values      # Pa
    no2_ppm = ds["nh3"].values     # ppm

    # Pressure at interfaces (Pa)
    preslev = ak[None, :, None, None] + bk[None, :, None, None] * ps[:, None, :, :]

    # Mid-layer pressure (Pa)
    presmid = dp / (np.log(preslev[:, 1:, :, :]) - np.log(preslev[:, :-1, :, :]))

    # Air column per layer : mol/m2
    # dp/g gives kg/m2, divide by kg/mol -> mol/m2
    airmass = (dp / grav) /mwtair

    # NO2 layer column (mol/m2)
    no2layer = no2_ppm * mixing_ratio_factor * airmass

    lev_dim = ds["dpres"].dims[1]

    no2_layer_da = xr.DataArray(
        no2layer,
        dims=ds["dpres"].dims,
        coords=ds["dpres"].coords,
        name="no2_layer",
        attrs={"units": "mol m-2"},
    )

    pres_mid_da = xr.DataArray(
        presmid,
        dims=ds["dpres"].dims,
        coords=ds["dpres"].coords,
        name="pres_pa_mid",
        attrs={"units": "Pa"},
    )
    
    no2_total = no2_layer_da.sum(dim=lev_dim, skipna=True)
    no2_total.name = "no2_totalcolumn_model"
    no2_total.attrs.update(long_name="UFS-Chem NO2 total column", units="mol m-2")


    out = xr.Dataset(
        data_vars={"no2_totalcolumn_model": no2_total,
            },
        coords=dict(
            time=ds["time"],
            latitude=(ds["lat"].dims, ds["lat"].values),
            longitude=(ds["lon"].dims, ds["lon"].values),
        ),
        attrs=dict(source="UFS-Chem"),
    )

    if keep_layers:
        out["no2_layer"] = no2_layer_da
        out["pres_pa_mid"] = pres_mid_da

    ds.close()
    return out
