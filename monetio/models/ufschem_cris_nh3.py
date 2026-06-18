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
    for v in ["dpres", "pressfc", "co", "lat", "lon"]:
        if v not in ds:
            raise KeyError(f"Missing required variable '{v}' in UFS output")

    ak = np.asarray(ds.attrs["ak"],dtype=np.float32)
    bk = np.array(ds.attrs["bk"],dtype=np.float32)

    dp = ds["dpres"].astype(np.float32)        # Pa
    time_dim = dp.dims[0]
    lev_dim = dp.dims[1]
    y_dim = dp.dims[2]
    x_dim = dp.dims[3]

    nlev = dp.sizes[lev_dim]
    time_utc_1_1 = ds["time"].dt.hour.values

    if len(ak) !=nlev + 1 or len(bk) != nlev +1:
        raise ValueError(f"ak/bk length mismatch: len(ak)={len(ak)}, len(bk)={len(bk)}, expected {nlev+1}")
    
    
    
    ps = ds["pressfc"].astype(np.float32)      # Pa
    ps_np = ps.data.astype(np.float32, copy=False)
    nh3_ppm = ds["co"].astype(np.float32)     # ppm
    
    ak_da = xr.DataArray(ak, dims=('ilev',),coords={'ilev':np.arange(len(ak))})
    bk_da = xr.DataArray(bk, dims=('ilev',),coords={'ilev':np.arange(len(bk))})


    # Pressure at interfaces (Pa)
    #preslev = ak[None, :, None, None] + bk[None, :, None, None] * ps[:, None, :, :]
    ps_expanded = ps.expand_dims(dim={'ilev': ak_da['ilev']})
    preslev = ak_da + bk_da*ps_expanded
    
    preslev_np = (ak.astype(np.float32)[None, :, None, None]
            + bk.astype(np.float32)[None, :, None, None] * ps_np[:, None, :, :])

    p_top = preslev_np[:, :-1, :, :]
    p_bot = preslev_np[:, 1:, :, :]
    presmid_np = (p_bot - p_top) / np.log(p_bot / p_top)
    # Mid-layer pressure (Pa)
    presmid = dp / (np.log(preslev[:, 1:, :, :]) - np.log(preslev[:, :-1, :, :]))

    # Air column per layer : mol/m2
    # dp/g gives kg/m2, divide by kg/mol -> mol/m2
    #airmass = (dp / grav) /mwtair
    airmass = (dp.data.astype(np.float32, copy=False) / np.float32(grav)) / np.float32(mwtair)

    # NO2 layer column (mol/m2)
    nh3layer = nh3_ppm * mixing_ratio_factor * airmass
    nh3layer_ppb = nh3_ppm*1000

    lev_dim = ds["dpres"].dims[1]

    nh3_layer_da = xr.DataArray(
        nh3layer,
        dims=ds["dpres"].dims,
        coords=ds["dpres"].coords,
        name="nh3_layer",
        attrs={"units": "mol m-2"},
    )

    pres_mid_da = xr.DataArray(
        presmid_np.astype(np.float32, copy=False),
        dims=(time_dim,lev_dim, y_dim, x_dim),
        coords={time_dim: ds[time_dim],
            lev_dim: ds[lev_dim],
            y_dim: ds[y_dim],
            x_dim: ds[x_dim],},
        attrs={"units": "Pa"}
    )

    nh3layer_ppb_da = xr.DataArray(
        nh3layer_ppb,
        dims=ds["dpres"].dims,
        coords=ds["dpres"].coords,
        name="nh3_layer_ppb",
        attrs={"units": "ppb"},
    )
    
    dp_da = xr.DataArray(
        dp,
        dims=ds["dpres"].dims,
        coords=ds["dpres"].coords,
        name="dpres",
        attrs={"units": "pa"},
    )
    nh3_total = nh3_layer_da.sum(dim=lev_dim, skipna=True)
    nh3_total.name = "nh3_totalcolumn_model"
    nh3_total.attrs.update(long_name="UFS-Chem NH3 total column", units="mol m-2")

    time_dim = ds["time"].dims[0]
    out = xr.Dataset(
        data_vars={"nh3_totalcolumn_model": nh3_total,
            "time_utc_hour": (time_dim, ds["time"].dt.hour.values),
            },
        coords=dict(
            time=ds["time"],
            latitude=(ds["lat"].dims, ds["lat"].values),
            longitude=(ds["lon"].dims, ds["lon"].values),
        ),
        attrs=dict(source="UFS-Chem"),
    )

    if keep_layers:
        out["nh3_layer"] = nh3_layer_da
        out["nh3_layer_ppb"] = nh3layer_ppb_da
        out["dpres"] = dp_da
        out["pres_pa_mid"] = pres_mid_da

    ds.close()
    del ds, dp, ps,nh3_ppm, ak, bk, ak_da, bk_da, preslev, presmid, airmass, nh3_layer_da, nh3_total, nh3layer_ppb_da, pres_mid_da, nh3layer 
    return out
