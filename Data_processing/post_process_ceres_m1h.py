# %%
# AUTHOR: Mareya Saba
# DATE CREATED: 10/09/2026
# LAST EDITED: 10/09/2026
# PURPOSE: Post-process CERES M1H diurnal cycle NetCDF files created by functions_ceres_m1h_clean.py.
#
# The script:
#   1. Opens one NetCDF produced by full_result()
#   2. Generates the HDR field from var_means_nolst
#   3. Generates the combined HDR + amplitude mask
#   4. Applies that mask to every spatial analysis field
#   5. Saves hdr and mask inside the new NetCDF
#   6. Writes a single "-removed.nc" output file

import os
import numpy as np
import xarray as xr
import xesmf as xe

home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/'

def _get_output_info(lvl, wave, sky):
    """Reproduce directory and filename tags used by full_result()."""

    if lvl == 'toa':
        if wave == 'lw':
            ext0 = 'OLR'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'olr'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'olr_clr'
            else:
                raise ValueError("For lvl='toa', wave='lw', sky must be 'all' or 'clear'.")

        elif wave == 'sw':
            ext0 = 'OSW'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_sw'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_sw_clr'
            else:
                raise ValueError("For lvl='toa', wave='sw', sky must be 'all' or 'clear'.")

        elif wave == 'wn':
            ext0 = 'Window'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_wn'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_wn_clr'
            else:
                raise ValueError("For lvl='toa', wave='wn', sky must be 'all' or 'clear'.")

        elif wave == 'lw_minus_wn':
            ext0 = 'Window'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_olr_minus_wn'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_olr_minus_wn_clr'
            else:
                raise ValueError("For lvl='toa', wave='lw_minus_wn', sky must be 'all' or 'clear'.")

        else:
            raise ValueError("For lvl='toa', wave must be 'lw', 'sw', 'wn', or 'lw_minus_wn'.")

    elif lvl == 'sfc':
        ext0 = 'Lw_up_SFC'
        ext1 = 'Lw_up_SFC'

        if sky == 'all':
            ext2 = 'lwup_sfc_all'
        elif sky == 'clear':
            ext2 = 'lwup_sfc_clr'
        elif sky == 'pristine':
            ext2 = 'lwup_sfc_pri'
        else:
            raise ValueError("For lvl='sfc', sky must be 'all', 'clear', or 'pristine'.")

    else:
        raise ValueError("lvl must be either 'toa' or 'sfc'.")

    return ext0, ext1, ext2


def calculate_hdr(var_means_nolst):
    """
    Calculate Harmonic Dominance Ratio (HDR) from the no-LST diurnal means.

    This follows generate_mask.py:
        FFT over the diurnal/time dimension
        HDR = first harmonic power / total non-DC fluctuation power
    """

    required_dims = {'time_bin', 'lat', 'lon'}
    if not required_dims.issubset(set(var_means_nolst.dims)):
        raise ValueError(
            "var_means_nolst must contain dimensions 'time_bin', 'lat', and 'lon'. "
            f"Found: {var_means_nolst.dims}"
        )

    data = var_means_nolst.transpose('time_bin', 'lat', 'lon').values
    time_len, lat_len, lon_len = data.shape

    # (time, lat, lon) -> (n_cells, time)
    data_2d = data.reshape(time_len, -1).T

    fft_result = np.fft.fft(data_2d, axis=1)
    power_spectrum = np.abs(fft_result) ** 2

    total_fluctuation_power = power_spectrum[:, 1:].sum(axis=1)
    first_harmonic_power = power_spectrum[:, 1]

    with np.errstate(divide='ignore', invalid='ignore'):
        hdr_flat = np.where(
            total_fluctuation_power > 0,
            first_harmonic_power / total_fluctuation_power,
            np.nan
        )

    hdr_2d = hdr_flat.reshape(lat_len, lon_len)

    return xr.DataArray(
        hdr_2d,
        dims=('lat', 'lon'),
        coords={
            'lat': var_means_nolst['lat'],
            'lon': var_means_nolst['lon'],
        },
        name='hdr',
        attrs={
            'long_name': 'harmonic dominance ratio',
            'description': (
                'First-harmonic FFT power divided by total non-DC fluctuation power, '
                'calculated from var_means_nolst.'
            ),
            'units': '1',
        }
    )


def generate_mask(ds, hdr_threshold=0.3, amplitude_threshold=1.0):
    """
    Generate the same combined mask used by generate_mask.py:
        HDR >= 0.3
        amp_nolst >= 1 W m-2
    """

    required_vars = ['var_means_nolst', 'amp_nolst']
    missing = [name for name in required_vars if name not in ds]
    if missing:
        raise KeyError(
            "Input dataset is missing variables needed to generate the mask: "
            + ', '.join(missing)
        )

    hdr = calculate_hdr(ds['var_means_nolst'])

    hdr_mask = hdr >= hdr_threshold
    amplitude_mask = ds['amp_nolst'] >= amplitude_threshold
    mask = (hdr_mask & amplitude_mask).rename('mask')

    mask.attrs = {
        'long_name': 'combined diurnal-cycle quality mask',
        'description': (
            f'True where HDR >= {hdr_threshold} and amp_nolst >= '
            f'{amplitude_threshold} W m-2.'
        ),
        'hdr_threshold': float(hdr_threshold),
        'amplitude_threshold_W_m-2': float(amplitude_threshold),
    }

    return hdr, mask


def apply_mask_to_dataset(ds, mask):
    """
    Apply the 2-D lat/lon mask to all variables containing lat and lon.

    times and times_nolst are left unchanged.
    """

    ds_removed = ds.copy(deep=True)

    for var_name in list(ds_removed.data_vars):
        da = ds_removed[var_name]
        if 'lat' in da.dims and 'lon' in da.dims:
            ds_removed[var_name] = da.where(mask)

    return ds_removed



def _prepare_global_longitude(ds):
    """
    Convert longitude coordinates to 0-360 and sort them before regridding.

    The CERES full_result() workflow preserves the original data ordering while
    remapping longitude values to -180..180. For xESMF, longitude coordinates
    should be monotonic and consistently paired with the data.
    """

    if 'lon' not in ds.coords:
        raise ValueError("Input dataset does not contain a 'lon' coordinate.")

    lon_0360 = ds['lon'] % 360
    ds = ds.assign_coords(lon=lon_0360)
    ds = ds.sortby('lon')

    return ds


def regrid_ceres_netcdf(
    input_file,
    output_file=None,
    method='bilinear',
    periodic=False,
    save_file=True,
):
    """
    Regrid a combined CERES diurnal-cycle NetCDF file to the AM4/CM4 grid.

    This is the NetCDF equivalent of the original ceres_regridder.ipynb
    workflow, which used xESMF bilinear regridding from the native CERES
    1-degree grid to the GFDL 180 x 288 grid.

    Parameters
    ----------
    input_file : str
        Path to an input CERES NetCDF file. This can be either a normal
        full_result() file or a post-processed '-removed.nc' file.
    output_file : str or None
        Optional explicit output path. If None, a 'Regridded/' directory is
        created beside the input file and '-rg.nc' is appended to the stem.
        Example:
            ceres1hm-olr-...-JJA-diurnal.nc
        becomes:
            Regridded/ceres1hm-olr-...-JJA-diurnal-rg.nc

        Likewise:
            ...-diurnal-removed.nc
        becomes:
            ...-diurnal-removed-rg.nc
    method : str
        xESMF method for ordinary numeric fields. Default: 'bilinear',
        matching ceres_regridder.ipynb.
    periodic : bool
        Passed to xESMF. Default False to match the original notebook.
    save_file : bool
        If True, save the regridded dataset.

    Returns
    -------
    ds_rg : xarray.Dataset
        Regridded dataset on the 180 x 288 AM4/CM4 grid.

    Notes
    -----
    - Every data variable containing both 'lat' and 'lon' is regridded.
    - Non-spatial variables such as 'times' and 'times_nolst' are copied
      unchanged.
    - Boolean 'mask' is regridded with nearest-neighbour rather than bilinear
      interpolation so that it remains a boolean quality mask.
    - Existing variable names, attributes, and the overall dataset structure
      are preserved.
    """

    input_file = os.path.abspath(input_file)

    if not os.path.exists(input_file):
        raise FileNotFoundError(
            f'Input NetCDF file does not exist:\n{input_file}'
        )

    if output_file is None:
        input_dir = os.path.dirname(input_file)
        regridded_dir = os.path.join(input_dir, 'Regridded')
        stem = os.path.splitext(os.path.basename(input_file))[0]
        output_file = os.path.join(
            regridded_dir,
            f'{stem}-rg.nc'
        )
    else:
        output_file = os.path.abspath(output_file)

    print('============================================================')
    print('CERES NetCDF regridding')
    print(f'Input:  {input_file}')
    print(f'Output: {output_file}')
    print(f'Method: {method}')
    print(f'Periodic: {periodic}')
    print('Target grid: 180 lat x 288 lon')
    print('============================================================')

    # Load input into memory so the source file can close before output writing.
    with xr.open_dataset(input_file) as ds_in:
        ds = ds_in.load()

    if 'lat' not in ds.coords or 'lon' not in ds.coords:
        raise ValueError(
            "Input dataset must contain 'lat' and 'lon' coordinates."
        )

    print(
        f"[regrid_ceres_netcdf] Input grid: "
        f"{ds.sizes.get('lat', '?')} lat x "
        f"{ds.sizes.get('lon', '?')} lon"
    )

    # Put input longitude onto a monotonic 0-360 grid before creating xESMF
    # weights. This also keeps the data paired with the corrected coordinates.
    ds_for_rg = _prepare_global_longitude(ds)

    # Exact AM4/CM4 grid used throughout this project.
    target_lat = np.linspace(-89.5, 89.5, 180)
    target_lon = np.linspace(0.625, 359.375, 288)

    grid_out = xr.Dataset(
        coords={
            'lat': ('lat', target_lat),
            'lon': ('lon', target_lon),
        }
    )

    # Regridder for ordinary numeric spatial fields.
    regridder = xe.Regridder(
        ds_for_rg,
        grid_out,
        method,
        periodic=periodic
    )

    # Separate nearest-neighbour regridder only if a boolean mask exists.
    mask_regridder = None
    if 'mask' in ds_for_rg:
        mask_regridder = xe.Regridder(
            ds_for_rg,
            grid_out,
            'nearest_s2d',
            periodic=periodic
        )

    data_vars = {}

    for var_name, da in ds_for_rg.data_vars.items():

        if 'lat' in da.dims and 'lon' in da.dims:

            print(
                f'[regrid_ceres_netcdf] Regridding {var_name} '
                f'{tuple(da.shape)}',
                flush=True
            )

            original_attrs = da.attrs.copy()

            if var_name == 'mask' or da.dtype == bool:
                # xESMF operates numerically; convert back to bool afterward.
                da_rg = mask_regridder(
                    da.astype(np.float32)
                )
                da_rg = (da_rg >= 0.5)
            else:
                da_rg = regridder(da)

            da_rg.attrs = original_attrs
            data_vars[var_name] = da_rg

        else:
            # Keep non-spatial variables unchanged.
            data_vars[var_name] = da.copy(deep=True)

    ds_rg = xr.Dataset(
        data_vars=data_vars,
        coords={
            'lat': (
                'lat',
                target_lat,
                {
                    'standard_name': 'latitude',
                    'long_name': 'latitude',
                    'units': 'degrees_north',
                }
            ),
            'lon': (
                'lon',
                target_lon,
                {
                    'standard_name': 'longitude',
                    'long_name': 'longitude',
                    'units': 'degrees_east',
                }
            ),
        },
        attrs=ds.attrs.copy()
    )

    # Preserve any non-spatial coordinates such as time_bin.
    for coord_name, coord in ds.coords.items():
        if coord_name not in ('lat', 'lon') and coord_name not in ds_rg.coords:
            ds_rg = ds_rg.assign_coords({
                coord_name: coord.copy(deep=True)
            })

    ds_rg.attrs.update({
        'regridded': 'yes',
        'regridding_method': method,
        'regridding_periodic': str(periodic),
        'source_grid': (
            f"{ds.sizes.get('lat', '?')} x "
            f"{ds.sizes.get('lon', '?')}"
        ),
        'target_grid': '180 x 288',
        'target_latitude_range': '-89.5 to 89.5 degrees_north',
        'target_longitude_range': '0.625 to 359.375 degrees_east',
        'regridding_source_file': os.path.basename(input_file),
        'regridding_description': (
            'CERES spatial fields regridded to the GFDL AM4/CM4 180 x 288 '
            'grid using xESMF. Non-spatial variables were retained unchanged.'
        ),
    })

    print(
        f"[regrid_ceres_netcdf] Output grid: "
        f"{ds_rg.sizes.get('lat', '?')} lat x "
        f"{ds_rg.sizes.get('lon', '?')} lon"
    )

    if save_file:
        os.makedirs(
            os.path.dirname(output_file),
            exist_ok=True
        )

        ds_rg.to_netcdf(
            output_file,
            mode='w'
        )

        print(
            f'[regrid_ceres_netcdf] Saved: {output_file}'
        )

    # Clean up xESMF weight files/objects.
    regridder.clean_weight_file()
    if mask_regridder is not None:
        mask_regridder.clean_weight_file()

    return ds_rg


def regrid_ceres_output(
    season,
    lvl,
    wave,
    sky,
    edition='4.1',
    time_freq='1h',
    year_range=(2000, 2014),
    removed=False,
    method='bilinear',
    periodic=False,
    save_file=True,
):
    """
    Convenience wrapper for regridding files produced by full_result() or
    post_process_ceres().

    It constructs the input/output filenames from the same configuration
    arguments used elsewhere in this file.

    Examples
    --------
    Normal file:
        regrid_ceres_output(
            season='JJA', lvl='toa', wave='lw', sky='all',
            edition='4.2', time_freq='1h', year_range=(2000, 2014)
        )

    Removed file:
        regrid_ceres_output(
            season='JJA', lvl='toa', wave='lw', sky='all',
            edition='4.2', time_freq='1h', year_range=(2000, 2014),
            removed=True
        )
    """

    ext0, ext1, ext2 = _get_output_info(
        lvl,
        wave,
        sky
    )

    year_tag = (
        f'{int(year_range[0])}-{int(year_range[1])}'
        if year_range is not None
        else 'all-years'
    )

    file_tag = (
        f'Ed{edition}_{time_freq}_{year_tag}'
    )

    input_dir = (
        f'{home_dir}/CERES_Output/'
        f'{ext0}/{ext1}'
    )

    removed_suffix = (
        '-removed'
        if removed
        else ''
    )

    input_file = (
        f'{input_dir}/'
        f'ceres1hm-{ext2}-{file_tag}-'
        f'{season}-diurnal{removed_suffix}.nc'
    )

    output_dir = os.path.join(
        input_dir,
        'Regridded'
    )

    output_file = (
        f'{output_dir}/'
        f'ceres1hm-{ext2}-{file_tag}-'
        f'{season}-diurnal{removed_suffix}-rg.nc'
    )

    return regrid_ceres_netcdf(
        input_file=input_file,
        output_file=output_file,
        method=method,
        periodic=periodic,
        save_file=save_file,
    )


def post_process_ceres(
    season,
    lvl,
    wave,
    sky,
    edition='4.1',
    time_freq='1h',
    year_range=(2000, 2014),
    hdr_threshold=0.3,
    amplitude_threshold=1.0,
    save_file=True,
):
    """
    Open a full_result() NetCDF file, generate the HDR/amplitude mask,
    apply it to all spatial output fields, and write one -removed.nc file.

    Returns
    -------
    ds_removed : xarray.Dataset
        Filtered dataset, including full-grid 'hdr' and boolean 'mask'.
    """

    ext0, ext1, ext2 = _get_output_info(lvl, wave, sky)

    year_tag = (
        f'{int(year_range[0])}-{int(year_range[1])}'
        if year_range is not None
        else 'all-years'
    )
    file_tag = f'Ed{edition}_{time_freq}_{year_tag}'

    input_dir = f'{home_dir}/CERES_Output/{ext0}/{ext1}'
    input_file = f'{input_dir}/ceres1hm-{ext2}-{file_tag}-{season}-diurnal.nc'
    output_file = f'{input_dir}/ceres1hm-{ext2}-{file_tag}-{season}-diurnal-removed.nc'

    print('============================================================')
    print('CERES post-processing')
    print(f'Input:  {input_file}')
    print(f'Output: {output_file}')
    print(f'HDR threshold:       {hdr_threshold}')
    print(f'Amplitude threshold: {amplitude_threshold} W m-2')
    print('============================================================')

    if not os.path.exists(input_file):
        raise FileNotFoundError(
            f'Input full_result() NetCDF does not exist:\n{input_file}'
        )

    # Load into memory so the source file can close safely before writing.
    with xr.open_dataset(input_file) as ds_in:
        ds = ds_in.load()

    print('[post_process_ceres] Input dataset loaded')
    print(
        f"[post_process_ceres] Grid: {ds.sizes.get('lat', '?')} lat x "
        f"{ds.sizes.get('lon', '?')} lon"
    )
    print(f"[post_process_ceres] Time bins: {ds.sizes.get('time_bin', '?')}")

    hdr, mask = generate_mask(
        ds,
        hdr_threshold=hdr_threshold,
        amplitude_threshold=amplitude_threshold
    )

    total_cells = mask.size
    retained_cells = int(mask.sum().values)
    removed_cells = total_cells - retained_cells
    retained_pct = 100.0 * retained_cells / total_cells
    removed_pct = 100.0 * removed_cells / total_cells

    print('[post_process_ceres] HDR and mask generated')
    print(
        f'[post_process_ceres] Retained: {retained_cells}/{total_cells} '
        f'cells ({retained_pct:.2f}%)'
    )
    print(
        f'[post_process_ceres] Removed:  {removed_cells}/{total_cells} '
        f'cells ({removed_pct:.2f}%)'
    )

    ds_removed = apply_mask_to_dataset(ds, mask)

    # Keep HDR and mask unmasked over the full grid for diagnostics.
    ds_removed['hdr'] = hdr
    ds_removed['mask'] = mask

    ds_removed.attrs = ds.attrs.copy()
    ds_removed.attrs.update({
        'post_processed': 'yes',
        'filter': 'HDR and minimum-amplitude filter',
        'hdr_threshold': float(hdr_threshold),
        'amplitude_threshold_W_m-2': float(amplitude_threshold),
        'mask_definition': (
            f'HDR >= {hdr_threshold} AND '
            f'amp_nolst >= {amplitude_threshold} W m-2'
        ),
        'retained_grid_cells': retained_cells,
        'removed_grid_cells': removed_cells,
        'retained_fraction': retained_cells / total_cells,
        'description_removed': (
            'Spatial analysis fields have been masked using the same HDR + amplitude '
            'criteria previously implemented in generate_mask.py. Non-spatial time '
            'variables are unchanged. The full-grid HDR and boolean mask are included.'
        ),
        'source_file': os.path.basename(input_file),
    })

    if save_file:
        os.makedirs(input_dir, exist_ok=True)
        ds_removed.to_netcdf(output_file, mode='w')
        print(f'[post_process_ceres] Saved: {output_file}')

    return ds_removed



# %%
# Example: post-process CERES all-sky OLR, JJA
#
# ds_removed = post_process_ceres(
#     season='JJA',
#     lvl='toa',
#     wave='lw',
#     sky='all',
#     edition='4.2',
#     time_freq='1h',
#     year_range=(2000, 2014),
#     hdr_threshold=0.3,
#     amplitude_threshold=1.0,
#     save_file=True
# )


# %%
# Example: regrid the normal combined NetCDF
#
# ds_rg = regrid_ceres_output(
#     season='JJA',
#     lvl='toa',
#     wave='lw',
#     sky='all',
#     edition='4.2',
#     time_freq='1h',
#     year_range=(2000, 2014),
#     removed=False,
#     save_file=True
# )


# %%
# Example: regrid the filtered / removed combined NetCDF
#
# ds_removed_rg = regrid_ceres_output(
#     season='JJA',
#     lvl='toa',
#     wave='lw',
#     sky='all',
#     edition='4.2',
#     time_freq='1h',
#     year_range=(2000, 2014),
#     removed=True,
#     save_file=True
# )


# %%
# Example: regrid any explicitly specified input NetCDF
#
# ds_rg = regrid_ceres_netcdf(
#     input_file='/path/to/input.nc',
#     output_file='/path/to/output-rg.nc',
#     save_file=True
# )
