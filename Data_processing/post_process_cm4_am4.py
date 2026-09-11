# %%
# AUTHOR: Mareya Saba
# DATE CREATED: 10/09/2026
# LAST EDITED: 10/09/2026
# PURPOSE: Post-process AM4/CM4 diurnal cycle NetCDF files created by functions_cm4_am4_clean.py.
#
# The script:
#   1. Opens one NetCDF produced by full_result()
#   2. Generates the HDR field from var_means_nolst
#   3. Generates the combined HDR + amplitude mask
#   4. Applies that mask to every spatial analysis field
#   5. Saves hdr and mask inside the new NetCDF
#   6. Writes a single "-removed.nc" output file
#
# This replaces the older workflow that generated mask/HDR .npy files and
# applied them separately to individual .npy outputs.

import os
import numpy as np
import xarray as xr

home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/'

def _get_output_info(sky):
    """
    Reproduce the directory and filename tags used by full_result()
    in the CM4/AM4 functions file.
    """

    if sky == 'all':
        ext1 = 'All_sky'
        ext2 = 'rlut'

    elif sky == 'clear':
        ext1 = 'Clear_sky'
        ext2 = 'rlutcs'

    elif sky == 'sfc':
        ext1 = 'Lw_up_SFC'
        ext2 = 'lwup_sfc'

    else:
        raise ValueError(
            "sky must be 'all', 'clear', or 'sfc'."
        )

    return ext1, ext2


def calculate_hdr(var_means_nolst):
    """
    Calculate Harmonic Dominance Ratio (HDR) from the no-LST diurnal means.

    This follows the same method used in the previous generate_mask.py:

        FFT over the diurnal/time dimension
        HDR = first harmonic power / total non-DC fluctuation power

    Parameters
    ----------
    var_means_nolst : xarray.DataArray
        Expected dimensions: ('time_bin', 'lat', 'lon').

    Returns
    -------
    hdr : xarray.DataArray
        2-D HDR field with dimensions ('lat', 'lon').
    """

    required_dims = {'time_bin', 'lat', 'lon'}

    if not required_dims.issubset(set(var_means_nolst.dims)):
        raise ValueError(
            "var_means_nolst must contain dimensions "
            "'time_bin', 'lat', and 'lon'. "
            f"Found: {var_means_nolst.dims}"
        )

    data = var_means_nolst.transpose(
        'time_bin',
        'lat',
        'lon'
    ).values

    time_len, lat_len, lon_len = data.shape

    # Flatten spatial dimensions:
    # (time, lat, lon) -> (n_cells, time)
    data_2d = data.reshape(time_len, -1).T

    # Same FFT/HDR calculation as the old .npy workflow.
    fft_result = np.fft.fft(
        data_2d,
        axis=1
    )

    power_spectrum = np.abs(fft_result) ** 2

    total_fluctuation_power = (
        power_spectrum[:, 1:].sum(axis=1)
    )

    first_harmonic_power = (
        power_spectrum[:, 1]
    )

    with np.errstate(
        divide='ignore',
        invalid='ignore'
    ):

        hdr_flat = np.where(
            total_fluctuation_power > 0,
            first_harmonic_power
            / total_fluctuation_power,
            np.nan
        )

    hdr_2d = hdr_flat.reshape(
        lat_len,
        lon_len
    )

    hdr = xr.DataArray(
        hdr_2d,
        dims=('lat', 'lon'),
        coords={
            'lat': var_means_nolst['lat'],
            'lon': var_means_nolst['lon'],
        },
        name='hdr',
        attrs={
            'long_name':
                'harmonic dominance ratio',
            'description': (
                'First-harmonic FFT power divided by total '
                'non-DC fluctuation power, calculated from '
                'var_means_nolst.'
            ),
            'units': '1',
        }
    )

    return hdr


def generate_mask(
    ds,
    hdr_threshold=0.3,
    amplitude_threshold=1.0
):
    """
    Generate the combined HDR + amplitude mask.

    This reproduces the previous filtering criterion:

        HDR >= 0.3
        amp_nolst >= 1 W m-2

    Parameters
    ----------
    ds : xarray.Dataset
        NetCDF dataset created by full_result().
    hdr_threshold : float
        Minimum accepted HDR. Default = 0.3.
    amplitude_threshold : float
        Minimum accepted no-LST amplitude in W m-2.
        Default = 1.0.

    Returns
    -------
    hdr : xarray.DataArray
        2-D HDR field.
    mask : xarray.DataArray
        Boolean 2-D combined mask.
        True = retain cell.
    """

    required_vars = [
        'var_means_nolst',
        'amp_nolst'
    ]

    missing = [
        name
        for name in required_vars
        if name not in ds
    ]

    if missing:
        raise KeyError(
            "Input dataset is missing variables needed "
            "to generate the mask: "
            + ', '.join(missing)
        )

    hdr = calculate_hdr(
        ds['var_means_nolst']
    )

    hdr_mask = (
        hdr >= hdr_threshold
    )

    amplitude_mask = (
        ds['amp_nolst']
        >= amplitude_threshold
    )

    mask = (
        hdr_mask
        & amplitude_mask
    ).rename('mask')

    mask.attrs = {
        'long_name':
            'combined diurnal-cycle quality mask',
        'description': (
            f'True where HDR >= {hdr_threshold} '
            f'and amp_nolst >= {amplitude_threshold} W m-2. '
            'False cells are removed from spatial '
            'analysis variables.'
        ),
        'hdr_threshold':
            float(hdr_threshold),
        'amplitude_threshold_W_m-2':
            float(amplitude_threshold),
    }

    return hdr, mask


def apply_mask_to_dataset(
    ds,
    mask
):
    """
    Apply a 2-D lat/lon mask to all variables that contain
    both lat and lon.

    Variables without spatial dimensions, such as
    times and times_nolst, are retained unchanged.

    Original variable names are kept.
    """

    ds_removed = ds.copy(
        deep=True
    )

    for var_name in list(
        ds_removed.data_vars
    ):

        da = ds_removed[var_name]

        if (
            'lat' in da.dims
            and 'lon' in da.dims
        ):
            ds_removed[var_name] = (
                da.where(mask)
            )

    return ds_removed


def post_process_cm4_am4(
    model,
    season,
    sky,
    hdr_threshold=0.3,
    amplitude_threshold=1.0,
    save_file=True,
):
    """
    Open an AM4/CM4 full_result() NetCDF file,
    generate the same HDR/amplitude mask used by
    the previous generate_mask.py workflow,
    apply it, and write one "-removed.nc" NetCDF file.

    Parameters
    ----------
    model : str
        'AM4' or 'CM4'
    season : str
        'DJF', 'MAM', 'JJA', or 'SON'
    sky : str
        'all', 'clear', or 'sfc'
    hdr_threshold : float
        HDR cutoff. Default 0.3.
    amplitude_threshold : float
        amp_nolst cutoff in W m-2.
        Default 1.0.
    save_file : bool
        If True, write the filtered NetCDF.

    Returns
    -------
    ds_removed : xarray.Dataset
        Filtered dataset containing the original
        variables plus:
            hdr
            mask
    """

    model_upper = model.upper()

    if model_upper not in (
        'AM4',
        'CM4'
    ):
        raise ValueError(
            "model must be 'AM4' or 'CM4'."
        )

    model_lower = (
        model_upper.lower()
    )

    ext1, ext2 = (
        _get_output_info(sky)
    )

    input_dir = (
        f'{home_dir}/'
        f'CM4_AM4_Output/OLR/'
        f'{ext1}'
    )

    input_file = (
        f'{input_dir}/'
        f'{model_lower}-{ext2}-'
        f'{season}-diurnal.nc'
    )

    output_file = (
        f'{input_dir}/'
        f'{model_lower}-{ext2}-'
        f'{season}-diurnal-removed.nc'
    )

    print(
        '============================================================'
    )

    print(
        f'{model_upper} post-processing'
    )

    print(
        f'Input:  {input_file}'
    )

    print(
        f'Output: {output_file}'
    )

    print(
        f'HDR threshold:       '
        f'{hdr_threshold}'
    )

    print(
        f'Amplitude threshold: '
        f'{amplitude_threshold} W m-2'
    )

    print(
        '============================================================'
    )

    if not os.path.exists(
        input_file
    ):

        raise FileNotFoundError(
            'Input full_result() NetCDF '
            'does not exist:\n'
            f'{input_file}'
        )

    # Load into memory so the input file
    # can be closed before writing.
    with xr.open_dataset(
        input_file
    ) as ds_in:

        ds = ds_in.load()

    print(
        '[post_process_cm4_am4] '
        'Input dataset loaded'
    )

    print(
        f"[post_process_cm4_am4] Grid: "
        f"{ds.sizes.get('lat', '?')} lat x "
        f"{ds.sizes.get('lon', '?')} lon"
    )

    print(
        f"[post_process_cm4_am4] Time bins: "
        f"{ds.sizes.get('time_bin', '?')}"
    )


    # ---------------------------------------------------------
    # Generate HDR and mask
    # ---------------------------------------------------------

    hdr, mask = generate_mask(
        ds,
        hdr_threshold=hdr_threshold,
        amplitude_threshold=amplitude_threshold
    )

    total_cells = mask.size

    retained_cells = int(
        mask.sum().values
    )

    removed_cells = (
        total_cells
        - retained_cells
    )

    retained_pct = (
        100.0
        * retained_cells
        / total_cells
    )

    removed_pct = (
        100.0
        * removed_cells
        / total_cells
    )

    print(
        '[post_process_cm4_am4] '
        'HDR and mask generated'
    )

    print(
        f'[post_process_cm4_am4] '
        f'Retained: '
        f'{retained_cells}/'
        f'{total_cells} cells '
        f'({retained_pct:.2f}%)'
    )

    print(
        f'[post_process_cm4_am4] '
        f'Removed:  '
        f'{removed_cells}/'
        f'{total_cells} cells '
        f'({removed_pct:.2f}%)'
    )


    # ---------------------------------------------------------
    # Apply mask
    # ---------------------------------------------------------

    ds_removed = (
        apply_mask_to_dataset(
            ds,
            mask
        )
    )

    # Add HDR + mask after applying
    # the filter so they remain
    # available over the full grid.
    ds_removed['hdr'] = hdr
    ds_removed['mask'] = mask


    # ---------------------------------------------------------
    # Global metadata
    # ---------------------------------------------------------

    ds_removed.attrs = (
        ds.attrs.copy()
    )

    ds_removed.attrs.update({
        'post_processed':
            'yes',
        'filter':
            'HDR and minimum-amplitude filter',
        'hdr_threshold':
            float(hdr_threshold),
        'amplitude_threshold_W_m-2':
            float(amplitude_threshold),
        'mask_definition': (
            f'HDR >= {hdr_threshold} AND '
            f'amp_nolst >= '
            f'{amplitude_threshold} W m-2'
        ),
        'retained_grid_cells':
            retained_cells,
        'removed_grid_cells':
            removed_cells,
        'retained_fraction':
            retained_cells
            / total_cells,
        'description_removed': (
            'Spatial analysis fields have been '
            'masked using the same HDR + amplitude '
            'criteria previously implemented in '
            'generate_mask.py. Non-spatial time '
            'variables are unchanged. The full-grid '
            'HDR and boolean mask are included in '
            'this file.'
        ),
        'source_file':
            os.path.basename(
                input_file
            ),
    })


    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    if save_file:

        os.makedirs(
            input_dir,
            exist_ok=True
        )

        ds_removed.to_netcdf(
            output_file,
            mode='w'
        )

        print(
            '[post_process_cm4_am4] '
            f'Saved: {output_file}'
        )

    return ds_removed


# %%
# Example:
# Post-process CM4 all-sky OLR, JJA

# ds_removed = post_process_cm4_am4(
#     model='CM4',
#     season='JJA',
#     sky='all',
#     hdr_threshold=0.3,
#     amplitude_threshold=1.0,
#     save_file=True
# )


# %%
# Example:
# Post-process AM4 clear-sky OLR, DJF

# ds_removed = post_process_cm4_am4(
#     model='AM4',
#     season='DJF',
#     sky='clear',
#     hdr_threshold=0.3,
#     amplitude_threshold=1.0,
#     save_file=True
# )
