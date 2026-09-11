#%%
# AUTHOR: Mareya Saba
# DATE CREATED: 10/09/2026
# LAST EDITED: 10/09/2026
# CLEANED FOR: paper_figures_regeneration.ipynb
# PURPOSE: Only functions required to regenerate paper Figure 3

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/'
figure_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/Figures/Paper_figures'

def predicted_diurnal_cycle(times, mean, amplitude, phase):
    """First-harmonic fit to the diurnal cycle."""
    return mean + np.sqrt(2) * amplitude * np.cos(
        (2 * np.pi / 24) * (times - phase)
    )

def load_diurnal_cycle_data(model='AM4', season='JJA'):
    """
    Load the NetCDF outputs needed for Figure 3.

    Uses the new combined NetCDF files produced by full_result().

    Parameters
    ----------
    model : str
        'AM4' or 'CM4'.
    season : str
        'DJF', 'MAM', 'JJA', or 'SON'.

    Returns
    -------
    ds : xarray.Dataset
        All-sky NetCDF dataset, including lat/lon coordinates.
    times : numpy.ndarray
        Non-LST diurnal time bins.
    var_means : numpy.ndarray
        Non-LST mean OLR in each time bin.
    mean : numpy.ndarray
        All-sky seasonal mean OLR.
    amp : numpy.ndarray
        All-sky diurnal amplitude.
    phase : numpy.ndarray
        All-sky diurnal phase.
    lwcre : numpy.ndarray
        LW cloud radiative effect = clear-sky mean - all-sky mean.
    """

    model = model.upper()

    if model not in ('AM4', 'CM4'):
        raise ValueError("model must be 'AM4' or 'CM4'.")

    model_lower = model.lower()

    all_sky_file = (
        f'{home_dir}/CM4_AM4_Output/OLR/All_sky/'
        f'{model_lower}-rlut-{season}-diurnal.nc'
    )

    clear_sky_file = (
        f'{home_dir}/CM4_AM4_Output/OLR/Clear_sky/'
        f'{model_lower}-rlutcs-{season}-diurnal.nc'
    )

    if not os.path.exists(all_sky_file):
        raise FileNotFoundError(
            f'All-sky NetCDF file not found:\n{all_sky_file}'
        )

    if not os.path.exists(clear_sky_file):
        raise FileNotFoundError(
            f'Clear-sky NetCDF file not found:\n{clear_sky_file}'
        )

    # Load all-sky data into memory so the file can be safely closed.
    with xr.open_dataset(all_sky_file) as ds_all:
        ds = ds_all.load()

    with xr.open_dataset(clear_sky_file) as ds_clear:
        mean_cs = ds_clear['mean_nolst'].values.copy()

    times = ds['times_nolst'].values
    var_means = ds['var_means_nolst'].values
    mean = ds['mean_nolst'].values
    amp = ds['amp_nolst'].values
    phase = ds['phase_nolst'].values

    # LW cloud radiative effect
    lwcre = mean_cs - mean

    return ds, times, var_means, mean, amp, phase, lwcre


def _nearest_idx(values, target, wrap=None):
    """Index of the entry in ``values`` closest to ``target``.

    ``wrap`` (e.g. 360) accounts for the longitude convention so that a
    request of -150 matches a 210 grid point.
    """
    values = np.asarray(values, dtype=float)

    if wrap is not None:
        diff = np.abs(
            (values - target + wrap / 2) % wrap - wrap / 2
        )
    else:
        diff = np.abs(values - target)

    return int(diff.argmin())


def _resolve_cell(spec, lats, lons):
    """Turn a {lat, lon} or {lat_idx, lon_idx} specification into indices."""

    if 'lat_idx' in spec:
        lat_idx = int(spec['lat_idx'])
    elif lats is not None:
        lat_idx = _nearest_idx(
            lats,
            spec['lat']
        )
    else:
        raise ValueError(
            "Provide lat_idx, or lat together with ds."
        )

    if 'lon_idx' in spec:
        lon_idx = int(spec['lon_idx'])
    elif lons is not None:
        lon_idx = _nearest_idx(
            lons,
            spec['lon'],
            wrap=360
        )
    else:
        raise ValueError(
            "Provide lon_idx, or lon together with ds."
        )

    return lat_idx, lon_idx


def _plot_cell(
    ax,
    times,
    var_means,
    lat_idx,
    lon_idx,
    lats=None,
    lons=None,
    mean=None,
    amp=None,
    phase=None,
    predicted=False,
    lwcre=None,
    panel_label=None,
    **plot_kwargs
):
    """Plot the diurnal cycle for one grid cell onto ``ax``."""

    plot_kwargs.setdefault(
        'color',
        'black'
    )

    if mean is not None:
        m = float(
            mean[lat_idx, lon_idx]
        )

        ax.axhline(
            m,
            ls='--',
            color='#CC79A7',
            label=fr'$\mu$ = {m:.1f}'
        )

    if mean is not None and amp is not None:
        a = float(
            amp[lat_idx, lon_idx]
        )

        ax.axhline(
            m + a,
            ls='--',
            color='#009E73'
        )

        ax.axhline(
            m - a,
            ls='--',
            color='#009E73',
            label=fr'$\mu \pm \sigma$ ({a:.1f})'
        )

    if phase is not None:
        p = float(
            phase[lat_idx, lon_idx]
        )

        ax.axvline(
            p,
            ls='--',
            color='#D55E00',
            label=fr'$c$ = {p:.1f} h'
        )

    if predicted:
        if (
            mean is None
            or amp is None
            or phase is None
        ):
            raise ValueError(
                "predicted=True needs mean, amp and phase."
            )

        t_fine = np.linspace(
            0,
            24,
            200
        )

        ax.plot(
            t_fine,
            predicted_diurnal_cycle(
                t_fine,
                m,
                a,
                p
            ),
            color='#0072B2',
            label='Harmonic fit'
        )

    if (
        mean is not None
        or amp is not None
        or phase is not None
    ):
        ax.legend(
            fontsize=8
        )

    ax.plot(
        times,
        var_means[:, lat_idx, lon_idx],
        marker='o',
        **plot_kwargs
    )

    ax.set_xlim(
        0,
        24
    )

    ax.set_xticks(
        np.arange(
            0,
            25,
            2
        )
    )

    ax.set_ylim(
        220,
        340
    )

    ax.set_xlabel(
        'Local solar time (h)'
    )

    if (
        lats is not None
        and lons is not None
    ):
        title = (
            f'lat={lats[lat_idx]:.2f}°, '
            f'lon={lons[lon_idx]:.2f}°'
        )
    else:
        title = (
            f'lat_idx={lat_idx}, '
            f'lon_idx={lon_idx}'
        )

    if lwcre is not None:
        title += (
            f'\nLWCRE = '
            f'{float(lwcre[lat_idx, lon_idx]):.1f} '
            r'W m$^{-2}$'
        )

    ax.set_title(
        title,
        loc='center',
        fontsize=9
    )

    if panel_label is not None:
        ax.set_title(
            panel_label,
            loc='left',
            fontweight='bold'
        )

    ax.grid(
        True
    )

    return ax


def plot_diurnal_cycle(
    model='AM4', season='JJA', left=None, right=None, mean=True,
    amp=True, phase=True, predicted=False, lwcre=True, axes=None,
    save_fig=False, fig_ext='pdf', **plot_kwargs
):
    """
    Plot the TOA OLR diurnal cycle for two grid cells.

    Calling this function with no arguments loads the AM4 JJA data and
    plots the default cells at 10N, 0E and 25N, 0E.

    ``left`` and ``right`` are dicts selecting each cell, either by coordinate
    value in degrees (``{'lat': ..., 'lon': ...}``, looked up against
    ``ds['lat']`` / ``ds['lon']``) or by array index
    (``{'lat_idx': ..., 'lon_idx': ...}``).

    Defaults:
        left:  lat=10, lon=0
        right: lat=25, lon=0

    Optional overlays:
            - mean, amp, phase, and lwcre default to the loaded fields. Use False
                to hide an overlay or pass an array to use custom values.
      - predicted=True
    """

    ds, times, var_means, mean_data, amp_data, phase_data, lwcre_data = (
        load_diurnal_cycle_data(model=model, season=season)
    )

    if left is None:
        left = {'lat': 10, 'lon': 0}
    if right is None:
        right = {'lat': 25, 'lon': 0}

    mean = mean_data if mean is True else (None if mean is False else mean)
    amp = amp_data if amp is True else (None if amp is False else amp)
    phase = phase_data if phase is True else (None if phase is False else phase)
    lwcre = lwcre_data if lwcre is True else (None if lwcre is False else lwcre)

    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(9, 3), dpi=200, sharey=True,
                               gridspec_kw={'wspace': 0.08})

    lats = np.asarray(ds['lat'].values)
    lons = np.asarray(ds['lon'].values)

    for ax, spec, label in zip(axes, (left, right), ('(a)', '(b)')):
        lat_idx, lon_idx = _resolve_cell(spec, lats, lons)

        _plot_cell(
            ax, times, var_means, lat_idx, lon_idx, lats, lons,
            mean=mean, amp=amp, phase=phase, predicted=predicted,
            lwcre=lwcre, panel_label=label, **plot_kwargs
        )

    axes[0].set_ylabel(r'TOA OLR Flux (W m$^{-2}$)')
    plt.tight_layout()

    if save_fig:
        os.makedirs(figure_dir, exist_ok=True)
        output_file = f'{figure_dir}/diurnal_cycle_two_examples.{fig_ext}'
        plt.savefig(output_file, bbox_inches='tight', dpi=200)
        print(
            f'Figure saved as: {output_file}'
        )

    return axes
