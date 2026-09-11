#%%
# AUTHOR: Mareya Saba
# DATE CREATED: 11/09/2026
# LAST EDITED: 11/09/2026
# PURPOSE:
#   Self-contained AM4 standalone diurnal-cycle processing script.
#   Combines functions_standalone.py and standalone_post_process.py,
#   with NetCDF-only saving/loading and runnable examples at the end.

import os
import time as t
import cartopy as cp
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import numpy.ma as ma
import pandas as pd
import xarray as xr

# Directory for loading/saving processed standalone output.
# This matches the directory containing the files listed in the prompt.
home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/Standalone_results'

# General helpers

def shift_cmap(cmap, frac):
    """Shift a colormap by a fraction between 0 and 1."""
    N = 256
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)
    name = cmap.name
    x = np.linspace(0, 1, N)
    out = np.roll(x, int(N * frac))
    return mpl.colors.LinearSegmentedColormap.from_list(f'{name}_s', cmap(out))

def find_nearest(array, value):
    array = np.asarray(array)
    return (np.abs(array - value)).argmin()

def _sky_extensions(sky):
    """Return plot label, GFDL variable name, and output subdirectory."""
    if sky == 'all':
        return 'All sky', 'rlut', 'All_sky'
    if sky == 'clear':
        return 'Clear sky', 'rlutcs', 'Clear_sky'
    raise ValueError("Invalid sky. Use 'all' or 'clear'.")

def _output_dir(experiment_group, sky_dir):
    path = os.path.join(home_dir, experiment_group, sky_dir)
    os.makedirs(path, exist_ok=True)
    return path

def _diurnal_nc_path(experiment, ext2, season, experiment_group, sky_dir):
    return os.path.join(home_dir, experiment_group, sky_dir, f'am5-standalone-{experiment}-{ext2}-{season}-diurnal.nc')

def load_standalone_result(experiment, season, sky, experiment_group='pdclim_jja', load=True):
    """
    Load one processed AM4 standalone NetCDF file.
    Example filename:
        am5-standalone-control-rlut-JJA-diurnal.nc
    Returns
    -------
    xarray.Dataset
        Expected variables are mean, amp, phase, times, var_means and
        mean_nolst, amp_nolst, phase_nolst, times_nolst,
        var_means_nolst.
    """
    _, ext2, ext3 = _sky_extensions(sky)
    path = _diurnal_nc_path(experiment, ext2, season, experiment_group, ext3)
    if not os.path.exists(path):
        raise FileNotFoundError(f'Processed NetCDF not found: {path}')
    ds = xr.open_dataset(path)
    if load:
        ds.load()
        ds.close()
    return ds

def _save_standalone_netcdf(
    mean,
    mean_nolst,
    amplitude,
    amplitude_nolst,
    phase,
    phase_nolst,
    times,
    times_nolst,
    var_means,
    var_means_nolst,
    lat_values,
    lon_values,
    season,
    lvl,
    wave,
    sky,
    experiment,
    experiment_group,
    ext2,
    ext3,
):
    """Save all LST and no-LST outputs for one experiment to one NetCDF."""
    times = np.asarray(times, dtype=float)
    times_nolst = np.asarray(times_nolst, dtype=float)
    lat_values = np.asarray(lat_values)
    lon_values = np.asarray(lon_values)
    if len(times) != len(times_nolst):
        raise ValueError('times and times_nolst must have the same number of bins ' 'for the shared time_bin dimension.')
    ntime = len(times)
    ds_out = xr.Dataset(
        data_vars={
            'mean': (
                ('lat', 'lon'), mean,
                {
                    'long_name': 'seasonal mean',
                    'units': 'W m-2',
                    'time_basis': 'LST',
                },
            ),
            'phase': (
                ('lat', 'lon'), phase,
                {
                    'long_name': 'diurnal phase',
                    'units': 'hour',
                    'time_basis': 'LST',
                },
            ),
            'amp': (
                ('lat', 'lon'), amplitude,
                {
                    'long_name': 'diurnal amplitude',
                    'units': 'W m-2',
                    'time_basis': 'LST',
                },
            ),
            'times': (
                ('time_bin',), times,
                {
                    'long_name': 'LST time associated with each diurnal bin',
                    'units': 'hour',
                },
            ),
            'var_means': (
                ('time_bin', 'lat', 'lon'), var_means,
                {
                    'long_name': 'mean value in each LST diurnal bin',
                    'units': 'W m-2',
                },
            ),
            'mean_nolst': (
                ('lat', 'lon'), mean_nolst,
                {
                    'long_name': 'seasonal mean calculated without LST binning',
                    'units': 'W m-2',
                },
            ),
            'phase_nolst': (
                ('lat', 'lon'), phase_nolst,
                {
                    'long_name': 'diurnal phase calculated without LST binning',
                    'units': 'hour',
                },
            ),
            'amp_nolst': (
                ('lat', 'lon'), amplitude_nolst,
                {
                    'long_name': 'diurnal amplitude calculated without LST binning',
                    'units': 'W m-2',
                },
            ),
            'times_nolst': (
                ('time_bin',), times_nolst,
                {
                    'long_name': 'time associated with each non-LST diurnal bin',
                    'units': 'hour',
                },
            ),
            'var_means_nolst': (
                ('time_bin', 'lat', 'lon'), var_means_nolst,
                {
                    'long_name': 'mean value in each non-LST diurnal bin',
                    'units': 'W m-2',
                },
            ),
        },
        coords={
            'time_bin': (
                'time_bin',
                np.arange(ntime),
                {'long_name': 'diurnal time-bin index'},
            ),
            'lat': (
                'lat',
                lat_values,
                {
                    'standard_name': 'latitude',
                    'long_name': 'latitude',
                    'units': 'degrees_north',
                },
            ),
            'lon': (
                'lon',
                lon_values,
                {
                    'standard_name': 'longitude',
                    'long_name': 'longitude',
                    'units': 'degrees_east',
                },
            ),
        },
        attrs={
            'dataset': 'GFDL AM4 standalone offline radiation',
            'experiment': experiment,
            'experiment_group': experiment_group,
            'season': season,
            'level': lvl,
            'wave': wave,
            'sky': sky,
            'variable_tag': ext2,
            'description': (
                'Seasonal AM4 standalone diurnal-cycle analysis produced by '
                'full_result(). Contains LST and no-LST mean, amplitude, phase, '
                'times, and var_means.'
            ),
        },
    )
    output_dir = _output_dir(experiment_group, ext3)
    output_file = os.path.join(output_dir, f'am5-standalone-{experiment}-{ext2}-{season}-diurnal.nc')
    ds_out.to_netcdf(output_file, mode='w')
    print(f'[full_result] Saved NetCDF: {output_file}')
    return output_file

# Core standalone processing functions

def convert_lst_group(ds, season, variable, lat_var_name, lon_var_name):
    start_time = t.time()
    ds_season = ds.sel(time=ds.time.dt.season.isin([season]))
    ds_season = ds_season[variable]
    use_cftime = False
    try:
        datetimeindex = ds_season.indexes['time'].to_datetimeindex()
        ds_season['time'] = datetimeindex
    except (OverflowError, ValueError) as exc:
        print('Warning: Could not convert to pandas datetime64[ns], ' f'keeping cftime objects: {exc}')
        use_cftime = True
    # Reassign longitudes to -180..180, preserving the original data order.
    ds_season = ds_season.assign_coords(
        {lon_var_name: ((ds_season[lon_var_name] + 180) % 360) - 180}
    )
    fin = t.time() - start_time
    print("convert_lst_group: --- %s seconds --- for converting 'time' to " 'datetimeindex, and correcting lons' % fin)
    start_time = t.time()
    if use_cftime:
        # Preserve the behavior of the original script for out-of-range cftime.
        print('Using UTC hour instead of LST due to cftime dates')
        hour_vals = ds_season['time'].dt.hour.values
        time_LST_list = [pd.Timestamp('2000-01-01') + pd.Timedelta(hours=int(h)) for h in hour_vals]
        time_LST_array = np.array(time_LST_list, dtype='datetime64[ns]')
        time_LST_3d = np.broadcast_to(
            time_LST_array[:, np.newaxis, np.newaxis],
            (
                len(ds_season['time']),
                len(ds_season[lat_var_name]),
                len(ds_season[lon_var_name]),
            ),
        )
        ds_season = ds_season.assign_coords(time_LST=(['time', lat_var_name, lon_var_name], time_LST_3d,))
    else:
        time_offset = ds_season[lon_var_name] / 15.0
        time_offset = pd.to_timedelta(time_offset, unit='hours')
        time_offset = time_offset.astype('timedelta64[ns]')
        time_offset_da = xr.DataArray(time_offset, dims=[lon_var_name], coords={lon_var_name: ds_season[lon_var_name]},)
        ds_season['time_LST'] = (ds_season['time'] + time_offset_da.broadcast_like(ds_season))
        time_LST = (ds_season['time_LST'] - ds_season['time_LST'].dt.floor('D')).astype('timedelta64[ns]')
        time_LST = time_LST % np.timedelta64(24, 'h')
        reference_datetime = pd.Timestamp('2000-01-01')
        time_LST = reference_datetime + time_LST
        ds_season = ds_season.assign_coords(time_LST=(['time', lat_var_name, lon_var_name], time_LST.values,))
    fin = t.time() - start_time
    print("convert_lst_group: --- %s seconds --- for adding 'time_LST'" % fin)
    return ds_season

def calculations_noLST(ds_season, lat_num, lon_num, lat_var_name, lon_var_name,):
    var_means = np.zeros((24, lat_num, lon_num))
    times = []
    for i in range(24):
        da_hourly = ds_season.where(ds_season.time.dt.hour == i, drop=True)
        mean_hour = da_hourly.mean(dim=['time'])
        var_means[i] = mean_hour
        if ds_season['time.minute'][0] == 30:
            times.append(i + 0.5)
        else:
            times.append(i)
    mean = np.mean(var_means, axis=0)
    amplitude = np.std(var_means, ddof=1, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        probs = var_means / np.sum(var_means, axis=0)
    probs = np.nan_to_num(probs)
    summ = np.zeros((lat_num, lon_num), dtype=complex)
    for i in range(24):
        y = 2 * np.pi * times[i] / 24
        summ = np.add(summ, probs[i] * np.exp(y * 1j))
    phase = (24 / (2 * np.pi)) * np.angle(summ)
    phase = phase + ds_season[lon_var_name].values * (12 / 180)
    phase[phase < 0] += 24
    phase[phase > 24] -= 24
    return mean, amplitude, phase, times, var_means

def calculations_LST(ds_season, lat_num, lon_num):
    var_means = np.zeros((24, lat_num, lon_num))
    times = []
    for i in range(24):
        da_hourly = ds_season.where(ds_season.time_LST.dt.hour == i, drop=True,)
        mean_hour = da_hourly.mean(dim=['time'])
        var_means[i] = mean_hour
        times.append(i + 0.5)
    mean = np.nanmean(var_means, axis=0)
    print('shape of mean,', np.shape(mean))
    amplitude = np.nanstd(var_means, ddof=1, axis=0)
    print('shape of amplitude,', np.shape(amplitude))
    with np.errstate(divide='ignore', invalid='ignore'):
        probs = var_means / np.nansum(var_means, axis=0)
    print('shape of probs,', np.shape(probs))
    summ = np.zeros((lat_num, lon_num), dtype=complex)
    for i in range(24):
        y = 2 * np.pi * times[i] / 24
        summ = np.add(summ, np.nan_to_num(probs[i]) * np.exp(y * 1j),)
    phase = (24 / (2 * np.pi)) * np.angle(summ)
    phase[phase < 0] += 24
    phase[phase > 24] -= 24
    return mean, amplitude, phase, times, var_means

def seasonal_diurnal_cycle_AP(ds_season, lat_var_name, lon_var_name):
    """Calculate both LST-binned and no-LST diurnal-cycle diagnostics."""
    start_time = t.time()
    lat_num = len(ds_season[lat_var_name].values)
    lon_num = len(ds_season[lon_var_name].values)
    fin = t.time() - start_time
    print('seasonal_diurnal_cycle_AP: --- %s seconds --- for getting ' 'number of lat/lon coords' % fin)
    start_time = t.time()
    (
        mean_nolst,
        amplitude_nolst,
        phase_nolst,
        times_nolst,
        var_means_nolst,
    ) = calculations_noLST(
        ds_season,
        lat_num,
        lon_num,
        lat_var_name,
        lon_var_name,
    )
    fin = t.time() - start_time
    print('seasonal_diurnal_cycle_AP: --- %s seconds --- for running ' 'calculations_noLST' % fin)
    start_time = t.time()
    mean, amplitude, phase, times, var_means = calculations_LST(ds_season, lat_num, lon_num,)
    fin = t.time() - start_time
    print('seasonal_diurnal_cycle_AP: --- %s seconds --- for running ' 'calculations_LST' % fin)
    return (mean, mean_nolst, amplitude, amplitude_nolst, phase, phase_nolst, times, times_nolst, var_means, var_means_nolst,)

# Plotting helpers

def background_plot(
    ax,
    grid=True,
    lon_labels=False,
    lat_labels=False,
    feature_lw=0.4,
    label_font=8,
):
    ax.add_feature(cp.feature.COASTLINE, lw=feature_lw)
    ax.add_feature(cp.feature.BORDERS, lw=0.8 * feature_lw, alpha=0.7,)
    if grid:
        g = ax.gridlines(crs=cp.crs.PlateCarree(), draw_labels=False, linewidth=feature_lw * 0.7, color='black', alpha=0.8, linestyle='--',)
        g.xlocator = mticker.FixedLocator(np.arange(-160, 180, 20))
        g.ylocator = mticker.FixedLocator(np.arange(-80, 100, 20))
        if lon_labels:
            g.bottom_labels = True
            g.xpadding = label_font * 2
        if lat_labels:
            g.left_labels = True
        g.xlabel_style = {'size': label_font, 'color': 'black', 'rotation': 'vertical', 'ha': 'center', 'va': 'center',}
        g.ylabel_style = {'size': label_font, 'color': 'black'}
    return ax

def plot_data(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, data, mask=False, debug=False, **kwargs,):
    if mask:
        data = ma.masked_where(np.isnan(data), data)
    lons, lats = np.meshgrid(np.linspace(lon_min, lon_max, lon_num), np.linspace(lat_min, lat_max, lat_num),)
    if debug:
        for key, value in kwargs.items():
            print(key, value)
    cmap = kwargs.get('cmap', 'jet')
    c_min = kwargs.get('c_min', data.min())
    c_max = kwargs.get('c_max', data.max())
    norm = mpl.colors.Normalize(vmin=c_min, vmax=c_max)
    return ax.pcolormesh(lons, lats, data, cmap=cmap, norm=norm)

def plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, data, var, mask=False, debug=False, **kwargs,):
    if mask:
        data = ma.masked_where(np.isnan(data), data)
    lons, lats = np.meshgrid(np.linspace(lon_min, lon_max, lon_num), np.linspace(lat_min, lat_max, lat_num),)
    if debug:
        for key, value in kwargs.items():
            print(key, value)
    if var == 'phase':
        bounds = np.arange(0, 25, 1)
    elif var == 'amp':
        bounds = np.arange(0, 26, 1)
    elif var == 'amp_clr':
        bounds = np.arange(0, 3.2, 0.2)
    elif var == 'mean':
        bounds = np.arange(100, 350, 10)
    else:
        raise ValueError("var must be 'phase', 'amp', 'amp_clr', or 'mean'.")
    if var == 'mean':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='both')
    elif var in ('amp', 'amp_clr'):
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
    else:
        cmap = shift_cmap(plt.cm.hsv, 0.5)
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    return ax.pcolormesh(lons, lats, data, cmap=cmap, norm=norm)

def plot_data_r_sq(lat_num, lon_num, ax, data, debug=False, **kwargs):
    data = ma.masked_where(np.isnan(data), data)
    lons, lats = np.meshgrid(np.linspace(0.625, 359.375, lon_num), np.linspace(-89.5, 89.5, lat_num),)
    if debug:
        for key, value in kwargs.items():
            print(key, value)
    cmap = kwargs.get('cmap', 'jet')
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    return ax.pcolormesh(lons, lats, data, cmap=cmap, norm=norm)

def _plot_result_maps(
    mean,
    amplitude,
    phase,
    phase_nolst,
    lat_values,
    lon_values,
    season,
    ext1,
    experiment,
    ext2,
    ext3,
    experiment_group,
    mask_amp=True,
    save_fig=False,
):
    """Plot the same four diagnostics as the original full_result()."""
    lat_num = len(lat_values)
    lon_num = len(lon_values)
    lat_min = float(np.nanmin(lat_values))
    lat_max = float(np.nanmax(lat_values))
    lon_min = float(np.nanmin(lon_values))
    lon_max = float(np.nanmax(lon_values))
    amplitude_plot = amplitude.copy()
    phase_plot = phase.copy()
    phase_nolst_plot = phase_nolst.copy()
    if mask_amp:
        mask = amplitude < 1
        amplitude_plot[mask] = np.nan
        phase_plot[mask] = np.nan
        phase_nolst_plot[mask] = np.nan
    fig, ax = plt.subplots(dpi=200, figsize=(7, 6), subplot_kw={'projection': cp.crs.PlateCarree()},)
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, mean, var='mean')
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('Wm$^{-2}$', fontsize=12)
    plt.title(f'{experiment.capitalize()} ({season}, {ext1})')
    if save_fig:
        figure_dir = os.path.join(home_dir, experiment_group, ext3, 'Figures')
        os.makedirs(figure_dir, exist_ok=True)
        fig.savefig(os.path.join(figure_dir, f'am5-standalone-mean-{experiment}-{ext2}-{season}.png',), bbox_inches='tight',)
    plt.show()
    fig, ax = plt.subplots(dpi=200, figsize=(7, 6), subplot_kw={'projection': cp.crs.PlateCarree()},)
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, amplitude_plot, var='amp')
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('Wm$^{-2}$', fontsize=12)
    plt.title(f'{experiment.capitalize()} ({season}, {ext1})')
    if save_fig:
        figure_dir = os.path.join(home_dir, experiment_group, ext3, 'Figures')
        os.makedirs(figure_dir, exist_ok=True)
        suffix = 'amp-mask' if mask_amp else 'amp'
        fig.savefig(os.path.join(figure_dir, f'am5-standalone-{suffix}-{experiment}-{ext2}-{season}.png',), bbox_inches='tight',)
    plt.show()
    fig, ax = plt.subplots(dpi=200, figsize=(7, 6), subplot_kw={'projection': cp.crs.PlateCarree()},)
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, phase_plot, var='phase')
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('h', fontsize=12)
    plt.title(f'{experiment.capitalize()} ({season}, {ext1}) (not continuous)')
    plt.show()
    fig, ax = plt.subplots(dpi=200, figsize=(7, 6), subplot_kw={'projection': cp.crs.PlateCarree()},)
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, phase_nolst_plot, var='phase')
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('h', fontsize=12)
    plt.title(f'{experiment.capitalize()} ({season}, {ext1})')
    if save_fig:
        figure_dir = os.path.join(home_dir, experiment_group, ext3, 'Figures')
        os.makedirs(figure_dir, exist_ok=True)
        suffix = 'phase-mask' if mask_amp else 'phase'
        fig.savefig(os.path.join(figure_dir, f'am5-standalone-{suffix}-{experiment}-{ext2}-{season}.png',), bbox_inches='tight',)
    plt.show()

# Main full processing function

def full_result(
    ds,
    season,
    lvl,
    wave,
    sky,
    experiment,
    experiment_group,
    mask_amp=True,
    save_fig=False,
    save_files=True,
):
    """
    Run the full AM4 standalone seasonal diurnal-cycle analysis.
    When save_files=True, all ten arrays formerly written as separate .npy
    files are saved together in one NetCDF file:
        am5-standalone-{experiment}-{variable}-{season}-diurnal.nc
    Returns
    -------
    mean, amplitude, phase, times, var_means
        Same return signature as the original function (LST-binned fields).
    """
    valid_experiments = {'control', 'dailyTs', 'dailyTa', 'dailyWV', 'dailyALL'}
    if experiment not in valid_experiments:
        raise ValueError('Invalid experiment. Use one of: control, dailyTs, dailyTa, ' 'dailyWV, dailyALL.')
    lat_var_name = 'lat'
    lon_var_name = 'lon'
    if lvl != 'toa':
        raise ValueError("Invalid lvl. Only 'toa' is supported.")
    if wave == 'lw':
        ext1, ext2, ext3 = _sky_extensions(sky)
    elif wave == 'sw':
        if sky == 'all':
            ext1, ext2, ext3 = 'All sky', 'rsut', 'All_sky'
        elif sky == 'clear':
            ext1, ext2, ext3 = 'Clear sky', 'rsutcs', 'Clear_sky'
        else:
            raise ValueError("Invalid sky. Use 'all' or 'clear'.")
    else:
        raise ValueError("Invalid wave. Use 'lw' or 'sw'.")
    ds_season = convert_lst_group(ds, season, ext2, lat_var_name, lon_var_name,)
    (
        mean,
        mean_nolst,
        amplitude,
        amplitude_nolst,
        phase,
        phase_nolst,
        times,
        times_nolst,
        var_means,
        var_means_nolst,
    ) = seasonal_diurnal_cycle_AP(
        ds_season,
        lat_var_name,
        lon_var_name,
    )
    # Use the coordinates associated with the processed arrays.
    lat_values = ds_season[lat_var_name].values
    lon_values = ds_season[lon_var_name].values
    _plot_result_maps(
        mean,
        amplitude,
        phase,
        phase_nolst,
        lat_values,
        lon_values,
        season,
        ext1,
        experiment,
        ext2,
        ext3,
        experiment_group,
        mask_amp=mask_amp,
        save_fig=save_fig,
    )
    if save_files:
        _save_standalone_netcdf(
            mean=mean,
            mean_nolst=mean_nolst,
            amplitude=amplitude,
            amplitude_nolst=amplitude_nolst,
            phase=phase,
            phase_nolst=phase_nolst,
            times=times,
            times_nolst=times_nolst,
            var_means=var_means,
            var_means_nolst=var_means_nolst,
            lat_values=lat_values,
            lon_values=lon_values,
            season=season,
            lvl=lvl,
            wave=wave,
            sky=sky,
            experiment=experiment,
            experiment_group=experiment_group,
            ext2=ext2,
            ext3=ext3,
        )
    return mean, amplitude, phase, times, var_means

# Replot from saved NetCDF

def just_create_plots(
    experiment,
    season,
    sky,
    experiment_group='pdclim_jja',
    mask_amp=False,
    save=False,
):
    """Recreate mean/amplitude/phase maps from a saved standalone NetCDF."""
    ext1, ext2, ext3 = _sky_extensions(sky)
    ds_saved = load_standalone_result(experiment=experiment, season=season, sky=sky, experiment_group=experiment_group,)
    required = ['mean', 'amp', 'phase', 'phase_nolst']
    missing = [name for name in required if name not in ds_saved]
    if missing:
        raise KeyError(f'Missing variables in saved NetCDF: {missing}. ' f'Available: {list(ds_saved.data_vars)}')
    _plot_result_maps(
        ds_saved['mean'].values,
        ds_saved['amp'].values,
        ds_saved['phase'].values,
        ds_saved['phase_nolst'].values,
        ds_saved['lat'].values,
        ds_saved['lon'].values,
        season,
        ext1,
        experiment,
        ext2,
        ext3,
        experiment_group,
        mask_amp=mask_amp,
        save_fig=save,
    )

# Harmonic-fit helpers retained from functions_standalone.py

def predicted_diurnal_cycle(times, mean, amplitude, phase):
    return mean + np.sqrt(2) * amplitude * np.cos((2 * np.pi / 24) * (times - phase))

def r_squared(lat_num, lon_num, mean, amplitude, phase, times, var_means):
    ntime = len(times)
    times_big = np.zeros((ntime, lat_num, lon_num))
    for i in range(ntime):
        times_big[i] = np.full((lat_num, lon_num), times[i])
    predict = predicted_diurnal_cycle(times_big, mean, amplitude, phase,)
    R_sq = np.zeros((lat_num, lon_num))
    for i in range(lat_num):
        for j in range(lon_num):
            corr_matrix = np.corrcoef(var_means[:, i, j], predict[:, i, j],)
            corr = corr_matrix[0, 1]
            R_sq[i, j] = corr ** 2
    fig, ax = plt.subplots(dpi=200, figsize=(7, 6), subplot_kw={'projection': cp.crs.PlateCarree()},)
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_r_sq(lat_num, lon_num, ax, R_sq)
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('R-sq', fontsize=12)
    plt.show()
    return predict, R_sq

# =============================================================================
# Post-processing: subtract standalone experiments
# (updated version of standalone_post_process.py)

# =============================================================================

def _compute_from_var_means_nolst(var_means, lon_values, times=None):
    """Compute mean, amplitude and phase from 24-hour no-LST var_means."""
    var_means = np.asarray(var_means)
    lon_values = np.asarray(lon_values)
    if var_means.shape[0] != 24:
        raise ValueError('Expected first dimension of var_means to be 24, ' f'got {var_means.shape[0]}')
    if times is None:
        times = np.arange(24, dtype=float) + 0.5
    else:
        times = np.asarray(times, dtype=float)
        if times.shape[0] != 24:
            raise ValueError(f'Expected times length to be 24, got {times.shape[0]}')
    mean = np.mean(var_means, axis=0)
    amplitude = np.std(var_means, ddof=1, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        probs = var_means / np.sum(var_means, axis=0)
    probs = np.nan_to_num(probs)
    lat_num = var_means.shape[1]
    lon_num = var_means.shape[2]
    summ = np.zeros((lat_num, lon_num), dtype=complex)
    for i in range(24):
        y = 2 * np.pi * times[i] / 24
        summ = np.add(summ, probs[i] * np.exp(y * 1j))
    phase = (24 / (2 * np.pi)) * np.angle(summ)
    phase = phase + lon_values * (12 / 180)
    phase[phase < 0] += 24
    phase[phase > 24] -= 24
    return mean, amplitude, phase, times

def _save_difference_netcdf(
    mean_diff,
    amplitude_diff,
    phase_diff,
    times,
    var_means_diff,
    lat_values,
    lon_values,
    first_exp,
    second_exp,
    season,
    sky,
    experiment_group,
    ext2,
    ext3,
):
    """Save a no-LST experiment difference as one diurnal NetCDF file."""
    diff_tag = f'{first_exp}-minus-{second_exp}'
    ds_out = xr.Dataset(
        data_vars={
            'mean_nolst': (
                ('lat', 'lon'),
                mean_diff,
                {
                    'long_name': f'{first_exp} minus {second_exp}: mean',
                    'units': 'W m-2',
                },
            ),
            'amp_nolst': (
                ('lat', 'lon'),
                amplitude_diff,
                {
                    'long_name': f'{first_exp} minus {second_exp}: amplitude',
                    'units': 'W m-2',
                },
            ),
            'phase_nolst': (
                ('lat', 'lon'),
                phase_diff,
                {
                    'long_name': f'{first_exp} minus {second_exp}: phase',
                    'units': 'hour',
                },
            ),
            'times_nolst': (
                ('time_bin',),
                np.asarray(times, dtype=float),
                {'long_name': 'non-LST diurnal-bin time', 'units': 'hour'},
            ),
            'var_means_nolst': (
                ('time_bin', 'lat', 'lon'),
                var_means_diff,
                {
                    'long_name': f'{first_exp} minus {second_exp}: hourly mean',
                    'units': 'W m-2',
                },
            ),
        },
        coords={
            'time_bin': np.arange(len(times)),
            'lat': (
                'lat',
                np.asarray(lat_values),
                {'units': 'degrees_north'},
            ),
            'lon': (
                'lon',
                np.asarray(lon_values),
                {'units': 'degrees_east'},
            ),
        },
        attrs={
            'dataset': 'GFDL AM4 standalone offline radiation',
            'post_process': 'difference of no-LST diurnal means',
            'first_experiment': first_exp,
            'second_experiment': second_exp,
            'experiment': diff_tag,
            'experiment_group': experiment_group,
            'season': season,
            'sky': sky,
            'variable_tag': ext2,
        },
    )
    output_dir = _output_dir(experiment_group, ext3)
    output_file = os.path.join(output_dir, f'am5-standalone-{diff_tag}-{ext2}-{season}-diurnal.nc',)
    ds_out.to_netcdf(output_file, mode='w')
    print(f'[difference_post_process] Saved NetCDF: {output_file}')
    return output_file

def difference_post_process(first_exp, second_exp, season, sky, experiment_group='pdclim_jja', save_figs=True, save_files=True,):
    """
    Subtract two saved standalone NetCDF runs using var_means_nolst.
    This replaces the old .npy loading/saving workflow. For example, it reads:
        am5-standalone-control-rlut-JJA-diurnal.nc
        am5-standalone-dailyTs-rlut-JJA-diurnal.nc
    and can save:
        am5-standalone-control-minus-dailyTs-rlut-JJA-diurnal.nc
    Returns
    -------
    mean_diff, amplitude_diff, phase_diff, times, var_means_diff
    """
    valid_experiments = {'control', 'dailyTs', 'dailyTa', 'dailyWV', 'dailyALL'}
    if first_exp not in valid_experiments:
        raise ValueError('Invalid first_exp. Use one of: control, dailyTs, dailyTa, ' 'dailyWV, dailyALL.')
    if second_exp not in valid_experiments:
        raise ValueError('Invalid second_exp. Use one of: control, dailyTs, dailyTa, ' 'dailyWV, dailyALL.')
    ext1, ext2, ext3 = _sky_extensions(sky)

    ds_first = load_standalone_result(first_exp, season, sky, experiment_group,)
    ds_second = load_standalone_result(second_exp, season, sky, experiment_group,)

    for name in ('var_means_nolst', 'times_nolst'):
        if name not in ds_first:
            raise KeyError(f'{name} not found in {first_exp} NetCDF. ' f'Available variables: {list(ds_first.data_vars)}')
        if name not in ds_second:
            raise KeyError(f'{name} not found in {second_exp} NetCDF. ' f'Available variables: {list(ds_second.data_vars)}')
        
    # xarray aligns by named coordinates before subtraction.
    first_da, second_da = xr.align(
        ds_first['var_means_nolst'],
        ds_second['var_means_nolst'],
        join='exact',
    )
    
    var_means_diff = (first_da - second_da).values
    times_first = ds_first['times_nolst'].values
    times_second = ds_second['times_nolst'].values
    if not np.allclose(times_first, times_second, equal_nan=True):
        raise ValueError(f'times_nolst differs between {first_exp} and {second_exp}.')
    lat_values = ds_first['lat'].values
    lon_values = ds_first['lon'].values
    mean_diff, amplitude_diff, phase_diff, times = (_compute_from_var_means_nolst(var_means_diff, lon_values, times=times_first,))
    lat_num = len(lat_values)
    lon_num = len(lon_values)
    lat_min = float(np.nanmin(lat_values))
    lat_max = float(np.nanmax(lat_values))
    lon_min = float(np.nanmin(lon_values))
    lon_max = float(np.nanmax(lon_values))

    fig_mean, ax = plt.subplots(dpi=200, figsize=(7, 6), subplot_kw={'projection': cp.crs.PlateCarree()},)
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, mean_diff, var='mean')
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('Wm$^{-2}$', fontsize=12)
    plt.title(f'{first_exp} minus {second_exp} ({season}, {ext1})')

    fig_amp, ax = plt.subplots(dpi=200, figsize=(7, 6), subplot_kw={'projection': cp.crs.PlateCarree()},)
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, amplitude_diff, var='amp')
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('Wm$^{-2}$', fontsize=12)
    plt.title(f'{first_exp} minus {second_exp} ({season}, {ext1})')

    fig_phase, ax = plt.subplots(dpi=200, figsize=(7, 6), subplot_kw={'projection': cp.crs.PlateCarree()},)
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, phase_diff, var='phase')
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('h', fontsize=12)
    plt.title(f'{first_exp} minus {second_exp} ({season}, {ext1})')

    diff_tag = f'{first_exp}-minus-{second_exp}'
    if save_figs:
        figure_dir = os.path.join(home_dir, experiment_group, ext3, 'Figures')
        os.makedirs(figure_dir, exist_ok=True)
        fig_mean.savefig(os.path.join(figure_dir, f'am5-standalone-mean-nolst-{diff_tag}-{ext2}-{season}.png',), bbox_inches='tight',)
        fig_amp.savefig(os.path.join(figure_dir, f'am5-standalone-amp-nolst-{diff_tag}-{ext2}-{season}.png',), bbox_inches='tight',)
        fig_phase.savefig(os.path.join(figure_dir, f'am5-standalone-phase-nolst-{diff_tag}-{ext2}-{season}.png',), bbox_inches='tight',)

    plt.show()

    if save_files:
        _save_difference_netcdf(
            mean_diff=mean_diff,
            amplitude_diff=amplitude_diff,
            phase_diff=phase_diff,
            times=times,
            var_means_diff=var_means_diff,
            lat_values=lat_values,
            lon_values=lon_values,
            first_exp=first_exp,
            second_exp=second_exp,
            season=season,
            sky=sky,
            experiment_group=experiment_group,
            ext2=ext2,
            ext3=ext3,
        )
    return mean_diff, amplitude_diff, phase_diff, times, var_means_diff

#%%
########################################
# RUNNABLE EXAMPLES
########################################

# First, open the standalone AM4 experiments

# Directory definitions (update these paths as needed)
control_dir = '/archive/Mareya.Saba/Standalone_output_new/offline_radiation'
experiment_dir_dailyTs = '/archive/Mareya.Saba/Standalone_output_new/offline_radiation_MS_dailyTs_pdclim'
experiment_dir_dailyTa = '/archive/Mareya.Saba/Standalone_output_new/offline_radiation_MS_dailyTa_pdclim'
experiment_dir_dailyWV = '/archive/Mareya.Saba/Standalone_output_new/offline_radiation_MS_dailyWV_pdclim'
experiment_dir_dailyALL = '/archive/Mareya.Saba/Standalone_output_new/offline_radiation_MS_dailyALL_pdclim'

# Uncomment only the run(s) you need.
# ds_ctl = xr.open_dataset(f'{control_dir}/00030101.rad_fluxes.timefix.nc')
# ds_dailyta = xr.open_dataset(f'{experiment_dir_dailyTa}/00030601.rad_fluxes.timefix.nc')
# ds_dailyts = xr.open_dataset(f'{experiment_dir_dailyTs}/00030601.rad_fluxes.timefix.nc')
# ds_dailywv = xr.open_dataset(f'{experiment_dir_dailyWV}/00030601.rad_fluxes.timefix.nc')
ds_dailyall = xr.open_dataset(f'{experiment_dir_dailyALL}/00030601.rad_fluxes.timefix.nc')

sky = 'all'
experiment = 'dailyALL'
experiment_group = 'pdclim_jja'

mean, amplitude, phase, times, var_means = full_result(
    ds_dailyall,
    season,
    lvl,
    wave,
    sky,
    experiment,
    experiment_group,
    mask_amp=False,
    save_fig=False,
    save_files=True,)

# Output should be:
# /archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/Standalone_results/pdclim_jja/All_sky/am5-standalone-dailyALL-rlut-JJA-diurnal.nc

#%%
# Example 3: Load an already processed run from netCDF

ds_control_saved = load_standalone_result(
    experiment='control',
    season='JJA',
    sky='all',
    experiment_group='pdclim_jja',)

var_means_ctl = ds_control_saved['var_means_nolst'].values
times_ctl = ds_control_saved['times_nolst'].values
print(ds_control_saved)

#%%
# Example 4: Control minus dailyTs (contribution of daily temperature) using the saved NetCDF files

mean_diff, amplitude_diff, phase_diff, times_diff, var_means_diff = (
    difference_post_process(
        first_exp='control',
        second_exp='dailyTs',
        season='JJA',
        sky='all',
        experiment_group='pdclim_jja',
        save_figs=False,
        save_files=True))

# Output should be:
# /archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/Standalone_results/pdclim_jja/All_sky/am5-standalone-control-minus-dailyTs-rlut-JJA-diurnal.nc

#%%
# Example 5: clear-sky difference
mean_diff, amplitude_diff, phase_diff, times_diff, var_means_diff = (
    difference_post_process(
        first_exp='control',
        second_exp='dailyTs',
        season='JJA',
        sky='clear',
        experiment_group='pdclim_jja',
        save_figs=False,
        save_files=True))

#%% 
# Example 6: replot a saved processed experiment

just_create_plots(
    experiment='control',
    season='JJA',
    sky='all',
    experiment_group='pdclim_jja',
    mask_amp=False,
    save=False)
