#%%
# AUTHOR: Mareya Saba
# CLEANED FOR: paper_figures_regeneration.ipynb
# PURPOSE: Only functions required to regenerate paper Figures 8 and 11

import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/'


# Defaults matching the current CERES full_result() NetCDF workflow.
CERES_EDITION = '4.2'
CERES_TIME_FREQ = '1h'
CERES_YEAR_RANGE = (2000, 2014)


def _load_nc_variable(path, variable):
    with xr.open_dataset(path) as ds:
        if variable in ds:
            return ds[variable].values
        removed_name = f'{variable}_removed'
        if removed_name in ds:
            return ds[removed_name].values
        raise KeyError(
            f'Neither "{variable}" nor "{removed_name}" found in {path}. '
            f'Available variables: {list(ds.data_vars)}'
        )


def _cm4_am4_olr_nc(model, sky_dir, ext_var, season, removed=False):
    suffix = '-removed' if removed else ''
    return (
        f'{home_dir}/CM4_AM4_Output/OLR/{sky_dir}/'
        f'{model}-{ext_var}-{season}-diurnal{suffix}.nc'
    )


def _ceres_olr_nc(sky_dir, ext_var, season, removed=False, adj=False):
    base_dir = 'OLR_Adj' if adj else 'OLR'
    base = f'{home_dir}/CERES_Output/{base_dir}/{sky_dir}'

    if adj:
        suffix = '-diurnal-nolst-removed.nc' if removed else '-diurnal-nolst.nc'
        return f'{base}/ceres1hm-{ext_var}-{season}{suffix}'

    year_tag = (
        f'{int(CERES_YEAR_RANGE[0])}-{int(CERES_YEAR_RANGE[1])}'
        if CERES_YEAR_RANGE is not None else 'all-years'
    )
    file_tag = f'Ed{CERES_EDITION}_{CERES_TIME_FREQ}_{year_tag}'
    suffix = '-diurnal-removed.nc' if removed else '-diurnal.nc'
    versioned = f'{base}/ceres1hm-{ext_var}-{file_tag}-{season}{suffix}'
    if os.path.exists(versioned):
        return versioned
    legacy_suffix = '-diurnal-removed.nc' if removed else '-diurnal.nc'
    return f'{base}/ceres1hm-{ext_var}-{season}{legacy_suffix}'


def _load_olr_field(model, sky, season, variable, removed=False, adj_all=False, adj_clr=False):
    model_upper = model.upper()

    if sky == 'all':
        ext1 = 'All_sky'
        ext2_gfdl = 'rlut'
        ext2_ceres = 'olr_adj' if adj_all else 'olr'
        ceres_adj = adj_all
    elif sky == 'clear':
        ext1 = 'Clear_sky'
        ext2_gfdl = 'rlutcs'
        ext2_ceres = 'olr_adj_clr' if adj_clr else 'olr_clr'
        ceres_adj = adj_clr
    else:
        raise ValueError("sky must be 'all' or 'clear'.")

    if model_upper == 'CERES':
        path = _ceres_olr_nc(ext1, ext2_ceres, season, removed=removed, adj=ceres_adj)
    elif model_upper == 'AM4':
        path = _cm4_am4_olr_nc('am4', ext1, ext2_gfdl, season, removed=removed)
    elif model_upper == 'CM4':
        path = _cm4_am4_olr_nc('cm4', ext1, ext2_gfdl, season, removed=removed)
    else:
        raise ValueError("model must be 'CERES', 'AM4', or 'CM4'.")

    return _load_nc_variable(path, variable)


def _load_lwcre(model, season, adj_all=False, adj_clr=False):
    """
    Compute LWCRE as mean_nolst(clear) - mean_nolst(all).
    This matches the CERES treatment already used previously and removes the
    need to load separate CRE .npy files.
    """
    clr = _load_olr_field(model, 'clear', season, 'mean_nolst', removed=False, adj_all=adj_all, adj_clr=adj_clr)
    all_sky = _load_olr_field(model, 'all', season, 'mean_nolst', removed=False, adj_all=adj_all, adj_clr=adj_clr)
    return clr - all_sky

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def calculate_table_new(sky, season, removed=False, adj_all=False, adj_clr=False, lower_lat=-60, upper_lat=60, low_percentile=20, high_percentile=80):
    """
    Calculate average amplitude and phase over land, ocean, and LWCRE thresholds based on percentiles.
    
    Parameters:
    - low_percentile: Percentile threshold for low LWCRE regions (default 20)
    - high_percentile: Percentile threshold for high LWCRE regions (default 80)
    """
    if sky == 'all':
        ext1 = 'All_sky'
        ext2_gfdl = 'rlut'
        ext0 = 'OLR_Adj' if adj_all else 'OLR'
        ext2_ceres = 'olr_adj' if adj_all else 'olr'
    elif sky == 'clear':
        ext1 = 'Clear_sky'
        ext2_gfdl = 'rlutcs'
        ext0 = 'OLR_Adj' if adj_clr else 'OLR'
        ext2_ceres = 'olr_adj_clr' if adj_clr else 'olr_clr'

    if removed == True:
        rem = '-removed'
    elif removed == False:
        rem = ''

    mask_paths={
        'CERES': '/archive/Mareya.Saba/Data/MSci_Saved_Files/CERES_SYN1deg-Month_Terra-Aqua-MODIS_Ed4.1_Subset_200003-202404.nc',
        'AM4': '/home/Veeshan.Narinesingh/atmos.static.nc',
        'CM4': '/home/Veeshan.Narinesingh/atmos.static.nc'}
    results = {}

    for model in ['CERES', 'AM4', 'CM4']:
        # Load mask
        if model == 'CERES':
            ceres_mask = xr.open_dataset(mask_paths[model])
            ceres_mask = ceres_mask['aux_ocean_mon'].mean(dim='time')  # average over time

            # Get indices for the cutoff points
            lower_lat_idx = find_nearest(ceres_mask['lat'].values, lower_lat)
            upper_lat_idx = find_nearest(ceres_mask['lat'].values, upper_lat)

            mask = ceres_mask.values
            # Replace any pixel with greater than 50% land coverage with 1, and anything else will be considered ocean (0)
            mask = np.where(mask > 50, 0., 1.)
            mask[:lower_lat_idx] = np.nan
            mask[upper_lat_idx:] = np.nan

            # Compute area weights
            lat = ceres_mask['lat'].values
            lat_weights = np.cos(np.radians(lat))
            weights = lat_weights[:, None]  # shape (lat, 1) to broadcast to (lat, lon)
            weights = np.where(np.isnan(mask), np.nan, weights)

        elif model == 'AM4' or model == 'CM4':
            model_mask = xr.open_dataset(mask_paths[model])
            model_mask_vals = model_mask['land_mask'].values

            # Get indices for the cutoff points
            lower_lat_idx = find_nearest(model_mask['lat'].values, lower_lat)
            upper_lat_idx = find_nearest(model_mask['lat'].values, upper_lat)

            # Replace any pixel with greater than 50% land coverage with 1, and anything else will be considered ocean
            mask = np.where(model_mask_vals > 0.5, 1., 0.)
            mask[:lower_lat_idx] = np.nan
            mask[upper_lat_idx:] = np.nan

            # Compute area weights
            lat = model_mask['lat'].values
            lat_weights = np.cos(np.radians(lat))
            weights = lat_weights[:, None]  # shape (lat, 1) to broadcast to (lat, lon)
            weights = np.where(np.isnan(mask), np.nan, weights)

        is_land = mask == 1
        is_ocean = mask == 0

        # Load OLR diagnostics from the new NetCDF workflow.
        lwcre = _load_lwcre(model, season, adj_all=adj_all, adj_clr=adj_clr)
        amp = _load_olr_field(model, sky, season, 'amp_nolst', removed=removed, adj_all=adj_all, adj_clr=adj_clr)
        phase = _load_olr_field(model, sky, season, 'phase_nolst', removed=removed, adj_all=adj_all, adj_clr=adj_clr)

        # Calculate percentile thresholds based on LWCRE over land
        lwcre_land = np.where(is_land, lwcre, np.nan)
        valid_lwcre_land = lwcre_land[~np.isnan(lwcre_land)]
        low_threshold = np.percentile(valid_lwcre_land, low_percentile)
        high_threshold = np.percentile(valid_lwcre_land, high_percentile)

        # Apply masks using np.where to preserve shape and convert others to np.nan
        amp_land = np.where(is_land, amp, np.nan)
        phase_land = np.where(is_land, phase, np.nan)

        amp_ocean = np.where(is_ocean, amp, np.nan)
        phase_ocean = np.where(is_ocean, phase, np.nan)

        high_lwcre_land = is_land & (lwcre > high_threshold)
        amp_high_lwcre = np.where(high_lwcre_land, amp, np.nan)
        phase_high_lwcre = np.where(high_lwcre_land, phase, np.nan)
        if model == 'CERES':
            phase_high_lwcre_ceres = phase_high_lwcre
        elif model == 'AM4':
            phase_high_lwcre_am4 = phase_high_lwcre
        elif model == 'CM4':
            phase_high_lwcre_cm4 = phase_high_lwcre

        low_lwcre_land = is_land & (lwcre <= low_threshold)
        amp_low_lwcre = np.where(low_lwcre_land, amp, np.nan)
        phase_low_lwcre = np.where(low_lwcre_land, phase, np.nan)
        if model == 'CERES':
            phase_low_lwcre_ceres = phase_low_lwcre
        elif model == 'AM4':
            phase_low_lwcre_am4 = phase_low_lwcre
        elif model == 'CM4':
            phase_low_lwcre_cm4 = phase_low_lwcre

        high_cell_count = int(np.count_nonzero(high_lwcre_land))
        low_cell_count = int(np.count_nonzero(low_lwcre_land))
        ocean_cell_count = int(np.count_nonzero(~np.isnan(phase_ocean)))
        print(f"\n{model} LWCRE thresholds:")
        print(f"Low threshold ({low_percentile}th percentile): {low_threshold:.2f} W/m²")
        print(f"High threshold ({high_percentile}th percentile): {high_threshold:.2f} W/m²")
        print(f"Ocean grid cells: {ocean_cell_count}")
        print(f"Low-category land grid cells: {low_cell_count}")
        print(f"High-category land grid cells: {high_cell_count}")

        # Function to compute weighted mean
        def weighted_mean(data, weights):
            valid = ~np.isnan(data)
            if np.sum(valid) == 0:
                return np.nan
            weighted_sum = np.sum(data[valid] * weights[valid])
            sum_weights = np.sum(weights[valid])
            return weighted_sum / sum_weights if sum_weights > 0 else np.nan

        results[model] = {
            'amp_land': weighted_mean(amp_land, weights),
            'phase_land': weighted_mean(phase_land, weights),
            'amp_ocean': weighted_mean(amp_ocean, weights),
            'phase_ocean': weighted_mean(phase_ocean, weights),
            'amp_high_lwcre': weighted_mean(amp_high_lwcre, weights),
            'phase_high_lwcre': weighted_mean(phase_high_lwcre, weights),
            'amp_low_lwcre': weighted_mean(amp_low_lwcre, weights),
            'phase_low_lwcre': weighted_mean(phase_low_lwcre, weights),}

    # Print all values and biases
    for model, vals in results.items():
        print(f"\n{model}:")
        for key in vals:
            print(f"  {key.replace('_', ' ').capitalize():<20}: {vals[key]:.2f}")

    for model in ['AM4', 'CM4']:
        print(f"\nBiases ({model} minus CERES):")
        for key in results['CERES']:
            bias = results[model][key] - results['CERES'][key]
            print(f"  {key.replace('_', ' ').capitalize():<20}: {bias:+.2f}")


    return results, is_land, phase_high_lwcre_ceres, phase_high_lwcre_am4, phase_high_lwcre_cm4, phase_low_lwcre_ceres, phase_low_lwcre_am4, phase_low_lwcre_cm4

def polar_plot(sky='all', season='JJA', removed=False, adj_all=False, adj_clr=False, lower_lat=-60, upper_lat=60, low_percentile=20, high_percentile=80, save_fig=False, ext='png', include_ocean_clearsky=True):
    """
    Creates a polar plot with two panels (All-sky and Clear-sky) for a selected season
    of average phase and amplitude over land, ocean, high LWCRE, and low LWCRE
    for CERES, AM4, and CM4.

    This method is kept consistent with calculate_table_new by using percentile-based LWCRE thresholds
    and area-weighted means.

    Notes:
    - Left panel is All-sky; right panel is Clear-sky.
    - The `sky` argument is retained for backward compatibility and is not used to select panels.
    """
    if removed:
        rem = '-removed'
    else:
        rem = ''

    # Define model markers
    marker_styles = {'CERES': 'o', 'AM4': 'P'}

    if season not in ['DJF', 'JJA']:
        raise ValueError("season must be 'DJF' or 'JJA'")

    sky_types = ['all', 'clear']
    fig, axs = plt.subplots(1, 2, subplot_kw={'projection': 'polar'}, figsize=(13, 5), dpi=200)

    for idx, sky_type in enumerate(sky_types):
        results, is_land, phase_high_lwcre_ceres, phase_high_lwcre_am4, phase_high_lwcre_cm4, phase_low_lwcre_ceres, phase_low_lwcre_am4, phase_low_lwcre_cm4 = calculate_table_new(
            sky_type, season, removed, adj_all, adj_clr, lower_lat, upper_lat, low_percentile=low_percentile, high_percentile=high_percentile)

        ax = axs[idx]
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.arange(0, 360, 30), labels=[str(h) for h in range(0, 24, 2)], fontsize=14)
        ax.set_rlabel_position(270)
        sky_title = 'All-sky' if sky_type == 'all' else 'Clear-sky'
        ax.set_title(f"({chr(97+idx)}) {sky_title}", fontsize=14, pad=30)

        for model, marker in marker_styles.items():
            # LAND (green)
            phase_land = results[model]['phase_land'] % 24
            amp_land = results[model]['amp_land']
            theta_land = 2 * np.pi * (phase_land / 24)
            ax.plot(theta_land, amp_land, marker,
                    label=f"{model} Land", color='darkorange', markersize=13,
                    linestyle='None', markeredgecolor='black', markeredgewidth=1)

            # OCEAN (blue): optionally omit ocean points from the clear-sky panel.
            if sky_type == 'all' or include_ocean_clearsky:
                phase_ocean = results[model]['phase_ocean'] % 24
                amp_ocean = results[model]['amp_ocean']
                theta_ocean = 2 * np.pi * (phase_ocean / 24)
                ax.plot(theta_ocean, amp_ocean, marker,
                        label=f"{model} Ocean", color='mediumblue', markersize=13,
                        linestyle='None', markeredgecolor='black', markeredgewidth=1)

            # HIGH LWCRE (red)
            phase_high = results[model]['phase_high_lwcre'] % 24
            amp_high = results[model]['amp_high_lwcre']
            theta_high = 2 * np.pi * (phase_high / 24)
            ax.plot(theta_high, amp_high, marker,
                    label=f"{model} High LWCRE", color='firebrick', markersize=9,
                    linestyle='None', markeredgecolor='black', markeredgewidth=1)

            # LOW LWCRE (purple)
            phase_low = results[model]['phase_low_lwcre'] % 24
            amp_low = results[model]['amp_low_lwcre']
            theta_low = 2 * np.pi * (phase_low / 24)
            ax.plot(theta_low, amp_low, marker,
                    label=f"{model} Low LWCRE", color='steelblue', markersize=9,
                    linestyle='None', markeredgecolor='black', markeredgewidth=1)

        # Auto radial limit
        max_amp = max([
            results[m][k] for m in results for k in ['amp_land', 'amp_ocean', 'amp_high_lwcre', 'amp_low_lwcre']
        ])
        ax.set_rlim(0, 16)
        radial_ticks = np.arange(0, 17, 2)
        radial_labels = [f'{int(tick)}' if (tick % 4 == 0) else '' for tick in radial_ticks]
        ax.set_rgrids(radial_ticks, labels=radial_labels)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.tick_params(axis='both', labelsize=14)  # ← also enlarge radial tick labels
    
    fig.suptitle(rf"Diurnal phase (h, LST) and amplitude (Wm$^{{-2}}$) ({season})", fontsize=16, y=1.0)
    # Use the all-sky handles so the legend retains ocean entries when they
    # are omitted from the clear-sky panel.
    handles, labels = axs[0].get_legend_handles_labels()
    axs[1].legend(handles, labels, loc='upper left', bbox_to_anchor=(1.1, 1.1), fontsize=14)
    #fig.suptitle(r"Diurnal phase (h, LST) and amplitude (Wm$^{-2}$)", fontsize=16, y=1.0)
    plt.tight_layout()
    if save_fig == True:
        adj_str = ''
        if adj_clr:
            adj_str += '_adj_clr'
        if adj_all:
            adj_str += '_adj_all'
        plt.savefig(f'{home_dir}/Figures/Generals_figures/Radial_plots/radial-skycompare-{season}{adj_str}{rem}.{ext}',bbox_inches='tight')
        print(f"Figure saved as: {home_dir}/Figures/Generals_figures/Radial_plots/radial-skycompare-{season}{adj_str}{rem}.{ext}")
    plt.show()

def plot_phase_histograms3(season, show_ocean=True, removed=False, adj_all=False, adj_clr=False, lower_lat=-60, upper_lat=60, low_percentile=20, high_percentile=80, ext='pdf', save_fig=False):
    """_summary_
    Args:
        season (string): 'JJA', 'DJF'
        show_ocean (bool, optional): Whether to include ocean regions. Defaults to True.
        removed (bool, optional): Whether to use 'cleaned' datasets where cells with weak diurnal cycle are set to NaN. Defaults to False.
        adj_all (bool, optional): Whether to use adjusted all-sky CERES data. Defaults to False.
        adj_clr (bool, optional): Whether to use adjusted clear-sky CERES data. Defaults to False.
        lower_lat (int, optional): Lower latitude bound. Defaults to -60.
        upper_lat (int, optional): Upper latitude bound. Defaults to 60.
        low_percentile (int, optional): Lower percentile for LWCRE. Defaults to 20.
        high_percentile (int, optional): Upper percentile for LWCRE. Defaults to 80.
        save_fig (bool, optional): Whether to save the figure. Defaults to False.

    Returns:
        None
    """
    if removed:
        rem = '-removed'
    else:
        rem = ''
    # use adj_all and adj_clr passed into function for CERES LWCRE computation

    model_names = ['CERES', 'AM4', 'CM4']
    sky_types = ['all', 'clear']

    mask_paths = {
        'CERES': '/archive/Mareya.Saba/Data/MSci_Saved_Files/CERES_SYN1deg-Month_Terra-Aqua-MODIS_Ed4.1_Subset_200003-202404.nc',
        'AM4': '/home/Veeshan.Narinesingh/atmos.static.nc',
        'CM4': '/home/Veeshan.Narinesingh/atmos.static.nc'}

    fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(10, 9), sharex=True, sharey=True, dpi=300)
    plt.subplots_adjust(wspace=0.05, hspace=0.25)
    letters = ['a', 'b', 'c', 'd', 'e', 'f']
    
    for j, sky in enumerate(sky_types):
        if sky == 'all':
            ext1 = 'All_sky'
            ext2_gfdl = 'rlut'
            ext0 = 'OLR_Adj' if adj_all else 'OLR'
            ext2_ceres = 'olr_adj' if adj_all else 'olr'
        else:
            ext1 = 'Clear_sky'
            ext2_gfdl = 'rlutcs'
            ext0 = 'OLR_Adj' if adj_clr else 'OLR'
            ext2_ceres = 'olr_adj_clr' if adj_clr else 'olr_clr'


        for i, model in enumerate(model_names):
            ax = axs[i, j]
            
            if model == 'CERES':
                mask_ds = xr.open_dataset(mask_paths[model])
                mask_da = mask_ds['aux_ocean_mon'].mean(dim='time')

                # Match calculate_table_new: apply latitude bounds before building masks.
                lower_lat_idx = find_nearest(mask_da['lat'].values, lower_lat)
                upper_lat_idx = find_nearest(mask_da['lat'].values, upper_lat)

                mask = mask_da.values
                mask = np.where(mask > 50, 0., 1.)
                mask[:lower_lat_idx] = np.nan
                mask[upper_lat_idx:] = np.nan
                # Compute area weights
                lat = mask_ds['lat'].values
                lat_weights = np.cos(np.radians(lat))
                weights_grid = lat_weights[:, None]  # shape (lat, 1) to broadcast to (lat, lon)
                weights_grid = np.where(np.isnan(mask), np.nan, weights_grid)
            else:
                mask_ds = xr.open_dataset(mask_paths[model])
                mask = np.where(mask_ds['land_mask'].values > 0.5, 1., 0.)

                # Match calculate_table_new: apply latitude bounds before building masks.
                lower_lat_idx = find_nearest(mask_ds['lat'].values, lower_lat)
                upper_lat_idx = find_nearest(mask_ds['lat'].values, upper_lat)
                mask[:lower_lat_idx] = np.nan
                mask[upper_lat_idx:] = np.nan

                # Compute area weights
                lat = mask_ds['lat'].values
                lat_weights = np.cos(np.radians(lat))
                weights_grid = lat_weights[:, None]  # shape (lat, 1) to broadcast to (lat, lon)
                weights_grid = np.where(np.isnan(mask), np.nan, weights_grid)

            phase = _load_olr_field(model, sky, season, 'phase_nolst', removed=removed, adj_all=adj_all, adj_clr=adj_clr)
            lwcre = _load_lwcre(model, season, adj_all=adj_all, adj_clr=adj_clr)

            is_land = mask == 1
            is_ocean = mask == 0

            # Match calculate_table_new: compute thresholds from LWCRE over land only.
            lwcre_land = np.where(is_land, lwcre, np.nan)
            valid_lwcre_land = lwcre_land[~np.isnan(lwcre_land)]
            low_thresh = np.percentile(valid_lwcre_land, low_percentile)
            high_thresh = np.percentile(valid_lwcre_land, high_percentile)

            # Match calculate_table_new: define high/low LWCRE masks from land + threshold.
            is_high_lwcre = (lwcre > high_thresh) & is_land
            is_low_lwcre = (lwcre <= low_thresh) & is_land

            colors = ['darkorange', 'steelblue', 'firebrick']
            labels = ['Land', f'LWCRE$\leq${low_percentile}th', rf'LWCRE$>${high_percentile}th']
            data_sets = [np.where(is_land, phase, np.nan).flatten(),
                         np.where(is_low_lwcre, phase, np.nan).flatten(),
                         np.where(is_high_lwcre, phase, np.nan).flatten()]
            
            weights_sets = [np.where(is_land, weights_grid, np.nan).flatten(),
                            np.where(is_low_lwcre, weights_grid, np.nan).flatten(),
                            np.where(is_high_lwcre, weights_grid, np.nan).flatten()]

            if show_ocean:
                colors.append('mediumblue')
                labels.append('Ocean')
                data_sets.append(np.where(is_ocean, phase, np.nan).flatten())
                weights_sets.append(np.where(is_ocean, weights_grid, np.nan).flatten())

            bin_width = 0.2

            # Prepare data_clean for each, keeping weights synchronized
            data_clean_list = []
            weights_clean_list = []
            for data, weights in zip(data_sets, weights_sets):
                data_flat = data.flatten() if data.ndim > 1 else data
                weights_flat = weights.flatten() if weights.ndim > 1 else weights
                valid = ~np.isnan(data_flat)
                data_clean_list.append(data_flat[valid])
                weights_clean_list.append(weights_flat[valid])

            # Print the number of cells in each category
            print(f"\n{model} ({sky.capitalize()}-sky, {season}):")
            print(f"  Land cells: {len(data_clean_list[0])}")
            print(f"  Low LWCRE cells: {len(data_clean_list[1])}")
            print(f"  High LWCRE cells: {len(data_clean_list[2])}")
            if show_ocean and len(data_clean_list) > 3:
                print(f"  Ocean cells: {len(data_clean_list[3])}")

            # Normalize land separately
            land_idx = 0  # assuming land is first
            sum_weights_land = np.sum(weights_clean_list[land_idx]) if len(weights_clean_list[land_idx]) > 0 else 0
            weights_land = weights_clean_list[land_idx] / (sum_weights_land * bin_width) if sum_weights_land > 0 else np.array([])

            # Normalize low and high together
            low_idx = 1
            high_idx = 2
            sum_weights_lwcre = np.sum(weights_clean_list[low_idx]) + np.sum(weights_clean_list[high_idx])
            weights_low = weights_clean_list[low_idx] / (sum_weights_lwcre * bin_width) if sum_weights_lwcre > 0 else np.array([])
            weights_high = weights_clean_list[high_idx] / (sum_weights_lwcre * bin_width) if sum_weights_lwcre > 0 else np.array([])

            weights_list = [weights_land, weights_low, weights_high]

            if show_ocean:
                ocean_idx = 3
                sum_weights_ocean = np.sum(weights_clean_list[ocean_idx]) if len(weights_clean_list[ocean_idx]) > 0 else 0
                weights_ocean = weights_clean_list[ocean_idx] / (sum_weights_ocean * bin_width) if sum_weights_ocean > 0 else np.array([])
                weights_list.append(weights_ocean)

            for data_clean, color, label, weights in zip(data_clean_list, colors, labels, weights_list):
                sns.histplot(x=data_clean, binwidth=0.2, binrange=(0, 24.5),
                             stat='count', weights=weights, alpha=0.3, kde=True, color=color,
                             label=label, edgecolor=None, linewidth=0.5,
                             line_kws=dict(alpha=1.0, linewidth=2), ax=ax)

            # Calculate area-weighted means using the same helper pattern as calculate_table_new.
            def weighted_mean(data, weights):
                valid = ~np.isnan(data)
                if np.sum(valid) == 0:
                    return np.nan
                weighted_sum = np.sum(data[valid] * weights[valid])
                sum_weights = np.sum(weights[valid])
                return weighted_sum / sum_weights if sum_weights > 0 else np.nan

            phase_land = np.where(is_land, phase, np.nan)
            phase_low_lwcre = np.where(is_low_lwcre, phase, np.nan)
            phase_high_lwcre = np.where(is_high_lwcre, phase, np.nan)

            means = [
                weighted_mean(phase_land, weights_grid),
                weighted_mean(phase_low_lwcre, weights_grid),
                weighted_mean(phase_high_lwcre, weights_grid),
            ]

            if show_ocean:
                phase_ocean = np.where(is_ocean, phase, np.nan)
                means.append(weighted_mean(phase_ocean, weights_grid))

            ax.text(0.04, 0.92, f"({letters[i*2 + j]}) {model}", transform=ax.transAxes,
                    fontsize=12, ha='left', va='top',
                    bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3', alpha=0.5))
            ax.text(0.02, 0.12, f'High: >{high_thresh:.1f} W/m²', transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color='firebrick')
            ax.text(0.02, 0.1, f'Low: ≤{low_thresh:.1f} W/m²', transform=ax.transAxes, ha='left', va='top', fontsize=8, color='steelblue')
            
            # Add area-weighted means in bottom right corner
            y_pos = 0.05
            for mean_val, color, label in zip(means, colors, labels):
                if not np.isnan(mean_val):
                    # Extract simple label name
                    if 'Land' in label:
                        display_label = 'Land'
                    elif 'Low' in label or 'leq' in label:
                        display_label = 'Low'
                    elif 'High' in label or '>' in label:
                        display_label = 'High'
                    else:
                        display_label = 'Ocean'
                    
                    ax.text(0.98, y_pos, f"{display_label} mean: {mean_val:.1f}h", transform=ax.transAxes,
                        ha='right', va='bottom', fontsize=8, color=color)
                    y_pos += 0.06
            ax.set_ylabel(None)
            ax.grid(True, which='both', axis='y', linestyle='--', alpha=0.5)
            ax.grid(True, which='major', axis='x', linestyle='--', alpha=0.5)
            ax.grid(True, which='minor', axis='x', linestyle='--', alpha=0.5)
            ax.tick_params(axis='both', labelsize=12)
            if i == 0:
                ax.legend(loc='upper right', fontsize=9)

    # Set column titles
    axs[0, 0].set_title(f'All-sky ({season})', fontsize=14)
    axs[0, 1].set_title(f'Clear-sky ({season})', fontsize=14)

    fig.text(0.03, 0.5, 'Normalized PDF', va='center', rotation='vertical', fontsize=12)
    for ax in axs[2, :]:
        ax.set_xlabel('Phase (hours, LST)', labelpad=7, fontsize=12)
        ax.set_xticks(np.arange(0, 25, 2))
        ax.set_xticks(np.arange(0, 25, 1), minor=True)
        ax.set_xlim([4, 20])
        
    plt.tight_layout(rect=[0.05, 0.05, 1, 0.97])
    if save_fig == True:
        adj_str = ''
        if adj_clr:
            adj_str += '_adj_clr'
        if adj_all:
            adj_str += '_adj_all'
        ocean_str = '-ocean' if show_ocean else ''
        rem_str = '-removed' if removed else ''
        plt.savefig(f'{home_dir}/Figures/Generals figures/Histograms/hist-{season}{adj_str}{rem_str}{ocean_str}_v3.{ext}', bbox_inches='tight')
        print(f'Figure saved successfully at {home_dir}/Figures/Generals figures/Histograms/hist-{season}{adj_str}{rem_str}{ocean_str}_v3.{ext}!')
    else:
        print('Figure not saved.')
    plt.show()
