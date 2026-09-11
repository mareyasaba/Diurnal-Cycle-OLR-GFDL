#%%
# AUTHOR: Mareya Saba
# DATE CREATED: 10/09/2026
# LAST EDITED: 10/09/2026
# CLEANED FOR: paper_figures_regeneration.ipynb
# PURPOSE: Only functions required to regenerate paper Figures 2, 4, 5, 6, and 7

import os
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import numpy.ma as ma
import matplotlib as mpl
import matplotlib.ticker as mticker
import cartopy as cp
import string
from matplotlib.gridspec import GridSpec

home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/'
figures_path = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/Figures/Generals_figures'


# Defaults matching the current CERES full_result() NetCDF workflow.
CERES_EDITION = '4.1'
CERES_TIME_FREQ = '1h'
CERES_YEAR_RANGE = (2000, 2014)


def _load_nc_variable(path, variable):
    """Load one variable from a NetCDF file and return it as a NumPy array."""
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


def _ceres_olr_nc(sky_dir, ext_var, season, removed=False, regridded=False, adj=False):
    """
    Resolve CERES OLR/OLR_Adj NetCDF filenames.
    """
    base_dir = 'OLR_Adj' if adj else 'OLR'
    base = f'{home_dir}/CERES_Output/{base_dir}/{sky_dir}'

    if regridded:
        base = f'{base}/Regridded'
        if adj:
            suffix = '-diurnal-nolst-removed-rg.nc' if removed else '-diurnal-nolst-rg.nc'
        else:
            suffix = '-diurnal-removed-rg.nc' if removed else '-diurnal-rg.nc'
        return f'{base}/ceres1hm-{ext_var}-{season}{suffix}'

    if adj:
        suffix = '-diurnal-nolst-removed.nc' if removed else '-diurnal-nolst.nc'
        return f'{base}/ceres1hm-{ext_var}-{season}{suffix}'

    year_tag = (
        f'{int(CERES_YEAR_RANGE[0])}-{int(CERES_YEAR_RANGE[1])}'
        if CERES_YEAR_RANGE is not None
        else 'all-years'
    )
    file_tag = f'Ed{CERES_EDITION}_{CERES_TIME_FREQ}_{year_tag}'
    suffix = '-diurnal-removed.nc' if removed else '-diurnal.nc'
    versioned = f'{base}/ceres1hm-{ext_var}-{file_tag}-{season}{suffix}'

    if os.path.exists(versioned):
        return versioned

    legacy_suffix = '-diurnal-removed.nc' if removed else '-diurnal.nc'
    return f'{base}/ceres1hm-{ext_var}-{season}{legacy_suffix}'

def shift_cmap(cmap, frac):
    """Shifts a colormap by a certain fraction.

    Keyword arguments:
    cmap -- the colormap to be shifted. Can be a colormap name or a Colormap object
    frac -- the fraction of the colorbar by which to shift (must be between 0 and 1)
    """
    N=256
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)
    n = cmap.name
    x = np.linspace(0,1,N)
    out = np.roll(x, int(N*frac))
    new_cmap = mpl.colors.LinearSegmentedColormap.from_list(f'{n}_s', cmap(out))
    return new_cmap

def background_plot(ax,grid=True,lon_labels=False,lat_labels=False,feature_lw=0.4,label_font=12):
	
	# ax has to be an instance of <class 'cartopy.mpl.geoaxes.GeoAxesSubplot'> i.e. the ax already has the projection
	ax.set_extent([-180, 180, -60, 60], crs=cp.crs.PlateCarree())
	ax.add_feature(cp.feature.COASTLINE,lw=feature_lw)
	ax.add_feature(cp.feature.BORDERS,lw=0.8*feature_lw,alpha=0.7)
	
	if grid:
		g = ax.gridlines(crs=cp.crs.PlateCarree(),
			draw_labels=False,
			linewidth=feature_lw*0.7,
			color='black',alpha=0.8,linestyle='--')

		g.xlocator = mticker.FixedLocator(np.arange(-160,180,40))
		# g.xformatter = LongitudeFormatter()

		g.ylocator = mticker.FixedLocator(np.arange(-80,100,40))
		# g.yformatter = LatitudeFormatter()

		# print(type(g))
	if lon_labels:
		g.bottom_labels = True
		g.xpadding = label_font*2
	# IMPORTANT: xlabels are shown at 90 degrees because the xpadding is sufficient

	if lat_labels:
		g.left_labels = True

	# can use g xlabel style parameters here
	# g.rotate_labels=False
	g.xlabel_style = {'size':label_font,'color':'black','rotation':'vertical','ha':'center','va':'center'}
	g.ylabel_style = {'size':label_font,'color':'black'}

	return ax

def plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,data,var,mask=False,debug=False,**kwargs):
    """
    Function to add data into a world map, takes the axis and data
    Accepts the following kwargs: cmap, c_min/max
    var = 'phase', 'amp' or 'mean'
    """
    if mask == True:
        data = ma.masked_where(np.isnan(data),data)

    lons, lats = np.meshgrid(np.linspace(lon_min,lon_max,lon_num),np.linspace(lat_min,lat_max,lat_num))
    if debug:
        for key, value in kwargs.items():
            print(key,value)

    # define the bins for normalization
    if var == 'phase':
        bounds = np.arange(6, 18.5, 0.5)
    elif var == 'amp':
        bounds = np.arange(0,32,2)
    elif var == 'amp_bt':
        bounds = np.arange(0,10.5,0.5)
    elif var == 'amp_wn':
        bounds = np.arange(0,19,1)
    elif var == 'mean':
        bounds = np.arange(100,350,5)
    elif var == 'mean_bt':
        bounds = np.arange(230,300,5)
    elif var == 'mean_wn':
        bounds = np.arange(20,125,5)
    elif var == 'mean_non_wn':
        bounds = np.arange(120,195,5)
    elif var == 'ratio':
        bounds = np.arange(0,1,0.05)
    elif var == 'lwcre':
        bounds = np.arange(0,90,5)
    elif var == 'r_sq':
        bounds = np.arange(0,1.1,0.1)
    elif var == 'rmse':
        bounds = np.arange(0,36,2)
    elif var == 'zsurf' or var == 'z_surf':
        # elevation/topography (meters) — discrete bins chosen for readability
        bounds = np.array([0, 10, 50, 100, 200, 500, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000])

    # DISCRETE COLORBAR
    if var == 'mean' or var == 'mean_wn' or var == 'mean_non_wn' or var == 'mean_bt':
        cmap = plt.cm.jet  # define the colormap
        cmaplist = [cmap(i) for i in range(cmap.N)] # extract all colors from the .jet map
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N) # create new map
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='both')
    elif var == 'amp' or var == 'amp_wn' or var == 'amp_bt':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
    elif var == 'phase': # phase
        cmap = shift_cmap(plt.cm.hsv,0.5)
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='both')
    elif var == 'ratio':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
    elif var == 'lwcre':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='both')
    elif var == 'r_sq':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    elif var == 'rmse':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
    elif var == 'zsurf' or var == 'z_surf':
        # use a terrain colormap for discrete topography
        cmap = plt.cm.terrain
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Topography cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
        
    #im = ax.pcolormesh(lons, lats, np.roll(data,lat_num,axis=1),cmap=cmap,norm=Norm)
    im = ax.pcolormesh(lons, lats, data, cmap=cmap, norm=Norm)

    return im #this line returns the mappable object so that it can be used for the colorbar if needed

def plot_data_diff_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,data,var,mask=False,debug=False,**kwargs):
    """
    Function to add data into a world map, takes the axis and data
    Accepts the following kwargs: cmap, c_min/max
    var = 'phase', 'amp' or 'mean'
    """
    if mask == True:
        data = ma.masked_where(np.isnan(data),data)

    lons, lats = np.meshgrid(np.linspace(lon_min,lon_max,lon_num),np.linspace(lat_min,lat_max,lat_num))
    if debug:
        for key, value in kwargs.items():
            print(key,value)

    # define the bins for normalization
    if var == 'phase':
        bounds = np.arange(-6, 6.5, 0.5)
    elif var == 'amp':
        bounds = np.arange(-10, 11, 1)
    elif var == 'mean':
        bounds = np.arange(-35, 40, 5)

    # DISCRETE COLORBAR
    if var == 'mean' or var == 'amp' or var == 'phase':
        cmap = plt.cm.seismic  # define the colormap
        cmaplist = [cmap(i) for i in range(cmap.N)] # extract all colors from the .jet map
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N) # create new map
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='both')

    cmap.set_under(cmaplist[0])
    cmap.set_over(cmaplist[-1])
    
    #im = ax.pcolormesh(lons, lats, np.roll(data,lat_num,axis=1),cmap=cmap,norm=Norm)
    im = ax.pcolormesh(lons, lats, data, cmap=cmap, norm=Norm)

    return im #this line returns the mappable object so that it can be used for the colorbar if needed

def plot_six_panel(var_type, season, stippling=False, adj_clr=False, adj_all=False, letter_labels=True, title=None, save_fig=True, ext='png'):
    models = ("AM4", "CM4", "CERES")
    skies = ("all", "clear")
    skies_display = ("All-sky", "Clear-sky")

    # Define/load NetCDF files in the following order: AM4-all, AM4-clear, CM4-all, CM4-clear, CERES-all, CERES-clear
    nc_files = []
    nc_files_removed = []
    for model in ['am4', 'cm4', 'ceres']:
        for sky in skies:
            if sky == 'all':
                ext_sky = 'All_sky'
                ext_var_gfdl = 'rlut'
                ext_var_ceres = 'olr'
                ext_var_ceres_adj = 'olr_adj'
            elif sky == 'clear':
                ext_sky = 'Clear_sky'
                ext_var_gfdl = 'rlutcs'
                ext_var_ceres = 'olr_clr'
                ext_var_ceres_adj = 'olr_adj_clr'

            if model in ['am4', 'cm4']:
                path = _cm4_am4_olr_nc(model, ext_sky, ext_var_gfdl, season, removed=False)
                path_removed = _cm4_am4_olr_nc(model, ext_sky, ext_var_gfdl, season, removed=True)
            elif model == 'ceres':
                use_adj = (sky == 'all' and adj_all) or (sky == 'clear' and adj_clr)
                ext_var = ext_var_ceres_adj if use_adj else ext_var_ceres
                path = _ceres_olr_nc(ext_sky, ext_var, season, removed=False, adj=use_adj)
                path_removed = _ceres_olr_nc(ext_sky, ext_var, season, removed=True, adj=use_adj)
            nc_files.append(path)
            nc_files_removed.append(path_removed)

    assert len(nc_files) == 6, "You must provide exactly six NetCDF file paths."

    removed_data = [_load_nc_variable(f, f'{var_type}_nolst') for f in nc_files_removed]

    if stippling:
        data = [_load_nc_variable(f, f'{var_type}_nolst') for f in nc_files]

    # Grid definitions
    grid_defs = {
        "CM4":    (180, 288, -89.5, 89.5, 0.625, 359.375),
        "AM4":    (180, 288, -89.5, 89.5, 0.625, 359.375),
        "CERES":  (180, 360, -89.5, 89.5, 0.5, 359.5)}

    # Create 6 panel figure
    fig = plt.figure(figsize=(10, 9), dpi=300)
    gs = GridSpec(3, 4, width_ratios=[1, 1, 0.02, 0.05], height_ratios=[1, 1, 1], wspace=0.05, hspace=-0.5)

    axs = np.empty((3, 2), dtype=object)
    for i in range(3):
        for j in range(2):
            ax = fig.add_subplot(gs[i, j], projection=cp.crs.PlateCarree())
            ax.set_extent([-180, 180, -60, 60], crs=cp.crs.PlateCarree())
            ax.set_position(gs[i, j].get_position(fig))
            axs[i, j] = ax

    # Define letter labels for panels
    letters = list(string.ascii_lowercase)
    
    for idx, ax in enumerate(axs.flat):
        row = idx // 2
        col = idx % 2
        label_idx = idx

        model = models[row]
        sky_display = skies_display[col]
        lat_num, lon_num, lat_min, lat_max, lon_min, lon_max = grid_defs[model]

        # Plot background and data
        background_plot(ax, lon_labels=(row == 2), lat_labels=(col == 0))
        if stippling:
            im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, data[idx], var=var_type)
        else:
            im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, removed_data[idx], var=var_type, mask=True)

        if stippling:
            mask = np.isnan(removed_data[idx])
            # Roll mask to shift longitude from 0-360 to -180-180 to avoid wrapping issues at 0°
            mask = np.roll(mask, lon_num // 2, axis=1)
            lons, lats = np.meshgrid(np.linspace(lon_min - 180, lon_max - 180, lon_num), np.linspace(lat_min, lat_max, lat_num))
            # Subsample for stippling
            mask_sub = mask[::5, ::5]
            lons_sub = lons[::5, ::5]
            lats_sub = lats[::5, ::5]
            lons_flat = lons_sub.flatten()
            lats_flat = lats_sub.flatten()
            mask_flat = mask_sub.flatten()
            ax.scatter(lons_flat[mask_flat], lats_flat[mask_flat], s=2, c='black', alpha=1.0, marker='.', transform=cp.crs.PlateCarree())

        # Row labels
        if col == 0:
            ax.text(-0.15, 0.5, model, va='center', ha='right', fontsize=14, transform=ax.transAxes, rotation=90)

        # Column titles
        if row == 0:
            ax.set_title(f"{sky_display} ({season})", fontsize=14, pad=10)

        # Panel letter (a)-(f)
        if letter_labels:
            ax.text(0.02, 1.2, f"({letters[label_idx]})", transform=ax.transAxes, fontsize=12, va='top')

    # Add one shared vertical colorbar to the right of all subplots
    cbar_ax = fig.add_subplot(gs[:, 3])  # spans both rows
    cbar = fig.colorbar(im, cax=cbar_ax)
    label = 'LST' if var_type == 'phase' else 'Wm$^{-2}$'
    cbar.ax.set_title(label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    # Center the colorbar vertically by adjusting its height and y-position
    pos = cbar_ax.get_position()
    new_height = 0.5  # fraction of figure height
    new_y0 = 0.5 - new_height / 2  # center vertically
    new_pos = [pos.x0, new_y0, pos.width, new_height]
    cbar_ax.set_position(new_pos)

    if title:
        fig.suptitle(title, fontsize=16)

    if save_fig == True:
        stipple_str = 'stippled' if stippling else 'masked'
        adj_str = 'adj' if (adj_clr or adj_all) else ''
        save_path = f'{figures_path}/Mean_amp_phase_panels/Sky compare/MAP-{var_type}-{season}-{adj_str}-{stipple_str}.{ext}'
        plt.savefig(save_path, bbox_inches='tight')
        print(f'Successfully saved figure at {save_path}')
    plt.show()

def plot_four_panel_diff(var_type, season, stippling=False, adj_clr=True, adj_all=False, letter_labels=True, title=None, save_fig=True, ext='png'):
    skies = ("all", "clear")
    skies_display = ("All-sky", "Clear-sky")

    data = []
    removed_am4 = []
    removed_cm4 = []
    removed_ceres = []

    am4_data = []
    cm4_data = []

    for sky in skies:
        if sky == 'all':
            ext_sky = 'All_sky'
            ext_var_gfdl = 'rlut'
            ext_var_ceres = 'olr'
            ext_var_ceres_adj = 'olr_adj'
        elif sky == 'clear':
            ext_sky = 'Clear_sky'
            ext_var_gfdl = 'rlutcs'
            ext_var_ceres = 'olr_clr'
            ext_var_ceres_adj = 'olr_adj_clr'

        use_adj = adj_all if sky == 'all' else adj_clr
        if sky == 'all':
            ext_var_ceres = 'olr_adj' if adj_all else 'olr'
        else:
            ext_var_ceres = 'olr_adj_clr' if adj_clr else 'olr_clr'

        # Load model and CERES data - FILTERED datasets (if needed) and REGRIDDED CERES datasets
        am4_season = _load_nc_variable(_cm4_am4_olr_nc('am4', ext_sky, ext_var_gfdl, season), f'{var_type}_nolst')
        cm4_season = _load_nc_variable(_cm4_am4_olr_nc('cm4', ext_sky, ext_var_gfdl, season), f'{var_type}_nolst')
        ceres_season = _load_nc_variable(
            _ceres_olr_nc(ext_sky, ext_var_ceres, season, regridded=True, adj=use_adj),
            f'{var_type}_nolst'
        )

        # Compute differences
        am4_minus_ceres = am4_season - ceres_season
        cm4_minus_ceres = cm4_season - ceres_season

        am4_data.append(am4_minus_ceres)
        cm4_data.append(cm4_minus_ceres)

        # Load removed versions
        am4_season_r = _load_nc_variable(_cm4_am4_olr_nc('am4', ext_sky, ext_var_gfdl, season, removed=True), f'{var_type}_nolst')
        cm4_season_r = _load_nc_variable(_cm4_am4_olr_nc('cm4', ext_sky, ext_var_gfdl, season, removed=True), f'{var_type}_nolst')
        ceres_season_r = _load_nc_variable(
            _ceres_olr_nc(
                ext_sky, ext_var_ceres, season, removed=True,
                regridded=True, adj=use_adj
            ),
            f'{var_type}_nolst'
        )

        removed_am4.append(am4_season_r)
        removed_cm4.append(cm4_season_r)
        removed_ceres.append(ceres_season_r)

    data = am4_data + cm4_data

    if not stippling:
        # Compute removed differences
        removed_am4_minus_ceres = [removed_am4[i] - removed_ceres[i] for i in range(2)]
        removed_cm4_minus_ceres = [removed_cm4[i] - removed_ceres[i] for i in range(2)]
        removed_data = removed_am4_minus_ceres + removed_cm4_minus_ceres

    fig = plt.figure(figsize=(10, 6), dpi=300)
    gs = GridSpec(2, 4, width_ratios=[1, 1, 0.04, 0.05], height_ratios=[1, 1], wspace=0.05, hspace=-0.5)

    axs = np.empty((2, 2), dtype=object)
    for i in range(2):
        for j in range(2):
            ax = fig.add_subplot(gs[i, j], projection=cp.crs.PlateCarree())
            background_plot(ax, lon_labels=(i == 1), lat_labels=(j == 0))
            axs[i, j] = ax

    models = ["AM4", "CM4"]
    skies_display = ("All-sky", "Clear-sky")
    letters = list(string.ascii_lowercase)

    for idx, ax in enumerate(axs.flat):
        row = idx // 2
        col = idx % 2
        model = models[row]
        lat_num, lon_num, lat_min, lat_max, lon_min, lon_max = (180, 288, -89.5, 89.5, 0.625, 359.375)

        im = plot_data_diff_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, data[idx] if stippling else removed_data[idx], var=var_type, mask=not stippling)

        if stippling:
            # Define mask based on NaNs in the removed data for either AM4/CM4 or CERES
            if idx == 0:  # AM4 all-sky
                mask = np.isnan(removed_am4[0]) | np.isnan(removed_ceres[0])
            elif idx == 1:  # AM4 clear-sky
                mask = np.isnan(removed_am4[1]) | np.isnan(removed_ceres[1])
            elif idx == 2:  # CM4 all-sky
                mask = np.isnan(removed_cm4[0]) | np.isnan(removed_ceres[0])
            elif idx == 3:  # CM4 clear-sky
                mask = np.isnan(removed_cm4[1]) | np.isnan(removed_ceres[1])
            # Roll mask to shift longitude from 0-360 to -180-180 to avoid wrapping issues at 0°
            mask = np.roll(mask, 144, axis=1)
            lons, lats = np.meshgrid(np.linspace(lon_min - 180, lon_max - 180, lon_num), np.linspace(lat_min, lat_max, lat_num))
            # Subsample for stippling
            mask_sub = mask[::5, ::5]
            lons_sub = lons[::5, ::5]
            lats_sub = lats[::5, ::5]
            lons_flat = lons_sub.flatten()
            lats_flat = lats_sub.flatten()
            mask_flat = mask_sub.flatten()
            ax.scatter(lons_flat[mask_flat], lats_flat[mask_flat], s=2, c='black', alpha=1.0, marker='.', transform=cp.crs.PlateCarree())

        if col == 0:
            ax.text(-0.15, 0.5, model, va='center', ha='right', fontsize=12, transform=ax.transAxes, rotation=90)
        if row == 0:
            ax.set_title(f"{skies_display[col]} ({season})", fontsize=12)
        if letter_labels:
            ax.text(0.02, 1.02, f"({letters[idx]})", transform=ax.transAxes,fontsize=10, va='bottom')

    # Add one shared vertical colorbar to the right of all subplots
    cbar_ax = fig.add_subplot(gs[:, 2])  # spans both rows
    cbar = fig.colorbar(im, cax=cbar_ax)
    label = 'h' if var_type == 'phase' else 'Wm$^{-2}$'
    cbar.ax.set_title(label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    # Center the colorbar vertically by adjusting its height and y-position
    pos = cbar_ax.get_position()
    new_height = 0.5  # fraction of figure height
    new_y0 = 0.5 - new_height / 2  # center vertically
    new_pos = [pos.x0, new_y0, pos.width, new_height]
    cbar_ax.set_position(new_pos)

    if title:
        fig.suptitle(title, fontsize=16)

    if save_fig:
        stipple_str = 'stippled' if stippling else 'masked'
        adj_str = ''
        if adj_clr:
            adj_str += '_adj_clr'
        if adj_all:
            adj_str += '_adj_all'
        save_path = f'{figures_path}/Mean amp phase difference panels/Sky compare/diff-{var_type}-{season}-{adj_str}-{stipple_str}.{ext}'
        plt.savefig(save_path, bbox_inches='tight')
        print(f'Successfully saved figure at {save_path}')
    plt.show()

def plot_two_panel_lwcre(season, adj_clr=False, adj_all=False, letter_labels=True, title=None, save_fig=True, ext='png'):
    """
    Plot two-panel LWCRE maps for a single season with CERES on the left and AM4 on the right.

    Parameters:
    - season: str, 'DJF' or 'JJA'
    - adj_clr: bool, whether to use adjusted CERES clear-sky OLR
    - adj_all: bool, whether to use adjusted CERES all-sky OLR
    - letter_labels: bool, whether to add panel letters (a, b)
    - title: str, optional figure title
    - save_fig: bool, whether to save the figure
    - ext: str, file extension for saving ('png', 'pdf', etc.)
    """
    if season not in ['DJF', 'JJA']:
        raise ValueError("season must be 'DJF' or 'JJA'")

    # AM4 always computed as clear - all
    am4_all = _load_nc_variable(_cm4_am4_olr_nc('am4', 'All_sky', 'rlut', season), 'mean_nolst')
    am4_clr = _load_nc_variable(_cm4_am4_olr_nc('am4', 'Clear_sky', 'rlutcs', season), 'mean_nolst')
    am4 = am4_clr - am4_all

    # CERES based on toggles
    all_dir = 'OLR_Adj' if adj_all else 'OLR'
    clr_dir = 'OLR_Adj' if adj_clr else 'OLR'
    ext_all = 'olr_adj' if adj_all else 'olr'
    ext_clr = 'olr_adj_clr' if adj_clr else 'olr_clr'

    ceres_all = _load_nc_variable(_ceres_olr_nc('All_sky', ext_all, season, adj=adj_all), 'mean_nolst')
    ceres_clr = _load_nc_variable(_ceres_olr_nc('Clear_sky', ext_clr, season, adj=adj_clr), 'mean_nolst')
    ceres = ceres_clr - ceres_all

    data = [ceres, am4]
    models = ["CERES", "AM4"]
    letters = list(string.ascii_lowercase)

    # Grid definitions
    grid_defs = {
        "CERES": (180, 360, -89.5, 89.5, 0.5, 359.5),
        "AM4": (180, 288, -89.5, 89.5, 0.625, 359.375)}

    fig = plt.figure(figsize=(10, 3.8), dpi=300)
    gs = GridSpec(1, 4, width_ratios=[1, 1, 0.04, 0.08], wspace=0.05)

    axs = np.empty(2, dtype=object)
    for j in range(2):
        ax = fig.add_subplot(gs[0, j], projection=cp.crs.PlateCarree())
        background_plot(ax, lon_labels=True, lat_labels=(j == 0))
        axs[j] = ax

    for idx, ax in enumerate(axs):
        model = models[idx]
        lat_num, lon_num, lat_min, lat_max, lon_min, lon_max = grid_defs[model]

        im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, data[idx], var='lwcre')
        ax.set_title(f'{model} ({season})', fontsize=12)
        if letter_labels:
            ax.text(0.02, 1.02, f"({letters[idx]})", transform=ax.transAxes, fontsize=10, va='bottom')

    # Add one shared vertical colorbar
    cbar_ax = fig.add_subplot(gs[:, 2])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.ax.set_title('Wm$^{-2}$', fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    # Center colorbar vertically
    pos = cbar_ax.get_position()
    new_height = 0.5
    new_y0 = 0.5 - new_height / 2
    cbar_ax.set_position([pos.x0, new_y0, pos.width, new_height])

    if title:
        fig.suptitle(title, fontsize=16)

    if save_fig:
        adj_str = ''
        if adj_clr:
            adj_str += '_adj_clr'
        if adj_all:
            adj_str += '_adj_all'
        save_path = f'{figures_path}/LWCRE/lwcre-two-panel-{season}{adj_str}.{ext}'
        plt.savefig(save_path, bbox_inches='tight')
        print(f'Successfully saved figure at {save_path}')
    plt.show()
