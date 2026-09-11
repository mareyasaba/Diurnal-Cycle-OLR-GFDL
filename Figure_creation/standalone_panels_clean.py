#%%
# AUTHOR: Mareya Saba
# CLEANED FOR: paper_figures_regeneration.ipynb
# PURPOSE: Only functions required to regenerate paper Figures 9 and 10

import os
import xarray as xr
import inspect
import time as t
import matplotlib.pyplot as plt
import numpy as np
import numpy.ma as ma
import matplotlib as mpl
import matplotlib.ticker as mticker
import cartopy as cp
import string
from matplotlib.gridspec import GridSpec

home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/Standalone_results/'
figures_path = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/Figures/Generals_figures/Standalone_panels'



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


def _standalone_nc_path(experiment_group, sky_dir, experiment_name, ext_var_gfdl, season, variable):
    base = f'{home_dir}/{experiment_group}/{sky_dir}'
    candidates = [
        f'{base}/am5-standalone-{experiment_name}-{ext_var_gfdl}-{season}-diurnal.nc',
        f'{base}/am5-standalone-{experiment_name}-{ext_var_gfdl}-{season}.nc',
        f'{base}/am5-standalone-{variable}-nolst-{experiment_name}-{ext_var_gfdl}-{season}.nc',
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def _load_standalone_field(experiment_group, sky_dir, experiment_name, ext_var_gfdl, season, variable):
    path = _standalone_nc_path(experiment_group, sky_dir, experiment_name, ext_var_gfdl, season, variable)
    return _load_nc_variable(path, f'{variable}_nolst')


def _load_land_mask_rg90_144():
    """Load the 90x144 land mask, preferring a NetCDF source if available."""
    nc_candidates = [
        '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/atmos_static_rg90.144.nc',
        '/home/Veeshan.Narinesingh/atmos.static.nc',
    ]
    for path in nc_candidates:
        if os.path.exists(path):
            with xr.open_dataset(path) as ds:
                for var_name in ['land_mask', 'land', 'mask']:
                    if var_name in ds:
                        arr = ds[var_name].values
                        if arr.ndim > 2:
                            arr = np.squeeze(arr)
                        if arr.shape == (90, 144):
                            return arr
    return np.load('/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/atmos_static_rg90.144.npy')

def get_figure_metadata(description, title='Standalone figure'):
    creation_date = t.strftime('%Y-%m-%d')
    source_file = globals().get('__file__')
    if source_file:
        source_file = os.path.abspath(source_file)
    else:
        source_file = inspect.getsourcefile(get_figure_metadata)
        source_file = os.path.abspath(source_file) if source_file else os.path.abspath('standalone_panels.py')
    return {'Author': 'Mareya Saba',
        'CreationDate': creation_date,
        'Subject': description,
        'File where figure was created': source_file,
        # Standard fields retained for better backend compatibility (e.g., PDF metadata viewers).
        'Title': title,
        'Creator': 'standalone_panels.py'}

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

def background_plot(ax,grid=True,lon_labels=False,lat_labels=False,feature_lw=0.4,label_font=10):
	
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
		# Custom formatter that shows labels only every 40 degrees
		def format_lon_labels(value, pos):
			if value % 40 == 0:
				abs_value = abs(int(value))
				if value < 0:
					return f'{abs_value}°W'
				elif value > 0:
					return f'{abs_value}°E'
				else:
					return '0°'
			else:
				return ''
		g.xformatter = mticker.FuncFormatter(format_lon_labels)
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
        #bounds = np.arange(0, 25, 1)
    elif var == 'amp':
        bounds = np.arange(0,23,1)
    elif var == 'amp_bt':
        bounds = np.arange(0,10.5,0.5)
    elif var == 'amp_wn':
        bounds = np.arange(0,19,1)
    elif var == 'mean':
        bounds = np.arange(100,350,10)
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

    # DISCRETE COLORBAR
    if var == 'mean' or var == 'mean_wn' or var == 'mean_non_wn' or var == 'mean_bt':
        cmap = plt.cm.jet  # define the colormap
        cmaplist = [cmap(i) for i in range(cmap.N)] # extract all colors from the .jet map
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N) # create new map
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='both')
    elif var == 'amp' or var == 'amp_wn' or var == 'amp_bt':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        if var == 'amp':
            cmaplist[0] = (0.6, 0.6, 0.6, 1.0)
            #cmaplist[0] = (0.35, 0.35, 0.35, 1.0)
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
    elif var == 'phase': # phase
        cmap = shift_cmap(plt.cm.hsv,0.5)
        #cmap = plt.cm.twilight_shifted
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
        
    #im = ax.pcolormesh(lons, lats, np.roll(data,lat_num,axis=1),cmap=cmap,norm=Norm)
    im = ax.pcolormesh(lons, lats, data, cmap=cmap, norm=Norm)

    return im #this line returns the mappable object so that it can be used for the colorbar if needed

def plot_eight_panel_standalone(sky, season, experiment_group, mask_ocean=True, letter_labels=True, title=None, file_ext='pdf', save_fig=True):
    if sky == 'all':
        ext_var_gfdl = 'rlut'
        ext3 = 'All_sky'
    elif sky == 'clear':
        ext_var_gfdl = 'rlutcs'
        ext3 = 'Clear_sky'
    else:
        raise ValueError("sky must be 'all' or 'clear'.")

    experiments = ("Control", r"$T_s$ contribution", "Clouds contribution", "$T_a$, WV, ozone contribution")
    variables = ("Amplitude", "Phase")

    amp_data = [
        _load_standalone_field(experiment_group, ext3, 'control', ext_var_gfdl, season, 'amp'),
        _load_standalone_field(experiment_group, ext3, 'control-minus-dailyTs', ext_var_gfdl, season, 'amp'),
        _load_standalone_field(experiment_group, ext3, 'dailyALL', ext_var_gfdl, season, 'amp'),
        _load_standalone_field(experiment_group, ext3, 'dailyTs-minus-dailyALL', ext_var_gfdl, season, 'amp')]

    phase_data = [
        _load_standalone_field(experiment_group, ext3, 'control', ext_var_gfdl, season, 'phase'),
        _load_standalone_field(experiment_group, ext3, 'control-minus-dailyTs', ext_var_gfdl, season, 'phase'),
        _load_standalone_field(experiment_group, ext3, 'dailyALL', ext_var_gfdl, season, 'phase'),
        _load_standalone_field(experiment_group, ext3, 'dailyTs-minus-dailyALL', ext_var_gfdl, season, 'phase')]

    if mask_ocean:
        land_mask = _load_land_mask_rg90_144()
        phase_data = [np.where(land_mask == 1, data, np.nan) for data in phase_data]

    data_panels = [amp_data, phase_data]

    # Grid definitions
    lat_num, lon_num, lat_min, lat_max, lon_min, lon_max = (90, 144, -89.0, 89.0, 1.25, 358.75)

    # Create 8 panel figure: 2 rows x 4 columns
    fig = plt.figure(figsize=(16, 4.2), dpi=300)
    gs = GridSpec(2, 4, width_ratios=[1, 1, 1, 1], height_ratios=[1, 1], wspace=0.08, hspace=0.25)

    axs = np.empty((2, 4), dtype=object)
    for i in range(2):
        for j in range(4):
            ax = fig.add_subplot(gs[i, j], projection=cp.crs.PlateCarree())
            ax.set_extent([-180, 180, -60, 60], crs=cp.crs.PlateCarree())
            ax.set_anchor('S' if i == 0 else 'N')
            axs[i, j] = ax

    fig.subplots_adjust(top=0.94, bottom=0.08, right=0.9)

    letters = list(string.ascii_lowercase)
    images = []

    for i in range(2):
        for j in range(4):
            ax = axs[i, j]
            idx = i * 4 + j
            var_type = 'amp' if i == 0 else 'phase'

            background_plot(ax, lon_labels=(i == 1), lat_labels=(j == 0))
            im = plot_data_disc(lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, ax, data_panels[i][j], var=var_type)

            if j == 0:
                images.append(im)
                ax.text(-0.18, 0.5, variables[i], va='center', ha='right', fontsize=12, transform=ax.transAxes, rotation=90)

            if i == 0:
                ax.set_title(experiments[j], fontsize=12, pad=10)

            if letter_labels:
                ax.text(0.02, 1.25, f"({letters[idx]})", transform=ax.transAxes, fontsize=12, va='top', fontweight='normal')

    # One shared colorbar per row, placed at the right of the 4th column.
    for i in range(2):
        var_type = 'amp' if i == 0 else 'phase'
        cax_height = axs[i, 3].get_position().height
        cax_y0 = axs[i, 3].get_position().y0
        cax = fig.add_axes([axs[i, 3].get_position().x1 + 0.012, cax_y0, 0.012, cax_height])
        cbar = fig.colorbar(images[i], cax=cax)
        if var_type == 'phase':
            phase_ticks = np.arange(6, 19, 3)
            cbar.set_ticks(phase_ticks)
            cbar.set_ticklabels([f'{tick:g}' for tick in phase_ticks])
        label = 'h (LST)' if var_type == 'phase' else 'Wm$^{-2}$'
        cbar.ax.set_title(label, fontsize=12)
        cbar.ax.tick_params(labelsize=10)

    if title:
        fig.suptitle(title, fontsize=14, y=0.94)

    if save_fig:
        filename = f'{figures_path}/standalone-exp-panels-{sky}-{season}-GREY.{file_ext}'
        description = f'Standalone 8-panel figure ({sky} sky, {season}, experiment group: {experiment_group}).'
        metadata = get_figure_metadata(description, title='Standalone experiment panels')
        plt.savefig(filename, bbox_inches='tight', metadata=metadata)
        print('Figure saved as:', filename)
        print('Metadata:', metadata)
    else:
        print('Figure not saved, set save_fig=True to save.')

    plt.show()
