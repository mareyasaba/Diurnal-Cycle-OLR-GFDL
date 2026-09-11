#%%
# AUTHOR: Mareya Saba
# DATE CREATED: 10/09/2026
# LAST EDITED: 10/09/2026
# PURPOSE: Pre-requisite functions needed to create seasonal amplitude and phase plots for the GFDL CM4 diurnal model output. Updated to save results to netCDF.

import os
import xarray as xr
import numpy as np
import numpy.ma as ma
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as mticker
import cartopy as cp
import pandas as pd
import time as t

from OLR.CERES.functions_ceres_old import calculations

# Directory for saving output
home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR'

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

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def convert_lst_group(ds, season, variable):

    start_time = t.time()

    #ds = ds.sel(time=slice(year_start,year_end))
    ds_season = ds.sel(time=ds.time.dt.season.isin([season]))

    # JUST EXTRACT VARIABLE DATA, BUT WE ARE NOT ISOLATING FOR THE LAT LON
    ds_season = ds_season[variable]

    datetimeindex = ds_season.indexes['time'].to_datetimeindex()
    ds_season['time'] = datetimeindex

    # Reassign longitude to go from -180 to 180
    ds_season = ds_season.assign_coords(lon=((ds_season.lon + 180) % 360) - 180) # reassign longitude coordinates

    fin = t.time() - start_time # end timer
    print("convert_lst_group: --- %s seconds --- for converting 'time' to datetimeindex, and correcting lons" % fin)

    start_time = t.time()
    
    # Calculate LST times
    time_offset = ds_season['lon'] / 15.0  # Offset in hours - note this is the same as lon * (12/180)
    time_offset = pd.to_timedelta(time_offset, unit='hours')
    time_offset = time_offset.astype("timedelta64[ns]")  # Convert to timedelta64 in hours
    time_offset_da = xr.DataArray(time_offset, dims=["lon"], coords={"lon": ds_season.lon})
    ds_season['time_of_day_24_LST'] = ds_season['time_of_day_24'] + time_offset_da.broadcast_like(ds_season)
    
    # Extract the time of day (hours since midnight) from 'time_LST'
    time_of_day_24_LST = (ds_season['time_of_day_24_LST'] - ds_season['time_of_day_24_LST'].dt.floor("D")).astype("timedelta64[ns]")
    
    # Wrap time_of_day within 0-24 hours
    time_of_day_24_LST = time_of_day_24_LST % np.timedelta64(24, "h")
    
    # Create a reference datetime
    reference_datetime = pd.Timestamp("2000-01-01")

    # Add reference datetime to convert to datetime
    time_of_day_24_LST = reference_datetime + time_of_day_24_LST
    
    # Assign time_of_day as a new coordinate along the time, lat, lon dimensions
    ds_season = ds_season.assign_coords(time_of_day_24_LST=(["time_of_day_24", "time", "lat", "lon"], time_of_day_24_LST.values))

    fin = t.time() - start_time # end timer
    print("convert_lst_group: --- %s seconds --- for adding 'time_of_day_24_LST'" % fin)

    return ds_season

# Calculate mean, amplitude, phase using 'time_of_day_24' variable NOT 'time_of_day_24_LST'
# This is how I did it before and at this point is solely to get a smooth global plot for phase
def calculations_noLST(ds_season, lat_num, lon_num):

    var_means = np.zeros((8,lat_num,lon_num))
    times = []

    for i in range(8):
        hours = np.arange(0,24,3)
        print('hour =', hours[i])

        da_hourly = ds_season.where(ds_season.time_of_day_24.dt.hour == hours[i], drop=True)

        mean_hour = da_hourly.mean(dim=['time','time_of_day_24'])

        var_means[i] = mean_hour

        # Make time array
        if ds_season['time_of_day_24.minute'][0] == 30:
            # If the first element in dataset is half past the hour, then add 0.5 to the hour values
            times.append(hours[i]+0.5)
        else:
            times.append(hours[i])

        print('calculations_noLST: hour %s done' % hours[i])

    # DO THE VECTORIZED CALCULATIONS FOR MEAN, AMPLITUDE AND PHASE FOR EACH PIXEL

    # Calculate the mean
    mean = np.mean(var_means, axis=0)

    # Calculate the amplitude
    amplitude = np.std(var_means,ddof=1,axis=0)

    probs = var_means/np.sum(var_means,axis=0)

    # Calculate sum in phase equation
    summ = np.zeros((lat_num,lon_num))
    for i in range(8):
        y = 2*np.pi*times[i]/24
        summ = np.add(summ, probs[i] * np.exp(y*1j))

    # Calculate the phase
    phase = (24/(2*np.pi))*np.angle(summ)

    # Adjust phase values based on longitude (LST CONVERSION)
    phase = phase + (ds_season['lon'].values)*(12/180)

    phase[phase < 0] += 24
    phase[phase > 24] -= 24

    return mean, amplitude, phase, times, var_means

def calculations_LST(ds_season, lat_num, lon_num):

    var_means = np.zeros((8,lat_num,lon_num))
    times = []

    for i in range(8):
        hours = np.arange(0,24,3)
        print('hour =', hours[i])
        
        da_hourly = ds_season.where((ds_season.time_of_day_24_LST.dt.hour >= hours[i]) & (ds_season.time_of_day_24_LST.dt.hour < hours[i]+3), drop=True)

        mean_hour = da_hourly.mean(dim=['time','time_of_day_24'])

        var_means[i] = mean_hour

        # Add hour+1.5 to the times array because in this case we are averaging over 3 hour LST windows
        times.append(hours[i]+1.5)

        print('calculations_LST: hour %s done' % hours[i])

    # DO THE VECTORIZED CALCULATIONS FOR MEAN, AMPLITUDE AND PHASE FOR EACH PIXEL

    # Calculate the mean
    mean = np.nanmean(var_means, axis=0)
    print('shape of mean,', np.shape(mean))

    # Calculate the amplitude
    amplitude = np.nanstd(var_means,ddof=1,axis=0)
    print('shape of amplitude,', np.shape(amplitude))

    probs = var_means/np.nansum(var_means,axis=0)
    print('shape of probs,', np.shape(probs))

    # Calculate sum in phase equation
    summ = np.zeros((lat_num,lon_num))
    for i in range(8):
        y = 2*np.pi*times[i]/24
        summ = np.add(summ, np.nan_to_num(probs[i]) * np.exp(y*1j))

    # Calculate the phase
    phase = (24/(2*np.pi))*np.angle(summ)
    
    phase[phase < 0] += 24
    phase[phase > 24] -= 24

    return mean, amplitude, phase, times, var_means

def seasonal_diurnal_cycle_AP(ds_season):
    """
    Inputs:
        ds: model output dataset (xarray Dataset)
        season: 'DJF', 'MAM', 'JJA', 'SON' (string format)
        variable: 'olr' (string format)
        year_start: beginning of time period for study. Defaults to 2000. (string format)
        year_end: end of time period for study. Defaults to 2020. (string format)

    Returns:
        lat_num, lon_num, mean, amplitude, phase, times, var_means, phase_old (for all pixels)
    """
    import time as t

    start_time = t.time()

    # Get the number of lat and lon coordinates
    lat_num = len(ds_season['lat'].values)
    lon_num = len(ds_season['lon'].values)

    fin = t.time() - start_time # end timer
    print("seasonal_diurnal_cycle_AP: --- %s seconds --- for getting number of lat/lon coords" % fin)

    start_time = t.time() # start timer
    
    mean_nolst, amplitude_nolst, phase_nolst, times_nolst, var_means_nolst = calculations_noLST(ds_season,lat_num,lon_num)
    
    fin = t.time() - start_time # end timer
    print("seasonal_diurnal_cycle_AP:--- %s seconds --- for running calculations_noLST" % fin)

    start_time = t.time() # start timer

    mean, amplitude, phase, times, var_means = calculations_LST(ds_season,lat_num,lon_num)
    
    fin = t.time() - start_time # end timer
    print("seasonal_diurnal_cycle_AP:--- %s seconds --- for running calculations_LST" % fin)
    
    lat = ds_season['lat'].values
    lon = ds_season['lon'].values

    return lat, lon, mean, mean_nolst, amplitude, amplitude_nolst, phase, phase_nolst, times, times_nolst, var_means, var_means_nolst

def background_plot(ax,grid=True,lon_labels=False,lat_labels=False,feature_lw=0.4,label_font=8):
	
	# ax has to be an instance of <class 'cartopy.mpl.geoaxes.GeoAxesSubplot'> i.e. the ax already has the projection

	ax.add_feature(cp.feature.COASTLINE,lw=feature_lw)
	ax.add_feature(cp.feature.BORDERS,lw=0.8*feature_lw,alpha=0.7)
	
	if grid:
		g = ax.gridlines(crs=cp.crs.PlateCarree(),
			draw_labels=False,
			linewidth=feature_lw*0.7,
			color='black',alpha=0.8,linestyle='--')

		g.xlocator = mticker.FixedLocator(np.arange(-160,180,20))
		# g.xformatter = LongitudeFormatter()

		g.ylocator = mticker.FixedLocator(np.arange(-80,100,20))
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

def plot_data(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,data,mask=False,debug=False,**kwargs):
    """
    Function to add data into a world map, takes the axis and data
    Accepts the following kwargs: cmap, c_min/max
    """
    if mask == True:
        data = ma.masked_where(np.isnan(data),data)

    lons, lats = np.meshgrid(np.linspace(lon_min,lon_max,lon_num),np.linspace(lat_min,lat_max,lat_num))
    if debug:
        for key, value in kwargs.items():
            print(key,value)

    # line setting the default value for the color map
    cmap = kwargs.get('cmap','jet')
    # this is to create the Norm so that plots can be comparable, defaults to data max min
    c_min = kwargs.get('c_min',data.min())
    c_max = kwargs.get('c_max',data.max())
    Norm = mpl.colors.Normalize(vmin=c_min,vmax=c_max)

    #im = ax.pcolormesh(lons, lats, np.roll(data,lat_num,axis=1),cmap=cmap,norm=Norm)
    im = ax.pcolormesh(lons, lats, data, cmap=cmap,norm=Norm)

    return im #this line returns the mappable object so that it can be used for the colorbar if needed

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

    # Define the bins for normalization
    if var == 'phase':
        bounds = np.arange(0, 25, 1)
    elif var == 'amp':
        bounds = np.arange(0,32,2)
    elif var == 'mean':
        bounds = np.arange(100,350,10)

    # DISCRETE COLORBAR
    if var == 'mean':
        cmap = plt.cm.jet  # define the colormap
        cmaplist = [cmap(i) for i in range(cmap.N)] # extract all colors from the .jet map
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N) # create new map
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='both')
    elif var == 'amp':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
    else: # phase
        cmap = shift_cmap(plt.cm.hsv,0.5)
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
        
    #Norm = mpl.colors.BoundaryNorm(bounds, cmap.N)

    #im = ax.pcolormesh(lons, lats, np.roll(data,lat_num,axis=1),cmap=cmap,norm=Norm)
    im = ax.pcolormesh(lons, lats, data, cmap=cmap, norm=Norm)

    return im #this line returns the mappable object so that it can be used for the colorbar if needed

def plot_data_r_sq(lat_num,lon_num,ax,data,debug=False,**kwargs):

	data = ma.masked_where(np.isnan(data),data)
	
	lons, lats = np.meshgrid(np.linspace(0.625,359.375,lon_num),np.linspace(-89.5,89.5,lat_num))

	if debug:
		for key, value in kwargs.items():
			print(key,value)
	
	# line setting the default value for the color map
	cmap = kwargs.get('cmap','jet')
	# this is to create the Norm so that plots can be comparable, defaults to data max min
	c_min = kwargs.get('c_min',data.min())
	c_max = kwargs.get('c_max',data.max())
	Norm = mpl.colors.Normalize(vmin=0,vmax=1)
	
	#im = ax.pcolormesh(lons, lats, np.roll(data,lat_num,axis=1), cmap=cmap, norm=Norm)
	im = ax.pcolormesh(lons, lats, data, cmap=cmap, norm=Norm)

	return im

def full_result(model,season,sky,year_start='2000',year_end='2020',save_fig=False,save_files=True):
    """
    Inputs:
        season: 'DJF', 'MAM', 'JJA', 'SON' (string format)
        variable: 'olr', 'olrcs' or 'lwup_sfc' (string format)
        model: model key, e.g. 'AWI' (string format)

    Returns:
        Completes the full analysis with seasonal_diurnal_cycle_AP and returns mean, amplitude and phase.
        Also produces plots of mean, amplitude and phase.

    """
    if sky == 'all':
        ext1 = 'All sky'
        ext2 = 'rlut'
    elif sky == 'clear':
        ext1 = 'Clear sky'
        ext2 = 'rlutcs'
    elif sky == 'sfc':
        ext1 = 'Lw up SFC'
        ext2 = 'lwup_sfc'
    else:
        return ValueError('Only "all", "clear", "sfc" variables accepted for sky.')

    ds = xr.open_dataset(f'/archive/Mareya.Saba/Data/GFDL_diurnal_files/{model}/atmos_diurnal_cmip.2000-2014.{ext2}.time_shift.nc')
    print(f'full_result: dataset at "/archive/Mareya.Saba/Data/GFDL_diurnal_files/{model}/atmos_diurnal_cmip.2000-2014.{ext2}.time_shift.nc" read')
    
    ds_season = convert_lst_group(ds, season, ext2)
    
    lat, lon, mean, mean_nolst, amplitude, amplitude_nolst, phase, phase_nolst, times, times_nolst, var_means, var_means_nolst = seasonal_diurnal_cycle_AP(ds_season)

    # GET MIN AND MAX LAT AND LON COORDINATES
    lat_num = len(ds['lat'].values)
    lon_num = len(ds['lon'].values)

    lat_min = ds['lat'].min()
    lat_max = ds['lat'].max()

    lon_min = ds['lon'].min()
    lon_max = ds['lon'].max()

    # PLOT MEAN
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})

    background_plot(ax,lon_labels=True,lat_labels=True) # This creates the blank canvas
    im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,mean,var='mean')
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('Wm$^{-2}$',fontsize=12)
    if save_fig == True:
        #plt.savefig(f'Figures/cm4_mean_{season}_{year_start}_{year_end}.png',bbox_inches='tight')
        plt.savefig(f'{home_dir}/Figures/{ext1}/{model.lower()}_diurnal_{ext2}_mean_{season}.png',bbox_inches='tight')
    plt.show()

    # PLOT AMPLITUDE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})

    background_plot(ax,lon_labels=True,lat_labels=True) # This creates the blank canvas
    im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,amplitude,var='amp')
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('Wm$^{-2}$',fontsize=12)
    if save_fig == True:
        #plt.savefig(f'Figures/cm4_amp_{season}_{year_start}_{year_end}.png',bbox_inches='tight')
        plt.savefig(f'{home_dir}/Figures/{ext1}/{model.lower()}_diurnal_{ext2}_amp_{season}.png',bbox_inches='tight')
    plt.show()

    # PLOT PHASE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})

    background_plot(ax,lon_labels=True,lat_labels=True) # create the blank canvas
    im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,phase,var='phase')
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('h',fontsize=12)
    plt.title('Phase LST (not continuous)')
    plt.show()

    # PLOT PHASE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})

    background_plot(ax,lon_labels=True,lat_labels=True) # create the blank canvas
    im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,phase_nolst,var='phase')
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('h',fontsize=12)
    if save_fig == True:
        #plt.savefig(f'Figures/cm4_phase_{season}_{year_start}_{year_end}.png',bbox_inches='tight')
        plt.savefig(f'{home_dir}/Figures/{ext1}/{model.lower()}_diurnal_{ext2}_phase_{season}.png',bbox_inches='tight')
    plt.show()


    if save_files == True:
        output_dir = f'{home_dir}/CM4_AM4_Output/OLR/{ext1.replace(" ", "_")}'
        os.makedirs(output_dir, exist_ok=True)

        ds_out = xr.Dataset(
            data_vars={
                'mean': (
                    ('lat', 'lon'),
                    mean,
                    {'long_name': 'seasonal mean OLR', 'units': 'W m-2'}
                ),
                'amp': (
                    ('lat', 'lon'),
                    amplitude,
                    {'long_name': 'diurnal amplitude of OLR', 'units': 'W m-2'}
                ),
                'phase': (
                    ('lat', 'lon'),
                    phase,
                    {'long_name': 'diurnal phase of OLR', 'units': 'hour'}
                ),
                'var_means': (
                    ('time_bin', 'lat', 'lon'),
                    var_means,
                    {'long_name': 'mean OLR in each LST diurnal time bin', 'units': 'W m-2'}
                ),
                'times': (
                    ('time_bin',),
                    np.asarray(times),
                    {'long_name': 'LST hour associated with each diurnal time bin', 'units': 'hour'}
                ),
                'mean_nolst': (
                    ('lat', 'lon'),
                    mean_nolst,
                    {'long_name': 'seasonal mean OLR calculated without LST binning', 'units': 'W m-2'}
                ),
                'amp_nolst': (
                    ('lat', 'lon'),
                    amplitude_nolst,
                    {'long_name': 'diurnal amplitude of OLR calculated without LST binning', 'units': 'W m-2'}
                ),
                'phase_nolst': (
                    ('lat', 'lon'),
                    phase_nolst,
                    {'long_name': 'diurnal phase calculated from non-LST time bins and converted to LST', 'units': 'hour'}
                ),
                'var_means_nolst': (
                    ('time_bin', 'lat', 'lon'),
                    var_means_nolst,
                    {'long_name': 'mean OLR in each non-LST diurnal time bin', 'units': 'W m-2'}
                ),
                'times_nolst': (
                    ('time_bin',),
                    np.asarray(times_nolst),
                    {'long_name': 'hour associated with each non-LST diurnal time bin', 'units': 'hour'}
                ),
            },
            coords={
                'time_bin': np.arange(len(times)),
                'lat': (
                    'lat',
                    lat,
                    {
                        'standard_name': 'latitude',
                        'long_name': 'latitude',
                        'units': 'degrees_north'
                    }
                ),
                'lon': (
                    'lon',
                    lon,
                    {
                        'standard_name': 'longitude',
                        'long_name': 'longitude',
                        'units': 'degrees_east'
                    }
                ),
            },
            attrs={
                'dataset': 'GFDL diurnal model output',
                'model': model.upper(),
                'season': season,
                'sky': ext1,
                'variable': ext2,
                'description': (
                    'Seasonal diurnal OLR analysis containing both LST-binned '
                    'and no-LST mean, amplitude, phase, time-bin means, and times.'
                ),
            }
        )

        output_file = f'{output_dir}/{model.lower()}-{ext2}-{season}-diurnal.nc'
        ds_out.to_netcdf(output_file)
        print(f'full_result: saved NetCDF to {output_file}')

    return mean, amplitude, phase, times, var_means


def just_create_plots(model, season, sky, save=False):
    """
    Load a saved NetCDF output from full_result() and recreate the mean,
    amplitude, and phase plots.

    Inputs:
        model: 'AM4' or 'CM4'
        season: 'DJF', 'MAM', 'JJA', or 'SON'
        sky: 'all', 'clear', or 'sfc'
        save: whether to save figures
    """

    if sky == 'all':
        ext1 = 'All sky'
        ext2 = 'rlut'
    elif sky == 'clear':
        ext1 = 'Clear sky'
        ext2 = 'rlutcs'
    elif sky == 'sfc':
        ext1 = 'Lw up SFC'
        ext2 = 'lwup_sfc'
    else:
        raise ValueError('Only "all", "clear", "sfc" variables accepted for sky.')

    input_file = (
        f'{home_dir}/CM4_AM4_Output/OLR/{ext1.replace(" ", "_")}/'
        f'{model.lower()}-{ext2}-{season}-diurnal.nc'
    )

    ds_out = xr.open_dataset(input_file)

    lat = ds_out['lat'].values
    lon = ds_out['lon'].values

    lat_num = len(lat)
    lon_num = len(lon)

    lat_min = float(lat.min())
    lat_max = float(lat.max())
    lon_min = float(lon.min())
    lon_max = float(lon.max())

    mean = ds_out['mean'].values
    amp = ds_out['amp'].values
    phase = ds_out['phase'].values

    # PLOT MEAN
    fig, ax = plt.subplots(
        dpi=200, figsize=(7,6), nrows=1, ncols=1,
        subplot_kw={'projection': cp.crs.PlateCarree()}
    )
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(
        lat_num, lat_min, lat_max, lon_num, lon_min, lon_max,
        ax, mean, var='mean'
    )
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('Wm$^{-2}$', fontsize=12)
    if save:
        plt.savefig(
            f'{home_dir}/Figures/{ext1}/{model.lower()}_diurnal_{ext2}_mean_{season}.png',
            bbox_inches='tight'
        )
    plt.show()

    # PLOT AMPLITUDE
    fig, ax = plt.subplots(
        dpi=200, figsize=(7,6), nrows=1, ncols=1,
        subplot_kw={'projection': cp.crs.PlateCarree()}
    )
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(
        lat_num, lat_min, lat_max, lon_num, lon_min, lon_max,
        ax, amp, var='amp'
    )
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('Wm$^{-2}$', fontsize=12)
    if save:
        plt.savefig(
            f'{home_dir}/Figures/{ext1}/{model.lower()}_diurnal_{ext2}_amp_{season}.png',
            bbox_inches='tight'
        )
    plt.show()

    # PLOT PHASE
    fig, ax = plt.subplots(
        dpi=200, figsize=(7,6), nrows=1, ncols=1,
        subplot_kw={'projection': cp.crs.PlateCarree()}
    )
    background_plot(ax, lon_labels=True, lat_labels=True)
    im = plot_data_disc(
        lat_num, lat_min, lat_max, lon_num, lon_min, lon_max,
        ax, phase, var='phase', mask=True
    )
    cbar = plt.colorbar(im, shrink=0.5, aspect=30)
    cbar.ax.set_title('h', fontsize=12)
    if save:
        plt.savefig(
            f'{home_dir}/Figures/{ext1}/{model.lower()}_diurnal_{ext2}_phase_{season}.png',
            bbox_inches='tight'
        )
    plt.show()

    ds_out.close()


# %%

# %%
# Example run: CM4 all-sky OLR, JJA

mean, amplitude, phase, times, var_means = full_result(
    model='CM4',
    season='JJA',
    sky='all',
    save_fig=False,
    save_files=True
)
