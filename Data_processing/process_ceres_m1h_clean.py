#%%
# AUTHOR: Mareya Saba
# DATE CREATED: 10/09/2026
# LAST EDITED: 10/09/2026
# PURPOSE: Pre-requisite functions needed to create seasonal mean, amplitude and phase plots from CERES MONTHLY HOURLY data. Updated to save results to netCDF.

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

home_dir = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/'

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

def load_ceres_file(time_freq, edition, year_range):
    """Load the concatenated CERES netCDF file.
    
    Inputs:
        edition: '4.1' or '4.2' (string)
        time_freq: '1h' or '3h' - hourly or 3-hourly data (string)
        year_range: None for all years, or tuple/list like (2000, 2014)
    
    Returns:
        ds: xarray Dataset with the concatenated CERES data
    """
    
    ceres_dir = f'/archive/Mareya.Saba/Data/CERES/SYN_hourly/Radiation_M1H_Ed{edition}'
    
    if time_freq == '1h':
        if edition == '4.1':
            filename = 'CERES_SYN1deg-1HM_Terra-Aqua-MODIS_Ed4.1_200003-202407.nc'
        elif edition == '4.2':
            filename = 'CERES_SYN1deg-1HM_Terra-Aqua-NOAA20_Ed4.2_200003-202512.nc'
        else:
            raise ValueError("Invalid edition - only '4.1' or '4.2' supported")
    elif time_freq == '3h':
        if edition == '4.1':
            filename = 'CERES_SYN1deg-1HM_Terra-Aqua-MODIS_Ed4.1_200003-202407_3hr.nc'
        elif edition == '4.2':
            filename = 'CERES_SYN1deg-1HM_Terra-Aqua-NOAA20_Ed4.2_200003-202512_3hr.nc'
        else:
            raise ValueError("Invalid edition - only '4.1' or '4.2' supported")
    else:
        raise ValueError("Invalid time_freq - only '1h' or '3h' supported")
    
    filepath = f'{ceres_dir}/{filename}'
    print(f'[load_ceres_file] Loading {filename} from {edition}')
    
    ds = xr.open_dataset(filepath, decode_times=True)

    if year_range is not None:
        start_year, end_year = year_range
        ds = ds.sel(time=slice(f'{int(start_year)}-01-01', f'{int(end_year)}-12-31'))
        print(f'[load_ceres_file] Using years {start_year}-{end_year}')
    
    return ds

def convert_lst(ds_season):
    """ Function to add 'time_LST' to seasonal xarray dataset.
    Inputs:
        ds_season: Seasonal xarray dataset (xarray.Dataset).

    Returns:
        ds_season: Updated dataset with time_LST coordinate added (xarray.Dataset).

    """

    start_time = t.time()

    # Calculate time_offset
    time_offset = ds_season['lon'] / 15.0  # Offset in hours - note this is the same as lon * (12/180)
    time_offset = pd.to_timedelta(time_offset, unit='hours')
    time_offset = time_offset.astype("timedelta64[ns]")  # Convert to timedelta64 in hours
    time_offset_da = xr.DataArray(time_offset, dims=["lon"], coords={"lon": ds_season.lon})

    # Add 'time_LST' variable
    ds_season['time_LST'] = ds_season['time'] + time_offset_da.broadcast_like(ds_season)
    
    # Extract the time of day (hours since midnight) from 'time_LST'
    time_LST = (ds_season['time_LST'] - ds_season['time_LST'].dt.floor("D")).astype("timedelta64[ns]")
    
    # Wrap time_of_day within 0-24 hours
    time_LST = time_LST % np.timedelta64(24, "h")
    
    # Create a reference datetime
    reference_datetime = pd.Timestamp("2000-03-01")
    
    # Add reference datetime to convert to datetime
    time_LST = reference_datetime + time_LST
    
    # Assign time_of_day as a new coordinate along the time, lat, lon dimensions
    ds_season = ds_season.assign_coords(time_LST=(["time", "lat", "lon"], time_LST.values))

    fin = t.time() - start_time # end timer
    print("[convert_lst] --- %s seconds --- for adding 'time_LST' to seasonal dataset" % fin)

    return ds_season

def calculations_noLST(ds_season, lat_num, lon_num, time_freq):

    num_hours = 24 if time_freq == '1h' else 8
    
    var_means = np.zeros((num_hours, lat_num, lon_num))
    times = []
    nan_count = np.zeros((num_hours, lat_num, lon_num))

    for i in range(num_hours):

        var_sum = np.zeros((lat_num, lon_num))
        number_of_days = 0
        number_of_nans = np.zeros((lat_num, lon_num))

        hour = ds_season['time.hour'].values[i] # define the hour at the i index

        ds_hourly = ds_season[ds_season["time.hour"] == hour]

        # COUNT THE NUMBER OF NAN VALUES
        number_of_nans += np.count_nonzero(np.isnan(ds_hourly.values), axis=0)

        # Add all variable values
        var_sum += np.nansum(ds_hourly.values, axis=0)
                    
        # Add the number of days to the total
        number_of_days += len(ds_hourly['time'].values)

        total = np.full((lat_num, lon_num), number_of_days)
        total = total - number_of_nans

        # Calculate mean for given hour
        mean = var_sum/total

        # Append mean and number of nans to arrays
        var_means[i] = mean
        nan_count[i] = number_of_nans

        # Make time array (depending on whether first element is half past the hour)
        if ds_season['time.minute'][0].values == 30:
            times.append(hour + 0.5)
            print('[calculations_noLST] hour %s done' % (hour + 0.5))
        else:
            times.append(hour)
            print('[calculations_noLST] hour %s done' % hour)

    #### DO THE VECTORIZED CALCULATIONS FOR MEAN, AMPLITUDE AND PHASE FOR EACH PIXEL ###
    # Calculate the mean
    mean = np.nanmean(var_means, axis=0)

    # Calculate the amplitude
    amplitude = np.nanstd(var_means, ddof=1, axis=0)

    probs = var_means / np.nansum(var_means, axis=0)

    # Calculate sum in phase equation
    summation = np.zeros((lat_num, lon_num))
    for i in range(num_hours):
        y = 2*np.pi*times[i]/24
        summation = np.add(summation, probs[i] * np.exp(y*1j))
    
    # Calculate the phase
    phase = (24/(2*np.pi)) * np.angle(summation)

    # Adjust phase values based on longitude (LST CONVERSION)
    phase = phase + (ds_season['lon'].values) * (12/180)
    
    phase[phase < 0] += 24
    phase[phase > 24] -= 24
    
    return mean, amplitude, phase, times, var_means, nan_count

def calculations_LST(ds_season, lat_num, lon_num, time_freq):

    num_hours = 24 if time_freq == '1h' else 8
    hours = np.arange(0,24,1) if time_freq == '1h' else np.arange(0,24,3)
    bin_width = 1 if time_freq == '1h' else 3
    minute_offset = 0.5 if ds_season['time.minute'][0].values == 30 else 0.0

    lst_hour = (
        ds_season.time_LST.dt.hour
        + ds_season.time_LST.dt.minute / 60.0
        + ds_season.time_LST.dt.second / 3600.0)
    
    var_means = np.zeros((num_hours, lat_num, lon_num))
    times = []

    for i in range(num_hours):
        center = hours[i] + minute_offset
        # Circular local-time binning avoids longitude-dependent aliasing from strict dt.hour matching.
        delta = ((lst_hour - center + 12) % 24) - 12
        mask = np.abs(delta) < (bin_width / 2)
        ds_hourly = ds_season.where(mask, other=np.nan)
        
        mean_hour = ds_hourly.mean(dim=['time'], skipna=True)
        var_means[i] = mean_hour.values

        times.append(center)
        print('[calculations_LST] hour %s done' % center)
                    
    # DO THE VECTORIZED CALCULATIONS FOR MEAN, AMPLITUDE AND PHASE FOR EACH PIXEL
    # Calculate the mean
    mean = np.nanmean(var_means, axis=0)

    # Calculate the amplitude
    amplitude = np.nanstd(var_means, ddof=1, axis=0)

    probs = var_means / np.nansum(var_means, axis=0)

    # Calculate sum in phase equation
    summation = np.zeros((lat_num, lon_num))
    for i in range(num_hours):
        y = 2*np.pi*times[i]/24
        summation = np.add(summation, probs[i] * np.exp(y*1j))
    
    # Calculate the phase
    phase = (24/(2*np.pi)) * np.angle(summation)

    phase[phase < 0] += 24
    phase[phase > 24] -= 24

    return mean, amplitude, phase, times, var_means

def seasonal_diurnal_cycle_AP(season, lvl, wave, sky, time_freq, edition, year_range):
    """
    Inputs:
        season: 'DJF', 'MAM', 'JJA', 'SON' (string format)
        lvl: 'toa' or 'sfc'
        wave: 'sw', 'lw', 'wn', or 'lw_minus_wn'
        sky: 'all', 'clear', or 'pristine' (as applicable)
        edition: '4.1' or '4.2'
        time_freq: '1h' or '3h'
        year_range: None for all years, or tuple/list like (2000, 2014)

    Returns:
        mean, amplitude, phase (for all pixels)

    """

    start_time = t.time()

    if lvl == 'toa':
        if wave == 'lw':
            if sky == 'all':
                variable = 'toa_lw_all_1hm'
            elif sky == 'clear':
                variable = 'toa_lw_clr_1hm'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")
        elif wave == 'sw':
            if sky == 'all':
                variable = 'toa_sw_all_1hm'
            elif sky == 'clear':
                variable = 'toa_sw_clr_1hm'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")
        elif wave == 'wn':
            if sky == 'all':
                variable = 'toa_wn_all_1hm'
            elif sky == 'clear':
                variable = 'toa_wn_clr_1hm'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")
        elif wave == 'lw_minus_wn':
            if sky == 'all':
                variable = 'toa_lw_minus_wn_all_1hm'
            elif sky == 'clear':
                variable = 'toa_lw_minus_wn_clr_1hm'
        else:
            raise ValueError("Invalid input for wave - only use 'lw', 'sw' or 'wn'")
    
    elif lvl == 'sfc':
        if wave == 'lw':
            if sky == 'all':
                variable = 'ini_sfc_lw_up_all_1hm'
            elif sky == 'clear':
                variable = 'ini_sfc_lw_up_clr_1hm'
            elif sky == 'pristine':
                variable = 'ini_sfc_lw_up_pri_1hm'
            else:
                raise ValueError("Invalid input for sky - only use 'all', 'clear' or 'pristine'")
        elif wave == 'sw':
            if sky == 'all':
                variable = 'ini_sfc_sw_up_all_1hm'
            elif sky == 'clear':
                variable = 'ini_sfc_sw_up_clr_1hm'
            elif sky == 'pristine':
                variable = 'ini_sfc_sw_up_pri_1hm'
            else:
                raise ValueError("Invalid input for sky - only use 'all', 'clear' or 'pristine'")
        else:
            raise ValueError("Invalid input for wave - only use 'lw', 'sw' or 'wn'")
    else:
        raise ValueError("Invalid input for lvl - only use 'toa' or 'sfc'")
    
    ds = load_ceres_file(edition=edition, time_freq=time_freq, year_range=year_range)

    # Get the number of lat and lon coordinates
    lat_num = len(ds['lat'].values)
    lon_num = len(ds['lon'].values)
    
    lat_min = float(ds['lat'].min().values)
    lat_max = float(ds['lat'].max().values)

    lon_min = float(ds['lon'].min().values)
    lon_max = float(ds['lon'].max().values)

    fin = t.time() - start_time # end timer
    print("[seasonal_diurnal_cycle_AP] --- %s seconds --- for loading CERES file and getting lat and lon coordinates" % fin)

    start_time = t.time() # start timer
    
    # Add new variables for OLR MINUS WINDOW, if that's what you are doing
    if variable == 'toa_lw_minus_wn_all_1hm':
        ds['toa_lw_minus_wn_all_1hm'] = ds['toa_lw_all_1hm'] - ds['toa_wn_all_1hm']
    elif variable == 'toa_lw_minus_wn_clr_1hm':
        ds['toa_lw_minus_wn_clr_1hm'] = ds['toa_lw_clr_1hm'] - ds['toa_wn_clr_1hm']

    # Extract only the requested variable
    ds_var = ds[variable]

    # Convert ALL pixel longitude values from 0 to 360 to -180 to 180
    ds_var = ds_var.assign_coords(lon=(((ds_var.lon + 180) % 360) - 180))

    # Keep only data from the selected season
    ds_season = ds_var[ds_var["time.season"] == season]
    
    fin = t.time() - start_time # end timer
    print("[seasonal_diurnal_cycle_AP] --- %s seconds --- for extracting variable data, correcting longitude values and selecting seasonal values" % fin)

    ds_season = convert_lst(ds_season)

    start_time = t.time() # start timer
    
    mean_nolst, amplitude_nolst, phase_nolst, times_nolst, var_means_nolst, nan_count = calculations_noLST(ds_season, lat_num, lon_num, time_freq=time_freq)

    fin = t.time() - start_time # end timer
    print("[seasonal_diurnal_cycle_AP] --- %s seconds --- for running calculations_noLST" % fin)
    
    start_time = t.time() # start timer

    mean, amplitude, phase, times, var_means = calculations_LST(ds_season, lat_num, lon_num, time_freq=time_freq)
    
    fin = t.time() - start_time # end timer
    print("[seasonal_diurnal_cycle_AP] --- %s seconds --- for running calculations_LST" % fin)

    # Preserve the exact coordinates corresponding to the output arrays.
    # Longitude has been remapped above, so these coordinate values must stay
    # paired with the current data ordering.
    lat_values = ds_season['lat'].values.copy()
    lon_values = ds_season['lon'].values.copy()

    return lat_num, lat_min, lat_max, lon_num, lon_min, lon_max, lat_values, lon_values, mean, mean_nolst, amplitude, amplitude_nolst, phase, phase_nolst, times, times_nolst, var_means, var_means_nolst, nan_count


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

def plot_data_r_sq(lat_num,lon_num,ax,data,var,debug=False,**kwargs):

    data = ma.masked_where(np.isnan(data),data)

    lons, lats = np.meshgrid(np.linspace(0.5,359.5,lon_num),np.linspace(-89.5,89.5,lat_num))

    if debug:
        for key, value in kwargs.items():
            print(key,value)
	
    # line setting the default value for the color map
    cmap = kwargs.get('cmap','jet')
    # this is to create the Norm so that plots can be comparable, defaults to data max min
    c_min = kwargs.get('c_min',data.min())
    c_max = kwargs.get('c_max',data.max())
    if var == 'rsq':
        Norm = mpl.colors.Normalize(vmin=0,vmax=1)
    elif var == 'rmse':
        Norm = mpl.colors.Normalize(vmin=0,vmax=35)
	
    #im = ax.pcolormesh(lons, lats, np.roll(data,lat_num,axis=1),cmap=cmap,norm=Norm)
    im = ax.pcolormesh(lons, lats, data,cmap=cmap,norm=Norm)

    return im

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
        bounds = np.arange(0, 25, 1)
    elif var == 'amp':
        bounds = np.arange(0,32,2)
    elif var == 'amp_wn':
        bounds = np.arange(0,19,1)
    elif var == 'amp_minus_wn':
        bounds = np.arange(0,19,1)
    elif var == 'mean':
        bounds = np.arange(100,350,10)
    elif var == 'mean_wn':
        bounds = np.arange(20,125,5)
    elif var == 'mean_minus_wn':
        bounds = np.arange(100,225,5)
    elif var == 'ratio':
        bounds = np.arange(0,1,0.05)
    elif var == 'lwcf':
        bounds = np.arange(0,90,5)
    elif var == 'r_sq':
        bounds = np.arange(0,1.1,0.1)
    elif var == 'rmse':
        bounds = np.arange(0,36,2)

    # DISCRETE COLORBAR
    if var == 'mean' or var == 'mean_wn' or var == 'mean_minus_wn':
        cmap = plt.cm.jet  # define the colormap
        cmaplist = [cmap(i) for i in range(cmap.N)] # extract all colors from the .jet map
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N) # create new map
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='both')
    elif var == 'amp' or var == 'amp_wn' or var == 'amp_minus_wn':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
    elif var == 'phase': # phase
        cmap = shift_cmap(plt.cm.hsv,0.5)
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    elif var == 'ratio':
        cmap = plt.cm.jet
        cmaplist = [cmap(i) for i in range(cmap.N)]
        cmap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplist, cmap.N)
        Norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend='max')
    elif var == 'lwcf':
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

def full_result(season, lvl, wave, sky, edition='4.1', time_freq='1h', year_range=(2000,2014), save_fig=False, save_files=True):
    """
    Inputs:
        season: 'DJF', 'MAM', 'JJA', 'SON' (string format)
        lvl: 'toa' or 'sfc' (string format)
        wave: 'lw', 'sw', 'wn', or 'lw_minus_wn' (string format)
        sky: 'all', 'clear', or 'pristine' (string format, as applicable)
        edition: '4.1' or '4.2' (string format)
        time_freq: '1h' or '3h' - hourly or 3-hourly data (string)
        year_range: None for all years, or tuple/list like (2000, 2014)
        save_fig: whether to save figures (boolean)
        save_files: whether to save all analysis outputs to one NetCDF file (boolean)

    Returns:
        Completes the full analysis with seasonal_diurnal_cycle_AP and returns mean, amplitude and phase.
        Also produces plots of mean, amplitude and phase.

    """

    if lvl == 'toa':
        sub_dir = 'Obs_TOA'
        if wave == 'lw':
            ext0 = 'OLR'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'olr'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'olr_clr'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")

        elif wave == 'sw':
            ext0 = 'OSW'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_sw'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_sw_clr'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")

        elif wave == 'wn':
            ext0 = 'Window'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_wn'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_wn_clr'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")

        elif wave == 'lw_minus_wn':
            ext0 = 'Window'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_olr_minus_wn'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_olr_minus_wn_clr'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")

        else:
            raise ValueError("Invalid input for wave - only use 'lw', 'sw' or 'wn'")
            
    elif lvl == 'sfc':
        sub_dir = 'Initial_SFC'
        if sky == 'all':
            ext1 = 'Lw up SFC'
            ext2 = 'lwup_sfc_all'
        elif sky == 'clear':
            ext1 = 'Lw up SFC'
            ext2 = 'lwup_sfc_clr'
        elif sky == 'pristine':
            ext1 = 'Lw up SFC'
            ext2 = 'lwup_sfc_pri'
        else:
            raise ValueError("Invalid input for sky - only use 'all', 'clear' or 'pristine'")
    else:
        raise ValueError("Invalid input for lvl - only use 'toa' or 'sfc'")
    
    lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,lat_values,lon_values,mean,mean_nolst,amplitude,amplitude_nolst,phase,phase_nolst,times,times_nolst,var_means,var_means_nolst,nan_count = seasonal_diurnal_cycle_AP(season,lvl,wave,sky,edition=edition,time_freq=time_freq,year_range=year_range)
    year_tag = f'{int(year_range[0])}-{int(year_range[1])}' if year_range is not None else 'all-years'
    file_tag = f'Ed{edition}_{time_freq}_{year_tag}'

    # PLOT MEAN
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})
    background_plot(ax,lon_labels=True,lat_labels=True) # This creates the blank canvas
    if wave == 'wn':
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,mean_nolst,var='mean_wn')
    elif wave == 'lw_minus_wn':
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,mean_nolst,var='mean_minus_wn')
    else:
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,mean_nolst,var='mean')
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('Wm$^{-2}$',fontsize=12)
    #plt.title('Mean')
    if save_fig == True:
        plt.savefig(f'{home_dir}/Figures/{ext0}/{ext1}/ceres1hm_{ext2}_{file_tag}_mean_{season}.png',bbox_inches='tight')
    plt.show()

    # PLOT AMPLITUDE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})
    background_plot(ax,lon_labels=True,lat_labels=True) # This creates the blank canvas
    if wave == 'wn':
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,amplitude_nolst,var='amp_wn')
    elif wave == 'lw_minus_wn':
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,amplitude_nolst,var='amp_minus_wn')
    else:
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,amplitude_nolst,var='amp')
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('Wm$^{-2}$',fontsize=12)
    #plt.title('Amplitude')
    if save_fig == True:
        plt.savefig(f'{home_dir}/Figures/{ext0}/{ext1}/ceres1hm_{ext2}_{file_tag}_amp_{season}.png',bbox_inches='tight')
    plt.show()

    # PLOT PHASE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})
    background_plot(ax,lon_labels=True,lat_labels=True) # create the blank canvas
    im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,phase,var='phase',mask=True)
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('h',fontsize=12)
    plt.title('Phase LST (not continuous, not saved)')
    plt.show()

    # PLOT PHASE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})
    background_plot(ax,lon_labels=True,lat_labels=True) # create the blank canvas
    im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,phase_nolst,var='phase',mask=True)
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('h',fontsize=12)
    #plt.title('Phase')
    if save_fig == True:
        plt.savefig(f'{home_dir}/Figures/{ext0}/{ext1}/ceres1hm_{ext2}_{file_tag}_phase_{season}.png',bbox_inches='tight')
    plt.show()

    if save_files == True:
        # Save all ten analysis outputs from this full_result() run in ONE NetCDF file.
        times = np.asarray(times, dtype=float)
        times_nolst = np.asarray(times_nolst, dtype=float)

        if len(times) != len(times_nolst):
            raise ValueError(
                f"times and times_nolst have different lengths: "
                f"{len(times)} vs {len(times_nolst)}"
            )

        ntime = len(times)

        ds_out = xr.Dataset(
            data_vars={
                "mean": (
                    ("lat", "lon"), mean,
                    {"long_name": "seasonal mean", "units": "W m-2", "time_basis": "LST"}
                ),
                "phase": (
                    ("lat", "lon"), phase,
                    {"long_name": "diurnal phase", "units": "hour", "time_basis": "LST"}
                ),
                "amp": (
                    ("lat", "lon"), amplitude,
                    {"long_name": "diurnal amplitude", "units": "W m-2", "time_basis": "LST"}
                ),
                "times": (
                    ("time_bin",), times,
                    {"long_name": "LST time associated with each diurnal bin", "units": "hour"}
                ),
                "var_means": (
                    ("time_bin", "lat", "lon"), var_means,
                    {"long_name": "mean value in each LST diurnal bin", "units": "W m-2"}
                ),
                "mean_nolst": (
                    ("lat", "lon"), mean_nolst,
                    {"long_name": "seasonal mean calculated without LST binning", "units": "W m-2"}
                ),
                "phase_nolst": (
                    ("lat", "lon"), phase_nolst,
                    {"long_name": "diurnal phase calculated without LST binning", "units": "hour"}
                ),
                "amp_nolst": (
                    ("lat", "lon"), amplitude_nolst,
                    {"long_name": "diurnal amplitude calculated without LST binning", "units": "W m-2"}
                ),
                "times_nolst": (
                    ("time_bin",), times_nolst,
                    {"long_name": "time associated with each non-LST diurnal bin", "units": "hour"}
                ),
                "var_means_nolst": (
                    ("time_bin", "lat", "lon"), var_means_nolst,
                    {"long_name": "mean value in each non-LST diurnal bin", "units": "W m-2"}
                ),
            },
            coords={
                "time_bin": (
                    "time_bin", np.arange(ntime),
                    {"long_name": "diurnal time-bin index"}
                ),
                "lat": (
                    "lat", lat_values,
                    {
                        "standard_name": "latitude",
                        "long_name": "latitude",
                        "units": "degrees_north",
                    }
                ),
                "lon": (
                    "lon", lon_values,
                    {
                        "standard_name": "longitude",
                        "long_name": "longitude",
                        "units": "degrees_east",
                    }
                ),
            },
            attrs={
                "dataset": "CERES SYN1deg",
                "edition": str(edition),
                "time_frequency": time_freq,
                "season": season,
                "level": lvl,
                "wave": wave,
                "sky": sky,
                "variable_tag": ext2,
                "year_range": year_tag,
                "description": (
                    "Seasonal CERES diurnal-cycle analysis produced by full_result(). "
                    "Contains LST and no-LST mean, amplitude, phase, times, and var_means."
                ),
            },
        )

        output_dir = f'{home_dir}/CERES_Output/{ext0}/{ext1}'
        os.makedirs(output_dir, exist_ok=True)

        output_file = f'{output_dir}/ceres1hm-{ext2}-{file_tag}-{season}-diurnal.nc'
        ds_out.to_netcdf(output_file, mode='w')

        print(f'[full_result] Saved NetCDF: {output_file}')

    return mean, amplitude, phase, times, var_means, nan_count

def just_create_plots(season,lvl,wave,sky,edition='4.1',time_freq='1h',year_range=(2000,2014),save_fig=False):
    """
    Load a previously saved full_result() NetCDF file and recreate the
    seasonal mean, amplitude, and phase plots.

    Spatial grid information is read directly from the NetCDF file, so
    lat_num, lat_min, lat_max, lon_num, lon_min, and lon_max do not need
    to be supplied manually.

    Inputs:
        season: 'DJF', 'MAM', 'JJA', or 'SON'
        lvl: 'toa' or 'sfc'
        wave: 'lw', 'sw', 'wn', or 'lw_minus_wn'
        sky: 'all', 'clear', or 'pristine' (where applicable)
        edition: '4.1' or '4.2'
        time_freq: '1h' or '3h'
        year_range: None for all years, or tuple/list such as (2000, 2014)
        save_fig: whether to save figures

    Returns:
        None. Produces plots of mean, amplitude, and phase.
    """

    if lvl == 'toa':
        sub_dir = 'Obs_TOA'
        if wave == 'lw':
            ext0 = 'OLR'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'olr'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'olr_clr'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")

        elif wave == 'sw':
            ext0 = 'OSW'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_sw'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_sw_clr'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")

        elif wave == 'wn':
            ext0 = 'Window'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_wn'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_wn_clr'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")

        elif wave == 'lw_minus_wn':
            ext0 = 'Window'
            if sky == 'all':
                ext1 = 'All_sky'
                ext2 = 'toa_olr_minus_wn'
            elif sky == 'clear':
                ext1 = 'Clear_sky'
                ext2 = 'toa_olr_minus_wn_clr'
            else:
                raise ValueError("Invalid input for sky - only use 'all' or 'clear'")

        else:
            raise ValueError("Invalid input for wave - only use 'lw', 'sw', 'wn' or 'lw_minus_wn'")

    elif lvl == 'sfc':
        ext0 = 'Lw_up_SFC'
        sub_dir = 'Initial_SFC'
        ext1 = 'Lw_up_SFC'
        if sky == 'all':
            ext2 = 'lwup_sfc_all'
        elif sky == 'clear':
            ext2 = 'lwup_sfc_clr'
        elif sky == 'pristine':
            ext2 = 'lwup_sfc_pri'
        else:
            raise ValueError("Invalid input for sky - only use 'all', 'clear' or 'pristine'")
    else:
        raise ValueError("Invalid input for lvl - only use 'toa' or 'sfc'")

    year_tag = f'{int(year_range[0])}-{int(year_range[1])}' if year_range is not None else 'all-years'
    file_tag = f'Ed{edition}_{time_freq}_{year_tag}'

    nc_file = f'{home_dir}/CERES_Output/{ext0}/{ext1}/ceres1hm-{ext2}-{file_tag}-{season}-diurnal.nc'
    ds_saved = xr.open_dataset(nc_file)

    # Load the variables needed for plotting.
    mean_nolst = ds_saved['mean_nolst'].values
    phase = ds_saved['phase'].values
    phase_nolst = ds_saved['phase_nolst'].values
    amplitude_nolst = ds_saved['amp_nolst'].values

    # Read the spatial grid directly from the NetCDF file.
    lat = ds_saved['lat'].values
    lon = ds_saved['lon'].values

    lat_num = len(lat)
    lon_num = len(lon)
    lat_min = float(np.nanmin(lat))
    lat_max = float(np.nanmax(lat))
    lon_min = float(np.nanmin(lon))
    lon_max = float(np.nanmax(lon))

    print(f'[just_create_plots] Loaded: {nc_file}')
    print(f'[just_create_plots] Grid: {lat_num} lat x {lon_num} lon')
    print(f'[just_create_plots] Latitude range: {lat_min} to {lat_max}')
    print(f'[just_create_plots] Longitude range: {lon_min} to {lon_max}')

    # PLOT MEAN
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})
    background_plot(ax,lon_labels=True,lat_labels=True)
    if wave == 'wn':
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,mean_nolst,var='mean_wn')
    elif wave == 'lw_minus_wn':
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,mean_nolst,var='mean_minus_wn')
    else:
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,mean_nolst,var='mean')
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('Wm$^{-2}$',fontsize=12)
    if save_fig == True:
        plt.savefig(f'{home_dir}/Figures/{ext0}/{ext1}/ceres1hm_{ext2}_{file_tag}_mean_{season}.png',bbox_inches='tight')
    plt.show()

    # PLOT AMPLITUDE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})
    background_plot(ax,lon_labels=True,lat_labels=True)
    if wave == 'wn':
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,amplitude_nolst,var='amp_wn')
    elif wave == 'lw_minus_wn':
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,amplitude_nolst,var='amp_minus_wn')
    else:
        im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,amplitude_nolst,var='amp')
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('Wm$^{-2}$',fontsize=12)
    if save_fig == True:
        plt.savefig(f'{home_dir}/Figures/{ext0}/{ext1}/ceres1hm_{ext2}_{file_tag}_amp_{season}.png',bbox_inches='tight')
    plt.show()

    # PLOT LST PHASE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})
    background_plot(ax,lon_labels=True,lat_labels=True)
    im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,phase,var='phase',mask=True)
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('h',fontsize=12)
    plt.title('Phase LST (not continuous, not saved)')
    plt.show()

    # PLOT NO-LST PHASE
    fig, ax = plt.subplots(dpi=200,figsize=(7,6),nrows=1,ncols=1,subplot_kw={'projection': cp.crs.PlateCarree()})
    background_plot(ax,lon_labels=True,lat_labels=True)
    im = plot_data_disc(lat_num,lat_min,lat_max,lon_num,lon_min,lon_max,ax,phase_nolst,var='phase',mask=True)
    cbar = plt.colorbar(im,shrink=0.5,aspect=30)
    cbar.ax.set_title('h',fontsize=12)
    if save_fig == True:
        plt.savefig(f'{home_dir}/Figures/{ext0}/{ext1}/ceres1hm_{ext2}_{file_tag}_phase_{season}.png',bbox_inches='tight')
    plt.show()

    ds_saved.close()

# %%

# Example run: CERES all-sky OLR, JJA

mean, amplitude, phase, times, var_means, nan_count = full_result(
    season='JJA',
    lvl='toa',
    wave='lw',
    sky='all',
    edition='4.2',
    time_freq='1h',
    year_range=(2000, 2014),
    save_fig=False,
    save_files=True
)