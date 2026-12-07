#%%
# PURPOSE: Single source of truth for data locations and the CERES product used
#          by every figure module. Change settings HERE, not in the plotting files.
#
# Every path that is resolved is printed once, so the notebook output always
# shows exactly which files a figure was made from. Nothing falls back silently:
# a missing file raises an error, and an old-style (un-versioned) file is only
# used if ALLOW_LEGACY is True, with a warning.

import os
import warnings

HOME_DIR = '/archive/Mareya.Saba/Saved_output_analysis/Project_diurnal_OLR/'

# CERES SYN1deg-1HM product used for the paper
CERES_EDITION = '4.1'
CERES_TIME_FREQ = '1h'
CERES_YEAR_RANGE = (2000, 2014)

# Old files were saved without the edition/years in their name
# (e.g. ceres1hm-olr-JJA-diurnal.nc). Keep True until those files are renamed
# or linked to versioned names (see revisions/tools/link_legacy_ceres.py), then
# set to False so only versioned files can be used.
ALLOW_LEGACY = True

VERBOSE = True
_reported = set()


def _report(path, note=''):
    if VERBOSE and path not in _reported:
        _reported.add(path)
        print(f'[data_paths] {note}{path}')


def ceres_file_tag(edition=None, time_freq=None, year_range=None):
    edition = edition or CERES_EDITION
    time_freq = time_freq or CERES_TIME_FREQ
    year_range = year_range if year_range is not None else CERES_YEAR_RANGE
    year_tag = (f'{int(year_range[0])}-{int(year_range[1])}'
                if year_range is not None else 'all-years')
    return f'Ed{edition}_{time_freq}_{year_tag}'


def ceres_olr_nc(sky_dir, ext_var, season, removed=False, regridded=False,
                 adj=False, edition=None, year_range=None):
    """Resolve a CERES OLR NetCDF path.

    Versioned names (written by process_ceres_m1h_clean.full_result and
    post_process_ceres_m1h) are always preferred:
        ceres1hm-{var}-Ed4.1_1h_2000-2014-{season}-diurnal[-removed][-rg].nc
    The old un-versioned name is used only when ALLOW_LEGACY is True, and a
    warning says so. If neither exists a FileNotFoundError lists both.
    Adjusted (OLR_Adj) files have only ever had one, un-versioned, name.
    """
    base_dir = 'OLR_Adj' if adj else 'OLR'
    base = os.path.join(HOME_DIR, 'CERES_Output', base_dir, sky_dir)
    if regridded:
        base = os.path.join(base, 'Regridded')
    rem = '-removed' if removed else ''
    rg = '-rg' if regridded else ''

    if adj:
        path = os.path.join(base, f'ceres1hm-{ext_var}-{season}-diurnal-nolst{rem}{rg}.nc')
        if not os.path.exists(path):
            raise FileNotFoundError(f'Adjusted CERES file not found: {path}')
        _report(path, 'CERES adjusted (no edition in name): ')
        return path

    tag = ceres_file_tag(edition=edition, year_range=year_range)
    versioned = os.path.join(base, f'ceres1hm-{ext_var}-{tag}-{season}-diurnal{rem}{rg}.nc')
    if os.path.exists(versioned):
        _report(versioned, 'CERES: ')
        return versioned

    legacy = os.path.join(base, f'ceres1hm-{ext_var}-{season}-diurnal{rem}{rg}.nc')
    if ALLOW_LEGACY and os.path.exists(legacy):
        if legacy not in _reported:
            warnings.warn(
                f'Using legacy CERES file without edition in its name: {legacy}. '
                f'It is ASSUMED to be {tag}. Link/rename it to the versioned name '
                f'and set ALLOW_LEGACY = False in data_paths.py.',
                stacklevel=2)
        _report(legacy, 'CERES LEGACY: ')
        return legacy

    raise FileNotFoundError(
        'No CERES file found. Looked for:\n'
        f'  {versioned}\n'
        f'  {legacy}' + ('' if ALLOW_LEGACY else ' (ignored: ALLOW_LEGACY = False)'))


def gfdl_olr_nc(model, sky_dir, ext_var, season, removed=False):
    """Resolve an AM4/CM4 OLR NetCDF path; error if missing."""
    suffix = '-removed' if removed else ''
    path = os.path.join(HOME_DIR, 'CM4_AM4_Output', 'OLR', sky_dir,
                        f'{model}-{ext_var}-{season}-diurnal{suffix}.nc')
    if not os.path.exists(path):
        raise FileNotFoundError(f'GFDL file not found: {path}')
    _report(path, f'{model.upper()}: ')
    return path
