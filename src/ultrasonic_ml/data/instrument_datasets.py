'''Time-stamped instrument data (pressure, temperature, ...) built from log files and cached in HDF5.

Each instrument gets one HDF5 file, separate from the acoustic HDF5 file, so one log can serve several experiments::

    <group_name>/                 e.g. 'pressure', 'thermocouple'
    |--time         f8 (N,)       Unix seconds (UTC), strictly increasing
    |--<variable>   f8 (N,)       one dataset per measured quantity, e.g. 'pressure', 'temperature_1'
    |   |--attrs: unit
    |--attrs: instrument, variables, time_units, timezone, source_files (time-ordered),
              file_meta (JSON list, one dict per source file: format specific details and rows kept/dropped)

Child classes implement the file format through the hooks `read_file`, `first_time` (optional, for speed) and
`valid_mask` (optional). An AcousticDatabase matches its `time_collected` to the instrument with
`AcousticDatabase.match_instrument`, which only uses the `Instrument` interface below.
'''

import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE" # Disable HDF5 file locking, matches acoustic_datasets

import json
from datetime import datetime
from typing import Protocol
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import pandas as pd
from dateutil.tz import tzlocal

from ..utils import print_h5_schema


class Instrument(Protocol):
    '''What `AcousticDatabase.match_instrument` needs from an instrument. `InstrumentDataset` provides all of it,
    but any object with these members works.'''
    group_name: str                 # e.g. 'pressure'
    h5_name: str                    # recorded in the matched attrs, for provenance
    variables: tuple                # e.g. ('pressure',)
    units: dict                     # variable -> unit
    sampling_interval: float        # median time between readings, in seconds

    def nearest(self, query_times: np.ndarray, max_dt: float | None = None, variable: str | None = None) -> dict: ...
    def window_mean(self, query_times: np.ndarray, window: float, min_samples: int = 1, variable: str | None = None) -> dict: ...


class InstrumentDataset:
    '''Base class for time-stamped instrument data built from log files and stored in an HDF5 file (layout above).

    Files are sorted by their first time, repeated timestamps are re-timed (`spread_repeats`), and rows that overlap
    earlier data or go backwards in time are dropped. Files can be added later (`add_files`).
    '''

    group_name = 'instrument'       # Hook: HDF5 group name
    instrument = 'instrument'       # Hook: human readable instrument name, stored in attrs
    variables: tuple = ()           # Hook: names of the measured quantities, one dataset each

    def __init__(self, parent_folder: str, h5_name: str, files: list, timezone: str | None = 'America/New_York', overwrite: bool = False):
        '''Initialize the InstrumentDataset. Builds the HDF5 cache from the files if it does not exist,
        otherwise only files not already in it are read.

        Parameters
        ----------
        parent_folder : str
            The folder containing the HDF5 file.
        h5_name : str
            The name of the HDF5 file.
        files : list
            The log files to load. Order does not matter, they are sorted by their first time.
        timezone : str | None, optional
            IANA timezone the logs were recorded in, used to convert naive datetimes to Unix time.
            By default 'America/New_York' (US Eastern). None uses the local timezone of this machine.
        overwrite : bool, optional
            Rebuild the HDF5 cache from the files even if it exists, by default False.
        '''
        self.parent_folder = parent_folder
        self.h5_name = f'{self.parent_folder}/{h5_name}'
        self.files = files
        self.timezone = ZoneInfo(timezone) if timezone else tzlocal()
        self.time = np.empty(0) # cached time array, used for nearest-time lookups
        self.units = {}

        if overwrite or not self.has_group(): self.build_h5(self.files)
        else: self.add_files(self.files)
        self.load_time()

    __len__ = lambda self: len(self.time)

    # -------------------------------------------------------------------------
    # Hooks
    # -------------------------------------------------------------------------

    def read_file(self, file_path: str) -> tuple[np.ndarray, dict, dict, dict]:
        '''Hook: read one log file.

        Parameters
        ----------
        file_path : str
            The log file.

        Returns
        -------
        tuple[np.ndarray, dict, dict, dict]
            time (Unix seconds, see `to_unix`), {variable: values}, {variable: unit},
            and meta: format specific details stored in file_meta (e.g. the selected channel).
        '''
        raise NotImplementedError

    def first_time(self, file_path: str) -> float:
        '''Hook: the first time in a file, used to sort files and to decide between append and rebuild.
        The default reads the whole file; override it to read only the first row.'''
        return self.read_file(file_path)[0][0]

    def valid_mask(self, values: dict) -> np.ndarray:
        '''Hook: rows with physically possible readings. Invalid rows are dropped before repeated timestamps
        are re-timed. By default a row is valid if every variable is finite.

        Parameters
        ----------
        values : dict
            {variable: values} of one file.

        Returns
        -------
        np.ndarray
            Boolean mask of rows to keep.
        '''
        return np.logical_and.reduce([np.isfinite(v) for v in values.values()])

    # -------------------------------------------------------------------------
    # Database
    # -------------------------------------------------------------------------

    def open_h5(self, mode='a') -> h5py.File:
        '''Open the HDF5 file.

        Parameters
        ----------
        mode : str, optional
            The mode to open the file in, by default 'a'.

        Returns
        -------
        h5py.File
            The open h5py file.
        '''
        return h5py.File(self.h5_name, mode)

    def has_group(self) -> bool:
        '''Check if the HDF5 file exists and contains the instrument group.'''
        if not os.path.exists(self.h5_name): return False
        with self.open_h5('r') as h5: return self.group_name in h5

    def print_schema(self):
        '''Print the schema of the HDF5 file. See `utils.print_h5_schema`.'''
        print_h5_schema(self.h5_name)

    @property
    def added_files(self) -> list:
        '''The source files already written to the HDF5 file (absolute paths, in time order).'''
        if not self.has_group(): return []
        with self.open_h5('r') as h5: return [str(f) for f in h5[self.group_name].attrs['source_files']]

    @property
    def file_meta(self) -> list[dict]:
        '''Per source file details: format specific meta (e.g. channel) and rows kept/dropped.'''
        with self.open_h5('r') as h5: return json.loads(h5[self.group_name].attrs.get('file_meta', '[]'))

    def build_h5(self, files: list):
        '''Create (or replace) the instrument group and write the files to it.

        Parameters
        ----------
        files : list
            The log files. Order does not matter, they are sorted by their first time.
        '''
        with self.open_h5() as h5:
            if self.group_name in h5: del h5[self.group_name]
            group = h5.create_group(self.group_name)
            group.create_dataset('time', shape=(0,), maxshape=(None,), dtype='f8', chunks=True)
            for variable in self.variables:
                group.create_dataset(variable, shape=(0,), maxshape=(None,), dtype='f8', chunks=True).attrs['unit'] = ''
            group.attrs['instrument'] = self.instrument
            group.attrs['variables'] = np.array(self.variables, dtype=h5py.string_dtype())
            group.attrs['time_units'] = 'unix seconds (UTC)'
            group.attrs['timezone'] = str(self.timezone) if isinstance(self.timezone, ZoneInfo) else f'local ({datetime.now().astimezone().tzname()})'
            group.attrs['source_files'] = np.array([], dtype=h5py.string_dtype())
            group.attrs['file_meta'] = '[]'
        self.write_files(self.order_files(self.unique_paths(files)))

    def add_files(self, files: list):
        '''Append files that are not already in the HDF5 file.
        New files that start after the stored data are appended. If any new file starts at or before
        the last stored time, the group is rebuilt from all files (stored + new) so the data stays in time order.

        Parameters
        ----------
        files : list
            The log files. Already added files are skipped, so the full list can be passed every time.
        '''
        added = self.added_files
        new = [f for f in self.unique_paths(files) if f not in added]
        if not new: return
        new = self.order_files(new)

        with self.open_h5('r') as h5:
            time_dset = h5[self.group_name]['time']
            last_time = time_dset[-1] if time_dset.shape[0] else -np.inf

        if self.first_time(new[0]) <= last_time:
            print('New files start before the end of the stored data, rebuilding from all files')
            self.build_h5(added + new)
        else: self.write_files(new)
        self.load_time()

    @staticmethod
    def unique_paths(files: list) -> list:
        '''Absolute paths with duplicates removed, keeping the first occurrence.'''
        return list(dict.fromkeys(os.path.abspath(f) for f in files))

    def write_files(self, files: list):
        '''Append time-ordered files to the instrument group. Each file is read whole, then appended with one write
        per variable. Invalid rows (`valid_mask`) and rows that overlap a previous file or go backwards in time
        are dropped. Rows with repeated timestamps are kept and re-timed (see `spread_repeats`).

        Parameters
        ----------
        files : list
            The log files, already in time order (see `order_files`).
        '''
        with self.open_h5() as h5:
            group = h5[self.group_name]
            time_dset = group['time']
            last_time = time_dset[-1] if time_dset.shape[0] else -np.inf
            file_meta = json.loads(group.attrs.get('file_meta', '[]'))

            for file_path in files:
                time, values, units, meta = self.read_file(file_path)
                n_rows = len(time)

                # Drop invalid readings first, so they do not take a slot when repeated timestamps are re-timed
                valid = self.valid_mask(values)
                time, values = time[valid], {k: v[valid] for k, v in values.items()}

                # Resolve repeated timestamps, then drop rows overlapping previous data or going backwards
                time, n_retimed, n_extra = self.spread_repeats(time)
                ordered = self.monotonic_mask(time, last_time)
                time, values = time[ordered], {k: v[ordered] for k, v in values.items()}
                if len(time): last_time = time[-1]

                # Append to the resizable datasets, one write per variable
                n = time_dset.shape[0]
                for name, data in {'time': time, **values}.items():
                    group[name].resize((n + len(time),))
                    group[name][n:] = data

                # Units: keep the first seen, warn on a change
                for variable, unit in units.items():
                    stored = group[variable].attrs.get('unit', '')
                    if not stored: group[variable].attrs['unit'] = unit
                    elif unit != stored: print(f"Warning: {os.path.basename(file_path)} {variable} unit '{unit}', stored unit is '{stored}'")

                counts = dict(rows=n_rows, kept=len(time), dropped_invalid=int((~valid).sum()),
                              dropped_order=int((~ordered).sum()), retimed=n_retimed, extra_decimal=n_extra)
                file_meta.append({'file': file_path, **meta, **counts})
                details = ', '.join(f'{k}={v}' for k, v in meta.items())
                print(f'{os.path.basename(file_path)}: {details + ", " if details else ""}kept {len(time)}/{n_rows} rows. '
                      f'Dropped: {counts["dropped_invalid"]} invalid, {counts["dropped_order"]} covered by earlier data or out of order. '
                      f'Re-timed: {n_retimed} rows with repeated timestamps ({n_extra} needed an extra decimal place)')

            group.attrs['source_files'] = np.array([*group.attrs['source_files'], *files], dtype=h5py.string_dtype())
            group.attrs['file_meta'] = json.dumps(file_meta)

    def set_timezone(self, timezone: str | None):
        '''Change the timezone the logs are read in, and rebuild the HDF5 group from the same source files.

        Parameters
        ----------
        timezone : str | None
            IANA timezone, e.g. 'America/Chicago'. None uses the local timezone of this machine.
        '''
        self.timezone = ZoneInfo(timezone) if timezone else tzlocal()
        self.build_h5(self.added_files)
        self.load_time()

    def load_time(self):
        '''Load the time array and units into memory. Values stay on disk and are read on demand.'''
        with self.open_h5('r') as h5:
            group = h5[self.group_name]
            self.time = group['time'][:]
            # 'unit' on the group is the layout before one dataset per variable
            self.units = {v: str(group[v].attrs.get('unit', group.attrs.get('unit', ''))) for v in self.variables if v in group}

    @property
    def sampling_interval(self) -> float:
        '''Median time between readings, in seconds.'''
        return float(np.median(np.diff(self.time))) if len(self.time) > 1 else np.nan

    def _variable(self, variable: str | None) -> str:
        '''The variable to read: `variable`, or the first one by default.'''
        variable = variable or self.variables[0]
        if variable not in self.variables: raise KeyError(f'{variable} not in {self.variables}')
        return variable

    def get_data(self, start: int = 0, stop: int | None = None, variable: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        '''Read a slice of the time and one variable.

        Parameters
        ----------
        start : int, optional
            The start index, by default 0.
        stop : int | None, optional
            The stop index, by default None (end of the data).
        variable : str | None, optional
            The variable, by default the first.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The time and variable arrays.
        '''
        with self.open_h5('r') as h5:
            return self.time[start:stop], h5[self.group_name][self._variable(variable)][start:stop]

    # -------------------------------------------------------------------------
    # Files
    # -------------------------------------------------------------------------

    def to_unix(self, time: pd.Series) -> np.ndarray:
        '''Convert a time column to Unix time (seconds since 1970-01-01 UTC).
        Naive datetimes (no timezone in the file) are interpreted in `self.timezone`.

        Parameters
        ----------
        time : pd.Series
            The time column: datetime-like, Excel serial days, or Unix seconds.

        Returns
        -------
        np.ndarray
            The times in Unix seconds. Unparseable entries are NaN.

        Raises
        ------
        ValueError
            If the converted times fall outside a plausible Unix range (2001-2096).
        '''
        if pd.api.types.is_numeric_dtype(time):
            values = time.to_numpy(dtype=float)
            if np.nanmax(values, initial=0) < 1e6: # Excel serial days since 1899-12-30, not Unix seconds
                time = pd.Series(pd.Timestamp('1899-12-30') + pd.to_timedelta(values, unit='D'))
            else: return self.check_unix(values)

        time = pd.to_datetime(time, errors='coerce')
        if time.dt.tz is None: time = time.dt.tz_localize(self.timezone, ambiguous='NaT', nonexistent='NaT')
        return self.check_unix(((time - pd.Timestamp(0, tz='UTC')) / pd.Timedelta(seconds=1)).to_numpy(dtype=float))

    @staticmethod
    def check_unix(time: np.ndarray) -> np.ndarray:
        '''Check that times look like Unix seconds (1e9-4e9, i.e. 2001-2096). NaN entries are ignored.'''
        valid = time[~np.isnan(time)]
        if len(valid) and not ((valid > 1e9) & (valid < 4e9)).all():
            raise ValueError(f'Times do not look like Unix seconds: range {valid.min()} to {valid.max()}')
        return time

    def order_files(self, files: list) -> list:
        '''Sort files by their first time (`first_time`). Files with no readable first time are dropped.

        Parameters
        ----------
        files : list
            The log files.

        Returns
        -------
        list
            The files in increasing time order.
        '''
        first_times = {f: self.first_time(f) for f in files}
        ordered = sorted((f for f, t in first_times.items() if not np.isnan(t)), key=lambda f: first_times[f])
        dropped = [f for f, t in first_times.items() if np.isnan(t)]
        if dropped: print(f'Dropped files with no readable first time: {dropped}')
        if ordered != [f for f in files if f in ordered]: print('Files were not in time order, sorted by first time')
        return ordered

    @staticmethod
    def time_decimals(time: np.ndarray, max_decimals: int = 6) -> int:
        '''Number of decimal places the logger records time with (e.g. 3 for millisecond timestamps).

        Parameters
        ----------
        time : np.ndarray
            The times, in Unix seconds.
        max_decimals : int, optional
            The largest number of decimals checked, by default 6.

        Returns
        -------
        int
            The smallest number of decimals that represents every time exactly.
        '''
        valid = time[~np.isnan(time)]
        if not len(valid): return max_decimals
        relative = valid - np.floor(valid.min()) # small values avoid float precision loss at ~1.7e9
        for decimals in range(max_decimals + 1):
            if np.allclose(relative, np.round(relative, decimals), rtol=0, atol=10.0**-(max_decimals + 1)): return decimals
        return max_decimals

    @classmethod
    def spread_repeats(cls, time: np.ndarray, max_steps: float = 10, max_extra_decimals: int = 3) -> tuple[np.ndarray, int, int]:
        '''Re-time repeated timestamps (consecutive rows with the same time), which come from logger rounding.
        All readings are kept, including identical ones. The n rows sharing time t keep their order and are
        interpolated towards the next distinct time: the k-th row (k = 0..n-1) moves to t + k/n * (t_next - t).
        New times are rounded to the logger's precision. If rounding would make times equal, that repeat
        gets an extra decimal place (up to `max_extra_decimals`).

        Parameters
        ----------
        time : np.ndarray
            The file's times, in Unix seconds.
        max_steps : float, optional
            Max distance from t to t_next, in typical sampling intervals, so a logging gap after a repeat
            does not push its readings far away, by default 10. The last repeat in a file uses one interval.
        max_extra_decimals : int, optional
            Max extra decimal places added to keep times distinct, by default 3.

        Returns
        -------
        tuple[np.ndarray, int, int]
            The re-timed times, the number of rows re-timed, and the number that needed extra decimal places.
        '''
        if len(time) < 2: return time, 0, 0

        # Group consecutive rows sharing a time, and find each row's rank and group size
        start = np.r_[True, time[1:] != time[:-1]]
        group_start = np.flatnonzero(start)
        group = np.cumsum(start) - 1
        rank = np.arange(len(time)) - group_start[group] # 0 for the first row of each group
        size = np.diff(np.r_[group_start, len(time)])[group]
        repeated = size > 1
        if not repeated.any(): return time, 0, 0

        # Next distinct time, capped at max_steps intervals; the last group steps one interval
        unique_time = time[group_start]
        step = np.nanmedian(np.diff(unique_time))
        next_time = np.r_[unique_time[1:], np.nan][group]
        next_time = np.fmin(np.where(np.isnan(next_time), time + step, next_time), time + max_steps * step)
        retimed = np.where(repeated, time + rank / size * (next_time - time), time)

        # Round to the logger's precision, adding a decimal place to any repeat whose rounded times collide
        origin = np.floor(np.nanmin(time)) # round small relative values to avoid float precision loss
        base = cls.time_decimals(time)
        decimals = np.full(len(time), base)
        for _ in range(max_extra_decimals + 1):
            scale = 10.0 ** decimals
            rounded = np.where(repeated, np.round((retimed - origin) * scale) / scale + origin, time)
            collide = np.flatnonzero(np.diff(rounded) <= 0) + 1
            if not len(collide): break
            bad_groups = np.unique(np.r_[group[collide], group[collide - 1]]) # either side may be the repeat
            bump = repeated & np.isin(group, bad_groups) & (decimals < base + max_extra_decimals)
            if not bump.any(): break
            decimals[bump] += 1
        return rounded, int(repeated.sum()), int((repeated & (decimals > base)).sum())

    @staticmethod
    def monotonic_mask(time: np.ndarray, last_time: float = -np.inf) -> np.ndarray:
        '''Mask of rows that are strictly later than every previous row (including previous files).

        Parameters
        ----------
        time : np.ndarray
            The file's times.
        last_time : float, optional
            The last kept time from previous files, by default -inf.

        Returns
        -------
        np.ndarray
            Boolean mask of rows to keep. NaN times are dropped.
        '''
        time = np.nan_to_num(time, nan=-np.inf) # NaN never passes the > check
        previous_max = np.maximum.accumulate(np.concatenate(([last_time], time[:-1])))
        return time > previous_max

    # -------------------------------------------------------------------------
    # Matching
    # -------------------------------------------------------------------------

    def nearest_index(self, query_times: np.ndarray) -> np.ndarray:
        '''Index of the nearest reading for each query time.

        Parameters
        ----------
        query_times : np.ndarray
            The times to match, in Unix seconds (e.g. acoustic `time_collected`), any shape.

        Returns
        -------
        np.ndarray
            The index into the data for each query time.
        '''
        query_times = np.asarray(query_times, dtype=float)
        if len(self.time) == 1: return np.zeros(query_times.shape, dtype=int)
        right = np.clip(np.searchsorted(self.time, query_times), 1, len(self.time) - 1)
        left = right - 1
        # Pick the closer neighbour, ties go to the earlier reading
        return np.where(query_times - self.time[left] <= self.time[right] - query_times, left, right)

    def nearest(self, query_times: np.ndarray, max_dt: float | None = None, variable: str | None = None) -> dict:
        '''Pull the nearest readings of one variable for a list of query times.
        Only the span of the HDF5 dataset covering the matches is read from disk.

        Parameters
        ----------
        query_times : np.ndarray
            The times to match, in Unix seconds (e.g. acoustic `time_collected`), any shape.
        max_dt : float | None, optional
            Max allowed ``|time difference|`` in seconds. Matches beyond it get NaN, by default None.
        variable : str | None, optional
            The variable, by default the first.

        Returns
        -------
        dict
            'index' : index into the data
            'time' : matched reading time
            <variable> : matched value (NaN if beyond max_dt or the query time is NaN)
            'dt' : matched time - query time, in seconds
        '''
        variable = self._variable(variable)
        query_times = np.asarray(query_times, dtype=float)
        index = self.nearest_index(query_times)
        with self.open_h5('r') as h5:
            lo, hi = index.min(), index.max() + 1
            values = h5[self.group_name][variable][lo:hi][index - lo]
        dt = self.time[index] - query_times
        keep = np.isfinite(dt) if max_dt is None else np.abs(dt) <= max_dt # NaN dt fails both
        return {'index': index, 'time': self.time[index], variable: np.where(keep, values, np.nan), 'dt': dt}

    def window_mean(self, query_times: np.ndarray, window: float, min_samples: int = 1, variable: str | None = None) -> dict:
        '''Mean of one variable over the window [t - window, t] before each query time.
        Use this rather than `nearest` when the value fluctuates within one acquisition: acoustic `time_collected`
        is stamped right after the acquisition, so the window covers the acquisition itself.
        Only the span of the HDF5 dataset covering the windows is read from disk.

        Parameters
        ----------
        query_times : np.ndarray
            The times to match, in Unix seconds, any shape (e.g. acoustic `time_collected` of shape (R, X, Z)).
        window : float
            The window length in seconds, e.g. the acquisition time of one collection.
        min_samples : int, optional
            Min readings in a window, fewer gives NaN, by default 1.
        variable : str | None, optional
            The variable, by default the first.

        Returns
        -------
        dict
            <variable> : mean in the window (NaN if fewer than min_samples, or NaN query time)
            'std' : standard deviation in the window
            'n' : number of readings in the window
            'dt' : time of the last reading in the window - query time, in seconds (<= 0, NaN if empty)
        '''
        variable = self._variable(variable)
        query_times = np.asarray(query_times, dtype=float)
        lo = np.searchsorted(self.time, query_times - window, side='left')
        hi = np.searchsorted(self.time, query_times, side='right') # NaN queries sort to the end, so lo == hi
        n = hi - lo
        valid = n >= max(min_samples, 1)

        mean, std, dt = (np.full(query_times.shape, np.nan) for _ in range(3))
        if valid.any():
            start, stop = lo[valid].min(), hi[valid].max()
            with self.open_h5('r') as h5: values = h5[self.group_name][variable][start:stop]
            # Window sums from cumulative sums, so every window costs O(1). Centred first to keep the variance precise
            ref = values.mean()
            c1 = np.concatenate(([0.0], np.cumsum(values - ref)))
            c2 = np.concatenate(([0.0], np.cumsum((values - ref)**2)))
            l, h, m = lo[valid] - start, hi[valid] - start, n[valid]
            centred = (c1[h] - c1[l]) / m
            mean[valid] = centred + ref
            std[valid] = np.sqrt(np.maximum((c2[h] - c2[l]) / m - centred**2, 0))
            dt[valid] = self.time[hi[valid] - 1] - query_times[valid]
        return {variable: mean, 'std': std, 'n': n, 'dt': dt}
