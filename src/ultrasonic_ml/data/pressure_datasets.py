'''Pressure datasets loaded from xlsx logger exports and cached in HDF5.

The xlsx files have the headings: Time, Unit, Channel 1, Channel 2, Channel 3, Channel 4.
Only one channel is in use at a time, so a single channel is kept per file.
Times are stored as Unix time (float64 seconds since 1970-01-01 UTC), the same as the acoustic `time_collected`,
so an AcousticDatabase can match each collection to its pressure with `AcousticDatabase.match_instrument`.
Everything not specific to the xlsx format lives in `InstrumentDataset`.
'''

import numpy as np
import pandas as pd

from .instrument_datasets import InstrumentDataset


class PressureDataset(InstrumentDataset):
    '''Pressure time series built from xlsx files and stored in an HDF5 file.

    HDF5 layout::

        pressure/
        |--time      float64 (N,)  Unix seconds (UTC), strictly increasing
        |--pressure  float64 (N,)  attrs: unit
        |--attrs: instrument, variables, time_units, timezone, source_files (time-ordered),
                  file_meta (JSON: selected channel and rows kept/dropped per file)
    '''

    group_name = 'pressure'
    instrument = 'pressure logger'
    variables = ('pressure',)
    channel_columns = ['Channel 1', 'Channel 2', 'Channel 3', 'Channel 4']
    default_channel = 'Channel 1'
    excel_engine = 'calamine' # pandas read_excel engine; 'openpyxl' also works, but is slower

    def __init__(self, parent_folder: str, h5_name: str, pressure_files: list, tol: float = 5.0, timezone: str | None = 'America/New_York', overwrite: bool = False):
        '''Initialize the PressureDataset. Builds the HDF5 cache from the xlsx files if it does not exist,
        otherwise only files not already in it are read.

        Parameters
        ----------
        parent_folder : str
            The folder containing the HDF5 file.
        h5_name : str
            The name of the HDF5 file.
        pressure_files : list
            The xlsx files to load. Order does not matter, they are sorted by their first Time entry.
        tol : float, optional
            Min fluctuation (max - min, in the file's Unit) for a channel to count as in use, by default 5.0.
        timezone : str | None, optional
            IANA timezone the xlsx Time column was logged in, used to convert naive datetimes to Unix time.
            By default 'America/New_York' (US Eastern). None uses the local timezone of this machine.
        overwrite : bool, optional
            Rebuild the HDF5 cache from the xlsx files even if it exists, by default False.
        '''
        self.tol = tol # used by select_channel, so set before the files are read
        super().__init__(parent_folder, h5_name, pressure_files, timezone=timezone, overwrite=overwrite)

    # Backwards compatible names
    pressure_files = property(lambda self: self.files)
    unit = property(lambda self: self.units.get('pressure', ''))
    xlsx_to_h5 = InstrumentDataset.build_h5

    # -------------------------------------------------------------------------
    # Hooks
    # -------------------------------------------------------------------------

    def first_time(self, file_path: str) -> float:
        '''Read only the first Time entry of a file.

        Parameters
        ----------
        file_path : str
            The xlsx file.

        Returns
        -------
        float
            The first time in Unix seconds.
        '''
        df = pd.read_excel(file_path, engine=self.excel_engine, usecols=['Time'], nrows=1)
        return self.to_unix(df['Time'])[0]

    def read_file(self, file_path: str) -> tuple[np.ndarray, dict, dict, dict]:
        '''Read one xlsx file and keep only the selected channel.

        Parameters
        ----------
        file_path : str
            The xlsx file.

        Returns
        -------
        tuple[np.ndarray, dict, dict, dict]
            The time (Unix seconds), {'pressure': values}, {'pressure': unit}, {'channel': selected channel}.
        '''
        df = pd.read_excel(file_path, engine=self.excel_engine)
        channel = self.select_channel(df)
        unit = str(df['Unit'].iloc[0]) if len(df) else ''
        return self.to_unix(df['Time']), {'pressure': df[channel].to_numpy(dtype=float)}, {'pressure': unit}, {'channel': channel}

    def valid_mask(self, values: dict) -> np.ndarray:
        '''Pressure is never negative, so negative (or NaN) readings are invalid.'''
        return values['pressure'] >= 0

    # -------------------------------------------------------------------------
    # Files
    # -------------------------------------------------------------------------

    def select_channel(self, df: pd.DataFrame) -> str:
        '''Select the channel in use: the channel that fluctuates. Unused channels have no input and sit flat.
        Fluctuation is max - min of the non-negative readings; a channel qualifies if it is above `tol`,
        and the one with the largest fluctuation is chosen. Negative readings are invalid and ignored,
        so an unused channel sitting at a negative offset never qualifies. Defaults to Channel 1 if none qualify.

        Parameters
        ----------
        df : pd.DataFrame
            The file's data, with the Channel columns.

        Returns
        -------
        str
            The selected channel column name.
        '''
        channels = [c for c in self.channel_columns if c in df.columns]
        values = df[channels].where(df[channels] >= 0) # negative -> NaN, skipped by max/min
        fluctuation = values.max() - values.min() # NaN for all-invalid channels, which fails > tol
        fluctuation = fluctuation[fluctuation > self.tol]
        return fluctuation.idxmax() if len(fluctuation) else self.default_channel
