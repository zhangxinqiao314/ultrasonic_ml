'''HDF5 acoustic databases built from one or more SQLite acquisition files.

`AcousticDatabase` is the base class (parameters, raw data, preprocessing, alignment, analysis and basic plots).
`AcousticScanDatabase` and `AcousticsSweepDatabase` describe specific experiment types.
'''
import sys
import os
import shutil

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE" # Disable HDF5 file locking, TODO: check if this is risky

import ast
import json
import itertools
from datetime import datetime
from zoneinfo import ZoneInfo
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator
import h5py
import pprint
from tqdm import tqdm

import math
import numpy as np  
from scipy.signal import butter, sosfiltfilt, sosfreqz, hilbert, find_peaks, correlate, correlation_lags, resample_poly
from scipy.interpolate import CubicSpline    
from scipy.ndimage import maximum_filter

import matplotlib.pyplot as plt

from ..utils import NumpyEncoder, print_h5_schema
from .sqlite_datasets import AcousticSQlite

import pywt


# AcousticDatabase class. Base class. This does not have full functionality
class AcousticDatabase:
    '''Base class for acoustic databases, providing common functionality for handling HDF5 and SQLite data.
    analytical frequency domain study https://www.sciencedirect.com/science/article/pii/S2352152X22006016

    One or more SQLite files are consolidated into a single HDF5 file with one dataset per quantity, of shape
    ``(W, R, *inner, T)``::

        W     : waveform channels (waveform_labels). Always axis 0.
        R     : records. Each SQLite file contributes a block of R_i records; blocks are concatenated along R.
        inner : experiment specific axes that must match between files, e.g. (X, Z) for scans, () for sweeps.
        T     : time samples.

    Child classes describe ONE SQLite file through the hooks `block_shape` and `block_index`.
    The base class handles everything that spans files (offsets, parameter merging, alignment, indexing).
    '''

    # parameters that must be identical across SQLite files. Mismatch always raises.
    MUST_MATCH = ('experiment', 'collectionMode', 'collectionDirection', 'pulserType') # write say to handle 'collectionMode', 'collectionDirection' mismatch. Include only intersecting scans
    # parameters that define the time axis. Mismatch handled by `on_mismatch` ('crop' or 'resample').
    TIME_KEYS = ('samples', 'dt', 'f_s', 'measureTime', 'measureDelay')
    # per-row SQLite columns written to indexed_parameters with shape (R, *inner)
    ROW_COLUMNS = ('collection_index', 'time_collected')
    # drop the R axis when there is only a single record (legacy shape for single scans)
    squeeze_single = False
    # target size of a chunk in the HDF5 datasets, and size of the chunk cache when opening the file
    chunk_mb = 1
    chunk_cache_mb = 64

    def __init__(self, parent_folder: str, h5_name: str, sqlite_paths: str | Path | list | None = None,
                 on_mismatch: str | list[str] = 'raise', sqlite_path: str | Path | None = None):
        '''Initialize the AcousticDatabase.

        Parameters
        ----------
        parent_folder : str
            The folder containing the HDF5 file.
        h5_name : str
            The name of the HDF5 file.
        sqlite_paths : str | Path | list | None, optional
            The path or list of paths to the SQLite database files, by default None.
            Files are concatenated along the record axis R in the order given.
        on_mismatch : str | list[str], optional
            How to handle parameters that differ between SQLite files, by default 'raise'. Options (can be combined):
                'raise'     : raise a ValueError.
                'crop'      : time axis with the same dt -> crop to the common time window.
                              inner axes (e.g. scan grid) -> crop to the common leading grid (assumes the same start position).
                'resample'  : time axis with different dt -> resample to the coarsest dt, then crop to the common time window.
                'intersect' : waveform channels -> keep only the channels shared by all files.
        sqlite_path : str | Path | None, optional
            Deprecated alias for a single entry in `sqlite_paths`.
        '''
        self.parent_folder = parent_folder
        self.h5_name = f'{self.parent_folder}/{h5_name}'

        # Prefer the current plural argument; fall back to the deprecated alias.
        if sqlite_paths is None: sqlite_paths = sqlite_path
        # Allow construction without SQLite sources (e.g. opening an existing HDF5 file).
        if sqlite_paths is None: sqlite_paths = []
        self.sqlite_paths = [str(sqlite_paths)] if isinstance(sqlite_paths, (str, Path)) else [str(p) for p in sqlite_paths]
        self.on_mismatch = {on_mismatch} if isinstance(on_mismatch, str) else set(on_mismatch)

        self.shape = None
        self.len = None
        self.parameters = {}

        try:
            self.load_parameters()
        except KeyError as e:
            print(e)
            print('Run parameter setup functions')
            pass
        
        try:
            self.sos = self._get_filter_sos()
        except Exception as e:
            print(e)
            print('Run preprocessing functions')
            pass

    __len__ = lambda self: self.len if self.len else 0

    # -------------------------------------------------------------------------
    # Database
    # -------------------------------------------------------------------------

    def open_h5(self, mode='a'):
        '''Open the HDF5 file. The chunk cache is set to `chunk_cache_mb` per dataset, so that
        chunk-ordered reads and writes (see `index_generator`) do not re-read chunks from disk.

        Parameters
        ----------
        mode : str, optional
            The mode to open the file in, by default 'a'.

        Returns
        -------
        h5py.File
            The open h5py file.
        '''
        return h5py.File(self.h5_name, mode, rdcc_nbytes=self.chunk_cache_mb*2**20, rdcc_nslots=1_000_003)

    def _iter_sqlite(self) -> Iterator[tuple[int, AcousticSQlite]]:
        '''Open the SQLite files one at a time. Only one connection is open at a time and it is closed after use.

        Yields
        ------
        tuple[int, AcousticSQlite]
            The file index and the open SQLite database.
        '''
        if not self.sqlite_paths: raise ValueError('No sqlite_paths given')
        for f, path in enumerate(self.sqlite_paths):
            with AcousticSQlite(path) as db:
                yield f, db

    def get_check_group(self, h5, group_name: str):
        '''Check if the waveform group exists and return the waveforms and hilbert data.

        Parameters
        ----------
        h5 : h5py.File
            The open h5py file.
        group_name : str
            The name of the group to check.

        Returns
        -------
        tuple
            A tuple containing the waveforms and hilbert data.
        '''
        try: return h5[group_name]['waveforms'], h5[group_name]['hilbert']
        except KeyError as e: print(e, f'Run setup for {group_name} first')

    def print_schema(self):
        '''Print the schema of the HDF5 file. See `utils.print_h5_schema`.'''
        print_h5_schema(self.h5_name)

    def print_sqlite_schema(self, file_index: int = 0):
        '''Print the schema of one of the SQLite databases.

        Parameters
        ----------
        file_index : int, optional
            Index into `sqlite_paths` of the file to print, by default 0.
        '''
        with AcousticSQlite(self.sqlite_paths[file_index]) as db:
            db.print_schema()

    def sqlite_to_h5(self, check_size: bool = True):
        """Convert the SQLite database(s) to a single HDF5 file.
        This method sets up the parameters, raw dataset, and indexing parameters.

        Parameters
        ----------
        check_size : bool, optional
            Passed to :meth:`setup_raw_dataset`, by default True.
        """
        self.setup_parameters()

        self.setup_raw_dataset(check_size=check_size)
        self.fill_raw_dataset(self.idx_sqlite_data_generator())

        self.write_indexed_parameters()

        print(f'\tFinished')

    # -------------------------------------------------------------------------
    # Parameters
    # -------------------------------------------------------------------------
            
    def get_sqlite_parameters(self, db: AcousticSQlite):
        # TODO: finish filling these out. Use descriptions from Sam's UltrasonicTesting/runUltrasonicExperiment.py, in the sweep branch.
        # TODO: Make template a part of docs page.
        '''Get the parameters from one SQLite database and return them as a dictionary with units and descriptions.

        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database to read the parameters from.

        Returns
        -------
        dict
            The parameters of this SQLite file.
        '''
        # with units and descriptions
        parameters = { # TODO: redo filling multiplexer measurments with scanned/changing offsets and gains.
            'experiment': {
                'value': db.parameters['experiment'],
                'description': '''options: 
                    'move': move the transducers 
                    'single pulse': perform a single test pulse
                    'repeat pulse': repeat a pulse at a single location for a given time and frequency
                    'single scan': perform a single 2D scan/ 'multi scan': repeat a 2D scan with a set frequency
                    'sweep': repeat pulse changing through parameters given in sweepParameters ''' },
            'collectionMode': {
                'value': db.parameters['collectionMode'],
                'description': '''options:
                    'echo': collect the echo signal from the transducer
                    'transmission': collect the transmitted signal from the transducer
                    'both': collect both echo and transmitted signals''' },
            'pulserType': {
                'value': db.parameters['pulserType'],
                'description': '''options:
                    'standard': single wave CompactPulser. 
                    'tone burst': USBUT350 tone burst pulser'''},
            'transducerFrequency': {
                'value': db.parameters['transducerFrequency'], 
                'unit': 'MHz', 
                'description': 'Transducer center frequency'}, 
            'measureTime': {
                'value': db.parameters['measureTime'], 
                'unit': 'us', 
                'description': 'Approx measurement time, in us. Note this can be changed by the picoscope time interval based on samples. Changes to the measureTime will be printed in the console when the script is run'},
            'measureDelay': {
                'value': db.parameters['measureDelay'], 
                'unit': 'us', 
                'description': 'Approx delay after trigger to start measuring, in us'},
            'voltageRange': {
                'value': db.parameters['voltageRange'], 
                'unit': 'V', 
                'description': 'Picoscope voltage range for transmission transducer in V. Note this is the total range: 1 V = [-0.5 V, 0.5 V]'},
            'waves': {
                'value': db.parameters['waves'],
                'description': 'Number of waves to collect and average'},
            'samples': {
                'value': db.parameters['samples'],
                'description': 'Number of data points per wave'},
            'dt': {
                'value': db.parameters['dt'], 
                'unit': 's', 
                'description': 'Sampling interval'},
            'f_s': {
                'value': db.parameters['f_s'], 
                'unit': 'Hz', 
                'description': 'Sampling frequency'},
            'pulserPort': {
                'value': db.parameters['pulserPort'],
                'description': 'COM port for the pulser'},
            'multiplexer': {
                'value': db.parameters['multiplexer'],
                'description': 'True/False: whether a multiplexer is used'},
            'collectionDirection': {
                'value': db.parameters['collectionDirection'],
                'description': 'forward/reverse/both'},
            'picoModule': {
                'value': db.parameters['picoModule'],
                'description': ''},
            'pulseModule': {
                'value': db.parameters['pulseModule'],
                'description': ''},
        }
        
        ### experiment types ###
        # scan specific parameters
        if 'scan' in parameters['experiment']['value']:
            for k in  ['primaryAxis','secondaryAxis']: 
                parameters[k] = { 'value': db.parameters[k]}
            for k in ['primaryAxisRange', 'primaryAxisStep', 'secondaryAxisRange', 'secondaryAxisStep']: 
                parameters[k] = {
                    'value': db.parameters[k], 
                    'unit': 'mm'}  
            parameters['scannerPort'] = {
                'value': db.parameters['scannerPort'],
                'description': 'Scanner port name' }
            
        # timing parameters, all experiment types
        for k in ['pulseInterval', 'experimentTime']:
            parameters[k] = {
                'value': db.parameters[k],
                'unit': 's',
                'description': ''}
        # repeated scan parameters
        if parameters['experiment']['value'] in ('single scan', 'multi scan'):
            parameters['scanInterval'] = {
                'value': db.parameters['scanInterval'],
                'unit': 's',
                'description': ''}
            parameters['numberOfScans'] = {
                'value': db.parameters['numberOfScans'],
                'description': ''}
        # sweep specific parameters
        if 'sweep' in parameters['experiment']['value']:
            parameters['sweepParameters'] = {
                'value': db.parameters['sweepParams'],
                'description': 'For sweep: Parameters to sweep through, in the format of a dictionary. Example: {"transducerFrequency": [1, 2, 3], "measureTime": [10, 20]}'} 
        
        ### collection mode ###
        if parameters['collectionMode']['value'] == 'transmission' or parameters['collectionMode']['value'] == 'both': 
            print('autoRange')
            parameters['autoRange'] = {
                'value': db.parameters['autoRange'], 
                'description': 'Set the oscilloscope to rerun measurements where the voltage range of the wave has significantly changed. This enables the tightest possible voltageRange to be used, increasing the accuracy of low intensity signals without cutting off high intensity ones. For transmission measurements, this changes the voltage range on the oscilloscope'}
            print('Auto range is', parameters['autoRange']['value'])
            if parameters['autoRange']['value']: # TODO: check
                if parameters['collectionDirection']['value'] == 'forward' or parameters['collectionDirection']['value'] == 'both': 
                    parameters['voltageOffsetForward'] = {
                        'value': db.parameters['voltageOffsetForward'], 
                        'unit': 'V'}                
                if parameters['collectionDirection']['value'] == 'reverse' or parameters['collectionDirection']['value'] == 'both': 
                    parameters['voltageOffsetReverse'] = {
                        'value': db.parameters['voltageOffsetReverse'], 
                        'unit': 'V'}
        elif parameters['collectionMode']['value'] == 'echo' or parameters['collectionMode']['value'] == 'both': 
            parameters['autoRangeEcho'] = {
                'value': db.parameters['autoRangeEcho'], 
                'description': 'Set the oscilloscope to rerun measurements where the voltage range of the wave has significantly changed. This enables the tightest possible voltageRange to be used, increasing the accuracy of low intensity signals without cutting off high intensity ones. For echo measurements, this can add significant overhead (2-3x increase in collection time) for each waveform where the range changes'}
            if parameters['autoRangeEcho']['value']: 
                if parameters['collectionDirection']['value'] == 'forward' or parameters['collectionDirection']['value'] == 'both': 
                    parameters['voltageOffsetForward'] = {
                        'value': db.parameters['voltageOffsetForward'], 
                        'unit': 'V'}                
                if parameters['collectionDirection']['value'] == 'reverse' or parameters['collectionDirection']['value'] == 'both': 
                    parameters['voltageOffsetReverse'] = {
                        'value': db.parameters['voltageOffsetReverse'], 
                        'unit': 'V'}
        
        ### pulser type ###
        if parameters['pulserType']['value'] == 'tone burst': 
            parameters['halfCycles'] = {
                'value': db.parameters['halfCycles'], 
                'description': 'Number of half-cycles in a tone burst pulse. Minimum 1, maximum 32'}

        if parameters['multiplexer']['value']:
            for k in  ['multiplexerPort','rfSwitch', 't0PulseSwitch', 't0ReceiveSwitch', 't1PulseSwitch', 't1ReceiveSwitch']:
                parameters[k] = {'value': db.parameters[k]}
        
        ####################################################
        # To format in the parameters table by index
        ####################################################
        # if parameters['autoRange']['value']: pass
        # if parameters['autoRangeEcho']['value']: pass
        
        ####################################################
        # for plotting
        ####################################################        
        parameters['time_array'] = db.fetch_time()
        parameters['waveform_labels'] = db.waveform_columns
        
        return parameters
     
    def print_parameters(self):
        '''Pretty-print the parameters dictionary with a threshold for large arrays.'''
        with np.printoptions(threshold=10, edgeitems=2,):
            # Adjust 'indent' to change tab sizing if needed
            pprint.pprint(self.parameters, indent=4, compact=True)
                     
    def save_parameters(self):
        '''Save the parameters dictionary to HDF5 file as a JSON string. Create dataset "config_metadata" in the root of the HDF5 file if it does not exist.'''
        with self.open_h5() as h5:
            json_str = json.dumps(self.parameters, cls=NumpyEncoder) # Convert dictionary to a JSON string
            dt = h5py.special_dtype(vlen=str) # save as special h5 type
            try: del h5['config_metadata']  
            except: pass
            h5.require_dataset('config_metadata', (), data=json_str, dtype=dt)

    def load_parameters(self): 
        '''Load the parameters dictionary from HDF5 file. Read dataset "config_metadata" in the root of the HDF5 file and convert it from a JSON string to a dictionary.'''
        print('Loading h5 parameters...')
        with self.open_h5() as h5:
            loaded_json = h5['config_metadata'][()]
            self.parameters = json.loads(loaded_json)
            self.parameters['time_array'] = np.array(self.parameters['time_array'])
            self.shape = tuple(self.parameters['shape'])
            self.len = self.parameters['len']
        print('\tFinished.')

    def setup_parameters(self):
        """Setup the parameters for the dataset from all SQLite files. Merges the per-file parameters, aligns the time axis,
        computes the record offsets and the shape ``(W, R, *inner, T)`` of the dataset, and saves the parameters to the HDF5 file."""
        print('Setting up parameters in HDF5 dataset...')
        per_file, blocks, rows_per_file, selected_rows = [], [], [], []
        swept = {} # ordered set of the parameters with a value per row (row_parameters), e.g. swept values
        for _, db in self._iter_sqlite():
            p = self.get_sqlite_parameters(db)
            per_file.append(p)
            blocks.append(tuple(int(b) for b in self.block_shape(db, p)))
            rows_per_file.append(len(db))
            rows = self.select_rows(db, p)
            selected_rows.append(None if rows is None else [int(r) for r in rows])
            swept.update(dict.fromkeys(self.row_parameters(db)))

        parameters, varying = self._merge_parameters(per_file)
        # the stored 'value' of a swept parameter is only its base value: flag it, the values per row are in indexed_parameters
        for k in swept:
            if isinstance(parameters.get(k), dict): parameters[k]['swept'] = True
        labels = self._merge_waveform_labels(per_file)
        time_array, alignment = self._align_time(per_file)
        inner = self._merge_inner_shapes(blocks)
        if alignment is not None: # time axis changed, update the parameters that describe it
            for k in ('dt', 'f_s', 'samples'): parameters[k].pop('varying', None)
            parameters['dt']['value'] = alignment['dt']*1e-9 # time_array is in ns
            parameters['f_s']['value'] = 1/parameters['dt']['value']
            parameters['samples']['value'] = len(time_array)

        offsets = [int(o) for o in np.cumsum([0] + [b[0] for b in blocks])]
        squeezed = self.squeeze_single and offsets[-1] == 1
        middle = inner if squeezed else (offsets[-1], *inner)

        parameters.update({
            'time_array': time_array,
            'waveform_labels': labels,
            'shape': (len(labels), *middle, len(time_array)),
            'len': math.prod(middle),
            'squeezed': squeezed,               # True if the R axis was dropped (single record)
            'source_files': self.sqlite_paths,  # file_index -> SQLite path
            'block_shapes': blocks,             # (R_i, *inner_i) of each file before cropping
            'rows_per_file': rows_per_file,
            'selected_rows': selected_rows,     # SQLite rows kept in each file (`select_rows`), None = all rows
            'offsets': offsets,                 # records of file f are R[offsets[f]:offsets[f+1]]
            'varying_parameters': varying,      # parameters that differ between files, written to indexed_parameters with shape (R,)
            'swept_parameters': list(swept),    # parameters that differ between rows (row_parameters), written to indexed_parameters with shape (R, *inner)
            'alignment': alignment,             # time axis alignment applied to each file, None if not needed
            })
        self.parameters = parameters
        self.shape = tuple(parameters['shape'])
        self.len = parameters['len']

        self.save_parameters()

    @staticmethod
    def _same(a, b) -> bool:
        '''Check if two parameter values are equal. Works for arrays, strings, and None.

        Parameters
        ----------
        a : Any
            First parameter value.
        b : Any
            Second parameter value.
        '''
        try: return bool(np.array_equal(a, b))
        except Exception: return a == b

    def _merge_parameters(self, per_file: list[dict]) -> tuple[dict, list[str]]:
        '''Merge the parameters of several SQLite files.
        Parameters equal in all files are kept as they are. Parameters that differ get the list of per-file values as 'value',
        and are written to indexed_parameters with shape (R,) by `write_indexed_parameters`.
        time_array and waveform_labels are handled by `_align_time` and `_merge_waveform_labels`.

        Parameters
        ----------
        per_file : list[dict]
            The parameters of each SQLite file, from `get_sqlite_parameters`.

        Returns
        -------
        tuple[dict, list[str]]
            The merged parameters, and the names of the parameters that vary between files.
        '''
        merged, varying = {}, []
        keys = dict.fromkeys(k for p in per_file for k in p if k not in ('time_array', 'waveform_labels')) # ordered union
        for k in keys:
            entries = [p.get(k) for p in per_file]
            values = [e.get('value') if isinstance(e, dict) else e for e in entries]
            merged[k] = dict(next(e for e in entries if e is not None))
            if all(self._same(v, values[0]) for v in values): continue

            if k in self.MUST_MATCH: raise ValueError(f"Parameter '{k}' differs between SQLite files: {values}")
            merged[k]['value'] = values
            merged[k]['varying'] = True
            if k not in self.TIME_KEYS: varying.append(k) # time parameters are resolved by _align_time
        return merged, varying

    def _merge_waveform_labels(self, per_file: list[dict]) -> list[str]:
        '''Get the waveform channels (W axis) shared by all SQLite files.

        Parameters
        ----------
        per_file : list[dict]
            The parameters of each SQLite file, from `get_sqlite_parameters`.

        Returns
        -------
        list[str]
            The waveform labels, in the order of the first file.
        '''
        labels = [list(p['waveform_labels']) for p in per_file]
        if all(l == labels[0] for l in labels): return labels[0]
        if 'intersect' not in self.on_mismatch:
            raise ValueError(f"Waveform channels differ between SQLite files: {labels}. Use on_mismatch='intersect' to keep the shared channels.")

        common = [l for l in labels[0] if all(l in other for other in labels)]
        if not common: raise ValueError('No waveform channels are shared by all SQLite files')
        print(f'Keeping the waveform channels shared by all files: {common}')
        return common

    def _merge_inner_shapes(self, blocks: list[tuple]) -> tuple:
        '''Get the inner shape (block shape without R) shared by all SQLite files.

        Parameters
        ----------
        blocks : list[tuple]
            The block shape ``(R_i, *inner_i)`` of each SQLite file, from `block_shape`.

        Returns
        -------
        tuple
            The inner shape of the dataset.
        '''
        inners = [tuple(b[1:]) for b in blocks]
        if all(i == inners[0] for i in inners): return inners[0]
        if 'crop' not in self.on_mismatch:
            raise ValueError(f"Inner shapes differ between SQLite files: {inners}. Use on_mismatch='crop' to crop to the common grid.")

        print('Warning: cropping inner axes to the common leading grid. This assumes every file starts at the same position.')
        return tuple(int(n) for n in np.min(inners, axis=0))

    def _align_time(self, per_file: list[dict]) -> tuple[np.ndarray, dict | None]:
        '''Find the common time axis of all SQLite files.
        Identical time arrays are used as they are. Otherwise, depending on `on_mismatch`:
            'crop'     : same dt -> keep the common time window. Exact, as long as the offsets are whole samples.
            'resample' : different dt -> resample each file to the coarsest dt (scipy.signal.resample_poly), then crop.

        Parameters
        ----------
        per_file : list[dict]
            The parameters of each SQLite file, from `get_sqlite_parameters`.

        Returns
        -------
        tuple[np.ndarray, dict | None]
            The common time array (ns), and the alignment (None if not needed):
            {'mode', 'dt' (ns), 'files': [{'up', 'down', 'start', 'n'}, ...]}. File f is resampled by up/down, then samples
            [start, start+n) are kept.
        '''
        times = [np.asarray(p['time_array'], dtype='f8') for p in per_file]
        if all(len(t) == len(times[0]) and np.allclose(t, times[0]) for t in times): return times[0], None

        dts = [float(np.median(np.diff(t))) for t in times]
        same_dt = bool(np.allclose(dts, dts[0], rtol=1e-6))
        if same_dt and not self.on_mismatch & {'crop', 'resample'}:
            raise ValueError("Time arrays differ between SQLite files. Use on_mismatch='crop' to crop to the common time window.")
        if not same_dt and 'resample' not in self.on_mismatch:
            raise ValueError(f"Sampling interval differs between SQLite files {dts}. Use on_mismatch='resample' to resample to the coarsest dt.")

        # resampled time grid of each file
        dt = max(dts)
        files, grids = [], []
        for t, dt_f in zip(times, dts):
            ratio = Fraction(dt_f/dt).limit_denominator(1000) # up/down <= 1
            files.append({'up': ratio.numerator, 'down': ratio.denominator})
            grids.append(t[0] + np.arange(math.ceil(len(t)*ratio)) * (dt_f/float(ratio)))

        # common time window
        start, end = max(g[0] for g in grids), min(g[-1] for g in grids)
        if end <= start: raise ValueError('The SQLite files have no overlapping time window')
        for g, file in zip(grids, files):
            file['start'] = int(np.argmin(np.abs(g - start)))
            if abs(g[file['start']] - start) > 0.01*dt:
                raise ValueError('Time grids are offset by a fraction of a sample. They cannot be cropped without interpolation.')
            file['n'] = int(np.sum(g[file['start']:] <= end + 0.01*dt))
        n = min(file['n'] for file in files)
        for file in files: file['n'] = n

        print(f'Aligned time axis of {len(files)} files: dt = {dt} ns, {n} samples from {start} ns')
        alignment = {'mode': 'crop' if same_dt else 'resample', 'dt': dt, 'files': files}
        return grids[0][files[0]['start']:files[0]['start'] + n], alignment

    def _align_waveform(self, f: int, waveform: np.ndarray) -> np.ndarray:
        '''Apply the time alignment of file f (see `_align_time`) to one waveform.

        Parameters
        ----------
        f : int
            The file index.
        waveform : np.ndarray
            The waveform as stored in the SQLite file.

        Returns
        -------
        np.ndarray
            The waveform on the common time axis.
        '''
        alignment = self.parameters.get('alignment')
        if not alignment: return waveform
        a = alignment['files'][f]
        if a['up'] != a['down']: waveform = resample_poly(waveform, a['up'], a['down'])
        return waveform[a['start']:a['start'] + a['n']]

    # -------------------------------------------------------------------------
    # Hooks: describe ONE SQLite file
    # -------------------------------------------------------------------------

    def block_shape(self, db: AcousticSQlite, parameters: dict) -> tuple[int, ...]:
        '''Hook: shape of the block that ONE SQLite file fills, excluding the W and T axes: ``(R_i, *inner)``.
        Example: scan file -> (1, X, Z). Sweep file -> (S_i,).

        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.
        parameters : dict
            The parameters of this file, from `get_sqlite_parameters`.
        '''
        raise NotImplementedError # specific to the child class

    def block_index(self, row: int, block: tuple[int, ...], position: int | None = None) -> tuple[int, ...]:
        '''Hook: position ``(r_local, *inner_idx)`` of a SQLite row inside its file's block.
        Example: scan -> (0, x, z). Sweep -> (s,).

        Parameters
        ----------
        row : int
            The row of the SQLite acoustics table.
        block : tuple[int, ...]
            The block shape of this file, from `block_shape`.
        position : int | None, optional
            Index of the row among the rows kept by `select_rows` (equal to `row` when all rows are kept).
        '''
        raise NotImplementedError # specific to the child class

    def select_rows(self, db: AcousticSQlite, parameters: dict) -> np.ndarray | None:
        '''Hook: SQLite rows of ONE file to write to the HDF5 file, in the order they are written.
        Rows that are not returned are never read. None (default) keeps every row.
        `block_shape` must describe the block filled by the kept rows only.

        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.
        parameters : dict
            The parameters of this file, from `get_sqlite_parameters`.

        Returns
        -------
        np.ndarray | None
            Integer row indices, or None for all rows.
        '''
        return None

    def row_parameters(self, db: AcousticSQlite) -> dict[str, np.ndarray]:
        '''Hook: per-row parameters of ONE SQLite file that are not stored as columns, e.g. swept values.
        Written to indexed_parameters with shape ``(R, *inner)``. None by default.

        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.

        Returns
        -------
        dict[str, np.ndarray]
            Parameter name -> numeric array of shape (len(db),).
        '''
        return {}

    # -------------------------------------------------------------------------
    # Indexing
    # -------------------------------------------------------------------------

    def _source_lookup(self) -> np.ndarray:
        '''Map every position of the dataset (all axes except W and T) to the SQLite row it is filled from.

        Returns
        -------
        np.ndarray
            Integer array of shape ``(*self.shape[1:-1], 2)`` holding (file_index, row).
            (-1, -1) where there is no row, e.g. an incomplete scan.
        '''
        squeezed = self.parameters['squeezed']
        middle = tuple(self.shape[1:-1])
        inner = middle if squeezed else middle[1:]

        lookup = np.full((*middle, 2), -1, dtype=np.int64)
        selected = self.parameters.get('selected_rows') or [None]*len(self.parameters['block_shapes'])
        for f, (block, n_rows, offset, rows) in enumerate(zip(self.parameters['block_shapes'], self.parameters['rows_per_file'],
                                                             self.parameters['offsets'], selected)):
            rows = range(n_rows) if rows is None else rows
            for position, row in enumerate(rows):
                r, *inner_idx = self.block_index(row, tuple(block), position)
                if r >= block[0] or any(i >= n for i, n in zip(inner_idx, inner)): continue # outside the block, or cropped
                lookup[tuple(inner_idx) if squeezed else (offset + r, *inner_idx)] = (f, row)
        return lookup

    def _chunks(self, shape: tuple, itemsize: int, middle: tuple | None = None) -> tuple:
        '''Chunk shape of about `chunk_mb` for a dataset of shape ``(W, *middle, last)``.
        W is chunked by 1. By default the middle axes are chunked by 64 for a single axis (e.g. sweeps), 16 for the last two
        axes (e.g. the X, Z grid of scans), and 1 for any axis before those (e.g. R of scans). The last axis fills the rest.
        This balances reading one trace [w, ..., :] against reading one image at a single time sample [w, r, :, :, t].

        Parameters
        ----------
        shape : tuple
            The shape of the dataset.
        itemsize : int
            Bytes per element, e.g. 4 for 'f4' and 8 for 'c8'.
        middle : tuple | None, optional
            Chunk shape of the middle axes, to override the default.

        Returns
        -------
        tuple
            The chunk shape.
        '''
        if middle is None:
            m = tuple(shape[1:-1])
            if len(m) == 1: middle = (min(m[0], 64),)
            else: middle = (1,)*(len(m)-2) + tuple(min(n, 16) for n in m[-2:])
        last = max(1, self.chunk_mb*2**20 // (itemsize*math.prod(middle)))
        last = min(int(shape[-1]), 2**int(np.log2(last))) # power of 2
        return (1, *middle, last)

    @staticmethod
    def _format_bytes(n: float) -> str:
        '''Format a number of bytes with binary units, e.g. 1536 -> '1.50 KB'.'''
        for unit in ('B', 'KB', 'MB', 'GB'):
            if n < 1024: return f'{n:.2f} {unit}'
            n /= 1024
        return f'{n:.2f} TB'

    def check_dataset_size(self, h5: h5py.File, group: str, datasets: dict[str, tuple[tuple, str]]) -> None:
        '''Print the estimated size of the datasets a ``setup_*`` method will create, and ask the user to confirm.

        The size is shape x itemsize: datasets are not compressed, so the file grows by about this much once they are filled.
        Datasets that already exist are reused by require_dataset and add nothing.
        Exits the interpreter (sys.exit) if the user does not answer 'y'.

        Parameters
        ----------
        h5 : h5py.File
            The open HDF5 file.
        group : str
            The group the datasets are created in.
        datasets : dict[str, tuple[tuple, str]]
            Dataset name -> (shape, dtype), e.g. ``{'waveforms': ((4, 120, 10000), 'f4')}``.
        '''
        new_bytes = 0
        print(f'Datasets to set up in {h5.filename}:')
        for name, (shape, dtype) in datasets.items():
            nbytes = math.prod(shape) * np.dtype(dtype).itemsize
            exists = group in h5 and name in h5[group]
            if not exists: new_bytes += nbytes
            print(f'\t{group}/{name}: shape {tuple(shape)}, {np.dtype(dtype).name}, {self._format_bytes(nbytes)}' + (' (exists, reused)' if exists else ''))

        free = shutil.disk_usage(Path(h5.filename).resolve().parent).free
        print(f'New data: {self._format_bytes(new_bytes)}, free disk space: {self._format_bytes(free)}')
        if new_bytes > free: print('WARNING: not enough free disk space')

        prompt = "Continue with this dataset size? (y - proceed with calculation / n - exit): "
        answer = input(prompt).strip().lower()
        if answer == 'y': return
        print("Dataset size rejected, exiting.")
        sys.exit(0)

    @staticmethod
    def _chunk_ordered_ndindex(shape: tuple, chunks: tuple) -> Iterator[tuple]:
        '''Yield every index of `shape`, one chunk at a time, so that consecutive indices hit the same chunks.

        Parameters
        ----------
        shape : tuple
            The shape to iterate over.
        chunks : tuple
            The chunk shape, same length as `shape`.
        '''
        for start in itertools.product(*(range(0, n, c) for n, c in zip(shape, chunks))):
            for local in np.ndindex(*(min(c, n - s) for s, c, n in zip(start, chunks, shape))):
                yield tuple(s + l for s, l in zip(start, local))

    def index_generator(self) -> Iterator[tuple]:
        '''Generate indices for all axes except time ``(W, R, *inner)``, in chunk order. Used by every fill_* method.'''
        return self._chunk_ordered_ndindex(self.shape[:-1], self._chunks(self.shape, 4)[:-1])

    def setup_indexed_parameters(self, keys, shapes, dtypes=None):
        '''Creates the 'indexed_parameters' group in the HDF5 file and sets up datasets for each parameter with the appropriate shape and data type.
        Existing datasets are replaced.

        Parameters
        ----------
        keys : list[str]
            List of parameter names to write.
        shapes : list[tuple]
            List of shapes for each parameter.
        dtypes : list | None, optional
            List of data types for each parameter, by default 'f4' for all.
        '''
        if dtypes is None: dtypes = ['f4']*len(keys)
        with self.open_h5() as h5:
            grp = h5.require_group('indexed_parameters')
            for k, s, d in zip(keys, shapes, dtypes):
                if k in grp: del grp[k]
                grp.create_dataset(k, shape=s, dtype=d, track_order=True)

    def fill_indexed_parameter(self, keys, values, shapes, idxs=None): # TODO: better and more scalable way to do keys and values?
        '''Fill parameter datasets with values.
        
        Parameters
        ----------
        keys : list[str]
            Indexing parameter datasets to write in.
        values : list[np.ndarray]
            List of parameter values to write.
        shapes : list[tuple]
            List of shapes for each parameter.
        idxs : list[Index] optional
            List of indices to write at.
        '''            
        with self.open_h5() as h5: 
            if not idxs:
                for k, v, s in tqdm(zip(keys, values, shapes)):
                    # values arrive in collection_index order (first axis fastest, e.g. c = x + z*nx), so fill Fortran-order
                    h5['indexed_parameters'][k][...] = np.array(v).reshape(s, order='F')
            else:
                for k, v in zip(keys, values):
                    for i, idx in enumerate(idxs):
                        h5['indexed_parameters'][k][idx] = v[i]

    @staticmethod
    def _as_indexed_array(values: list) -> np.ndarray:
        '''Convert a list of per-file parameter values to an array for indexed_parameters.
        float64 if all values are numeric (None -> NaN), otherwise strings.'''
        if all(v is None or (isinstance(v, (int, float, np.number)) and not isinstance(v, bool)) for v in values):
            return np.asarray(values, dtype='f8')
        return np.asarray([str(v) for v in values], dtype=object)

    def write_indexed_parameters(self):
        """Write the indexed parameters to the HDF5 file::

            shape (R, *inner): ROW_COLUMNS, `row_parameters` (e.g. swept values), row_in_file, valid
            shape (R,)       : file_index, and the parameters that vary between files (`varying_parameters`)

        Without an R axis (single record, squeezed) only the ``(*inner)`` datasets are written.
        Per-row parameters take precedence over per-file parameters with the same name.
        """
        middle = tuple(self.shape[1:-1])
        lookup = self._source_lookup()

        # one value per record
        per_record = {}
        if not self.parameters['squeezed']:
            offsets = np.asarray(self.parameters['offsets'])
            file_index = np.searchsorted(offsets, np.arange(offsets[-1]), side='right') - 1
            per_record['file_index'] = file_index
            for k in self.parameters['varying_parameters']:
                per_record[k] = self._as_indexed_array(self.parameters[k]['value'])[file_index]

        # one value per position
        per_position = {'row_in_file': lookup[..., 1], 'valid': lookup[..., 0] >= 0}
        for f, db in self._iter_sqlite():
            mask = lookup[..., 0] == f
            rows = lookup[mask][:, 1]
            columns = {k: db.fetch_column(k) for k in self.ROW_COLUMNS}
            columns.update(self.row_parameters(db))
            for k, column in columns.items():
                if k not in per_position: per_position[k] = np.full(middle, np.nan)
                per_position[k][mask] = np.asarray(column, dtype='f8')[rows]

        values = {**per_record, **per_position}
        keys = list(values)
        print(f'Writing indexed parameters for: {keys}')
        shapes = [values[k].shape for k in keys]
        dtypes = [h5py.string_dtype() if values[k].dtype == object else values[k].dtype for k in keys]
        self.setup_indexed_parameters(keys, shapes, dtypes)
        self.fill_indexed_parameter(keys, [values[k] for k in keys], shapes)
        self._warn_stale_instruments()

    def _warn_stale_instruments(self):
        '''Warn about instrument keys (from `match_instrument`) whose shape no longer matches time_collected.
        They are not replaced by `write_indexed_parameters`, so they go stale when the record layout changes.'''
        with self.open_h5('r') as h5:
            ip = h5['indexed_parameters']
            if 'time_collected' not in ip: return
            shape = ip['time_collected'].shape
            stale = sorted({ip[k].attrs['instrument'] for k in ip if ip[k].attrs.get('source') == 'instrument' and ip[k].shape != shape})
        if stale: print(f'Warning: matched instrument data {stale} no longer fits the records, re-run match_instrument')

    def get_indexed_parameter(self, key: str) -> np.ndarray:
        '''Read one indexed parameter from the HDF5 file, e.g. to match `time_collected` to an instrument dataset.

        Parameters
        ----------
        key : str
            The indexed parameter, e.g. 'time_collected', 'file_index' or a swept parameter.

        Returns
        -------
        np.ndarray
            The values, shape ``(R, *inner)`` or ``(R,)`` (see `write_indexed_parameters`).
        '''
        with self.open_h5('r') as h5:
            return h5['indexed_parameters'][key][()]

    # -------------------------------------------------------------------------
    # Instrument Matching
    # -------------------------------------------------------------------------

    def match_instrument(self, instrument, variables: list | None = None, method: str = 'window', window: float | None = None,
                         tol: float | None = None, min_samples: int = 1, on_gap: str = 'nan', prefix: str = '',
                         max_consecutive_gaps: int = 25):
        '''Match each record's `time_collected` to an instrument (e.g. a `PressureDataset`) and write the result to
        indexed_parameters, with the shape of time_collected::

            <prefix><variable>        matched value (NaN where there is no reading, see on_gap)
            <prefix><variable>_dt     matched reading time - time_collected, in seconds
            <prefix><variable>_std    'window' only: standard deviation in the window
            <prefix><variable>_n      'window' only: number of readings in the window

        Each dataset gets attrs: source='instrument', instrument, instrument_h5, variable, unit, method, window, tol.
        Only the `instrument_datasets.Instrument` interface is used, so any instrument file format works.

        Parameters
        ----------
        instrument : Instrument
            The instrument, e.g. a PressureDataset.
        variables : list | None, optional
            The variables to match, by default all of the instrument's variables.
        method : str, optional
            'window' (default): mean over [t - window, t]. time_collected is stamped after the acquisition,
            so the window covers it. 'nearest': the reading nearest to t.
        window : float | None, optional
            Window length in seconds, required for 'window' (e.g. the acquisition time of one record).
        tol : float | None, optional
            'nearest' only: max |dt| in seconds for a reading to count as a match, by default the spacing between
            consecutive records (`collection_spacing`). 'window' uses the window itself: a gap is a window with
            fewer than min_samples.
        min_samples : int, optional
            'window' only: min readings in a window, by default 1.
        on_gap : str, optional
            Records with a time but no matching reading: 'nan' (default) writes NaN and prints a summary,
            'raise' raises a ValueError with the summary and writes nothing.
        prefix : str, optional
            Prefix of the written keys, e.g. to avoid a clash with an existing (non-instrument) indexed parameter.
        max_consecutive_gaps : int, optional
            More than this many consecutive records (in time) without a match usually means the instrument's timezone
            is wrong. The timezone is then asked for (default US Eastern), the instrument is rebuilt with it and matched
            again. Raises a ValueError if it still fails, or the instrument cannot change timezone. By default 25.
        '''
        if method not in ('window', 'nearest'): raise ValueError(f"method must be 'window' or 'nearest', not {method!r}")
        if on_gap not in ('nan', 'raise'): raise ValueError(f"on_gap must be 'nan' or 'raise', not {on_gap!r}")
        if method == 'window' and window is None: raise ValueError("method='window' needs a window length in seconds")

        t = self.get_indexed_parameter('time_collected').astype('f8')
        has_time = np.isfinite(t) # NaN where there is no record (e.g. an incomplete scan)
        if method == 'nearest' and tol is None: tol = self.collection_spacing(t)

        while True:
            values, attrs, summaries, longest = self._match_variables(instrument, variables, method, t, window, tol, min_samples, prefix)
            if longest <= max_consecutive_gaps: break
            message = '\n'.join(summaries) + f'\n{longest} consecutive records have no matching reading (max {max_consecutive_gaps})'
            timezone = self._ask_timezone(instrument, message)
            print(f'Rebuilding {instrument.group_name} with timezone {timezone}')
            instrument.set_timezone(timezone)

        if summaries and on_gap == 'raise': raise ValueError('\n'.join(summaries))
        for s in summaries: print(s)

        # never overwrite a non-instrument key (e.g. a swept parameter)
        with self.open_h5('r') as h5:
            ip = h5['indexed_parameters']
            clash = [k for k in values if k in ip and ip[k].attrs.get('source') != 'instrument']
        if clash: raise ValueError(f'{clash} already exist in indexed_parameters and are not instrument data, pass a prefix')

        keys = list(values)
        self.setup_indexed_parameters(keys, [t.shape] * len(keys), ['f8'] * len(keys))
        with self.open_h5() as h5:
            for k in keys:
                h5['indexed_parameters'][k][...] = values[k]
                h5['indexed_parameters'][k].attrs.update(attrs[k])
        print(f'Wrote {keys} to indexed_parameters ({int(has_time.sum())} records)')

    def _match_variables(self, instrument, variables, method, t, window, tol, min_samples, prefix) -> tuple[dict, dict, list, int]:
        '''Match every variable once (see `match_instrument`).

        Returns
        -------
        tuple[dict, dict, list, int]
            {key: values}, {key: attrs}, gap summaries, and the longest run of consecutive records without a match.
        '''
        has_time = np.isfinite(t)
        values, attrs, summaries, longest = {}, {}, [], 0
        for variable in variables or instrument.variables:
            if method == 'window':
                match = instrument.window_mean(t, window, min_samples=min_samples, variable=variable)
                gap = has_time & (match['n'] < max(min_samples, 1))
                out = {'': match[variable], '_dt': match['dt'], '_std': match['std'], '_n': match['n'].astype('f8')}
            else:
                match = instrument.nearest(t, max_dt=tol, variable=variable)
                gap = has_time & ~(np.abs(match['dt']) <= tol)
                out = {'': match[variable], '_dt': match['dt']}
            if gap.any():
                summaries.append(self._gap_summary(instrument, variable, t, gap, match['dt'], method))
                longest = max(longest, self._longest_gap_run(t, gap))

            unit = instrument.units.get(variable, '')
            for suffix, value in out.items():
                key = f'{prefix}{variable}{suffix}'
                values[key] = value
                attrs[key] = dict(source='instrument', instrument=instrument.group_name, instrument_h5=str(instrument.h5_name),
                                  variable=variable, unit={'': unit, '_std': unit, '_dt': 's', '_n': ''}[suffix], method=method,
                                  window=np.nan if window is None else float(window), tol=np.nan if tol is None else float(tol))
        return values, attrs, summaries, longest

    @staticmethod
    def _longest_gap_run(t: np.ndarray, gap: np.ndarray) -> int:
        '''Longest run of consecutive records (sorted by time_collected) without a match.'''
        finite = np.isfinite(t)
        is_gap = gap[finite][np.argsort(t[finite])].astype(int)
        edges = np.flatnonzero(np.diff(np.r_[0, is_gap, 0]))
        return int((edges[1::2] - edges[::2]).max()) if len(edges) else 0

    @staticmethod
    def _ask_timezone(instrument, message: str, default: str = 'America/New_York') -> str:
        '''Ask for the instrument's timezone after a long run of unmatched records.

        Parameters
        ----------
        instrument : Instrument
            The instrument; must have `set_timezone` and `timezone`.
        message : str
            The gap summary, shown before the question and in any error.
        default : str, optional
            The timezone used when the answer is empty, by default 'America/New_York'.

        Returns
        -------
        str
            The IANA timezone to rebuild the instrument with.

        Raises
        ------
        ValueError
            If the instrument cannot change timezone, no answer can be given (non-interactive run), the timezone is
            unknown, or it is the one already used (so rebuilding cannot help).
        '''
        if not hasattr(instrument, 'set_timezone'): raise ValueError(message + '\nThe instrument cannot change timezone.')
        print(message)
        try: answer = input(f"Timezone of the {instrument.group_name} log (IANA name, empty for {default}): ").strip() or default
        except EOFError: raise ValueError(message + '\nNo timezone given (non-interactive run).') from None
        try: ZoneInfo(answer)
        except Exception: raise ValueError(message + f'\nUnknown timezone {answer!r}.') from None
        if answer == str(instrument.timezone): raise ValueError(message + f'\nThe instrument already uses {answer}, so the timezone is not the cause.')
        return answer

    def collection_spacing(self, t: np.ndarray | None = None) -> float:
        '''Median time between consecutive records, in seconds: the default matching tolerance in `match_instrument`.

        Parameters
        ----------
        t : np.ndarray | None, optional
            time_collected, any shape, by default read from indexed_parameters.

        Returns
        -------
        float
            The median spacing of the sorted, finite collection times (NaN with fewer than two records).
        '''
        if t is None: t = self.get_indexed_parameter('time_collected')
        t = np.unique(np.asarray(t, dtype='f8')[np.isfinite(t)]) # sorted, no repeats
        return float(np.median(np.diff(t))) if len(t) > 1 else np.nan

    @staticmethod
    def _gap_summary(instrument, variable: str, t: np.ndarray, gap: np.ndarray, dt: np.ndarray, method: str, max_spans: int = 5) -> str:
        '''Describe records with no matching reading: count, largest |dt|, and the time spans they fall in,
        e.g. before the instrument log starts.

        Parameters
        ----------
        instrument : Instrument
            The instrument.
        variable : str
            The matched variable.
        t : np.ndarray
            time_collected, any shape.
        gap : np.ndarray
            True for records with a time but no match.
        dt : np.ndarray
            Matched reading time - time_collected.
        method : str
            The matching method.
        max_spans : int, optional
            Max number of spans listed, by default 5.

        Returns
        -------
        str
            The summary.
        '''
        times, is_gap = t[np.isfinite(t)], gap[np.isfinite(t)]
        order = np.argsort(times)
        times, is_gap = times[order], is_gap[order]
        # runs of consecutive (in time) records without a match
        edges = np.flatnonzero(np.diff(np.r_[0, is_gap.astype(int), 0]))
        spans = list(zip(edges[::2], edges[1::2]))

        tz = getattr(instrument, 'timezone', None)
        fmt = lambda s: datetime.fromtimestamp(s, tz).strftime('%Y-%m-%d %H:%M:%S')
        log_start, log_end = (instrument.time[0], instrument.time[-1]) if len(getattr(instrument, 'time', [])) else (np.nan, np.nan)
        lines = []
        for a, b in spans[:max_spans]:
            where = ' (before the log starts)' if times[b - 1] < log_start else ' (after the log ends)' if times[a] > log_end else ''
            lines.append(f'    {b - a} records {fmt(times[a])} -> {fmt(times[b - 1])}{where}')
        if len(spans) > max_spans: lines.append(f'    ... and {len(spans) - max_spans} more spans')
        worst = f', largest |dt| {np.nanmax(np.abs(dt[gap])):.3g} s' if method == 'nearest' else ''
        return (f'{instrument.group_name}/{variable}: {int(gap.sum())} of {int(np.isfinite(t).sum())} records '
                f'have no matching reading (written as NaN){worst}:\n' + '\n'.join(lines))

    def idx_sqlite_data_generator(self) -> Iterator[tuple[tuple, np.ndarray]]:
        '''Generate (index, waveform) pairs from the SQLite files for filling the raw dataset, in chunk order.
        Positions without a SQLite row (e.g. an incomplete scan) are skipped and keep the NaN fill value.
        SQLite files are opened when first needed and closed when the generator finishes.
        '''
        labels = self.parameters['waveform_labels']
        lookup = self._source_lookup()
        dbs = {}
        try:
            for idx in self.index_generator():
                f, row = lookup[idx[1:]]
                if f < 0: continue
                if f not in dbs: dbs[f] = AcousticSQlite(self.sqlite_paths[f])
                yield idx, self._align_waveform(f, dbs[f].fetch_waveform(labels[idx[0]], int(row)))
        finally:
            for db in dbs.values(): db.close()

    # -------------------------------------------------------------------------
    # Raw data
    # -------------------------------------------------------------------------
        
    def setup_raw_dataset(self, check_size: bool = True):
        '''Creates the 'raw_data' group in the HDF5 file and sets up the 'waveforms' and 'hilbert' datasets with the appropriate shape and data type.
        It also saves the time array as an attribute of the 'waveforms' dataset.

        Parameters
        ----------
        check_size : bool, optional
            Print the estimated size of the new datasets and ask to confirm before creating them (see `check_dataset_size`),
            by default True.
        '''
        with self.open_h5() as h5:
            if check_size: self.check_dataset_size(h5, 'raw_data', {'waveforms': (self.shape, 'f4'), 'hilbert': (self.shape, 'c8')})
            grp = h5.require_group('raw_data')
            waveforms_dset = grp.require_dataset('waveforms', shape=self.shape, dtype='f4', chunks=self._chunks(self.shape, 4), fillvalue=np.nan, track_order=True)
            hilbert_dset = grp.require_dataset('hilbert', shape=self.shape, dtype='c8', chunks=self._chunks(self.shape, 8), fillvalue=np.complex64(np.nan), track_order=True)
            waveforms_dset.attrs['time_array'] = self.parameters['time_array']
            hilbert_dset.attrs['time_array'] = self.parameters['time_array']
            
    def fill_raw_dataset(self, idx_data : Iterator[tuple[tuple, np.ndarray]]):
        '''Fill a series of specific locations in the raw data dataset.
        
        Parameters
        ----------
        idx_data : Iterator[tuple[tuple, np.ndarray]]
            An iterator of tuples, where each tuple contains an index (tuple) and the corresponding data (np.ndarray) to fill at that index.
            The index should fill axis until the last dimension, and the data should be a 1D array of shape (time_length,).
        '''
        with self.open_h5() as h5: # TODO: calculate the hilbert window and maxes. Look at preprocessed.
            waveform_dset, hilbert_dset = self.get_check_group(h5, 'raw_data')
            
            for idx, data in tqdm(idx_data, desc="Filling raw data and hilbert", total=math.prod(self.shape[:-1])):
                waveform_dset[idx] = data
                hilbert_dset[idx] = self._hilbert(data)
   
    # -------------------------------------------------------------------------
    # Time crop: used before preprocessing (raw_data) and before the CWT
    # -------------------------------------------------------------------------

    @staticmethod
    def _time_crop_slice(crop, n):
        '''Turn a time crop ``(start, stop)`` in samples into a slice. ``stop = -1`` means up to and including the last sample,
        so ``(0, -1)`` is the full waveform. Other negative values count from the end as in Python slicing.

        Parameters
        ----------
        crop : tuple[int, int] | None
            The (start, stop) sample indices, or None for the full waveform.
        n : int
            The number of samples in the waveform.

        Returns
        -------
        slice
            The resolved slice with non-negative start and stop.
        '''
        if crop is None: return slice(0, n)
        start, stop = crop
        stop = n if stop == -1 else stop
        start, stop, _ = slice(start, stop).indices(n)
        if stop <= start: raise ValueError(f'Empty time crop {crop} for {n} samples')
        return slice(start, stop)

    @staticmethod
    def _grid_positions(spatial_shape: tuple, n_grid: int = 10) -> list[tuple]:
        '''Positions on an evenly spaced grid of up to `n_grid` points along each spatial axis.

        Parameters
        ----------
        spatial_shape : tuple
            Shape of the axes between W and time, e.g. (X, Z).
        n_grid : int, optional
            Points per axis, by default 10 (fewer if the axis is shorter).

        Returns
        -------
        list[tuple]
            The position indices.
        '''
        axes = [np.unique(np.linspace(0, n - 1, min(n_grid, n)).round().astype(int)) for n in spatial_shape]
        return list(itertools.product(*axes))

    def view_time_crop(self, crop=(0, -1), idx=None, from_group='preprocessed_data', n_grid: int = 10):
        '''Plot the mean waveform of each channel over an `n_grid` x `n_grid` grid of positions, with the time crop
        shaded.

        Parameters
        ----------
        crop : tuple[int, int] | None, optional
            The (start, stop) sample indices, see `_time_crop_slice`. By default (0, -1), the full waveform.
        idx : tuple | None, optional
            Plot this single position (excluding the W and time axes) instead of the grid mean. By default None.
        from_group : str, optional
            The group containing 'waveforms', by default 'preprocessed_data'.
        n_grid : int, optional
            Grid points per spatial axis for the mean, by default 10.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        '''
        with self.open_h5('r') as h5:
            waveforms = h5[from_group]['waveforms']
            time_array = waveforms.attrs['time_array'] / 1e3   # ns -> us
            sl = self._time_crop_slice(crop, waveforms.shape[-1])
            positions = self._grid_positions(waveforms.shape[1:-1], n_grid) if idx is None else [tuple(idx)]
            traces = [np.nanmean([waveforms[(w, *pos)] for pos in positions], axis=0) # full trace, crop shaded below
                      for w in range(waveforms.shape[0])]
        labels = self.parameters.get('waveform_labels', [f'channel {w}' for w in range(len(traces))])

        fig, ax = plt.subplots(figsize=(8, 3))
        for trace, label in zip(traces, labels): ax.plot(time_array, trace, lw=0.8, label=label)
        ax.axvspan(time_array[sl.start], time_array[sl.stop - 1], color='C3', alpha=0.15,
                   label=f'kept [{sl.start}:{sl.stop}] ({sl.stop - sl.start} samples)')
        where = f'at {idx}' if idx is not None else f'mean of {len(positions)} positions ({n_grid} x {n_grid} grid)'
        ax.set(xlabel='Time (us)', ylabel='Voltage (mV)', title=f'Time crop, {where}')
        ax.legend(fontsize='small')
        fig.tight_layout()
        return fig

    def check_time_crop(self, crop=(0, -1), idx=None, from_group='preprocessed_data') -> slice:
        '''Plot one waveform per channel with the time crop shaded (see `view_time_crop`) and ask the user to confirm
        before continuing. Exits the interpreter (sys.exit) if the user does not answer 'y'.

        Parameters
        ----------
        crop : tuple[int, int] | None, optional
            The (start, stop) sample indices, see `_time_crop_slice`. By default (0, -1), the full waveform.
        idx : tuple | None, optional
            The position to plot, excluding the W and time axes. By default the first position.
        from_group : str, optional
            The group containing 'waveforms', by default 'preprocessed_data'.

        Returns
        -------
        slice
            The resolved time crop.
        '''
        self.view_time_crop(crop, idx=idx, from_group=from_group)
        plt.show() # draw before the prompt
        with self.open_h5('r') as h5: sl = self._time_crop_slice(crop, h5[from_group]['waveforms'].shape[-1])

        prompt = f"Time crop [{sl.start}:{sl.stop}] ({sl.stop - sl.start} samples). Are you satisfied with this crop? (y - proceed with calculation / n - exit): "
        answer = input(prompt).strip().lower()
        if answer == 'y': return sl
        print("Time crop rejected, exiting.")
        sys.exit(0)

    # -------------------------------------------------------------------------
    # Preprocessing
    # -------------------------------------------------------------------------
    
    @staticmethod
    def _absolute_max(waveform): 
        '''Calculate the absolute maximum of a waveform.
        
        Parameters
        ----------
        waveform : np.ndarray
            The input waveform. Should be 1D array of shape (time_length,).

        Returns
        -------
        float
            The absolute maximum of the waveform.
        '''
        return float(np.max(np.abs(waveform)))

    @staticmethod
    def _hilbert(waveform): 
        '''Calculate the hilbert envelope of a waveform.
        
        Parameters
        ----------
        waveform : np.ndarray
            The input waveform. Should be array of shape (...,time_length).

        Returns
        -------
        np.ndarray
            The hilbert envelope of the waveform.
        '''
        return hilbert(waveform)

    @staticmethod
    def _undo_gain(waveform, gain, offset): 
        '''Undo the gain of a waveform.
        
        Parameters
        ----------
        waveform : np.ndarray
            The input waveform. Should be 1D array of shape (time_length,).
        gain : float
            The gain to undo.
        offset : float
            The offset to undo.

        Returns
        -------
        np.ndarray
            The waveform with the gain undone.
        '''
        return (waveform - offset) / gain
    
    def _build_filter_sos(self, lower_fs_coeff: float, upper_fs_coeff: float, filter_order: int) -> Any:
        """Build Butterworth bandpass filter coefficients.

        Parameters
        ----------
        lower_fs_coeff : float
            Highpass filter lower limit of lower_fs_coeff*f_s.
        upper_fs_coeff : float
            Lowpass filter upper limit of upper_fs_coeff*f_s.
        filter_order : int
            The order of the filter.

        Returns
        -------
        Any
            The second-order sections of the filter.
        """
        if self.parameters['f_s']['value'] is None: raise ValueError("Sampling frequency is unavailable")
        f_s = self.parameters['f_s']['value']
        return butter(filter_order, [f_s * lower_fs_coeff, f_s * upper_fs_coeff], btype="bandpass", fs=f_s, output="sos")
    
    def _get_filter_sos(self):
        '''Rebuild the band-pass filter used for preprocessing from the attributes of preprocessed_data/waveforms.

        Returns
        -------
        np.ndarray
            Second order sections, see `_build_filter_sos`.
        '''
        print('retrieving filter...')
        with self.open_h5('r') as h5:
            lower_fs_coeff = h5['preprocessed_data/waveforms'].attrs['lower_fs_coeff']
            upper_fs_coeff = h5['preprocessed_data/waveforms'].attrs['upper_fs_coeff']
            filter_order = h5['preprocessed_data/waveforms'].attrs['filter_order']
        return self._build_filter_sos(lower_fs_coeff=lower_fs_coeff, upper_fs_coeff=upper_fs_coeff, filter_order=filter_order)
        
    # TODO: intergrate standards from transducer user manuals. Include the serial number or part number as part of the "paramters" dictionary. This will allow for a more accurate representation of the transducer's characteristics and performance.
    # TODO: put in information about system, such as your smallest features. This will let you estimate the lowpass limit
    @staticmethod
    def _filtfilt_gain(sos: np.ndarray, freqs: np.ndarray, f_s: float) -> np.ndarray:
        '''Amplitude gain of a filter applied with `sosfiltfilt` (forwards and backwards).

        `sosfreqz` evaluates the complex frequency response H(f) of the second-order sections. Filtering forwards
        applies H, filtering backwards applies its conjugate, so the combined gain is |H|^2 with zero phase.
        At a Butterworth cutoff |H| = 1/sqrt(2) (-3 dB), so the filtfilt gain there is 1/2 (-6 dB).
        In dB: 20*log10(gain), since the gain scales the waveform amplitude.

        Parameters
        ----------
        sos : np.ndarray
            The second-order sections of the filter, e.g. from `_build_filter_sos`.
        freqs : np.ndarray
            The frequencies to evaluate, in Hz.
        f_s : float
            The sampling frequency, in Hz.

        Returns
        -------
        np.ndarray
            The amplitude gain at each frequency, from 0 to 1.
        '''
        _, h = sosfreqz(sos, worN=np.asarray(freqs, dtype='f8'), fs=f_s)
        return np.abs(h)**2

    def _transducer_frequencies(self) -> np.ndarray:
        '''Transducer frequencies (MHz) in the data: the swept values if transducerFrequency was swept (or differs between
        files), otherwise the single parameter value.'''
        try: return np.unique(self.get_indexed_parameter('transducerFrequency'))
        except KeyError: return np.unique(np.atleast_1d(np.asarray(self.parameters['transducerFrequency']['value'], dtype='f8')))
    
    def check_filter_parameters(self, lower_fs_coeff: float, upper_fs_coeff: float, filter_order: int, idx: tuple | None = None,
                                crop: slice | None = None):
        '''Build the bandpass filter, print its cutoffs and its gain at the transducer frequencies, plot its response over
        the spectrum of one raw waveform, and ask the user to confirm before continuing.

        The gain is the squared filter response, since `sosfiltfilt` applies the filter forwards and backwards
        (zero phase): the cutoffs are at -6 dB, not -3 dB. Exits the interpreter (sys.exit) if the user does not answer 'y'.

        Parameters
        ----------
        lower_fs_coeff : float
            Highpass filter lower limit of lower_fs_coeff*f_s.
        upper_fs_coeff : float
            Lowpass filter upper limit of upper_fs_coeff*f_s.
        filter_order : int
            The order of the filter.
        idx : tuple | None, optional
            Index of the middle axes of the raw waveform whose spectrum is plotted, by default None (the first one).
        crop : slice | None, optional
            Time crop applied to the raw waveform before its spectrum is taken (see `setup_preprocessed_data`), by default
            None (the full waveform).

        Returns
        -------
        Any
            The second-order sections of the filter.
        '''
        sos = self._build_filter_sos(lower_fs_coeff, upper_fs_coeff, filter_order)
        f_s = self.parameters['f_s']['value'] # Hz
        f_transducer = self._transducer_frequencies() # MHz
        print(f'Sampling rate {f_s/1e6:.1f} MHz. Bandpass {f_s*lower_fs_coeff/1e6:.3g} - {f_s*upper_fs_coeff/1e6:.3g} MHz (-6 dB), order {filter_order}')

        # Gain at the lowest, middle and highest transducer frequency
        checks = np.unique(f_transducer[[0, len(f_transducer)//2, -1]])
        for f, g in zip(checks, self._filtfilt_gain(sos, checks*1e6, f_s)):
            print(f'  transducer {f:.3g} MHz: gain {g:.3f} ({20*np.log10(g):.1f} dB)' + ('  <-- attenuated' if g < 0.9 else ''))

        # Filter response over the spectrum of one raw waveform per channel
        idx = (0,)*(len(self.shape) - 2) if idx is None else tuple(idx)
        with self.open_h5('r') as h5: raw = h5['raw_data']['waveforms'][(slice(None), *idx, crop or slice(None))] # (W, T)
        freq = np.fft.rfftfreq(raw.shape[-1], d=1/f_s)[1:] # Hz, without DC for the log axis
        spectra = np.abs(np.fft.rfft(np.nan_to_num(raw - np.nanmean(raw, axis=-1, keepdims=True)), axis=-1))[:, 1:]
        spectra_db = 20*np.log10(spectra/np.max(spectra, axis=-1, keepdims=True) + 1e-12)

        fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        self._plot_channels(ax, freq/1e6, spectra_db, alpha=0.6, linewidth=0.8)
        ax.plot(freq/1e6, 20*np.log10(self._filtfilt_gain(sos, freq, f_s) + 1e-12), color='k', linewidth=1.5, label='filter gain (filtfilt)')
        ax.axvspan(f_transducer.min()*0.98, f_transducer.max()*1.02, color='gray', alpha=0.2, label='transducer frequencies')
        for cutoff in (f_s*lower_fs_coeff, f_s*upper_fs_coeff): ax.axvline(x=cutoff/1e6, color='k', linestyle=':', linewidth=1)
        ax.set_xscale('log')
        ax.set_ylim(-80, 5)
        self._label(ax, 'Frequency (MHz)', 'dB (spectra normalized to max)')
        fig.legend(loc='outside lower center', ncol=(len(raw) + 2)//2, fontsize='small') # W channels + filter gain + transducer band
        fig.suptitle(f'Bandpass check, raw spectrum at idx={idx}')
        fig.show() # draw before the prompt

        prompt = "Are you satisfied with these filter parameters? (y - proceed with calculation / n - exit): "
        answer = input(prompt).strip().lower()
        if answer == 'y': return sos
        print("Parameters rejected, exiting.")
        sys.exit(0)

    def _block_slices(self, shape: tuple) -> Iterator[tuple]:
        '''Yield slices over the middle axes ``(R, *inner)`` of `shape`, one HDF5 chunk block at a time.
        Each block is read and written as one slab (all time samples), so every chunk is touched once.

        Parameters
        ----------
        shape : tuple
            The dataset shape ``(W, *middle, T)``.
        '''
        middle, chunks = tuple(shape[1:-1]), self._chunks(shape, 4)[1:-1]
        for start in itertools.product(*(range(0, n, c) for n, c in zip(middle, chunks))):
            yield tuple(slice(s, min(s + c, n)) for s, c, n in zip(start, chunks, middle))

    def _preprocess_block(self, data: np.ndarray) -> np.ndarray:
        '''Apply the preprocessing (band-pass filter if `self.sos` is set) along the time axis of a block of waveforms.

        Parameters
        ----------
        data : np.ndarray
            Raw waveforms, time on the last axis.

        Returns
        -------
        np.ndarray
            The preprocessed waveforms, same shape.
        '''
        # if apply_ungain: data = self._undo_gain(data, gain, offset)
        if self.sos is not None: data = sosfiltfilt(self.sos, data, axis=-1)
        return data

    def setup_preprocessed_data(self, apply_ungain: bool = False, apply_filter: bool = False, align_first_break: bool = False,
                                lower_fs_coeff: float = 1/2500, upper_fs_coeff: float = 1/5, filter_order: int = 3, 
                                check_filter: bool = True, check_size: bool = True,
                                onset_fraction: float = 0.1, rollback_stride: int = 10, check_rollback: bool = True,
                                crop=(0, -1), crop_idx: tuple | None = None,
                                ):
        '''Setup preprocessed group, dataset, and attributes.

        Steps, in order: time crop of the raw data (``crop``, checked with `check_time_crop` unless it keeps the full
        waveform), band-pass filter, first break alignment. The time axis follows the crop: it starts at the first kept
        sample.

        With ``align_first_break``, the channels are shifted so that their first breaks line up: the rollback of each channel
        is found from the onset of its mean preprocessed Hilbert envelope over every ``rollback_stride``-th position
        (see `_first_break_rollbacks` and `_calculate_rollback`), in a read-only pass over the raw data. Channel w is then stored from sample ``rollbacks[w]``, and every channel is cut to
        ``T - max(rollbacks)`` samples. Alignment needs more than one channel; with a single channel the rollbacks are 0.

        Attributes written on 'waveforms' and 'hilbert': 'crop' (kept raw samples (start, stop)), 'align_first_break',
        'rollbacks', 'time_array' (of the cropped and aligned time axis), and the filter settings on 'waveforms'.

        Parameters
        ----------
        apply_ungain : bool
            Whether to apply ungain to the data.
        apply_filter : bool
            Whether to apply a bandpass filter to the data.
        lower_fs_coeff : float
            Highpass filter lower limit of lower_fs_coeff*f_s.
        upper_fs_coeff : float
            Lowpass filter upper limit of upper_fs_coeff*f_s.
        filter_order : int
            The order of the filter.
        check_filter : bool
            Show the filter response and ask for confirmation before filtering, see `check_filter_parameters`.
            By default True.
        check_size : bool
            Print the estimated size of the new datasets and ask to confirm before creating them (see `check_dataset_size`),
            by default True.
        align_first_break : bool
            Align the first break of the channels, by default False.
        onset_fraction : float
            Alignment only: the onset is the first sample where the mean envelope exceeds this fraction of its maximum
            (same rule as `_tof_idx`), by default 0.1.
        rollback_stride : int
            Alignment only: use every `rollback_stride`-th position to estimate the rollbacks, by default 10.
        check_rollback : bool
            Alignment only: plot the mean waveforms with their onsets and ask for confirmation, see
            `check_first_break_rollbacks`. By default True.
        crop : tuple[int, int] | None
            Raw samples (start, stop) to keep, applied before anything else, e.g. (500, -1) to drop the first 500 samples.
            See `_time_crop_slice`. By default (0, -1), the full waveform.
        crop_idx : tuple | None
            Position of the waveform plotted in the crop check, by default the first position.
        '''
        # 1. time crop of the raw data
        n_raw = self.shape[-1]
        sl = self._time_crop_slice(crop, n_raw)
        if (sl.start, sl.stop) != (0, n_raw): sl = self.check_time_crop(crop, idx=crop_idx, from_group='raw_data')

        # 2. filter
        if apply_ungain: pass # TODO: later, get gain columns and indices/values from paramters collection mode
        if not apply_filter: self.sos = None
        elif check_filter: self.sos = self.check_filter_parameters(lower_fs_coeff, upper_fs_coeff, filter_order, crop=sl)
        else: self.sos = self._build_filter_sos(lower_fs_coeff, upper_fs_coeff, filter_order)
        metadata = {"lower_fs_coeff": lower_fs_coeff, "upper_fs_coeff": upper_fs_coeff, "filter_order": filter_order} if apply_filter else {}

        # 3. first break alignment, on the cropped and filtered data
        n_channels = len(self.parameters['waveform_labels'])
        rollbacks = np.zeros(n_channels, dtype=np.int64)
        if align_first_break:
            if n_channels < 2: print('Only one waveform. No need to align first breaks')
            elif check_rollback: rollbacks = self.check_first_break_rollbacks(onset_fraction=onset_fraction, stride=rollback_stride, crop=sl)
            else: rollbacks = self._first_break_rollbacks(onset_fraction=onset_fraction, stride=rollback_stride, crop=sl)
        n_time = (sl.stop - sl.start) - int(rollbacks.max())
        shape = self.shape[:-1] + (n_time,)
        time_array = np.asarray(self.parameters['time_array'])[sl.start:sl.start + n_time] # starts at the first kept sample

        with self.open_h5() as h5:
            if check_size: self.check_dataset_size(h5, 'preprocessed_data', {'waveforms': (shape, 'f4'), 'hilbert': (shape, 'c8')})
            grp = h5.require_group('preprocessed_data')
            for name in ('waveforms', 'hilbert'):
                if name in grp and grp[name].shape != shape:
                    raise ValueError(f"preprocessed_data/{name} exists with shape {grp[name].shape}, new shape is {shape} "
                                     "(crop or alignment changed the time length). Delete the 'preprocessed_data' group and rerun.")
            waveform_dset = grp.require_dataset('waveforms', shape=shape, dtype='f4', chunks=self._chunks(shape, 4), fillvalue=np.nan, track_order=True)
            hilbert_dset = grp.require_dataset('hilbert', shape=shape, dtype='c8', chunks=self._chunks(shape, 8), fillvalue=np.complex64(np.nan), track_order=True)

            waveform_dset.attrs.update(metadata)
            for dset in (waveform_dset, hilbert_dset):
                dset.attrs['crop'] = (sl.start, sl.stop)
                dset.attrs['align_first_break'] = bool(align_first_break)
                dset.attrs['rollbacks'] = rollbacks
                dset.attrs['time_array'] = time_array

    def fill_preprocessed_data(self) -> None:
        '''Fill 'preprocessed_data' from 'raw_data', one chunk block at a time: crop the raw samples to 'crop', preprocess,
        compute the Hilbert transform, and keep samples ``[rollbacks[w], rollbacks[w] + T)`` of channel w
        (see `setup_preprocessed_data`).
        '''
        with self.open_h5() as h5:
            raw = h5['raw_data']['waveforms']
            waveform_dset, hilbert_dset = self.get_check_group(h5, 'preprocessed_data')
            rollbacks, n_time = waveform_dset.attrs['rollbacks'], waveform_dset.shape[-1]
            start, stop = waveform_dset.attrs['crop'] if 'crop' in waveform_dset.attrs else (0, raw.shape[-1])
            blocks = list(self._block_slices(self.shape))

            for w in range(self.shape[0]):
                window = slice(int(rollbacks[w]), int(rollbacks[w]) + n_time)
                for block in tqdm(blocks, desc=f"Writing preprocessed data, channel {w}", unit="block"):
                    data = self._preprocess_block(raw[(w, *block, slice(int(start), int(stop)))])
                    analytic = self._hilbert(data)
                    waveform_dset[(w, *block)] = data[..., window]
                    hilbert_dset[(w, *block)] = analytic[..., window]

    def write_preprocessed_data(self, **kwargs):
        '''Write preprocessed data to the HDF5 file.

        Parameters
        ----------
        **kwargs
            Parameters passed to :meth:`setup_preprocessed_data`, e.g. ``apply_filter`` or ``align_first_break``.
            See that method for the available preprocessing options.
        '''
        self.setup_preprocessed_data(**kwargs)
        self.fill_preprocessed_data()
        print('\tFinished')

    # -------------------------------------------------------------------------
    # Alignment - TODO: is it better to implement as phase shift in fft instead?
    # -------------------------------------------------------------------------

    @staticmethod
    def _calculate_rollback(waveform, onset_fraction=0.1):
        '''
        Calculate the rollback of each channel: the onset of its envelope, i.e. the first sample above `onset_fraction` of
        its maximum (same rule as `_tof_idx`), relative to the earliest channel.

        Parameters:
        -----------
        waveform: np.ndarray
            Envelopes with the channel in the first axis and the time in the last axis. Any axes in between are averaged.
        onset_fraction: float
            Fraction of the maximum that defines the onset, by default 0.1.

        Returns:
        --------
        np.ndarray
            The rollback of each channel.
        '''
        mean_profile = np.nanmean(waveform, axis=tuple(i for i in range(1,len(waveform.shape)-1)))
        onsets = AcousticDatabase._envelope_onsets(mean_profile, onset_fraction)
        rollback = onsets-min(onsets)
        return rollback

    @staticmethod
    def _envelope_onsets(profiles: np.ndarray, onset_fraction: float = 0.1) -> np.ndarray:
        '''First sample of each envelope above `onset_fraction` of its maximum (same rule as `_tof_idx`).

        Parameters
        ----------
        profiles : np.ndarray
            Envelopes, shape (W, T).
        onset_fraction : float, optional
            Fraction of the maximum that defines the onset, by default 0.1.

        Returns
        -------
        np.ndarray
            The onset index of each envelope.
        '''
        return np.array([ int(np.argmax(profile > onset_fraction*np.nanmax(profile))) for profile in profiles ])

    def check_first_break_rollbacks(self, onset_fraction: float = 0.1, stride: int = 10, crop: slice | None = None) -> np.ndarray:
        '''Compute the first break rollbacks (see `_first_break_rollbacks`), plot the mean preprocessed waveform of the
        sampled positions for each channel with its onset (rollback location) as a dotted line, and ask the user to
        confirm before continuing. Exits the interpreter (sys.exit) if the user does not answer 'y'.
        Uses the current filter (`self.sos`).

        Parameters
        ----------
        onset_fraction : float, optional
            Fraction of the envelope maximum that defines the onset, by default 0.1.
        stride : int, optional
            Use every `stride`-th position, by default 10.
        crop : slice | None, optional
            Time crop of the raw data, see `_first_break_rollbacks`. By default None (the full waveform).

        Returns
        -------
        np.ndarray
            The rollback (samples) of each channel.
        '''
        crop = crop or slice(0, self.shape[-1])
        rollbacks, mean_waveform, mean_profile = self._first_break_rollbacks(onset_fraction, stride, return_profiles=True, crop=crop)
        onsets = self._envelope_onsets(mean_profile, onset_fraction)
        time_us = np.asarray(self.parameters['time_array'])[crop] / 1e3 # cropped time axis, ns -> us
        labels = self.parameters['waveform_labels']

        fig, axes = plt.subplots(len(labels), 1, figsize=(8, 1.8*len(labels) + 0.6), sharex=True, layout='constrained', squeeze=False)
        for w, ax in enumerate(axes[:, 0]):
            ax.plot(time_us, mean_waveform[w], color=f'C{w}', linewidth=0.8, label=labels[w])
            ax.axvline(time_us[onsets[w]], color='k', linestyle=':', linewidth=1.2,
                       label=f'onset {time_us[onsets[w]]:.2f} us, rollback {rollbacks[w]}')
            ax.set_ylabel('mean (mV)')
            ax.legend(loc='upper right', fontsize='small')
        axes[-1, 0].set_xlabel('Time (us)')
        fig.suptitle(f'First break check, mean preprocessed waveform of every {stride}th position')
        plt.show() # draw before the prompt

        prompt = "Are you satisfied with these first break rollbacks? (y - proceed with calculation / n - exit): "
        answer = input(prompt).strip().lower()
        if answer == 'y': return rollbacks
        print("Rollbacks rejected, exiting.")
        sys.exit(0)

    def _first_break_rollbacks(self, onset_fraction: float = 0.1, stride: int = 10, return_profiles: bool = False,
                               crop: slice | None = None):
        '''Read-only pass over the raw data: mean preprocessed Hilbert envelope of each channel over every `stride`-th
        position (in flattened position order), then the rollback of each channel from its onset (see `_calculate_rollback`).
        Only the sampled positions are filtered and transformed. See `check_first_break_rollbacks` to plot and confirm them.

        Parameters
        ----------
        onset_fraction : float, optional
            Fraction of the envelope maximum that defines the onset, by default 0.1.
        stride : int, optional
            Use every `stride`-th position, by default 10.
        return_profiles : bool, optional
            Also return the mean preprocessed waveform and mean envelope of the sampled positions, by default False.
        crop : slice | None, optional
            Time crop applied to the raw data before preprocessing (see `setup_preprocessed_data`); the rollbacks are
            relative to its start. By default None (the full waveform).

        Returns
        -------
        np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]
            The rollback (samples) of each channel, and with `return_profiles` the mean waveform and mean envelope, (W, T).
        '''
        crop = crop or slice(0, self.shape[-1])
        n_channels, n_time = self.shape[0], crop.stop - crop.start
        total, count = np.zeros((n_channels, n_time)), np.zeros((n_channels, n_time))
        waveform_total = np.zeros((n_channels, n_time)) # for the plot: mean preprocessed waveform
        blocks = list(self._block_slices(self.shape))
        with self.open_h5('r') as h5:
            raw = h5['raw_data']['waveforms']
            for w in range(n_channels):
                seen = 0 # positions passed so far, keeps one global stride across blocks
                for block in tqdm(blocks, desc=f"Finding first break, channel {w}", unit="block"):
                    traces = raw[(w, *block, crop)].reshape(-1, n_time)
                    sampled = traces[(-seen) % stride::stride]
                    seen += len(traces)
                    if len(sampled) == 0: continue
                    data = self._preprocess_block(sampled)
                    envelope = np.abs(self._hilbert(data))
                    waveform_total[w] += np.nansum(data, axis=0)
                    total[w] += np.nansum(envelope, axis=0)
                    count[w] += np.sum(~np.isnan(envelope), axis=0)
        mean_profile = total / np.maximum(count, 1)
        rollbacks = self._calculate_rollback(mean_profile, onset_fraction)
        print(f'First break rollbacks per channel (samples), onset at {onset_fraction:g} of max, every {stride}th position: {rollbacks}')
        if return_profiles: return rollbacks, waveform_total / np.maximum(count, 1), mean_profile
        return rollbacks
    
    # -------------------------------------------------------------------------
    # Basic Analysis
    # -------------------------------------------------------------------------
    
    @staticmethod
    def _tof_idx(hilbert, threshold_fraction=0.1, crop=None):
        '''Calculate the time of flight based on the hilbert envelope of the waveform and a threshold fraction of the max.

        Parameters:
        -----------
        hilbert: np.ndarray
            The 1D analytic signal (Hilbert transform) of the waveform.
        threshold_fraction: float
            The fraction of the maximum value to use as the threshold for detecting the peak.
        crop : tuple[int, int] | None
            The start and end indices for cropping the hilbert signal before thresholding, by default None.

        Returns:
        --------
        np.ndarray
            The time of flight for each waveform.
        '''
        if crop is not None: hilbert = hilbert[crop[0]:crop[1]]
        hilbert = np.abs(hilbert)
        threshold_ = hilbert.max()*threshold_fraction
        return int(np.argmax(hilbert > threshold_))
      
    def setup_tof_data(self, from_group='preprocessed_data', threshold_fraction=0.1, crop=None, check_size: bool = True):
        '''Set up the time of flight (ToF) dataset 'tof' in `from_group`, with shape ``(W, R, *inner)``.

        Parameters
        ----------
        from_group : str
            The name of the group from which to read the hilbert envelopes.
        threshold_fraction : float
            The fraction of the maximum value to use as the threshold for detecting the first break, by default 0.1.
        crop : tuple
            The start and end indices for cropping the hilbert signal before calculating the time of flight.
        check_size : bool, optional
            Print the estimated size of the new dataset and ask to confirm before creating it (see `check_dataset_size`),
            by default True.
        '''

        with self.open_h5() as h5:
            _,hilbert = self.get_check_group(h5, from_group)
            if check_size: self.check_dataset_size(h5, from_group, {'tof': (hilbert.shape[:-1], 'f4')})
            dset = h5[from_group].require_dataset('tof', shape=hilbert.shape[:-1], dtype='f4', track_order=True)
            dset.attrs['threshold_fraction'] = threshold_fraction
            dset.attrs['from_group'] = from_group
            if crop: dset.attrs['crop'] = crop
            
    def fill_tof_data(self, idxs: Iterator[tuple], from_group='preprocessed_data', crop=None) -> None:
        """Calculate the time of flight (first time the hilbert envelope crosses the threshold) and write it to 'tof'.
        If the channels were first-break aligned (attribute 'rollbacks' of `from_group`/waveforms, see
        `setup_preprocessed_data`), the rollback time ``rollbacks[w] * dt`` is added back to channel w, so the ToF is on
        the original time axis of each channel.

        Parameters
        ----------
        idxs : Iterator[tuple]
            An iterator of tuples containing indices to span all but first and last axis.
        from_group : str
            The name of the group from which to read the hilbert envelopes.
        crop : tuple
            The start and end indices for cropping the hilbert signal before calculating the time of flight.
        """
        with self.open_h5() as h5:
            threshold_fraction = h5[from_group]['tof'].attrs['threshold_fraction']
            hilbert = h5[from_group]['hilbert']
            waveforms = h5[from_group]['waveforms']
            time_array = waveforms.attrs['time_array']
            tof_dset = h5[from_group]['tof']
            # time each channel was shifted by first break alignment (ns), 0 if not aligned
            dt = time_array[1] - time_array[0]
            rollbacks = np.asarray(waveforms.attrs.get('rollbacks', np.zeros(waveforms.shape[0])))
            rollback_time = rollbacks * dt
            tof_dset.attrs['rollback_time'] = rollback_time
            start = crop[0] if crop is not None else 0 # _tof_idx is relative to the start of the crop

            for idx in tqdm(idxs, desc="Calculating ToF", total=math.prod(self.shape[:-1])):
                tof_idx = self._tof_idx(hilbert[*idx], threshold_fraction=threshold_fraction, crop=crop)
                tof_dset[*idx] = time_array[start + tof_idx] + rollback_time[idx[0]]
    
    def write_tof_data(self, from_group='preprocessed_data', threshold_fraction=0.1, crop=None, check_size: bool = True):
        """Write time of flight data to the HDF5 file. Calls setup and fill functions with specific indexer.

        Parameters
        ----------
        from_group : str, optional
            The name of the group from which to read the hilbert envelopes, by default 'preprocessed_data'.
        threshold_fraction : float, optional
            The fraction of the maximum value to use as the threshold for detecting the first break, by default 0.1.
        crop : tuple[int, int] | None, optional
            The start and end indices for cropping the hilbert signal before calculating the time of flight.
        check_size : bool, optional
            Passed to :meth:`setup_tof_data`, by default True.
        """
        self.setup_tof_data(from_group=from_group, threshold_fraction=threshold_fraction, crop=crop, check_size=check_size)
        self.fill_tof_data(self.index_generator(), from_group=from_group, crop=crop)
        print('\tFinished')
           
    @staticmethod
    def _amplitude(hilbert, crop=None):
            '''
            Calculate the amplitude of the hilbert envelope of the waveform. Optionally crop the hilbert signal before calculating the amplitude.
            
            Parameters:
            -----------
            hilbert: np.ndarray
                The 1D analytic signal (Hilbert transform) of the waveform.
            crop: tuple
                The start and end indices for cropping the hilbert signal.
    
            Returns:
            --------
            np.ndarray
                The amplitude of the hilbert envelope for each waveform.
            '''
            if crop is not None: hilbert = hilbert[crop[0]:crop[1]]
            hilbert = np.abs(hilbert)
            return (hilbert.max())
             
    def setup_amplitude_data(self, from_group='preprocessed_data', crop=None, check_size: bool = True):
        '''Set up the amplitude dataset 'amplitude' in `from_group`, with shape ``(W, R, *inner)``.

        Parameters
        ----------
        from_group : str
            The name of the group from which to read the hilbert envelopes.
        crop : tuple
            The start and end indices for cropping the hilbert signal before calculating the amplitude.
        check_size : bool, optional
            Print the estimated size of the new dataset and ask to confirm before creating it (see `check_dataset_size`),
            by default True.
        '''
        with self.open_h5() as h5:
            _,hilbert = self.get_check_group(h5, from_group)
            if check_size: self.check_dataset_size(h5, from_group, {'amplitude': (hilbert.shape[:-1], 'f4')})
            h5[from_group].require_dataset('amplitude', shape=hilbert.shape[:-1], dtype='f4', track_order=True)
            if crop is not None: h5[from_group]['amplitude'].attrs['crop'] = crop    
            
    def fill_amplitude_data(self, idxs: Iterator[tuple], from_group='preprocessed_data', crop=None) -> None:
        """Calculate the maximum of the hilbert envelope and write it to 'amplitude'.

        Parameters
        ----------
        idxs : Iterator[tuple]
            An iterator of tuples containing indices to span all but first and last axis.
        from_group : str
            The name of the group from which to read the hilbert envelopes.
        crop : tuple
            The start and end indices for cropping the hilbert signal before calculating the amplitude.
        """
        with self.open_h5() as h5:
            hilbert = h5[from_group]['hilbert']
            amplitude_dset = h5[from_group]['amplitude']
            
            for idx in tqdm(idxs, desc="Calculating Amplitude", total=math.prod(self.shape[:-1])):
                amplitude_dset[*idx] = self._amplitude(hilbert[*idx], crop=crop)
    
    def write_amplitude_data(self, from_group='preprocessed_data', crop=None, check_size: bool = True):
        """Write amplitude data to the HDF5 file. Calls setup and fill functions with specific indexer.

        Parameters
        ----------
        from_group : str, optional
            The name of the group from which to read the hilbert envelopes, by default 'preprocessed_data'.
        crop : tuple[int, int] | None, optional
            The start and end indices for cropping the hilbert signal before calculating the amplitude.
        check_size : bool, optional
            Passed to :meth:`setup_amplitude_data`, by default True.
        """
        self.setup_amplitude_data(from_group, crop, check_size=check_size)
        self.fill_amplitude_data(self.index_generator(), from_group, crop)
        print('\tFinished')

    # -------------------------------------------------------------------------
    # Correlation Functions
    # -------------------------------------------------------------------------          
    
    @staticmethod
    def _xcorr(waveform, mother_waveform, mode='same'):
            '''Calculate the cross-correlation of the waveform with the mother waveform.

            Parameters:
            -----------
            waveform: np.ndarray
                The 1D waveform to calculate the cross-correlation of.
            mother_waveform: np.ndarray
                The 1D mother waveform to cross-correlate with.
            mode : str
                The mode passed to scipy.signal.correlate ('full', 'valid' or 'same'), by default 'same'.

            Returns:
            --------
            np.ndarray
                The cross-correlation of the waveform with the mother waveform.
            '''
            return correlate(waveform, mother_waveform, mode=mode)
            
    def _mother_filter_sos(self):
        '''The preprocessing band-pass filter to apply to the mother waveform, or None if the preprocessing had no filter.

        Returns
        -------
        np.ndarray | None
            `self.sos`, or None (with a message) if it is None or was never set, e.g. `apply_filter=False`.
        '''
        sos = getattr(self, 'sos', None)
        if sos is None: print('No preprocessing filter: the mother waveform is not filtered.')
        return sos

    def _setup_mother_waveform(self, mother_db_path, thresh=0.1, butterworth_filter=True, check=True, **kwargs):
        """Load the mother waveform for cross-correlation and crop it around its main pulse.

        The first waveform (row 0, first waveform column) of the SQLite file is used. The crop is
        ``(2*first - peak, 2*last - peak)``, where first/last are the first/last samples where the hilbert envelope
        exceeds `thresh` times its maximum, and peak is the index of the maximum.

        Parameters
        ----------
        mother_db_path : str
            The path to the SQLite database containing the mother waveform.
        thresh : float, optional
            The threshold for cropping the mother waveform based on the hilbert envelope, by default 0.1.
        butterworth_filter : bool, optional
            Whether to filter the mother waveform first with the preprocessing band-pass filter (`self.sos`: the cutoffs
            and order chosen in `setup_preprocessed_data`, or read back from 'preprocessed_data/waveforms'), by default
            True. Skipped with a message if the preprocessing had no filter (see `_mother_filter_sos`).
        check : bool, optional
            Plot the crop against the surrounding waveform and ask to confirm it, see `check_mother_waveform`.
            By default True.
        **kwargs
            ``row``: row of the SQLite file to use, by default 0.

        Returns
        -------
        tuple
            The cropped waveform, the cropped time array, and the transducer frequency (MHz).
        """
        row = kwargs.get('row', 0)
        with AcousticSQlite(mother_db_path) as mother_db:
            mother_waveform = mother_db.fetch_waveform(waveform=mother_db.waveform_columns[0], row=row)
            mother_time_array = mother_db.fetch_time(row=row)
            if 'transducerFrequency' not in self.parameters:
                transducerFrequency = mother_db.parameters['transducerFrequency']
            else: transducerFrequency = mother_db.fetch_value(column='transducerFrequency', row=row, table='acoustics')

        sos = self._mother_filter_sos() if butterworth_filter else None
        if sos is not None: mother_waveform = sosfiltfilt(sos, mother_waveform)
            
        hilbert_ = np.abs(hilbert(mother_waveform))
        indices = np.where(hilbert_ > hilbert_.max()*thresh)[0]
        max_ind = np.argmax(hilbert_)
        crop = ( max(0, 2*indices[0]-max_ind), min(len(mother_waveform), 2*indices[-1]-max_ind) )
        
        if check: self.check_mother_waveform(mother_time_array, mother_waveform, crop, transducerFrequency, mother_db_path)
        return mother_waveform[crop[0]:crop[1]], mother_time_array[crop[0]:crop[1]], transducerFrequency

    def check_mother_waveform(self, time_array, waveform, crop, mother_frequency, source='', pad=2.0):
        '''Plot the mother waveform crop against a larger portion of the waveform (see `_plot_mother_crop`) and ask the
        user to confirm before continuing. Exits the interpreter (sys.exit) if the user does not answer 'y'.

        Parameters
        ----------
        time_array : np.ndarray
            The uncropped time array (ns).
        waveform : np.ndarray
            The uncropped (filtered) mother waveform.
        crop : tuple[int, int]
            The (start, stop) samples kept for the cross-correlation.
        mother_frequency : float
            The transducer frequency (MHz).
        source : str, optional
            Where the mother waveform comes from, shown in the prompt.
        pad : float | None, optional
            Shown context on each side, in crop widths, by default 2. None shows the full waveform.
        '''
        self._plot_mother_crop(time_array, waveform, crop, mother_frequency, pad=pad)
        plt.show() # draw before the prompt
        prompt = (f"Mother waveform from {source}, {mother_frequency:.5g} MHz, crop [{crop[0]}:{crop[1]}] "
                  f"({crop[1] - crop[0]} samples). Proceed with cross-correlation? (y/n): ")
        if input(prompt).strip().lower() == 'y': return
        print("Cross-correlation aborted.")
        sys.exit(0)

    def _interp_mother_waveform(self, time_array, mother_waveform, mother_time_array):
        '''Interpolate the mother waveform to match the time step of the dataset. The starting times are matched.

        Parameters
        ----------
        time_array : np.ndarray
            The time array of the dataset waveforms. Only the first value and the time step are used.
        mother_waveform : np.ndarray
            The 1D mother waveform to interpolate.
        mother_time_array : np.ndarray
            The time array of the mother waveform. Modified in place (shifted to start at time_array[0]).

        Returns
        -------
        (np.ndarray, np.ndarray)
            The interpolated mother waveform, normalized to a maximum absolute value of 1, and its corresponding time array.
        '''
        t_diff = mother_time_array[0]-time_array[0] # so interpolated and true data start at the same time. TODO: phase effect?
        mother_time_array-=t_diff
        interp_func = CubicSpline(mother_time_array, mother_waveform)  
        new_time_array = np.arange(mother_time_array[0], mother_time_array[-1], time_array[1]-time_array[0])
        new_waveform = interp_func(new_time_array)      
        return new_waveform/np.max(np.abs(new_waveform)), new_time_array
            
    def setup_xcorrelation_data(self, mother_db_path, from_group='preprocessed_data', mode='same', thresh=0.1, check_size: bool = True, **kwargs):
        '''Set up the cross-correlation dataset 'x_corr' in `from_group`, and store the mother waveform as its attributes.

        Attributes written: 'mode', 'mother_waveform', 'mother_time_array', 'mother_frequency', 'lags'.
        Order: load the mother waveform and confirm its crop (see `check_mother_waveform`), then check the dataset size,
        then create the dataset.

        Parameters
        ----------
        mother_db_path : str
            The path to the SQLite database containing the mother waveform (see `_setup_mother_waveform`).
        from_group : str
            The name of the group from which to read the waveforms to correlate.
        mode : str
            The mode to use for the cross-correlation calculation.
        thresh : float, optional
            The threshold for cropping the mother waveform based on its hilbert envelope, by default 0.1.
        check_size : bool, optional
            Print the estimated size of the new dataset and ask to confirm before creating it (see `check_dataset_size`),
            by default True.
        **kwargs
            Passed to `_setup_mother_waveform`.
        '''
        # 1. load the mother waveform and confirm its crop
        mother_waveform, mother_time_array, mother_frequency = self._setup_mother_waveform(mother_db_path, thresh, **kwargs)
        with self.open_h5('r') as h5:
            waveform, hilbert = self.get_check_group(h5, from_group)
            shape, n_time, time_array = hilbert.shape, waveform.shape[-1], waveform.attrs['time_array']
        lags = correlation_lags(n_time, mother_waveform.shape[-1], mode=mode)
        mother_interp, mother_time_interp = self._interp_mother_waveform(time_array, mother_waveform, mother_time_array)

        # 2. check the dataset size, 3. create the dataset
        with self.open_h5() as h5:
            if check_size: self.check_dataset_size(h5, from_group, {'x_corr': (shape, 'f4')})
            x_corr = h5[from_group].require_dataset('x_corr', shape=shape, dtype='f4', chunks=self._chunks(shape, 4), track_order=True)
            x_corr.attrs['mode'] = mode
            x_corr.attrs['mother_waveform'], x_corr.attrs['mother_time_array'] = mother_interp, mother_time_interp
            x_corr.attrs['mother_frequency'] = mother_frequency
            x_corr.attrs['lags'] = lags

    def fill_xcorrelation_data(self, idxs: Iterator[tuple], from_group='preprocessed_data', mode='same') -> None:
        """Cross-correlate each waveform with the mother waveform and write it to 'x_corr'.

        Parameters
        ----------
        idxs : Iterator[tuple]
            An iterator of tuples containing indices to span all but first and last axis.
        from_group : str
            The name of the group from which to read the waveforms to correlate.
        mode : str
            The mode to use for the cross-correlation calculation.
        """
        with self.open_h5() as h5:
            waveforms = h5[from_group]['waveforms']
            mother_waveform = h5[from_group]['x_corr'].attrs['mother_waveform']
            
            for idx in tqdm(idxs, desc= "Calculating Cross-correlation", total=math.prod(self.shape[:-1])):
                h5[from_group]['x_corr'][*idx] = self._xcorr(waveforms[*idx], mother_waveform, mode=mode)
    
    def write_xcorrelation_data(self, mother_db_path: str, from_group='preprocessed_data', mode='same', check_size: bool = True, **kwargs):
        """Write cross-correlation data to the HDF5 file. Calls setup and fill functions with specific indexer.

        Parameters
        ----------
        mother_db_path : str
            The path to the SQLite database containing the mother waveform.
        from_group : str, optional
            The name of the group from which to read the waveforms to correlate, by default 'preprocessed_data'.
        mode : str, optional
            The mode to use for the cross-correlation calculation, by default 'same'.
        check_size : bool, optional
            Passed to :meth:`setup_xcorrelation_data`, by default True.
        """
        self.setup_xcorrelation_data(mother_db_path, from_group, mode, check_size=check_size, **kwargs)
        self.fill_xcorrelation_data(self.index_generator(), from_group, mode)
        print('\tFinished')

    # -------------------------------------------------------------------------
    # Frequency Domain
    # -------------------------------------------------------------------------
    
    @staticmethod
    def _fft(waveform): 
        '''Real FFT along the last axis. O(B · N log N)

        Parameters
        ----------
        waveform : np.ndarray
            The waveform(s), time on the last axis.

        Returns
        -------
        np.ndarray
            The complex one-sided spectrum.
        '''
        return np.fft.rfft(waveform) 
    
    @staticmethod
    def _abs(fft_): 
        '''Magnitude of the FFT. O(B · M)

        Parameters
        ----------
        fft_ : np.ndarray
            The complex spectrum.

        Returns
        -------
        np.ndarray
            The magnitude of the spectrum.
        '''
        return np.abs(fft_) # O(B · M)

    @staticmethod
    def _angle(fft_): 
        '''Phase of the FFT in radians (wrapped to [-pi, pi]). O(B · M)

        Parameters
        ----------
        fft_ : np.ndarray
            The complex spectrum.

        Returns
        -------
        np.ndarray
            The phase of the spectrum.
        '''
        return np.angle(fft_)

    @staticmethod
    def _phase_delay(phase_, freq): 
        '''Phase divided by frequency. O(B · M)

        Parameters
        ----------
        phase_ : np.ndarray
            The phase of the FFT (radians).
        freq : np.ndarray
            The frequencies corresponding to the FFT.

        Returns
        -------
        np.ndarray
            phase_ / freq. #TODO: fill documentation (the phase delay is usually -phase / ``(2*pi*freq)``, check the sign and the 2*pi)
        '''
        return phase_ / freq

    @staticmethod
    def _group_delay(phase_, freq): 
        '''O(B · M)

        Parameters
        ----------
        phase_ : np.ndarray
            The phase of the FFT in (radians).
        freq : np.ndarray
            The frequencies corresponding to the FFT.
            
        Returns
        -------
        np.ndarray
            The group delay, in units of 1/(frequency units).
        '''
        phase_ = np.asarray(phase_, dtype='f8') # unwrap in float64: the unwrapped phase grows large, float32 loses precision
        return -np.gradient(np.unwrap(phase_, axis=-1, discont=0.5*np.pi), 2*np.pi*np.asarray(freq, dtype='f8'), axis=-1)
    
    @staticmethod
    def _ifft(fft_):
        '''Inverse real FFT along the last axis. O(B · N log N)

        Parameters
        ----------
        fft_ : np.ndarray
            The complex one-sided spectrum.

        Returns
        -------
        np.ndarray
            The real waveform(s).
        '''
        return np.fft.irfft(fft_)
    
    def setup_fft_data(self, from_group='preprocessed_data', window=np.hanning, check_size: bool = True):
        '''Set up the dataset 'fft_data' storing waveforms in the frequency domain, with attributes 'freq_array' and 'window'.

        Parameters
        ----------
        from_group : str
            The name of the group from which to read the waveforms to transform.
        window : callable | None
            Window function (e.g. np.hanning), called with the number of samples. Only its name is stored here.
        check_size : bool, optional
            Print the estimated size of the new dataset and ask to confirm before creating it (see `check_dataset_size`),
            by default True.
        '''
        with self.open_h5() as h5:
            from_waveform, _ = self.get_check_group(h5, from_group)
            fft_shape = from_waveform.shape[:-1] + (from_waveform.shape[-1]//2+1,)
            if check_size: self.check_dataset_size(h5, from_group, {'fft_data': (fft_shape, 'c8')})
            dset = h5[from_group].require_dataset('fft_data', shape=fft_shape, dtype='c8', chunks=self._chunks(fft_shape, 8), track_order=True)
            
            dset.attrs['freq_array'] = np.fft.rfftfreq(from_waveform.shape[-1], d=self.parameters['dt']['value'])
            dset.attrs['window'] = window.__name__ if window is not None else None
            
    def fill_fft_data(self, idxs: Iterator[tuple], from_group='preprocessed_data', window=np.hanning) -> None:
        '''Compute the (windowed) real FFT of each waveform and write it to 'fft_data'.

        Parameters
        ----------
        idxs : Iterator[tuple]
            An iterator of tuples containing indices to span all but first and last axis.
        from_group : str
            The name of the group from which to read the waveforms to transform.
        window : callable | None
            Window function applied before the FFT, by default np.hanning. None for no window.
        '''
        with self.open_h5() as h5:
            from_waveform, _ = self.get_check_group(h5, from_group)
            fft_dset = h5[from_group]['fft_data']

            if window is not None:
                window = window(from_waveform.shape[-1])
                for idx in tqdm(idxs, desc="Computing FFT", total=math.prod(self.shape[:-1])):
                    fft_dset[*idx] = self._fft(window * from_waveform[*idx])
            else:
                for idx in tqdm(idxs, desc="Computing FFT", total=math.prod(self.shape[:-1])):
                    fft_dset[*idx] = self._fft(from_waveform[*idx])
         
    def write_fft_data(self, from_group='preprocessed_data', window=np.hanning, check_size: bool = True):
        '''Write FFT data to the HDF5 file. Calls setup and fill functions with specific indexer.

        Parameters
        ----------
        from_group : str
            The name of the group from which to read the waveforms to transform.
        window : callable | None
            Window function applied before the FFT, by default np.hanning.
        check_size : bool, optional
            Passed to :meth:`setup_fft_data`, by default True.
        '''
        self.setup_fft_data(from_group=from_group, window=window, check_size=check_size)
        self.fill_fft_data(self.index_generator(), from_group=from_group, window=window)
        print('\tFinished')
                
    def get_fft_data(self, idx, h5, from_group='preprocessed_data'):
        '''Get the values as the full spectrum, not just real portion

        #TODO: fill documentation (reads h5[from_group]['fft_data']['calculations'], which is not written by `setup_fft_data`)

        Parameters
        ----------
        idx : tuple
            The index of the FFT data to retrieve.
        h5 : h5py.File
            The open HDF5 file.
        from_group : str, optional
            The group containing 'fft_data', by default 'preprocessed_data'.

        Returns
        -------
        np.ndarray
            The FFT data for the given index, or None if the dataset is missing.
        '''
        try: 
            return np.stack( [ h5[from_group]['fft_data'][*idx][...,::-1], h5[from_group]['fft_data']['calculations'][*idx]] )
        except KeyError as e: 
            print(e, 'Run setup_fft_data first'); return None
            
    def get_fft_frequencies(self, idx, h5, from_group='preprocessed_data'):
        '''Get the frequencies of the full spectrum, not just real portion

        #TODO: fill documentation (reads h5[from_group]['fft_data']['calculations'], which is not written by `setup_fft_data`)

        Parameters
        ----------
        idx : tuple
            The index of the FFT data to retrieve.
        h5 : h5py.File
            The open HDF5 file.
        from_group : str, optional
            The group containing 'fft_data', by default 'preprocessed_data'.

        Returns
        -------
        np.ndarray
            The frequencies for the given index, or None if the dataset is missing.
        '''
        try: 
            return np.stack( [ h5[from_group]['fft_data'].attrs['freq_array'][...,::-1], h5[from_group]['fft_data']['calculations'][*idx].attrs['freq_array'] ] )
        except KeyError as e: 
            print(e, 'Run setup_fft_data first'); return None

    # -------------------------------------------------------------------------
    # Time-frequency
    # -------------------------------------------------------------------------          
    
    # Complex Morlet CWT - Time-dependent amplitude and phase changes
    def morlet_fwhm_info(self, wavelet_name, transducer_frequency):
        """FWHM of a PyWavelets complex Morlet ('cmorB-C') scaled to transducer_frequency.
        Prints the width of the amplitude envelope (not power).

        Parameters
        ----------
        wavelet_name : str
            The PyWavelets complex Morlet name 'cmorB-C', with bandwidth B and center frequency C.
        transducer_frequency : float
            The frequency the wavelet is scaled to (Hz).
        """
        B, C = map(float, wavelet_name.removeprefix('cmor').split('-'))
        time_fwhm = 2 * np.sqrt(B * np.log(2)) * C / transducer_frequency
        print(wavelet_name, f"at {transducer_frequency/1e6:.2f} MHz, width at fwhm: {time_fwhm * 1e6:.2f} us")

    def check_wavelet_parameters(self, wavelet_name, n_scales, sampling_period, samples, f_range=None):
        '''Compute the CWT scales, print the wavelet widths, and ask the user to confirm before continuing.

        The frequencies of interest are `n_scales` log-spaced frequencies over `f_range`.
        Exits the interpreter (sys.exit) if the user does not answer 'y'.

        Parameters
        ----------
        wavelet_name : str
            The PyWavelets wavelet name, e.g. 'cmor0.5-1.0'.
        n_scales : int
            The number of scales (frequencies).
        sampling_period : float
            The time between samples, in the same time unit as 1/frequency (s).
        samples : int
            The number of samples per waveform.
        f_range : tuple[float, float] | None, optional
            Lowest and highest frequency of interest (Hz). By default None: 1/5 to 10 times the transducer frequency.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The scales and the corresponding frequencies of interest (Hz).
        '''
        transducer_frequency = self.parameters['transducerFrequency']['value']*1e6
        if f_range is None: f_range = (transducer_frequency / 5, transducer_frequency * 10)
        freqs_of_interest = np.geomspace(f_range[0], f_range[1], num=n_scales) #  in Hz
        scales = pywt.central_frequency( wavelet_name)/ sampling_period/ freqs_of_interest # scale = f_c * fs / f_target
        
        self.morlet_fwhm_info(wavelet_name, freqs_of_interest[0])
        self.morlet_fwhm_info(wavelet_name, transducer_frequency)
        self.morlet_fwhm_info(wavelet_name, freqs_of_interest[-1])
        period_samples = scales / pywt.central_frequency(wavelet_name) # wavelet period in samples
        print('Periods in record (lowest f, highest f):', samples/period_samples.max(), samples/period_samples.min())
        
        prompt = "Are you satisfied with these parameters? (y - proceed with calculation / n - exit): "
        answer = input(prompt).strip().lower()
        if answer == 'y': return scales, freqs_of_interest
        print("Parameters rejected, exiting.")
        sys.exit(0)

    def find_scalogram_peaks(self, scalogram, min_distance=(5, 20), threshold_rel=0.2):
        """Find local maxima in a 2D scalogram (scales x time).

        Parameters
        ----------
        scalogram : np.ndarray
            Two-dimensional array of wavelet magnitudes, such as
            ``np.abs(cwt_matrix)``.
        min_distance : tuple of int, default=(5, 20)
            Neighborhood size as ``(scale_window, time_window)``.
        threshold_rel : float, default=0.2
            Minimum peak height as a fraction of the maximum value, from 0 to 1.

        Returns
        -------
        tuple of np.ndarray
            Scale indices and time indices of the detected peaks.
        """
        local_max = (scalogram == maximum_filter(scalogram, size=min_distance))  # 1. Apply a 2D maximum filter over the neighborhood window
      
        threshold = threshold_rel * np.max(scalogram)  # 2. Filter out low-amplitude background noise
        detected_peaks = local_max & (scalogram > threshold)
        
        # 3. Extract (scale_index, time_index) coordinates
        scale_indices, time_indices = np.where(detected_peaks)
        
        return scale_indices, time_indices
    
    def check_cwt_scalogram(self, waveforms, sl: slice, scales, freqs_of_interest, wavelet_name, time_stride=1,
                            n_preview: int = 5, seed=None):
        '''Compute the CWT of `n_preview` randomly selected positions with the chosen settings, plot their magnitudes
        (rows: positions, columns: channels), and ask the user to confirm before the rest is computed. Exits the
        interpreter (sys.exit) if the user does not answer 'y'.

        Parameters
        ----------
        waveforms : h5py.Dataset
            The waveforms to transform, shape (W, ..., T).
        sl : slice
            The time crop.
        scales, freqs_of_interest : np.ndarray
            The CWT scales and their frequencies (Hz), see `check_wavelet_parameters`.
        wavelet_name : str
            The pywt wavelet name.
        time_stride : int, optional
            Keep every `time_stride`-th output sample, by default 1.
        n_preview : int, optional
            Number of random positions to show, by default 5.
        seed : int | None, optional
            Seed of the random selection, by default None (different each call).
        '''
        spatial = waveforms.shape[1:-1]
        flat = np.random.default_rng(seed).choice(math.prod(spatial), size=min(n_preview, math.prod(spatial)), replace=False)
        positions = [tuple(int(i) for i in np.unravel_index(f, spatial)) for f in np.sort(flat)]
        time_us = waveforms.attrs['time_array'][sl.start:sl.stop:time_stride] / 1e3 # ns -> us
        freqs, c_freq = freqs_of_interest / 1e6, self.parameters['transducerFrequency']['value'] # MHz
        labels, n_channels = self.parameters['waveform_labels'], waveforms.shape[0]

        fig, axes = plt.subplots(len(positions), n_channels, figsize=(6*n_channels, 2.5*len(positions)), squeeze=False,
                                 sharex=True, sharey=True)
        for r, pos in enumerate(positions):
            for w in range(n_channels):
                ax = axes[r, w]
                coefs, _ = pywt.cwt(waveforms[(w, *pos, sl)], scales, wavelet_name, sampling_period=self.parameters['dt']['value'], method='fft')
                pcm = ax.pcolormesh(time_us, freqs, np.abs(coefs[:, ::time_stride]), cmap='viridis')
                fig.colorbar(pcm, ax=ax)
                ax.axhline(c_freq, color='red', linestyle='--', linewidth=1)
                ax.set_yscale('log')
                ax.set_title(f'{labels[w]} at {pos}', fontsize='small')
            axes[r, 0].set_ylabel('Frequency (MHz)')
        for ax in axes[-1]: ax.set_xlabel('Time (us)')
        fig.suptitle('CWT magnitude of random positions (red: transducer frequency)')
        fig.tight_layout()
        plt.show() # draw before the prompt

        if input("Are you satisfied with these scalograms? (y - proceed with calculation / n - exit): ").strip().lower() == 'y': return
        print("Scalograms rejected, exiting.")
        sys.exit(0)

    def setup_cwt_data(self, from_group='preprocessed_data', wavelet_name='cmor0.5-1.0', n_scales=100, check_size: bool = True,
                       crop=(0, -1), f_range=None, time_stride: int = 1, overwrite: bool = False, **kwargs):
        '''Set up the continuous wavelet transform dataset 'cwt' in `from_group`, with shape
        ``(W, R, *inner, n_scales, ceil(T_crop / time_stride))``.

        Attributes written: 'wavelet_name', 'freqs_of_interest', 'scales', 'crop' (resolved (start, stop)), 'time_stride',
        'time_array' (cropped and decimated, ns).
        Confirmation order: time crop (`check_time_crop`), wavelet parameters (`check_wavelet_parameters`), the
        dataset size (`check_dataset_size`), which depends on both, then preview scalograms of 5 random positions
        (`check_cwt_scalogram`).

        Parameters
        ----------
        from_group : str
            The name of the group from which to read the waveforms to transform.
        wavelet_name : str
            The pywt wavelet to use for the continuous wavelet transform, by default 'cmor0.5-1.0'.
        n_scales : int
            The number of scales (frequencies), by default 100.
        check_size : bool, optional
            Print the estimated size of the new dataset and ask to confirm before creating it (see `check_dataset_size`),
            by default True.
        crop : tuple[int, int] | None, optional
            Time samples (start, stop) to transform, see `_time_crop_slice`. By default (0, -1), the full waveform.
        f_range : tuple[float, float] | None, optional
            Lowest and highest frequency of interest (Hz). By default None: 1/5 to 10 times the transducer frequency.
        time_stride : int, optional
            Keep every `time_stride`-th time sample of the CWT output, by default 1 (all). The CWT is computed on the full
            cropped waveform and then decimated, so values at the kept samples are unchanged; only the output (and the
            dataset size) shrinks.
        overwrite : bool, optional
            Delete an existing 'cwt' dataset (after all checks pass) and write a new one, by default False (an existing
            dataset of the same shape is reused, a different shape raises an error).
        **kwargs
            ``plot_idx``: position of the sample waveform to plot in the crop check (default the grid mean).
        '''
        sampling_period = self.parameters['dt']['value']
        sl = self.check_time_crop(crop, idx=kwargs.get('plot_idx'), from_group=from_group)                     # 1. time crop
        n_time = sl.stop - sl.start
        scales, freqs_of_interest = self.check_wavelet_parameters(wavelet_name, n_scales, sampling_period, n_time, f_range)  # 2. wavelet
        time_stride = int(time_stride)
        if time_stride < 1: raise ValueError(f"time_stride must be >= 1, got {time_stride}")
        kept = slice(sl.start, sl.stop, time_stride) # output time samples
        n_out = len(range(sl.start, sl.stop, time_stride))
        if time_stride > 1:
            nyquist = 1 / (2 * sampling_period * time_stride) # of the decimated output
            print(f"CWT time axis: every {time_stride}th sample, {n_out} of {n_time} samples, "
                  f"Nyquist frequency {nyquist/1e6:.3g} MHz (real part / phase above it look aliased)")
        with self.open_h5() as h5:
            waveform, _ = self.get_check_group(h5, from_group)
            cwt_shape = waveform.shape[:-1]+(n_scales, n_out)
            if check_size: self.check_dataset_size(h5, from_group, {'cwt': (cwt_shape, 'c8')})                         # 3. size
            self.check_cwt_scalogram(waveform, sl, scales, freqs_of_interest, wavelet_name, time_stride)       # 4. preview
            cwt_chunks = self._chunks(cwt_shape, 8, middle=(1,)*(len(cwt_shape)-3) + (n_scales,)) # one scalogram per position, split along time
            if overwrite and 'cwt' in h5[from_group]:
                print(f"Deleting existing {from_group}/cwt {h5[from_group]['cwt'].shape}")
                del h5[from_group]['cwt']
            cwt_dset = h5[from_group].require_dataset('cwt', shape=cwt_shape, dtype='c8', chunks=cwt_chunks, track_order=True)

            cwt_dset.attrs['wavelet_name'] = wavelet_name
            cwt_dset.attrs['freqs_of_interest'] = freqs_of_interest
            cwt_dset.attrs['scales'] = scales
            cwt_dset.attrs['crop'] = (sl.start, sl.stop)
            cwt_dset.attrs['time_stride'] = time_stride
            cwt_dset.attrs['time_array'] = waveform.attrs['time_array'][kept] # used by the viewers for the time axis

    def fill_cwt_data(self, idxs: Iterator[tuple], from_group='preprocessed_data') -> None:
        """Compute the continuous wavelet transform of each waveform and write it to 'cwt'.

        Parameters
        ----------
        idxs : Iterator[tuple]
            An iterator of tuples containing indices to span all but first and last axis.
        from_group : str
            The name of the group from which to read the waveforms to transform.
        """
        with self.open_h5() as h5:
            waveforms = h5[from_group]['waveforms']
            cwt_dset =  h5[from_group]['cwt']
            scales = cwt_dset.attrs['scales']
            wavelet = cwt_dset.attrs['wavelet_name']
            sampling_period = self.parameters['dt']['value']
            start, stop = cwt_dset.attrs['crop'] if 'crop' in cwt_dset.attrs else (0, waveforms.shape[-1]) # older files: no crop
            stride = int(cwt_dset.attrs.get('time_stride', 1))

            for idx in tqdm(idxs, desc= "Calculating CWT", total=math.prod(self.shape[:-1])):
               coefs, _ = pywt.cwt(waveforms[*idx, start:stop], scales, wavelet, sampling_period=sampling_period, method='fft')
               cwt_dset[*idx] = coefs[:, ::stride] # full-resolution CWT, then keep every stride-th sample
    
    def write_cwt_data(self, from_group='preprocessed_data', wavelet_name='cmor0.5-1.0', n_scales=100, check_size: bool = True,
                       crop=(0, -1), plot_idx=None, f_range=None, time_stride: int = 1, overwrite: bool = False):
        """Write continuous wavelet transform data to the HDF5 file. Calls setup and fill functions with specific indexer.

        Parameters
        ----------
        from_group : str, optional
            The name of the group from which to read the waveforms, by default 'preprocessed_data'.
        wavelet_name : str, optional
            The pywt wavelet to use, by default 'cmor0.5-1.0'. This is a complex Morlet wavelet with bandwidth 0.5 and center frequency 1.0. When choosing the wavelet, it is best to choose one with bandwidth matching you feature size
        n_scales : int, optional
            The number of scales (frequencies), by default 100.
        check_size : bool, optional
            Passed to :meth:`setup_cwt_data`, by default True.
        crop : tuple[int, int] | None, optional
            Time samples (start, stop) to transform, by default (0, -1), the full waveform. See `_time_crop_slice`.
        plot_idx : tuple | None, optional
            Position of the sample waveform plotted with the crop shaded, by default the first position.
        f_range : tuple[float, float] | None, optional
            Lowest and highest frequency of interest (Hz). By default None: 1/5 to 10 times the transducer frequency.
        time_stride : int, optional
            Keep every `time_stride`-th time sample of the CWT output, by default 1 (all). The CWT is computed on the full
            cropped waveform and then decimated, so values at the kept samples are unchanged; only the output (and the
            dataset size) shrinks.
        overwrite : bool, optional
            Delete an existing 'cwt' dataset (after all checks pass) and write a new one, by default False (an existing
            dataset of the same shape is reused, a different shape raises an error).
        """
        self.setup_cwt_data(from_group, wavelet_name, n_scales, check_size=check_size, crop=crop, f_range=f_range,
                            time_stride=time_stride, overwrite=overwrite, plot_idx=plot_idx)
        self.fill_cwt_data(self.index_generator(), from_group,)
        print('\tFinished')
    
    # Cross-wavelet transform,  Wavelet coherence?
    
    
    # -------------------------------------------------------------------------
    # Plot helpers: each takes an axes and draws or labels on it.
    # The layout of a figure (panels, legend, title) is done in the view_ methods.
    # -------------------------------------------------------------------------

    LINESTYLES = ('-', '--', ':', '-.') # one line style per SQLite file, when several files share a plot

    def _plot_channels(self, ax, x: np.ndarray, lines: np.ndarray, **style):
        '''Plot one line per channel on `ax`. Channel w is always color 'C{w}' and is labelled with its waveform label,
        so colors match across panels and figures.

        Parameters
        ----------
        ax : plt.Axes
            The axes to plot on.
        x : np.ndarray
            The x values, shape (n,).
        lines : np.ndarray
            One line per channel, shape (W, n).
        **style
            Passed to `ax.plot`, e.g. linestyle, marker, alpha.
        '''
        for w, line in enumerate(lines):
            ax.plot(x, line, color=f'C{w}', label=self.parameters['waveform_labels'][w], **style)

    @staticmethod
    def _mark(ax, x: float):
        '''Draw a dashed red vertical line at `x` on `ax`, e.g. the selected sample.'''
        ax.axvline(x=x, color='r', linestyle='--', linewidth=1)

    @staticmethod
    def _label(ax, xlabel: str, ylabel: str, title: str | None = None):
        '''Set the axis labels, and the title if given, of `ax`.'''
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title: ax.set_title(title)

    @staticmethod
    def _phase(z: np.ndarray, unwrap: bool = False) -> np.ndarray:
        '''Phase angle of complex data in radians, unwrapped along the last axis if `unwrap`.
        Unwrapped in float64: the unwrapped phase grows to ~1e3 rad, where float32 loses ~1e-4 rad.'''
        phase = np.angle(z)
        return np.unwrap(phase.astype('f8'), axis=-1) if unwrap else phase

    @classmethod
    def _inst_frequency(cls, z: np.ndarray, time_us: np.ndarray) -> np.ndarray:
        '''Instantaneous frequency (MHz) of an analytic signal along the last axis: d(unwrapped phase)/d(2 pi t).

        Parameters
        ----------
        z : np.ndarray
            The analytic signal (hilbert), shape (..., n) with n >= 2.
        time_us : np.ndarray
            The time of each sample in us, shape (n,).
        '''
        return np.gradient(cls._phase(z, unwrap=True), 2*np.pi*np.asarray(time_us, dtype='f8'), axis=-1)

    # -------------------------------------------------------------------------
    # basic viz
    # -------------------------------------------------------------------------

    def view_waveform(self, idx: tuple, from_group='preprocessed_data', from_dataset='waveforms'):    
        '''Plot the waveform of every channel at one index.

        Parameters
        ----------
        idx : tuple
            Index of the middle axes (excludes the channel and time axes), e.g. (s,) for a sweep or (x, z) for a scan.
        from_group : str, optional
            The group containing the dataset, by default 'preprocessed_data'.
        from_dataset : str, optional
            The dataset to plot, by default 'waveforms'.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        with self.open_h5('r') as h5:
            dset = h5[from_group][from_dataset]
            time_us = dset.attrs['time_array'] / 1e3   # ns -> us
            traces = dset[:, *idx]                     # (W, T)

        fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        self._plot_channels(ax, time_us, traces)
        self._label(ax, 'Time (us)', 'Ampl. (mV)')
        fig.legend(loc='outside lower center', ncol=2, fontsize='small')
        fig.suptitle(f'idx={tuple(idx)}, {from_dataset} from {from_group}')
        return fig

    def view_instantaneous_amplitude_plot(self, idx: tuple, from_group='preprocessed_data'):
        '''Plot the instantaneous amplitude abs(hilbert) of every channel at one index.

        Parameters
        ----------
        idx : tuple
            Index of the middle axes (excludes the channel and time axes), e.g. (s,) for a sweep or (x, z) for a scan.
        from_group : str, optional
            The group containing 'hilbert', by default 'preprocessed_data'.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3   # ns -> us
            traces = np.abs(hilbert[:, *idx])             # (W, T)

        fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        self._plot_channels(ax, time_us, traces)
        self._label(ax, 'Time (us)', 'Ampl. (au)')
        fig.legend(loc='outside lower center', ncol=2, fontsize='small')
        fig.suptitle(f'idx={tuple(idx)}, inst. magnitude from {from_group}')
        return fig

    def view_instantaneous_phase_plot(self, idx: tuple, from_group='preprocessed_data', unwrap=False):
        '''Plot the instantaneous phase angle(hilbert) of every channel at one index.

        Parameters
        ----------
        idx : tuple
            Index of the middle axes (excludes the channel and time axes), e.g. (s,) for a sweep or (x, z) for a scan.
        from_group : str, optional
            The group containing 'hilbert', by default 'preprocessed_data'.
        unwrap : bool, optional
            Whether to unwrap the phase, by default False.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3          # ns -> us
            traces = self._phase(hilbert[:, *idx], unwrap)       # (W, T)

        fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        self._plot_channels(ax, time_us, traces)
        self._label(ax, 'Time (us)', 'Phase (rad)')
        fig.legend(loc='outside lower center', ncol=2, fontsize='small')
        fig.suptitle(f'idx={tuple(idx)}, inst. phase from {from_group}')
        return fig

    def view_instantaneous_frequency_plot(self, idx: tuple, from_group='preprocessed_data'):
        '''Plot the instantaneous frequency (gradient of the unwrapped hilbert phase) of every channel at one index.

        Parameters
        ----------
        idx : tuple
            Index of the middle axes (excludes the channel and time axes), e.g. (s,) for a sweep or (x, z) for a scan.
        from_group : str, optional
            The group containing 'hilbert', by default 'preprocessed_data'.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3                    # ns -> us
            traces = self._inst_frequency(hilbert[:, *idx], time_us)       # (W, T)

        fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        self._plot_channels(ax, time_us, traces)
        self._label(ax, 'Time (us)', 'Inst. Freq. (MHz)')
        fig.legend(loc='outside lower center', ncol=2, fontsize='small')
        fig.suptitle(f'idx={tuple(idx)}, inst. freq. from {from_group}')
        return fig

    def view_fft_plots(self, idx, crop=None, from_group='preprocessed_data', unwrap=False): #TODO: check
        '''Plot the waveform, FFT magnitude, phase and group delay of every channel at one index.

        Parameters
        ----------
        idx : tuple
            The index of the data to view. Excludes the waveform axis.
        crop : list[int] | None, optional
            [start, stop] frequency indices to plot, by default None (all).
        from_group : str, optional
            The group containing 'waveforms' and 'fft_data', by default 'preprocessed_data'.
        unwrap : bool, optional
            Whether to unwrap the phase, by default False.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        with self.open_h5('r') as h5:
            waveforms, fft_data = h5[from_group]['waveforms'], h5[from_group]['fft_data']
            time_us = waveforms.attrs['time_array'] / 1e3    # ns -> us
            freq_mhz = fft_data.attrs['freq_array'] / 1e6    # Hz -> MHz
            traces = waveforms[:, *idx]                      # (W, T)
            spectra = fft_data[:, *idx]                      # (W, F)

        magnitude = np.abs(spectra) / spectra.shape[-1] * 2
        phase = self._phase(spectra, unwrap)
        group_delay = self._group_delay(np.angle(spectra), freq_mhz)
        c = slice(*crop) if crop is not None else slice(None)   # frequencies to plot

        fig, ax = plt.subplots(2, 2, figsize=(8, 7), layout='constrained')
        ax = ax.flatten()
        self._plot_channels(ax[0], time_us, traces)
        self._label(ax[0], 'Time (us)', 'Ampl. (mV)', title='Original Waveform')
        self._plot_channels(ax[1], freq_mhz[c], magnitude[:, c])
        self._label(ax[1], 'Frequency (MHz)', 'Magnitude (normalized)', title='Magnitude')
        self._plot_channels(ax[2], freq_mhz[c], phase[:, c])
        self._label(ax[2], 'Frequency (MHz)', 'Phase (rad)', title='Phase')
        self._plot_channels(ax[3], freq_mhz[c], group_delay[:, c])
        self._label(ax[3], 'Frequency (MHz)', 'Group Delay (us)', title='Group Delay')
        fig.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncol=2, fontsize='small')
        fig.suptitle(f'idx={tuple(idx)}, fft from {from_group}')
        return fig

    def view_mother_waveform(self, from_group='preprocessed_data', from_dataset='x_corr'):
        '''Plot the mother waveform stored in the attributes of the cross-correlation dataset.

        Parameters
        ----------
        from_group : str, optional
            The group containing the cross-correlation dataset, by default 'preprocessed_data'.
        from_dataset : str, optional
            The cross-correlation dataset, by default 'x_corr'.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        with self.open_h5('r') as h5:
            attrs = h5[from_group][from_dataset].attrs
            return self._plot_mother_waveform(attrs['mother_time_array'], attrs['mother_waveform'], attrs['mother_frequency'])

    @staticmethod
    def _plot_mother_waveform(mother_time_array, mother_waveform, mother_frequency):
        '''Plot a mother waveform, time in us.

        Parameters
        ----------
        mother_time_array : np.ndarray
            The time array (ns).
        mother_waveform : np.ndarray
            The mother waveform.
        mother_frequency : float
            The transducer frequency (MHz), shown in the title.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        '''
        fig, ax = plt.subplots(figsize=(4,3))
        ax.plot(np.asarray(mother_time_array) / 1e3, mother_waveform) # ns -> us
        ax.set(xlabel='Time (us)', ylabel='Voltage (mV)', title=f'Mother Waveform, {mother_frequency} MHz')
        return fig

    @staticmethod
    def _plot_mother_crop(time_array, waveform, crop, mother_frequency, pad=2.0):
        '''Plot the mother waveform around its crop, with the crop (the part used for the cross-correlation) shaded.

        Parameters
        ----------
        time_array : np.ndarray
            The uncropped time array (ns).
        waveform : np.ndarray
            The uncropped (filtered) mother waveform.
        crop : tuple[int, int]
            The (start, stop) samples kept for the cross-correlation.
        mother_frequency : float
            The transducer frequency (MHz), shown in the title.
        pad : float | None, optional
            Shown context on each side, in crop widths, by default 2. None shows the full waveform.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        '''
        start, stop = int(crop[0]), int(crop[1])
        margin = len(waveform) if pad is None else int(pad * (stop - start))
        view = slice(max(0, start - margin), min(len(waveform), stop + margin)) # full waveform when pad is None
        time_us = np.asarray(time_array) / 1e3 # ns -> us

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(time_us[view], np.asarray(waveform)[view], lw=0.8)
        ax.axvspan(time_us[start], time_us[stop - 1], color='C3', alpha=0.15,
                   label=f'used [{start}:{stop}] ({stop - start} samples)')
        ax.set(xlabel='Time (us)', ylabel='Voltage (mV)', title=f'Mother Waveform, {mother_frequency} MHz')
        ax.legend(fontsize='small')
        fig.tight_layout()
        return fig

    def view_wavelet(self, idx, center_freq=2.25, from_group='preprocessed_data', from_dataset='cwt'):
        """Plot the CWT wavelet (real and imaginary parts) over the start of the original waveform.

        Parameters
        ----------
        idx : tuple
            The index of the waveform to plot. Excludes the time axis.
        center_freq : float or None
            Target center frequency of the wavelet in MHz (time axis is in us).
            If None, the wavelet is drawn at scale 1 (one sample per unit of x),
            i.e. the unscaled mother wavelet.
        from_group : str, optional
            The group containing 'waveforms' and the CWT dataset, by default 'preprocessed_data'.
        from_dataset : str, optional
            The CWT dataset, whose 'wavelet_name' attribute is used, by default 'cwt'.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        fig, ax = plt.subplots(figsize=(4, 3))
        ax2 = ax.twinx()
        with self.open_h5() as h5:
            orig = h5[from_group]['waveforms']
            time_array = orig.attrs['time_array'] / 1e3   # ns -> us
            dt = time_array[1] - time_array[0]            # us per sample
            dset = h5[from_group][from_dataset]
            wavelet = pywt.ContinuousWavelet(dset.attrs['wavelet_name'])
            psi, x = wavelet.wavefun()   # precision sets sample count (2**precision points)

            # scale such that the wavelet's central frequency equals center_freq
            if center_freq is None: scale = 1.0
            else: scale = pywt.central_frequency(wavelet) / (center_freq * dt)

            # x is in units of samples at scale 1; stretch by scale and convert to us
            psi_time = x * scale * dt
            psi_time = psi_time + (time_array[0] - psi_time[0])   # align start with waveform

            # show ~4x the wavelet's duration of the original waveform
            t_max = time_array[0] + 2 * (psi_time[-1] - psi_time[0])
            n = max(int(np.searchsorted(time_array, t_max)), 2)

            l1, = ax2.plot(psi_time, np.real(psi), color='C1', lw=1, label='Re(psi)')
            l2, = ax2.plot(psi_time, np.imag(psi), color='C2', lw=1, label='Im(psi)')
            l3, = ax.plot(time_array[:n], orig[*idx, :n], color='C0', lw=1, label='orig')
        ax.set_xlabel('time (us)')
        ax2.set_ylabel('wavelet (a.u.)')
        ax.set_ylabel('orig waveform (mV)')
        title = 'unscaled wavelet' if center_freq is None else f'wavelet @ {center_freq:g} MHz'
        ax.set_title(title, fontsize=9)
        lines = [l1, l2, l3]
        ax.legend(lines, [l.get_label() for l in lines])
        plt.tight_layout()
        return fig

    def view_cwt_scalogram(self, idx, from_group='preprocessed_data', from_dataset='cwt', annotate=True):
        """Plot a CWT scalogram for the specified dataset index.

        Parameters
        ----------
        idx : tuple
            The index of the CWT data to retrieve. Includes all axes except the last two (scales and time).
        from_group : str, optional
            The HDF5 group containing the waveforms and CWT data.
        from_dataset : str, optional
            The name of the CWT dataset.
        annotate : bool, optional
            Whether to draw the transducer frequency as a horizontal line, by default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        fig, ax = plt.subplots(figsize=(8, 4))
        with self.open_h5() as h5:
            dset = h5[from_group][from_dataset]
            time_array = dset.attrs.get('time_array', h5[from_group]['waveforms'].attrs['time_array']) / 1e3 # cropped if set; ns -> us
            freqs = dset.attrs['freqs_of_interest']/1e6 # Hz->MHz
            c_freq = self.parameters['transducerFrequency']['value']
            mag = np.abs(dset[*idx])

            pcm = ax.pcolormesh(time_array, freqs, mag, cmap="viridis")
            fig.colorbar(pcm, ax=ax, label="Magnitude")
            ax.set_xlabel("Time (us)")
            ax.set_yscale("log")
            ax.set_ylabel("Frequency (MHz)")
            ax.set_title("Continuous Wavelet Transform Magnitude")
            if annotate:
                # scale_indices, time_indices = find_scalogram_peaks()
                ax.axhline(c_freq, color="red", linestyle="--", linewidth=1.5, label="Transducer frequency")
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
        fig.tight_layout()
        return fig


# --------------------------------------------------------
# Child Classes for other experiment types 
# --------------------------------------------------------
# Naming convention:  Acoustic<ExperimentType>Database 
# -- Specific to the type of experiment and how the data is collected. They describe ONE SQLite file through the hooks
#    `block_shape` and `block_index` (and optionally `row_parameters`). The base class combines any number of files.
# -- Have full functionality and can be used to store analysis results in the HDF5 file.
class AcousticScanDatabase(AcousticDatabase):
    """Acoustics database subclass for 2D scan experiments (collection_index <-> X,Z coordinates).
    
    Each SQLite file holds one scan ('single scan', or one file per scan of a 'multi scan', named experimentBaseName_<i>).
    Shape of the datasets::

        one file          : (W, X, Z, T)        (legacy shape, R axis dropped)
        N files (N scans) : (W, N, X, Z, T)
    """
    ROW_COLUMNS = AcousticDatabase.ROW_COLUMNS + ('X', 'Z')
    squeeze_single = True
    
    def __init__(self, **kwargs):
        '''Initialize the AcousticScanDatabase.

        Parameters
        ----------
        **kwargs
            Passed to `AcousticDatabase.__init__`.
        '''
        super().__init__(**kwargs)
        
    # -------------------------------------------------------------------------
    # Hooks: describe ONE SQLite file
    # -------------------------------------------------------------------------
    
    def block_shape(self, db: AcousticSQlite, parameters: dict) -> tuple[int, ...]:
        """Shape of the block of one scan file, excluding W and T: (1, X, Z).
        
        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.
        parameters : dict
            The parameters of this file, from `get_sqlite_parameters`.
        """
        # TODO: confirm each multi-scan file holds exactly one scan (collection_index restarts at 0), see ultrasonicTesting/multiscan.py
        return (1,
                math.ceil(parameters["primaryAxisRange"]['value'] / abs(parameters["primaryAxisStep"]['value'])) + 1,
                math.ceil(parameters["secondaryAxisRange"]['value'] / abs(parameters["secondaryAxisStep"]['value'])) + 1)
    
    def block_index(self, row: int, block: tuple[int, ...], position: int | None = None) -> tuple[int, ...]:
        """Position (0, x, z) of a SQLite row in the scan. Rows are collected with x fastest: row = x + z*X.
        
        Parameters
        ----------
        row : int
            The row of the SQLite acoustics table.
        block : tuple[int, ...]
            The block shape (1, X, Z) of this file.
        position : int | None, optional
            Not used: the scan position depends on the SQLite row only.
        """
        return (0, row % block[1], row // block[1])
 
    # -------------------------------------------------------------------------
    # basic viz
    # -------------------------------------------------------------------------
    # TODO: viz methods assume (W, X, Z, ...). For multi-file scans (W, N, X, Z, ...) add a scan= argument that slices [:, scan] first.

    @staticmethod
    def _draw_image(ax, image: np.ndarray, title: str, cbar_label: str, mark: tuple | None = None, cmap: str | None = None):
        '''Draw one channel's image over the (X, Z) grid on `ax`, with Z vertical, a colorbar, and a red dot at `mark`.

        Parameters
        ----------
        ax : plt.Axes
            The axes to draw on.
        image : np.ndarray
            The image, shape (X, Z).
        title : str
            The axes title.
        cbar_label : str
            The colorbar label.
        mark : tuple | None, optional
            The (x, z) index to mark with a red dot, by default None.
        cmap : str | None, optional
            The colormap, by default None (matplotlib default).
        '''
        im = ax.imshow(image.T, cmap=cmap)
        ax.figure.colorbar(im, ax=ax, label=cbar_label)
        ax.set_title(title)
        if mark is not None: ax.plot(mark[0], mark[1], 'ro', markersize=5)

    def view_img_plot(self, idx, from_group = 'preprocessed_data', from_dataset = 'waveforms'): 
        '''Plot every channel's image at one time sample (top), and every channel's waveform at one position (bottom).

        Parameters
        ----------
        idx : tuple
            (x_index, z_index, time_index).
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.
        from_dataset : str, optional
            The dataset to plot, by default 'waveforms'.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        x, z, t = idx
        with self.open_h5('r') as h5:
            dset = h5[from_group][from_dataset]
            time_us = dset.attrs['time_array'] / 1e3   # ns -> us
            images = dset[:, :, :, t]                  # (W, X, Z) at sample t
            traces = dset[:, x, z, :]                  # (W, T) at position (x, z)

        labels = self.parameters['waveform_labels']
        fig, ax = plt.subplots(len(labels) + 1, 1, figsize=(6, 2*(len(labels) + 1)), layout='constrained')
        for w, image in enumerate(images):
            self._draw_image(ax[w], image, labels[w], 'Ampl. (mV)', mark=(x, z))
        self._plot_channels(ax[-1], time_us, traces)
        self._mark(ax[-1], time_us[t])
        self._label(ax[-1], 'Time (us)', 'Ampl. (mV)')
        fig.legend(*ax[-1].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.suptitle(f't={time_us[t]:.2f} us, x,z=({x},{z}), {from_dataset} from {from_group}')
        return fig

    def view_instantaneous_amplitude_img_plot(self, idx, from_group = 'preprocessed_data'): 
        '''Plot every channel's instantaneous amplitude abs(hilbert) image at one time sample (top), and every channel's
        instantaneous amplitude at one position (bottom).

        Parameters
        ----------
        idx : tuple
            (x_index, z_index, time_index).
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        x, z, t = idx
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3   # ns -> us
            images = np.abs(hilbert[:, :, :, t])          # (W, X, Z) at sample t
            traces = np.abs(hilbert[:, x, z, :])          # (W, T) at position (x, z)

        labels = self.parameters['waveform_labels']
        fig, ax = plt.subplots(len(labels) + 1, 1, figsize=(6, 2*(len(labels) + 1)), layout='constrained')
        for w, image in enumerate(images):
            self._draw_image(ax[w], image, labels[w], 'Ampl. (au)', mark=(x, z))
        self._plot_channels(ax[-1], time_us, traces)
        self._mark(ax[-1], time_us[t])
        self._label(ax[-1], 'Time (us)', 'Ampl. (au)')
        fig.legend(*ax[-1].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.suptitle(f't={time_us[t]:.2f} us, x,z=({x},{z}), inst. magnitude from {from_group}')
        return fig
    
    def view_instantaneous_phase_img_plot(self, idx, from_group = 'preprocessed_data', unwrap=False):
        '''Plot every channel's instantaneous phase angle(hilbert) image at one time sample (top), and every channel's
        instantaneous phase at one position (bottom).

        Parameters
        ----------
        idx : tuple
            (x_index, z_index, time_index).
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.
        unwrap : bool, optional
            Whether to unwrap the phase data (along time, from sample 0).

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        x, z, t = idx
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3   # ns -> us
            # the unwrapped phase at t depends on every sample before it, so read 0..t; otherwise only t
            window = hilbert[:, :, :, :t + 1] if unwrap else hilbert[:, :, :, t:t + 1]
            images = self._phase(window, unwrap)[..., -1]            # (W, X, Z) at sample t
            traces = self._phase(hilbert[:, x, z, :], unwrap)        # (W, T) at position (x, z)

        labels = self.parameters['waveform_labels']
        cmap = 'viridis' if unwrap else 'twilight'   # twilight is cyclic, for the wrapped phase
        fig, ax = plt.subplots(len(labels) + 1, 1, figsize=(6, 2*(len(labels) + 1)), layout='constrained')
        for w, image in enumerate(images):
            self._draw_image(ax[w], image, labels[w], 'Phase (rad)', mark=(x, z), cmap=cmap)
        self._plot_channels(ax[-1], time_us, traces)
        self._mark(ax[-1], time_us[t])
        self._label(ax[-1], 'Time (us)', 'Phase (rad)')
        fig.legend(*ax[-1].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.suptitle(f't={time_us[t]:.2f} us, x,z=({x},{z}), inst. phase from {from_group}')
        return fig
    
    def view_instantaneous_frequency_img_plot(self, idx, from_group = 'preprocessed_data'): #TODO: check
        '''Plot every channel's instantaneous frequency image at one time sample (top), and every channel's
        instantaneous frequency at one position (bottom). Works with the analytic signal.

        Parameters
        ----------
        idx : tuple
            (x_index, z_index, time_index).
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        x, z, t = idx
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3   # ns -> us
            # the frequency at t is a central difference, so only samples t-1, t, t+1 are needed for the images
            lo, hi = max(t - 1, 0), min(t + 2, hilbert.shape[-1])
            images = self._inst_frequency(hilbert[:, :, :, lo:hi], time_us[lo:hi])[..., t - lo]   # (W, X, Z) at sample t
            traces = self._inst_frequency(hilbert[:, x, z, :], time_us)                          # (W, T) at position (x, z)

        labels = self.parameters['waveform_labels']
        fig, ax = plt.subplots(len(labels) + 1, 1, figsize=(6, 2*(len(labels) + 1)), layout='constrained')
        for w, image in enumerate(images):
            self._draw_image(ax[w], image, labels[w], 'Inst. Freq. (MHz)', mark=(x, z))
        self._plot_channels(ax[-1], time_us, traces)
        self._mark(ax[-1], time_us[t])
        self._label(ax[-1], 'Time (us)', 'Inst. Freq. (MHz)')
        fig.legend(*ax[-1].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.suptitle(f't={time_us[t]:.2f} us, x,z=({x},{z}), inst. freq. from {from_group}')
        return fig

    def img_tof(self, idx=None, from_group='preprocessed_data'): #TODO: check
        '''Plot every channel's time of flight image.

        Parameters
        ----------
        idx : tuple | None, optional
            (x_index, z_index) to mark and print the value of, by default None.
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        with self.open_h5('r') as h5:
            tof = h5[from_group]['tof'][()] / 1e3   # (W, X, Z), ns -> us

        labels = self.parameters['waveform_labels']
        fig, ax = plt.subplots(len(labels), 1, figsize=(6, 2*len(labels)), layout='constrained', squeeze=False)
        for w, image in enumerate(tof):
            title = labels[w] if idx is None else f'{labels[w]}: {image[idx[0], idx[1]]:.2f} us'
            self._draw_image(ax[w, 0], image, title, 'ToF (us)', mark=idx)
        fig.suptitle(f'ToF of {from_group}' + (f', x,z=({idx[0]},{idx[1]})' if idx is not None else ''))
        return fig
        
    def img_amplitude(self, idx=None, from_group='preprocessed_data'): #TODO: check
        '''Plot every channel's amplitude (maximum of the hilbert envelope) image.

        Parameters
        ----------
        idx : tuple | None, optional
            (x_index, z_index) to mark and print the value of, by default None.
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        with self.open_h5('r') as h5:
            amplitude = h5[from_group]['amplitude'][()]   # (W, X, Z)

        labels = self.parameters['waveform_labels']
        fig, ax = plt.subplots(len(labels), 1, figsize=(6, 2*len(labels)), layout='constrained', squeeze=False)
        for w, image in enumerate(amplitude):
            title = labels[w] if idx is None else f'{labels[w]}: {image[idx[0], idx[1]]:.2f} mV'
            self._draw_image(ax[w, 0], image, title, 'Amplitude (mV)', mark=idx)
        fig.suptitle(f'Amplitude of {from_group}' + (f', x,z=({idx[0]},{idx[1]})' if idx is not None else ''))
        return fig

    def view_fft_amplitude_img_plot(self, idx, crop=None, from_group = 'preprocessed_data'): 
        '''Plot every channel's FFT magnitude image at one frequency (top), and every channel's spectrum at one
        position (bottom).

        Parameters
        ----------
        idx : tuple
            (x_index, z_index, frequency_index). The frequency index counts from the start of `crop`.
        crop : list[int] | None, optional
            [start, stop] frequency indices to plot, by default None (all).
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        x, z, f = idx
        start, stop = crop if crop is not None else (0, None)
        with self.open_h5('r') as h5:
            fft_data = h5[from_group]['fft_data']
            freq_mhz = fft_data.attrs['freq_array'][start:stop] / 1e6   # Hz -> MHz
            norm = 2 / fft_data.shape[-1]                                # one-sided spectrum normalization
            images = np.abs(fft_data[:, :, :, start + f]) * norm         # (W, X, Z) at frequency f
            traces = np.abs(fft_data[:, x, z, start:stop]) * norm        # (W, F) at position (x, z)

        labels = self.parameters['waveform_labels']
        fig, ax = plt.subplots(len(labels) + 1, 1, figsize=(6, 2*(len(labels) + 1)), layout='constrained')
        for w, image in enumerate(images):
            self._draw_image(ax[w], image, labels[w], 'Ampl. (au)', mark=(x, z))
        self._plot_channels(ax[-1], freq_mhz, traces)
        self._mark(ax[-1], freq_mhz[f])
        self._label(ax[-1], 'Frequency (MHz)', 'Ampl. (au)')
        fig.legend(*ax[-1].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.suptitle(f'f={freq_mhz[f]:.2f} MHz, x,z=({x},{z}), fft magnitude from {from_group}')
        return fig
    
    def view_fft_phase_img_plot(self, idx, from_group = 'preprocessed_data', crop=None, unwrap=False):
        '''Plot every channel's FFT phase image at one frequency (top), and every channel's phase spectrum at one
        position (bottom).

        Parameters
        ----------
        idx : tuple
            (x_index, z_index, frequency_index). The frequency index counts from the start of `crop`.
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.
        crop : list[int] | None, optional
            [start, stop] frequency indices to plot, by default None (all).
        unwrap : bool, optional
            Whether to unwrap the phase data (along frequency, from the start of `crop`).

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        x, z, f = idx
        start, stop = crop if crop is not None else (0, None)
        with self.open_h5('r') as h5:
            fft_data = h5[from_group]['fft_data']
            freq_mhz = fft_data.attrs['freq_array'][start:stop] / 1e6   # Hz -> MHz
            # the unwrapped phase at f depends on every frequency before it, so read start..f; otherwise only f
            window = fft_data[:, :, :, start:start + f + 1] if unwrap else fft_data[:, :, :, start + f:start + f + 1]
            images = self._phase(window, unwrap)[..., -1]                       # (W, X, Z) at frequency f
            traces = self._phase(fft_data[:, x, z, start:stop], unwrap)         # (W, F) at position (x, z)

        labels = self.parameters['waveform_labels']
        cmap = 'viridis' if unwrap else 'twilight'   # twilight is cyclic, for the wrapped phase
        fig, ax = plt.subplots(len(labels) + 1, 1, figsize=(6, 2*(len(labels) + 1)), layout='constrained')
        for w, image in enumerate(images):
            self._draw_image(ax[w], image, labels[w], 'Phase (rad)', mark=(x, z), cmap=cmap)
        self._plot_channels(ax[-1], freq_mhz, traces)
        self._mark(ax[-1], freq_mhz[f])
        self._label(ax[-1], 'Frequency (MHz)', 'Phase (rad)')
        fig.legend(*ax[-1].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.suptitle(f'f={freq_mhz[f]:.2f} MHz, x,z=({x},{z}), fft phase from {from_group}')
        return fig
    
    def view_fft_gdelay_img_plot(self, idx, from_group = 'preprocessed_data', crop=None): #TODO: check
        '''Plot every channel's group delay image at one frequency (top), and every channel's group delay at one
        position (bottom). See `_group_delay`.

        Parameters
        ----------
        idx : tuple
            (x_index, z_index, frequency_index). The frequency index counts from the start of `crop`.
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.
        crop : list[int] | None, optional
            [start, stop] frequency indices to plot, by default None (all).

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        x, z, f = idx
        start, stop = crop if crop is not None else (0, None)
        with self.open_h5('r') as h5:
            fft_data = h5[from_group]['fft_data']
            freq_all = fft_data.attrs['freq_array'] / 1e6   # Hz -> MHz
            k = start + f                                     # frequency index in the full spectrum
            # the group delay at k is a central difference, so only frequencies k-1, k, k+1 are needed for the images
            lo, hi = max(k - 1, 0), min(k + 2, fft_data.shape[-1])
            images = self._group_delay(np.angle(fft_data[:, :, :, lo:hi]), freq_all[lo:hi])[..., k - lo]   # (W, X, Z) at frequency f
            traces = self._group_delay(np.angle(fft_data[:, x, z, :]), freq_all)[:, start:stop]           # (W, F) at position (x, z)
        freq_mhz = freq_all[start:stop]

        labels = self.parameters['waveform_labels']
        fig, ax = plt.subplots(len(labels) + 1, 1, figsize=(6, 2*(len(labels) + 1)), layout='constrained')
        for w, image in enumerate(images):
            self._draw_image(ax[w], image, labels[w], 'Group Delay (us)', mark=(x, z))
        self._plot_channels(ax[-1], freq_mhz, traces)
        self._mark(ax[-1], freq_mhz[f])
        self._label(ax[-1], 'Frequency (MHz)', 'Group Delay (us)')
        fig.legend(*ax[-1].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.suptitle(f'f={freq_mhz[f]:.2f} MHz, x,z=({x},{z}), group delay from {from_group}')
        return fig

    def view_img_correlation(self, idx=None, from_group='preprocessed_data', from_dataset='x_corr'):
        '''Plot every channel's cross-correlation image at one lag (top), and every channel's cross-correlation at one
        position (bottom).

        Parameters
        ----------
        idx : tuple
            (x_index, z_index, lag_index).
        from_group : str, optional
            The group in the HDF5 file from which to retrieve the data.
        from_dataset : str, optional
            The cross-correlation dataset to plot, by default 'x_corr'.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        '''
        x, z, t = idx
        with self.open_h5('r') as h5:
            dset = h5[from_group][from_dataset]
            lag_us = dset.attrs['lags'] / 1e3   # ns -> us
            images = dset[:, :, :, t]           # (W, X, Z) at lag t
            traces = dset[:, x, z, :]           # (W, L) at position (x, z)

        labels = self.parameters['waveform_labels']
        fig, ax = plt.subplots(len(labels) + 1, 1, figsize=(6, 2*(len(labels) + 1)), layout='constrained')
        for w, image in enumerate(images):
            self._draw_image(ax[w], image, labels[w], 'Ampl. (mV)', mark=(x, z))
        self._plot_channels(ax[-1], lag_us, traces)
        self._mark(ax[-1], lag_us[t])
        self._label(ax[-1], 'Time lag (us)', 'Ampl. (mV)')
        fig.legend(*ax[-1].get_legend_handles_labels(), loc='outside lower center', ncol=2)
        fig.suptitle(f'lag={lag_us[t]:.2f} us, x,z=({x},{z}), {from_dataset} from {from_group}')
        return fig
 
      
class AcousticsSweepDatabase(AcousticDatabase):
    """Acoustics database subclass for sweep experiments (collection_index <-> swept parameter values).
    
    Each SQLite file holds one sweep of S_i points (ultrasonicTesting/repeatPulse.py: sweepParameters). 
    Files are concatenated along the sweep index S::

        one file  : (W, S_1, T)
        N files   : (W, S_1 + ... + S_N, T)

    The swept values are not stored per row in the SQLite file. They are rebuilt from sweepParams and written to
    indexed_parameters/<parameter> with shape (S,), next to indexed_parameters/file_index.
    """
    
    def __init__(self, **kwargs):
        '''Initialize the AcousticsSweepDatabase.

        Parameters
        ----------
        **kwargs
            Passed to `AcousticDatabase.__init__`.
        '''
        super().__init__(**kwargs)
    
    # -------------------------------------------------------------------------
    # Hooks: describe ONE SQLite file
    # -------------------------------------------------------------------------
    
    def block_shape(kself, db: AcousticSQlite, parameters: dict) -> tuple[int, ...]:
        """Shape of the block of one sweep file, excluding W and T: (S_i,).
        
        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.
        parameters : dict
            The parameters of this file, from `get_sqlite_parameters`.
        """
        return (len(db),)
    
    def block_index(self, row: int, block: tuple[int, ...], position: int | None = None) -> tuple[int, ...]:
        """Position (s,) of a SQLite row in the sweep.
        
        Parameters
        ----------
        row : int
            The row of the SQLite acoustics table.
        block : tuple[int, ...]
            The block shape (S_i,) of this file.
        position : int | None, optional
            Not used (sweeps keep every row).
        """
        return (row,)
    
    def row_parameters(self, db: AcousticSQlite) -> dict[str, np.ndarray]:
        """Value of every swept parameter at each row of one sweep file.
        The row order IS the sweepParams list order (shuffled or not): repeatPulse.sweepParameters runs each key in order,
        each of its values in list order, with the other keys at their base value, and saves that same list.
        
        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.

        Returns
        -------
        dict[str, np.ndarray]
            Swept parameter name -> array of shape (len(db),). NaN for rows beyond sweepParams.
        """
        # TODO: (ultrasonicTesting) store the swept value as a per-row column, so the row order never has to be inferred
        sweep = ast.literal_eval(db.parameters['sweepParams'])
        rows = [(key, value) for key, values in sweep.items() for value in values]
        if len(rows) != len(db): print(f'Warning: {db.path} has {len(db)} rows but sweepParams describes {len(rows)}')
        
        out = {}
        for key in sweep:
            column = np.full(len(db), np.nan)
            n = min(len(db), len(rows))
            column[:n] = [float(value) if k == key else float(db.parameters[key]) for k, value in rows[:n]]
            out[key] = column
        return out
    
    def get_sweep_values(self, key: str | None = None) -> np.ndarray:
        """Get the swept parameter's values along the sweep axis S, from the HDF5 file, in collection order.

        Parameters
        ----------
        key : str | None, optional
            The swept parameter, by default the first key of sweepParams.

        Returns
        -------
        np.ndarray
            The swept values, shape (S,).
        """
        if key is None:
            sweep = self.parameters['sweepParameters']['value']
            key = next(iter(ast.literal_eval(sweep if isinstance(sweep, str) else sweep[0])))
        return self.get_indexed_parameter(key)

    def get_sorted(self, key: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Sort the sweep axis by a swept parameter, e.g. for a shuffled frequency sweep.
        The HDF5 data stays in collection order; apply `order` after reading, since h5py fancy indexing
        needs increasing indices::

            values, order = db.get_sorted('transducerFrequency')
            with db.open_h5('r') as h5: traces = h5['raw_data/waveforms'][w][order]

        Parameters
        ----------
        key : str | None, optional
            The swept parameter, by default the first key of sweepParams.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The sorted values (S,) and the sort order (S,). Repeated values keep their collection order.
        """
        values = self.get_sweep_values(key)
        order = np.argsort(values, kind='stable')
        return values[order], order

    def _sweep_rows(self) -> dict[str, np.ndarray]:
        """Rows of the sweep axis S belonging to each swept parameter, rebuilt from each file's sweepParams
        (each key in order, each of its values in list order) and indexed_parameters file_index, row_in_file.

        Returns
        -------
        dict[str, np.ndarray]
            Swept parameter name -> boolean mask of shape (S,).
        """
        sweep = self.parameters['sweepParameters']
        n_files = len(self.parameters['source_files'])
        per_file = sweep['value'] if sweep.get('varying') else [sweep['value']]*n_files
        file_index = self.get_indexed_parameter('file_index').astype(int)
        row = self.get_indexed_parameter('row_in_file').astype(int)

        rows = {}
        for f, params in enumerate(per_file):
            start = 0
            for key, values in ast.literal_eval(params).items():
                mask = (file_index == f) & (row >= start) & (row < start + len(values))
                rows[key] = rows.get(key, np.zeros(len(row), dtype=bool)) | mask
                start += len(values)
        return rows

    def _param_label(self, key: str) -> str:
        """Axis label of a parameter with its unit, e.g. 'transducerFrequency (MHz)'. Just the name if it has no unit."""
        unit = self.parameters.get(key, {}).get('unit') if isinstance(self.parameters.get(key), dict) else None
        return f'{key} ({unit})' if unit else key

    def _sweep_point_label(self, s: int) -> str:
        """Describe sweep point s for a title, e.g. 's=25 (transducerFrequency=2.25 MHz)'."""
        for key, mask in self._sweep_rows().items():
            if mask[s]:
                unit = self.parameters.get(key, {}).get('unit', '') if isinstance(self.parameters.get(key), dict) else ''
                return f's={s} ({key}={self.get_sweep_values(key)[s]:g} {unit})'.replace(' )', ')')
        return f's={s}'

    # -------------------------------------------------------------------------
    # Plot helpers: each takes an axes (or the figure, for the legend) and draws or labels on it
    # -------------------------------------------------------------------------

    def _plot_sweep_panel(self, ax, key: str, values: np.ndarray, ylabel: str, s: int | None = None, sort: bool = True):
        """Plot `values` of every channel against one swept parameter on `ax`.
        Only the sweep points that sweep `key` are plotted, one line per channel and SQLite file
        (color = channel, line style = file, see `_sweep_legend`).

        Parameters
        ----------
        ax : plt.Axes
            The axes to plot on.
        key : str
            The swept parameter, e.g. 'transducerFrequency'.
        values : np.ndarray
            The values to plot, shape (W, S): one value per channel and sweep point.
        ylabel : str
            The y axis label.
        s : int | None, optional
            The sweep point to mark with a red line, by default None.
        sort : bool, optional
            x is the swept value, in sorted order (True), or the sweep index in collection order (False),
            e.g. to see drift over time in a shuffled sweep. By default True.
        """
        swept = self.get_sweep_values(key)                                   # (S,) value of `key` at each sweep point
        in_panel = self._sweep_rows()[key]                                   # (S,) True where the sweep point sweeps `key`
        file_index = self.get_indexed_parameter('file_index').astype(int)    # (S,) SQLite file of each sweep point
        x = swept if sort else np.arange(len(swept))

        for f in np.unique(file_index[in_panel]):
            points = np.flatnonzero(in_panel & (file_index == f))
            if sort: points = points[np.argsort(swept[points], kind='stable')]   # connect the points in swept-value order
            self._plot_channels(ax, x[points], values[:, points], linestyle=self.LINESTYLES[f % len(self.LINESTYLES)],
                                marker='o', markersize=2)
        if s is not None and in_panel[s]: self._mark(ax, x[s])
        self._label(ax, self._param_label(key) if sort else 'Sweep index (collection order)', ylabel, title=self._param_label(key))

    def _sweep_legend(self, fig):
        """Add one legend below the figure: colors are channels, line styles are SQLite files (only if several)."""
        handles = [plt.Line2D([], [], color=f'C{w}', label=label) for w, label in enumerate(self.parameters['waveform_labels'])]
        files = self.parameters['source_files']
        if len(files) > 1:
            handles += [plt.Line2D([], [], color='gray', linestyle=self.LINESTYLES[f % len(self.LINESTYLES)], label=Path(path).stem)
                        for f, path in enumerate(files)]
        fig.legend(handles=handles, loc='outside lower center', ncol=2, fontsize='small')

    # -------------------------------------------------------------------------
    # Basic viz
    # -------------------------------------------------------------------------

    def view_sweep_plot(self, from_dataset: str = 'tof', from_group: str = 'preprocessed_data', t: int | None = None,
                        s: int | None = None, quantity: str = 'value', ylabel: str | None = None, sort: bool = True, unwrap: bool = False):
        """Plot a dataset across the sweep only: one panel per swept parameter, every channel, no time trace.
        Works for datasets of shape (W, S) such as 'tof' or 'amplitude', and for datasets of shape (W, S, n) at sample t.
        The time axis is not read, so the sample is given as an index.

        Parameters
        ----------
        from_dataset : str, optional
            The dataset, by default 'tof'.
        from_group : str, optional
            The group containing the dataset, by default 'preprocessed_data'.
        t : int | None, optional
            The sample index of the last axis, required for datasets of shape (W, S, n). By default None.
        s : int | None, optional
            The sweep point to mark with a red line, by default None.
        quantity : str, optional
            'value', 'amplitude' (abs) or 'phase' (angle), by default 'value'.
        ylabel : str | None, optional
            The y axis label, by default the dataset name.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.
        unwrap : bool, optional
            Unwrap the phase along the last axis (from sample 0), by default False.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        with self.open_h5('r') as h5:
            dset = h5[from_group][from_dataset]
            if dset.ndim == 2: data = dset[()]                                       # (W, S)
            elif t is None: raise ValueError(f'{from_dataset} has shape {dset.shape}: give the sample index t')
            elif quantity == 'phase' and unwrap: data = dset[:, :, :t + 1]            # (W, S, t+1): unwrapping needs 0..t
            else: data = dset[:, :, t:t + 1]                                         # (W, S, 1)

        if quantity == 'amplitude': data = np.abs(data)
        elif quantity == 'phase': data = self._phase(data, unwrap)
        if data.ndim == 3: data = data[..., -1]                                      # (W, S) at sample t

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys), 1, figsize=(7, 2.5*len(keys) + 1.5), layout='constrained', squeeze=False)
        for a, key in zip(ax[:, 0], keys):
            self._plot_sweep_panel(a, key, data, ylabel or from_dataset, s=s, sort=sort)
        self._sweep_legend(fig)
        title = f'{from_dataset} from {from_group}' + (f', sample {t}' if t is not None else '')
        fig.suptitle(title + (f'\n{self._sweep_point_label(s)}' if s is not None else ''))
        return fig

    def view_sweep_waveform(self, idx: tuple, from_group='preprocessed_data', from_dataset='waveforms', sort=True):
        """Plot the waveform value at one time across every swept parameter (top panels), and the waveform at one sweep
        point (bottom panel).

        Parameters
        ----------
        idx : tuple
            (sweep_index, time_index).
        from_group : str, optional
            The group containing the dataset, by default 'preprocessed_data'.
        from_dataset : str, optional
            The dataset to plot, by default 'waveforms'.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        s, t = idx
        with self.open_h5('r') as h5:
            dset = h5[from_group][from_dataset]
            time_us = dset.attrs['time_array'] / 1e3   # ns -> us
            at_t = dset[:, :, t]                       # (W, S) every sweep point at sample t
            trace = dset[:, s, :]                      # (W, T) sweep point s

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(7, 2.5*(len(keys) + 1) + 1.5), layout='constrained')
        for a, key in zip(ax, keys):
            self._plot_sweep_panel(a, key, at_t, 'Ampl. (mV)', s=s, sort=sort)
        self._plot_channels(ax[-1], time_us, trace)
        self._mark(ax[-1], time_us[t])
        self._label(ax[-1], 'Time (us)', 'Ampl. (mV)', title=f'sweep point {s}')
        self._sweep_legend(fig)
        fig.suptitle(f'{from_dataset} from {from_group}\nt={time_us[t]:.2f} us, {self._sweep_point_label(s)}')
        return fig

    def view_instantaneous_amplitude_sweep_plot(self, idx: tuple, from_group='preprocessed_data', sort=True):
        """Plot the instantaneous amplitude abs(hilbert) at one time across every swept parameter (top panels), and at one
        sweep point across time (bottom panel).

        Parameters
        ----------
        idx : tuple
            (sweep_index, time_index).
        from_group : str, optional
            The group containing 'hilbert', by default 'preprocessed_data'.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        s, t = idx
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3   # ns -> us
            at_t = np.abs(hilbert[:, :, t])               # (W, S) every sweep point at sample t
            trace = np.abs(hilbert[:, s, :])              # (W, T) sweep point s

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(7, 2.5*(len(keys) + 1) + 1.5), layout='constrained')
        for a, key in zip(ax, keys):
            self._plot_sweep_panel(a, key, at_t, 'Ampl. (au)', s=s, sort=sort)
        self._plot_channels(ax[-1], time_us, trace)
        self._mark(ax[-1], time_us[t])
        self._label(ax[-1], 'Time (us)', 'Ampl. (au)', title=f'sweep point {s}')
        self._sweep_legend(fig)
        fig.suptitle(f'inst. magnitude from {from_group}\nt={time_us[t]:.2f} us, {self._sweep_point_label(s)}')
        return fig

    def view_instantaneous_phase_sweep_plot(self, idx: tuple, from_group='preprocessed_data', unwrap=False, sort=True):
        """Plot the instantaneous phase angle(hilbert) at one time across every swept parameter (top panels), and at one
        sweep point across time (bottom panel).

        Parameters
        ----------
        idx : tuple
            (sweep_index, time_index).
        from_group : str, optional
            The group containing 'hilbert', by default 'preprocessed_data'.
        unwrap : bool, optional
            Whether to unwrap the phase (along time, from sample 0), by default False.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        s, t = idx
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3   # ns -> us
            # the unwrapped phase at t depends on every sample before it, so read 0..t; otherwise only t
            window = hilbert[:, :, :t + 1] if unwrap else hilbert[:, :, t:t + 1]
            at_t = self._phase(window, unwrap)[..., -1]       # (W, S) every sweep point at sample t
            trace = self._phase(hilbert[:, s, :], unwrap)     # (W, T) sweep point s

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(7, 2.5*(len(keys) + 1) + 1.5), layout='constrained')
        for a, key in zip(ax, keys):
            self._plot_sweep_panel(a, key, at_t, 'Phase (rad)', s=s, sort=sort)
        self._plot_channels(ax[-1], time_us, trace)
        self._mark(ax[-1], time_us[t])
        self._label(ax[-1], 'Time (us)', 'Phase (rad)', title=f'sweep point {s}')
        self._sweep_legend(fig)
        fig.suptitle(f'inst. phase from {from_group}\nt={time_us[t]:.2f} us, {self._sweep_point_label(s)}')
        return fig

    def view_instantaneous_frequency_sweep_plot(self, idx: tuple, from_group='preprocessed_data', sort=True):
        """Plot the instantaneous frequency at one time across every swept parameter (top panels), and at one sweep point
        across time (bottom panel).

        Parameters
        ----------
        idx : tuple
            (sweep_index, time_index).
        from_group : str, optional
            The group containing 'hilbert', by default 'preprocessed_data'.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        s, t = idx
        with self.open_h5('r') as h5:
            hilbert = h5[from_group]['hilbert']
            time_us = hilbert.attrs['time_array'] / 1e3   # ns -> us
            # the frequency at t is a central difference, so only samples t-1, t, t+1 are needed across the sweep
            lo, hi = max(t - 1, 0), min(t + 2, hilbert.shape[-1])
            at_t = self._inst_frequency(hilbert[:, :, lo:hi], time_us[lo:hi])[..., t - lo]   # (W, S) every sweep point at sample t
            trace = self._inst_frequency(hilbert[:, s, :], time_us)                         # (W, T) sweep point s

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(7, 2.5*(len(keys) + 1) + 1.5), layout='constrained')
        for a, key in zip(ax, keys):
            self._plot_sweep_panel(a, key, at_t, 'Inst. Freq. (MHz)', s=s, sort=sort)
        self._plot_channels(ax[-1], time_us, trace)
        self._mark(ax[-1], time_us[t])
        self._label(ax[-1], 'Time (us)', 'Inst. Freq. (MHz)', title=f'sweep point {s}')
        self._sweep_legend(fig)
        fig.suptitle(f'inst. freq. from {from_group}\nt={time_us[t]:.2f} us, {self._sweep_point_label(s)}')
        return fig

    def view_sweep_tof(self, s: int | None = None, from_group='preprocessed_data', sort=True):
        """Plot the time of flight of every channel across every swept parameter. Run `write_tof_data` first.

        Parameters
        ----------
        s : int | None, optional
            The sweep point to mark with a red line, by default None.
        from_group : str, optional
            The group containing 'tof', by default 'preprocessed_data'.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        with self.open_h5('r') as h5:
            tof = h5[from_group]['tof'][()] / 1e3   # (W, S), ns -> us

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys), 1, figsize=(7, 2.5*len(keys) + 1.5), layout='constrained', squeeze=False)
        for a, key in zip(ax[:, 0], keys):
            self._plot_sweep_panel(a, key, tof, 'ToF (us)', s=s, sort=sort)
        self._sweep_legend(fig)
        fig.suptitle(f'Time of flight from {from_group}' + (f'\n{self._sweep_point_label(s)}' if s is not None else ''))
        return fig

    def view_sweep_amplitude(self, s: int | None = None, from_group='preprocessed_data', sort=True):
        """Plot the amplitude (maximum of the hilbert envelope) of every channel across every swept parameter.
        Run `write_amplitude_data` first.

        Parameters
        ----------
        s : int | None, optional
            The sweep point to mark with a red line, by default None.
        from_group : str, optional
            The group containing 'amplitude', by default 'preprocessed_data'.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        with self.open_h5('r') as h5:
            amplitude = h5[from_group]['amplitude'][()]   # (W, S)

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys), 1, figsize=(7, 2.5*len(keys) + 1.5), layout='constrained', squeeze=False)
        for a, key in zip(ax[:, 0], keys):
            self._plot_sweep_panel(a, key, amplitude, 'Amplitude (mV)', s=s, sort=sort)
        self._sweep_legend(fig)
        fig.suptitle(f'Amplitude from {from_group}' + (f'\n{self._sweep_point_label(s)}' if s is not None else ''))
        return fig

    def view_fft_amplitude_sweep_plot(self, idx: tuple, crop=None, from_group='preprocessed_data', sort=True):
        """Plot the FFT magnitude at one frequency across every swept parameter (top panels), and the spectrum at one
        sweep point (bottom panel). Run `write_fft_data` first.

        Parameters
        ----------
        idx : tuple
            (sweep_index, frequency_index). The frequency index counts from the start of `crop`.
        crop : list[int] | None, optional
            [start, stop] frequency indices to plot, by default None (all).
        from_group : str, optional
            The group containing 'fft_data', by default 'preprocessed_data'.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        s, f = idx
        start, stop = crop if crop is not None else (0, None)
        with self.open_h5('r') as h5:
            fft_data = h5[from_group]['fft_data']                       # (W, S, F)
            freq_mhz = fft_data.attrs['freq_array'][start:stop] / 1e6   # Hz -> MHz
            norm = 2 / fft_data.shape[-1]                                # one-sided spectrum normalization, as in view_fft_amplitude_img_plot
            at_f = np.abs(fft_data[:, :, start + f]) * norm              # (W, S) every sweep point at frequency f
            trace = np.abs(fft_data[:, s, start:stop]) * norm            # (W, F) sweep point s

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(7, 2.5*(len(keys) + 1) + 1.5), layout='constrained')
        for a, key in zip(ax, keys):
            self._plot_sweep_panel(a, key, at_f, 'Magnitude (au)', s=s, sort=sort)
        self._plot_channels(ax[-1], freq_mhz, trace)
        self._mark(ax[-1], freq_mhz[f])
        self._label(ax[-1], 'Frequency (MHz)', 'Magnitude (au)', title=f'sweep point {s}')
        self._sweep_legend(fig)
        fig.suptitle(f'fft magnitude from {from_group}\nf={freq_mhz[f]:.2f} MHz, {self._sweep_point_label(s)}');
        return fig

    def view_fft_phase_sweep_plot(self, idx: tuple, crop=None, from_group='preprocessed_data', unwrap=False, sort=True):
        """Plot the FFT phase at one frequency across every swept parameter (top panels), and the phase spectrum at one
        sweep point (bottom panel). Run `write_fft_data` first.

        Parameters
        ----------
        idx : tuple
            (sweep_index, frequency_index). The frequency index counts from the start of `crop`.
        crop : list[int] | None, optional
            [start, stop] frequency indices to plot, by default None (all).
        from_group : str, optional
            The group containing 'fft_data', by default 'preprocessed_data'.
        unwrap : bool, optional
            Unwrap the phase along frequency, from the start of `crop`. By default False.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        s, f = idx
        start, stop = crop if crop is not None else (0, None)
        with self.open_h5('r') as h5:
            fft_data = h5[from_group]['fft_data']                       # (W, S, F)
            freq_mhz = fft_data.attrs['freq_array'][start:stop] / 1e6   # Hz -> MHz
            # the unwrapped phase at f depends on every frequency before it, so read start..f; otherwise only f
            window = fft_data[:, :, start:start + f + 1] if unwrap else fft_data[:, :, start + f:start + f + 1]
            at_f = self._phase(window, unwrap)[..., -1]                  # (W, S) every sweep point at frequency f
            trace = self._phase(fft_data[:, s, start:stop], unwrap)      # (W, F) sweep point s

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(7, 2.5*(len(keys) + 1) + 1.5), layout='constrained')
        for a, key in zip(ax, keys):
            self._plot_sweep_panel(a, key, at_f, 'Phase (rad)', s=s, sort=sort)
        self._plot_channels(ax[-1], freq_mhz, trace)
        self._mark(ax[-1], freq_mhz[f])
        self._label(ax[-1], 'Frequency (MHz)', 'Phase (rad)', title=f'sweep point {s}')
        self._sweep_legend(fig)
        fig.suptitle(f'fft phase{" (unwrapped)" if unwrap else ""} from {from_group}\nf={freq_mhz[f]:.2f} MHz, {self._sweep_point_label(s)}')
        return fig

    def view_fft_gdelay_sweep_plot(self, idx: tuple, crop=None, from_group='preprocessed_data', sort=True):
        """Plot the group delay at one frequency across every swept parameter (top panels), and the group delay spectrum
        at one sweep point (bottom panel). See `_group_delay`. Run `write_fft_data` first.

        Parameters
        ----------
        idx : tuple
            (sweep_index, frequency_index). The frequency index counts from the start of `crop`.
        crop : list[int] | None, optional
            [start, stop] frequency indices to plot, by default None (all).
        from_group : str, optional
            The group containing 'fft_data', by default 'preprocessed_data'.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        s, f = idx
        start, stop = crop if crop is not None else (0, None)
        with self.open_h5('r') as h5:
            fft_data = h5[from_group]['fft_data']                       # (W, S, F)
            freq_all = fft_data.attrs['freq_array'] / 1e6               # Hz -> MHz, so the group delay is in us
            k = start + f                                                # frequency index in the full spectrum
            # the group delay at k is a central difference, so only frequencies k-1, k, k+1 are needed across the sweep
            lo, hi = max(k - 1, 0), min(k + 2, fft_data.shape[-1])
            at_f = self._group_delay(np.angle(fft_data[:, :, lo:hi]), freq_all[lo:hi])[..., k - lo]   # (W, S) at frequency f
            trace = self._group_delay(np.angle(fft_data[:, s, :]), freq_all)[:, start:stop]           # (W, F) sweep point s
        freq_mhz = freq_all[start:stop]

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(7, 2.5*(len(keys) + 1) + 1.5), layout='constrained')
        for a, key in zip(ax, keys):
            self._plot_sweep_panel(a, key, at_f, 'Group Delay (us)', s=s, sort=sort)
        self._plot_channels(ax[-1], freq_mhz, trace)
        self._mark(ax[-1], freq_mhz[f])
        self._label(ax[-1], 'Frequency (MHz)', 'Group Delay (us)', title=f'sweep point {s}')
        self._sweep_legend(fig)
        fig.suptitle(f'group delay from {from_group}\nf={freq_mhz[f]:.2f} MHz, {self._sweep_point_label(s)}')
        return fig

    def view_xcorr_sweep_plot(self, idx: tuple, crop=None, from_group='preprocessed_data', from_dataset='x_corr', sort=True):
        """Plot the correlation coefficient at one frequency across every swept parameter (top panels), and the correlation
        spectrum at one sweep point (bottom panel). Run `write_fft_data` first.

        Parameters
        ----------
        idx : tuple
            (sweep_index, frequency_index). The frequency index counts from the start of `crop`.
        crop : list[int] | None, optional
            [start, stop] frequency indices to plot, by default None (all).
        from_group : str, optional
            The group containing the dataset, by default 'preprocessed_data'.
        from_dataset : str, optional
            The dataset to plot, by default 'x_corr'.
        sort : bool, optional
            Plot against the swept value in sorted order (True), or the sweep index in collection order (False).
            By default True.

        Returns
        -------
        matplotlib.figure.Figure
            The figure, e.g. to edit a label with fig.axes[0].set_ylabel(...).
        """
        s, t = idx
        with self.open_h5('r') as h5:
            dset = h5[from_group][from_dataset]
            lags = dset.attrs['lags'] / 1e3   # ns -> us
            at_t = dset[:, :, t]                       # (W, S) every sweep point at sample t
            trace = dset[:, s, :]                      # (W, T) sweep point s

        keys = list(self._sweep_rows())
        fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(7, 2.5*(len(keys) + 1) + 1.5), layout='constrained')
        for a, key in zip(ax, keys):
            self._plot_sweep_panel(a, key, at_t, 'Ampl. (mV)', s=s, sort=sort)
        self._plot_channels(ax[-1], lags, trace)
        self._mark(ax[-1], lags[t])
        self._label(ax[-1], 'Lag (us)', 'Ampl. (mV)', title=f'sweep point {s}')
        self._sweep_legend(fig)
        fig.suptitle(f'{from_dataset} from {from_group}\nt={lags[t]:.2f} us, {self._sweep_point_label(s)}')
        return fig


class AcousticRecordDatabase(AcousticDatabase):
    """Acoustics database of selected SQLite rows, stored as flat records ``(W, N, T)``.

    Every kept row of every SQLite file becomes one record, in file order then row order::

        N = sum over files of the rows kept by `select`

    Use it to pull a subset out of scans, sweeps or repeat pulses without writing the full dataset, e.g. only the rows
    where transducerFrequency is 2.25 MHz. Spatial scan axes are flattened; X and Z (if present) and the swept values
    are written to indexed_parameters with shape (N,), next to file_index, row_in_file and time_collected.

    Row values available to the rule (per row, shape (len(db),)):

        - SQLite columns in ROW_COLUMNS and X, Z if the table has them
        - swept values rebuilt from sweepParams (see `AcousticsSweepDatabase.row_parameters`), in SQLite units (e.g. MHz)
        - any other key of the SQLite parameters table (one value per file, repeated for every row)
    """
    squeeze_single = False

    def __init__(self, select: dict | Any | None = None, rtol: float = 1e-6, atol: float = 1e-9, **kwargs):
        '''Initialize the AcousticRecordDatabase.

        Parameters
        ----------
        select : dict | callable | None, optional
            Rule for the rows to keep, by default None (all rows).
                dict     : key -> value (np.isclose), (low, high) tuple (inclusive range) or list of values (any of).
                           All keys must match. Example: {'transducerFrequency': 2.25}.
                callable : f(values: dict[str, np.ndarray]) -> bool array of shape (len(db),).
        rtol, atol : float, optional
            Tolerances for value matches, by default 1e-6 and 1e-9.
        **kwargs
            Passed to `AcousticDatabase.__init__`.
        '''
        self.select, self.rtol, self.atol = select, rtol, atol
        self._selection_cache = {}
        super().__init__(**kwargs)

    # -------------------------------------------------------------------------
    # Row selection
    # -------------------------------------------------------------------------

    def row_values(self, db: AcousticSQlite, keys: list | None = None) -> dict[str, np.ndarray]:
        '''Per-row values of ONE SQLite file that a selection rule can use.

        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.
        keys : list | None, optional
            File-level parameter keys to repeat for every row, by default None (none).

        Returns
        -------
        dict[str, np.ndarray]
            Name -> array of shape (len(db),).
        '''
        n = len(db)
        values = {k: np.asarray(db.fetch_column(k)) for k in self.ROW_COLUMNS}
        values.update(self.row_parameters(db))
        for k in keys or []:
            if k in values or k not in db.parameters: continue
            v = db.parameters[k]
            try: v = float(v)
            except (TypeError, ValueError): pass
            values[k] = np.full(n, v, dtype=object if isinstance(v, str) else 'f8')
        return values

    def _match(self, column: np.ndarray, target) -> np.ndarray:
        '''Rows of `column` that match one rule entry (value, (low, high) range, or list of values).'''
        if isinstance(target, tuple): return (column >= target[0]) & (column <= target[1])
        targets = target if isinstance(target, list) else [target]
        if column.dtype == object: return np.isin(column, targets)
        return np.any([np.isclose(column, t, rtol=self.rtol, atol=self.atol) for t in targets], axis=0)

    def select_rows(self, db: AcousticSQlite, parameters: dict) -> np.ndarray | None:
        '''Rows of ONE SQLite file kept by `select`. Cached per file, because `block_shape` needs the count too.

        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.
        parameters : dict
            The parameters of this file, from `get_sqlite_parameters`.

        Returns
        -------
        np.ndarray | None
            Kept row indices, None if there is no rule.
        '''
        if self.select is None: return None
        if db.path in self._selection_cache: return self._selection_cache[db.path]
        if callable(self.select):
            mask = np.asarray(self.select(self.row_values(db, list(db.parameters))), dtype=bool)
        else:
            values = self.row_values(db, list(self.select))
            missing = [k for k in self.select if k not in values]
            if missing: raise KeyError(f'{db.path}: no row values for {missing}. Available: {list(values)}')
            mask = np.ones(len(db), dtype=bool)
            for k, target in self.select.items(): mask &= self._match(values[k], target)
        rows = np.flatnonzero(mask)
        print(f'{Path(db.path).name}: keeping {len(rows)} of {len(db)} rows')
        self._selection_cache[db.path] = rows
        return rows

    # -------------------------------------------------------------------------
    # Hooks: describe ONE SQLite file
    # -------------------------------------------------------------------------

    def block_shape(self, db: AcousticSQlite, parameters: dict) -> tuple[int, ...]:
        """Shape of the block of one file, excluding W and T: (number of kept rows,).

        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.
        parameters : dict
            The parameters of this file, from `get_sqlite_parameters`.
        """
        rows = self.select_rows(db, parameters)
        return (len(db) if rows is None else len(rows),)

    def block_index(self, row: int, block: tuple[int, ...], position: int | None = None) -> tuple[int, ...]:
        """Position (n,) of a kept SQLite row inside its file's block.

        Parameters
        ----------
        row : int
            The row of the SQLite acoustics table.
        block : tuple[int, ...]
            The block shape (N_i,) of this file.
        position : int | None, optional
            Index of the row among the kept rows.
        """
        return (row if position is None else position,)

    def row_parameters(self, db: AcousticSQlite) -> dict[str, np.ndarray]:
        """Per-row values written to indexed_parameters: swept values (if the file has sweepParams) and X, Z (if present).

        Parameters
        ----------
        db : AcousticSQlite
            The open SQLite database.

        Returns
        -------
        dict[str, np.ndarray]
            Parameter name -> array of shape (len(db),).
        """
        out = {}
        sweep = db.parameters.get('sweepParams')
        if sweep and ast.literal_eval(str(sweep)): out.update(AcousticsSweepDatabase.row_parameters(self, db))
        columns = db.get_columns('acoustics')
        for k in ('X', 'Z'):
            if k in columns and k not in self.ROW_COLUMNS: out[k] = np.asarray(db.fetch_column(k), dtype='f8')
        return out

    def setup_parameters(self):
        '''Run `AcousticDatabase.setup_parameters` and store a description of the selection rule.'''
        self._selection_cache = {}
        super().setup_parameters()
        self.parameters['row_selection'] = repr(self.select) if callable(self.select) else self.select
        self.save_parameters()



'''Example output of print_sqlite_schema
├── parameters
│   ├── gui
│   ├── experiment
│   ├── axis
│   ├── distance
│   ├── transducerFrequency
│   ├── collectionMode
│   ├── pulserType
│   ├── measureTime
│   ├── measureDelay
│   ├── voltageRange
│   ├── autoRange
│   ├── autoRangeEcho
│   ├── waves
│   ├── samples
│   ├── halfCycles
│   ├── multiplexer
│   ├── collectionDirection
│   ├── voltageOffsetForward
│   ├── voltageOffsetReverse
│   ├── gainForward
│   ├── gainReverse
│   ├── picoModule
│   ├── pulseModule
│   ├── rfSwitch
│   ├── t0PulseSwitch
│   ├── t0ReceiveSwitch
│   ├── t1PulseSwitch
│   ├── t1ReceiveSwitch
│   ├── experimentFolder
│   ├── experimentName
│   ├── experimentBaseName
│   ├── saveFormat
│   ├── postAnalysis
│   ├── primaryAxis
│   ├── secondaryAxis
│   ├── primaryAxisRange
│   ├── primaryAxisStep
│   ├── secondaryAxisRange
│   ├── secondaryAxisStep
│   ├── scanInterval
│   ├── numberOfScans
│   ├── pulseInterval
│   ├── experimentTime
│   ├── sweepParams
│   ├── pulserPort
│   ├── scannerPort
│   ├── dllFile
│   ├── multiplexerPort
│   ├── transducerHolderHeight
│   ├── scannerMaxDimensions
│   ├── fileName
│   ├── omega_scaled
│   ├── dt
│   └── f_s
└── acoustics
    ├── voltage_echo_forward
    ├── voltage_echo_reverse
    ├── time
    ├── time_collected
    ├── collection_index
    ├── X
    └── Z
'''


'''Example output of print_schema for scan database
<HDF5 file "091626_singleroll_scan_1mm_multiplexer.h5" (mode r+)>
|--<HDF5 dataset "config_metadata": shape (), type "|O"> [0.00 MB]
|
|--<HDF5 group "/indexed_parameters" (4 members)>
|  |--<HDF5 dataset "X": shape (151, 31), type "<f4"> [0.02 MB]
|  |--<HDF5 dataset "Z": shape (151, 31), type "<f4"> [0.02 MB]
|  |--<HDF5 dataset "collection_index": shape (151, 31), type "<f4"> [0.02 MB]
|  |--<HDF5 dataset "time_collected": shape (151, 31), type "<f4"> [0.02 MB]
|
|--<HDF5 group "/preprocessed_data" (7 members)>
|  |--<HDF5 dataset "amplitude": shape (2, 151, 31), type "<f4"> [0.04 MB]
|  |  |--'crop': [   0 7500]  <int64, shape=(2,)>
|  |--<HDF5 dataset "cwt": shape (2, 151, 31, 100, 17111), type "<c8"> [122217.70 MB]
|  |  |--'wavelet_name': cmor2.0-1.0 
|  |  |--'freqs_of_interest': [  450000. ... 22500000.]  <float64, shape=(100,)>
|  |  |--'scales': [277.78 ...   5.56]  <float64, shape=(100,)>
|  |--<HDF5 dataset "fft_data": shape (2, 151, 31, 8556), type "<c8"> [611.12 MB]
|  |  |--'freq_array': [       0.   ... 62496347.38]  <float64, shape=(8556,)>
|  |  |--'window': hanning 
|  |--<HDF5 dataset "hilbert": shape (2, 151, 31, 17111), type "<c8"> [1222.18 MB]
|  |  |--'align_first_break': True  <bool, shape=()>
|  |  |--'rollbacks': [2889    0]  <int64, shape=(2,)>
|  |  |--'time_array': [ 20000. ... 156880.]  <float64, shape=(17111,)>
|  |--<HDF5 dataset "tof": shape (2, 151, 31), type "<f4"> [0.04 MB]
|  |  |--'threshold_fraction': 0.1  <float64, shape=()>
|  |  |--'from_group': preprocessed_data 
|  |  |--'crop': [   0 7500]  <int64, shape=(2,)>
|  |--<HDF5 dataset "waveforms": shape (2, 151, 31, 17111), type "<f4"> [611.09 MB]
|  |  |--'lower_fs_coeff': 0.004  <float64, shape=()>
|  |  |--'upper_fs_coeff': 0.2  <float64, shape=()>
|  |  |--'filter_order': 3  <int64, shape=()>
|  |  |--'align_first_break': True  <bool, shape=()>
|  |  |--'rollbacks': [2889    0]  <int64, shape=(2,)>
|  |  |--'time_array': [ 20000. ... 156880.]  <float64, shape=(17111,)>
|  |--<HDF5 dataset "x_corr": shape (2, 151, 31, 17111), type "<f4"> [611.09 MB]
|  |  |--'time_array': [ 20000. ... 156880.]  <float64, shape=(17111,)>
|  |  |--'mode': same 
|  |  |--'mother_waveform': [0. ... 0.]  <float64, shape=(440,)>
|  |  |--'mother_time_array': [20000. ... 23512.]  <float64, shape=(440,)>
|  |  |--'mother_frequency': 2.25  <float64, shape=()>
|  |  |--'lags': [ -878 ... 16232]  <int64, shape=(17111,)>
|
|--<HDF5 group "/raw_data" (2 members)>
|  |--<HDF5 dataset "hilbert": shape (2, 151, 31, 20000), type "<c8"> [1428.53 MB]
|  |  |--'time_array': [ 20000. ... 179992.]  <float64, shape=(20000,)>
|  |--<HDF5 dataset "waveforms": shape (2, 151, 31, 20000), type "<f4"> [714.26 MB]
|  |  |--'time_array': [ 20000. ... 179992.]  <float64, shape=(20000,)>
'''