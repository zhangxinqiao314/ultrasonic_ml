# Data structure and classes

How acquisition files become an HDF5 file, what the HDF5 file contains, and which classes read and write it.
The full list of methods of each class is in the [API Reference](api_reference.rst).

## Overview

```text
SQLite files (one per scan or per sweep, written by the ultrasonicTesting acquisition code)
    |
    |  AcousticSQlite              reads the parameters table and the waveform BLOBs of one file
    v
Acoustic<Experiment>Database      sqlite_to_h5(): combines any number of SQLite files into ONE HDF5 file
    |  (AcousticDatabase)          write_<...>(): preprocessing, alignment and analysis, stored in the same file
    v
HDF5 file  ---------------------> Acoustic<Experiment>Viewer (AcousticViewer): interactive dashboard, launch()
    |
    '-- indexed_parameters/time_collected --> PressureDataset.nearest / window_mean (separate instrument file)
```

| Class | Module | Role |
|---|---|---|
| `AcousticSQlite` | `data/sqlite_datasets.py` | One SQLite file: parameters, waveforms, time array. May be modified for alternative input data structures. |
| `AcousticDatabase` | `data/acoustic_datasets.py` | Base class: multi sqlite file to HDF5 build, preprocessing, analysis, plots |
| `AcousticScanDatabase` | `data/acoustic_datasets.py` | 2D scans (single or multi scan) |
| `AcousticsSweepDatabase` | `data/acoustic_datasets.py` | Parameter sweeps (e.g. transducer frequency), shuffled or ordered |
| `AcousticViewer`, `AcousticScanViewer` | `viz/acoustic_viewers.py` | Interactive HoloViz viewers of an HDF5 file |
| `PressureDataset` | `data/pressure_datasets.py` | Pressure logger exports (xlsx) cached in HDF5, matched to acoustic times. General schema should be used for other instruments as well, for ease of use with `AcousticDatabase` objects |

```python
from ultrasonic_ml.data.acoustic_datasets import AcousticsSweepDatabase

db = AcousticsSweepDatabase(parent_folder='<folder>', h5_name='sweep.h5',
                            sqlite_paths=['rig_0_kg.sqlite3', 'rig_50_kg.sqlite3'])
db.sqlite_to_h5()                                # parameters, raw_data, indexed_parameters
db.write_preprocessed_data(apply_filter=True)   # shows the bandpass check and asks to confirm
db.print_schema()
```

## SQLite file structure

Written by the acquisition code, one file per scan or per sweep. Tables, then columns:

```text
DATABASE.sqlite3
|
|-- parameters                  one row: the experiment settings
|   |-- experiment TEXT         'single scan', 'multi scan', 'sweep', ...
|   |-- transducerFrequency, measureTime, measureDelay, samples, waves, voltageRange, ...
|   |-- primaryAxisRange, primaryAxisStep, secondaryAxisRange, secondaryAxisStep   (scans)
|   |-- sweepParams TEXT        dict of swept parameter -> list of values, in run order (sweeps)
|   |-- omega_scaled, dt, f_s   added by AcousticSQlite.initialize_frequency_parameters
|
|-- acoustics                   one row per acquisition
|   |-- voltage_<...> BLOB      one column per waveform channel, e.g. voltage_echo_forward
|   |-- time BLOB               time array (ns)
|   |-- time_collected REAL     Unix time (s), stamped after the acquisition
|   |-- collection_index INTEGER
|   |-- X, Z REAL               scan position (scans only)
```

`AcousticDatabase.print_sqlite_schema(file_index)` prints the full list of a file.

## HDF5 file structure

All SQLite files go into **one** dataset per quantity, of shape `(W, R, *inner, T)`:

| Axis | Meaning |
|---|---|
| `W` | waveform channels (`waveform_labels`). Always axis 0 |
| `R` | records. File *i* contributes a block of `R_i` records, blocks are concatenated |
| `inner` | experiment specific axes that must match between files |
| `T` | time samples (or frequency / lag samples for derived datasets) |

| Experiment | One file | N files |
|---|---|---|
| Scan | `(W, X, Z, T)` (R axis dropped) | `(W, N, X, Z, T)` |
| Sweep | `(W, S_1, T)` | `(W, S_1 + ... + S_N, T)`, `S_i` = sweep points of file *i* |

Groups:

| Group / dataset | Written by | Contents |
|---|---|---|
| `config_metadata` | `setup_parameters` | JSON of the merged parameters (`{'value', 'unit', ...}`), plus `source_files`, `offsets`, `varying_parameters` (differ between files), `swept_parameters` (differ between rows, e.g. sweeps; their `'value'` is only the base value and is tagged `'swept': True`), `alignment` |
| `indexed_parameters/` | `write_indexed_parameters` | One value per record or position: `file_index`, `row_in_file`, `valid`, `time_collected`, `collection_index`, `X`/`Z` (scans), swept values (sweeps), parameters that differ between files |
| `raw_data/` | `sqlite_to_h5` | `waveforms`, `hilbert`. NaN where a file has no data (e.g. an incomplete scan) |
| `preprocessed_data/` | `write_preprocessed_data` | Filtered `waveforms`, `hilbert`. With `align_first_break=True` the channels are shifted to line up their first breaks and cut to a common length. Filter settings, `align_first_break` and `rollbacks` in the attributes |
| `<group>/tof`, `amplitude`, `x_corr`, `fft_data`, `cwt` | `write_tof_data`, ... | Analysis results, in the group they were computed from |

Time and frequency axes are stored as attributes (`time_array` in ns, `freq_array` in Hz) of each dataset.
Datasets are chunked so that reading one trace or one image at a single time sample are both fast.

Example: `print_schema()` of a sweep built from 3 files (4 channels, 50 + 50 + 20 sweep points):

```text
<HDF5 file "sweep.h5" (mode r)>
|--<HDF5 dataset "config_metadata": shape (), type "|O">
|
|--<HDF5 group "/indexed_parameters" (6 members)>
|  |--<HDF5 dataset "collection_index": shape (120,), type "<f8">
|  |--<HDF5 dataset "file_index": shape (120,), type "<i8">
|  |--<HDF5 dataset "row_in_file": shape (120,), type "<i8">
|  |--<HDF5 dataset "time_collected": shape (120,), type "<f8">
|  |--<HDF5 dataset "transducerFrequency": shape (120,), type "<f8">
|  |--<HDF5 dataset "valid": shape (120,), type "|b1">
|
|--<HDF5 group "/preprocessed_data" (3 members)>
|  |--<HDF5 dataset "hilbert": shape (4, 120, 10000), type "<c8">
|  |--<HDF5 dataset "tof": shape (4, 120), type "<f4">
|  |--<HDF5 dataset "waveforms": shape (4, 120, 10000), type "<f4">
|  |  |--'lower_fs_coeff': 0.0004, 'upper_fs_coeff': 0.2, 'filter_order': 3, 'time_array': [0. ... 19998.]
|
|--<HDF5 group "/raw_data" (2 members)>
|  |--<HDF5 dataset "hilbert": shape (4, 120, 10000), type "<c8">
|  |--<HDF5 dataset "waveforms": shape (4, 120, 10000), type "<f4">
```

## Adding an experiment type

A child class of `AcousticDatabase` only describes **one** SQLite file. The base class combines any number of files
(offsets, parameter merging, time alignment, indexed parameters) and provides every `setup_`/`fill_`/`write_` method.

| Hook | Returns | Scan | Sweep |
|---|---|---|---|
| `block_shape(db, parameters)` | `(R_i, *inner)` of one file | `(1, X, Z)` | `(S_i,)` |
| `block_index(row, block)` | `(r_local, *inner_idx)` of one SQLite row | `(0, row % X, row // X)` | `(row,)` |
| `row_parameters(db)` (optional) | per-row values not stored as columns | | swept values from `sweepParams` |
| `ROW_COLUMNS` | SQLite columns copied to `indexed_parameters` | `+ ('X', 'Z')` | default |
| `squeeze_single` | drop R when there is one record | `True` | `False` |

```python
class AcousticRepeatDatabase(AcousticDatabase):
    '''One SQLite file holds P_i repeated pulses. Files are concatenated along R: (W, P_1 + ... + P_N, T).'''

    def block_shape(self, db, parameters): return (len(db),)   # (R_i, *inner)
    def block_index(self, row, block): return (row,)            # (r_local, *inner_idx)
```

Parameters that must be identical in every file are listed in `MUST_MATCH`. Time axis mismatches and channel mismatches
raise by default; pass `on_mismatch='crop'`, `'resample'` or `'intersect'` to resolve them explicitly.

## Viewers

`AcousticViewer` (a `param.Parameterized` class from HoloViz Param) owns the read-only HDF5 handle and byte-bounded caches,
and draws the plots of one position (line plots, scalograms). Datasets are shaped `(W, *position, ...)`; each child viewer
names its position axes in `POSITION` and draws the position plot on top.

| Method | Role |
|---|---|
| `launch(db=..., from_group=...)` | classmethod: opens the file, serves the dashboard, closes the file on exit |
| `open()`, `close()`, `clear_cache()` | file and cache handling |
| `get_trace(name, *position)`, `get_slice(name, s, k)` | cached reads of one trace, or one sample at every position (all channels) |
| `build_line_plot()`, `build_scalogram()` | plots of the selected position; click to choose the sample |
| `build_view()`, `create_dashboard()` | hooks: layout of one dataset, and the whole dashboard (called by `launch`) |

| Viewer | Position | Top plot (click to choose the position) |
|---|---|---|
| `AcousticScanViewer` | `(x, z)` | one spatial image per channel. Expects single-scan shapes `(W, X, Z, ...)` |
| `AcousticSweepViewer` | `(s,)` | value at the selected sample vs a swept parameter, every channel (color) and file (line style). Sorted or in collection order |

```python
from ultrasonic_ml.viz import acoustic_viewers as viz
viz.AcousticSweepViewer.launch(db=database, from_group='preprocessed_data', crop=[0, 1500])
```
