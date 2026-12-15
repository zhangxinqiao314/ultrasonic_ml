'''Interactive HoloViz (panel / holoviews) viewers for the datasets of an `AcousticDatabase` HDF5 file.

Layout of every viewer: a position plot on top (choose the position), line plots or scalograms of the selected
position below (choose the sample). A second tab correlates the selected dataset with an indexed parameter
(e.g. pressure from `AcousticDatabase.match_instrument`)::

    AcousticViewer        (W, *position, samples): file handle, caches, line plots, scalograms, correlation tab, launch
    |-- AcousticScanViewer   position = (x, z): one spatial image per channel on top
    |-- AcousticSweepViewer  position = (s,):   one sweep line plot (all channels) on top
'''
import math
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import spearmanr
from tqdm import tqdm

import param
import panel as pn
import holoviews as hv
from holoviews import streams

from bokeh.models import CustomJS, CustomJSTickFormatter


# Image transforms for complex datasets, selectable from the 'component' dropdown
COMPONENTS = {'abs': np.abs, 'angle': np.angle, 'real': np.real}

# Display order for datasets in the dropdown; anything else found in the group is appended
DATASET_ORDER = ['waveforms', 'hilbert', 'x_corr', 'fft_data', 'cwt', 'tof', 'amplitude']

# indexed_parameters that are bookkeeping, never offered for correlation
SKIP_INDEXED = ('collection_index', 'row_in_file', 'valid', 'file_index')


class RangeColorLink:
    '''Links line plot y ranges to the colour range of the spatial images, in the browser (CustomJS), so zooming a line
    plot (scroll, box, pan, reset) recolours the images instantly without a server round trip.

    Bokeh models are created per browser session, so they are grouped by the session's root model id. The line plot
    hook registers the y range of every channel, the image hook registers the image's colour mapper; whichever runs
    second wires them. Each mapper is tagged with the line plot (spec label) it follows, so changing the component
    (e.g. abs -> angle) switches which plot drives it. On re-render, the image hook re-applies the current range, so a
    new sample or position keeps the zoom.
    '''
    JS = "if (m.tags.length && m.tags[0] === tag && r.start != null && r.end != null) { m.low = r.start; m.high = r.end; }"

    def __init__(self):
        self.sessions = {} # root id -> {'ranges': {(tag, w): range}, 'mappers': {w: mapper}, 'wired': set()}

    def _session(self, plot) -> dict:
        '''The models registered for the browser session of `plot`.'''
        return self.sessions.setdefault(plot.root.ref['id'], dict(ranges={}, mappers={}, wired=set()))

    def line_hook(self, tag: str, separate: bool, vdim_names: list):
        '''HoloViews hook for one line plot: register the y range each channel is drawn on.

        Parameters
        ----------
        tag : str
            Identifies the line plot, e.g. its y label.
        separate : bool
            True if every channel has its own y-axis (multi_y). Channel 0 is on the main axis.
        vdim_names : list
            The value dimension name of each channel; names the extra y range with separate axes.
        '''
        def hook(plot, element):
            session, figure = self._session(plot), plot.state
            for w, name in enumerate(vdim_names):
                session['ranges'][(tag, w)] = figure.extra_y_ranges.get(name, figure.y_range) if separate else figure.y_range
            self._wire(session)
        return hook

    def image_hook(self, w: int, tag):
        '''HoloViews hook for the spatial image of channel w: register its colour mapper and follow the current range.

        Parameters
        ----------
        w : int
            Waveform channel index.
        tag : callable
            Returns the tag of the line plot the image currently follows (depends on the component).
        '''
        def hook(plot, element):
            session, mapper = self._session(plot), plot.handles['color_mapper']
            current = tag()
            mapper.tags = [current]
            session['mappers'][w] = mapper
            rng = session['ranges'].get((current, w))
            if rng is not None and rng.start is not None and rng.end is not None: mapper.update(low=rng.start, high=rng.end)
            self._wire(session)
        return hook

    def _wire(self, session: dict):
        '''Attach the CustomJS callback to every (range, mapper) pair of a session that is not wired yet.'''
        for (tag, w), rng in session['ranges'].items():
            mapper = session['mappers'].get(w)
            if mapper is None or (rng.id, mapper.id) in session['wired']: continue
            callback = CustomJS(args=dict(r=rng, m=mapper, tag=tag), code=self.JS)
            rng.js_on_change('start', callback)
            rng.js_on_change('end', callback)
            session['wired'].add((rng.id, mapper.id))

class LRUCache:
    '''Least-recently-used cache for numpy arrays, bounded by total bytes rather than entry count.

    Byte bounding lets one cache hold many small 1D traces or a few large CWT blocks without tuning per dataset.
    '''

    def __init__(self, max_bytes: int):
        '''Create an empty cache.

        Parameters
        ----------
        max_bytes : int
            Maximum total size (bytes) of the cached arrays.
        '''
        self.max_bytes = int(max_bytes)
        self._data = OrderedDict()
        self.nbytes = 0

    def get(self, key, loader):
        '''Return the cached value for key, calling loader() and storing the result on a miss.

        Parameters
        ----------
        key : Hashable
            Cache key.
        loader : callable
            Called with no arguments on a miss; its result is converted to an array and cached.
        '''
        if key in self._data:
            self._data.move_to_end(key)
            return self._data[key]

        value = np.asarray(loader())
        self._data[key] = value
        self.nbytes += value.nbytes
        while self.nbytes > self.max_bytes and len(self._data) > 1: # always keep the newest entry
            _, old = self._data.popitem(last=False)
            self.nbytes -= old.nbytes
        return value

    def clear(self):
        '''Remove every entry.'''
        self._data.clear()
        self.nbytes = 0


class AcousticViewer(param.Parameterized):
    '''Base viewer: owns the read-only HDF5 handle, the sample axes of every dataset in from_group, the byte-bounded
    caches, and the plots of one position (line plots, scalograms).

    Every dataset in from_group is shaped ``(n_waveforms, *position, ...)``, where the position axes are named by the
    child class in POSITION, e.g. ('x_idx', 'z_idx') for a scan or ('sweep_idx',) for a sweep. By number of axes::

        (W, *position)                     map   (tof, amplitude)
        (W, *position, samples)            trace (waveforms, hilbert, x_corr, fft_data)
        (W, *position, scales, samples)    cwt

    Child classes provide: POSITION and its param.Integer parameters, `_position_label`, `build_view`, `create_dashboard`.
    '''
    POSITION: tuple = ()   # Hook: names of the param.Integer parameters holding the selected position

    dataset = param.Selector(default=None, objects=[])
    component = param.Selector(default='abs', objects=list(COMPONENTS))
    s_idx = param.Integer(default=0) # index into the current dataset's sample axis (after crop)
    k_idx = param.Integer(default=0) # CWT scale index
    corr_key = param.Selector(default=None, objects=[]) # indexed parameter shown in the correlation tab

    # -------------------------------------------------------------------------
    # Magic Methods
    # -------------------------------------------------------------------------

    def __init__(self, db, from_group='preprocessed_data', crop=None, width=600, height=200, max_scalogram_cols=2000,
                 trace_cache_mb=512, slice_cache_mb=256, separate_axes_ratio=5.0, **params):
        '''
        Parameters
        ----------
        db : AcousticDatabase
            Database whose h5 file is viewed.
        from_group : str
            HDF5 group whose datasets are offered in the dropdown.
        crop : list[int], optional
            [start, stop] sample indices kept on frequency axes (fft_data).
        width, height : int
            Data-area (frame) size of every plot, in pixels. Colorbars and legends are drawn outside the frame.
        max_scalogram_cols : int
            Scalograms are max-pooled along time to at most this many columns before display.
        trace_cache_mb, slice_cache_mb : int
            Memory budgets for cached per-position traces and per-sample slices.
        separate_axes_ratio : float | None
            Amplitude/magnitude line plots give each channel its own y-axis when the channels' typical peak
            magnitudes differ by more than this factor (see `_channel_scales`). None to always share one axis.
        '''
        super().__init__(**params)
        self.db = db
        self.from_group = from_group
        self.crop = crop
        self.width, self.height = width, height
        self.max_scalogram_cols = max_scalogram_cols
        self.separate_axes_ratio = separate_axes_ratio
        self.labels = list(db.parameters['waveform_labels'])
        self.palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

        self.h5 = None
        self._is_open = False
        self._traces = LRUCache(trace_cache_mb * 2**20) # key: (name, *position) -> all channels at one position
        self._slices = LRUCache(slice_cache_mb * 2**20) # key: (name, *idx)      -> all channels at one sample
        self._maps = {}                                 # name -> fully loaded map (tof, amplitude)
        self._views = {}                                # view key -> built panel layout
        self._corr_views = {}                           # correlation view key -> built panel layout
        self._profiles = {}                             # (name, key, component, points) -> correlation per sample
        self._line_ranges = {}                          # (name, spec ylabel) -> (y range per channel, separate, vdim names)
        self._taps = []                                 # keep stream references alive
        self.open()

        # indexed parameters with one value per position, offered in the correlation tab
        self.corr_data = self._correlatable_parameters()
        self.param.corr_key.objects = list(self.corr_data)
        if self.corr_data: self.corr_key = next(iter(self.corr_data))
        self.time_collected = self._indexed_flat('time_collected')

        self._clim_titles = {}
        self._scalogram_clim = None # see `scalogram_clim_widgets`

    @property
    def scalogram_clim_widgets(self) -> list[dict]:
        '''Per channel colour range controls of the scalograms (used by `build_scalogram`, shown by `_scalogram_clim_row`).
        Created on first use, so child classes can set `width` (which sizes the boxes) after `AcousticViewer.__init__`.'''
        if self._scalogram_clim is None:
            self._scalogram_clim = [self._clim_widgets(w, lambda w=w: self._pooled_scalogram(self.dataset, *self._position())[0][w], 'scalogram')
                                    for w in range(self.shape[0])]
        return self._scalogram_clim

    def __enter__(self):
        '''Open the HDF5 file and return the viewer.'''
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        '''Close the HDF5 file and clear the caches.'''
        self.close()

    # -------------------------------------------------------------------------
    # Database management
    # -------------------------------------------------------------------------

    def open(self):
        '''Open the HDF5 file read-only and collect the datasets of from_group. No-op if already open.'''
        if self._is_open: return

        # TODO: open with a chunk cache (see AcousticDatabase.open_h5, rdcc_nbytes) so image and trace reads reuse cached chunks
        self.h5 = h5py.File(self.db.h5_name, 'r')
        self._open_datasets()
        self._is_open = True

    def close(self):
        '''Release the datasets, clear the caches and close the HDF5 file. No-op if already closed.'''
        if not self._is_open: return
        self._close_datasets()
        self.clear_cache()
        if self.h5 is not None: self.h5.close()
        self.h5 = None
        self._is_open = False
        print("AcousticViewer closed and cache cleared.")

    def clear_cache(self):
        '''Clear the trace, slice and map caches, the built layouts and the tap streams.'''
        self._traces.clear()
        self._slices.clear()
        self._maps.clear()
        self._views.clear()
        self._corr_views.clear()
        self._profiles.clear()
        self._taps.clear()

    @property
    def n_lead(self) -> int:
        '''Number of leading axes (channel + position) shared by every dataset.'''
        return 1 + len(self.POSITION)

    def _open_datasets(self):
        '''Collect every (n_waveforms, *position, ...) dataset in from_group along with its sample axes.'''
        group = self.h5[self.from_group]
        self.shape = self._find_lead_shape(group)

        group_time = next((d.attrs['time_array'] for d in group.values()
                           if isinstance(d, h5py.Dataset) and 'time_array' in d.attrs), None)
        self.info = {}
        for name, dset in group.items():
            if not isinstance(dset, h5py.Dataset) or dset.shape[:self.n_lead] != self.shape: continue
            self.info[name] = self._describe(name, dset, group_time)

        names = [n for n in DATASET_ORDER if n in self.info] + sorted(n for n in self.info if n not in DATASET_ORDER)
        if not names: raise ValueError(f"No (waveform, {', '.join(self.POSITION)}, ...) datasets found in '{self.from_group}'")
        self.param.dataset.objects = names
        self.dataset = names[0]

    def _close_datasets(self):
        '''Drop the references to the h5py datasets so the file can be closed.'''
        for info in self.info.values(): info['dset'] = None

    def _find_lead_shape(self, group) -> tuple:
        '''Return the leading (n_waveforms, *position) dimensions, taken from the highest-rank dataset in the group.'''
        dsets = [d for d in group.values() if isinstance(d, h5py.Dataset) and d.ndim >= self.n_lead]
        if not dsets: raise ValueError(f"Group '{group.name}' has no datasets with {self.n_lead} leading axes")
        return max(dsets, key=lambda d: d.ndim).shape[:self.n_lead]

    def _describe(self, name, dset, group_time) -> dict:
        '''Build the metadata dict for one dataset: kind, sample axis (display units), crop slice, CWT frequencies.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        dset : h5py.Dataset
            The dataset.
        group_time : np.ndarray | None
            A 'time_array' found on any dataset of the group, used when the dataset has no axis attribute.
        '''
        kind = {self.n_lead: 'map', self.n_lead + 1: 'trace', self.n_lead + 2: 'cwt'}.get(dset.ndim)
        info = dict(dset=dset, kind=kind, complex=np.iscomplexobj(np.empty(0, dset.dtype)),
                    axis=None, axis_label=None, sl=slice(None))
        if kind in (None, 'map'): return info

        n = dset.shape[-1]
        attrs = dset.attrs
        if 'freq_array' in attrs:
            c0, c1 = self.crop if self.crop is not None else (0, n)
            c1 = min(c1, n)
            info.update(axis=attrs['freq_array'][c0:c1] / 1e6, axis_label='Frequency (MHz)', sl=slice(c0, c1),
                        freq_hz=attrs['freq_array'][c0:c1])
        elif 'lags' in attrs:
            dt = np.diff(attrs['time_array'][:2])[0] if 'time_array' in attrs else 1.0
            info.update(axis=attrs['lags'] * dt / 1e3, axis_label='Time lag (us)')
        elif 'time_array' in attrs:
            info.update(axis=attrs['time_array'] / 1e3, axis_label='Time (us)')
        elif group_time is not None and len(group_time) == n:
            info.update(axis=group_time / 1e3, axis_label='Time (us)')
        else:
            info.update(axis=np.arange(n, dtype=float), axis_label='Sample')

        if kind == 'cwt':
            freqs = attrs['freqs_of_interest'] if 'freqs_of_interest' in attrs else np.arange(dset.shape[-2])
            info['cwt_freqs'] = np.asarray(freqs) / 1e6

        stop = info['sl'].stop if info['sl'].stop is not None else n
        if len(info['axis']) != stop - (info['sl'].start or 0): # attribute does not match the data length
            info.update(axis=np.arange(n, dtype=float), axis_label='Sample', sl=slice(None))
        return info

    def _n_samples(self, name=None) -> int:
        '''Length of the sample axis of dataset `name` (default the selected one); 0 for maps.'''
        axis = self.info[name or self.dataset]['axis']
        return 0 if axis is None else len(axis)

    def _on_dataset(self, event):
        '''Keep the sample/scale indices in range for the newly selected dataset.

        Parameters
        ----------
        event : param.parameterized.Event
            The dataset change event.
        '''
        self.s_idx = min(self.s_idx, max(self._n_samples() - 1, 0))
        if self.info[self.dataset]['kind'] == 'cwt':
            self.k_idx = min(self.k_idx, len(self.info[self.dataset]['cwt_freqs']) - 1)

    # -------------------------------------------------------------------------
    # Data Fetchers (all cached; every read returns all channels at once)
    # -------------------------------------------------------------------------

    def get_trace(self, name: str, *position: int) -> np.ndarray:
        '''(n_waveforms, n_samples) trace at one position; for CWT (n_waveforms, n_scales, n_samples).

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        *position : int
            Position indices, e.g. x, z for a scan or s for a sweep.
        '''
        info = self.info[name]
        position = tuple(int(p) for p in position)
        if info['kind'] == 'cwt': return self._traces.get((name, *position), lambda: info['dset'][:, *position, :, info['sl']])
        return self._traces.get((name, *position), lambda: info['dset'][:, *position, info['sl']])

    def get_trace_uncached(self, name: str, *position: int) -> np.ndarray:
        '''Raw read that bypasses the cache, for large blocks only needed once (CWT before pooling).

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        *position : int
            Position indices.
        '''
        info = self.info[name]
        return info['dset'][:, *(int(p) for p in position), :, info['sl']]

    def get_slice(self, name: str, s: int = 0, k: int = 0) -> np.ndarray:
        '''``(n_waveforms, *position)`` values at sample s (and CWT scale k) of every position; whole map for maps.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        s : int, optional
            Sample index along the (cropped) sample axis, by default 0.
        k : int, optional
            CWT scale index, by default 0.
        '''
        info = self.info[name]
        if info['kind'] == 'map':
            if name not in self._maps: self._maps[name] = info['dset'][()]
            return self._maps[name]

        s = (info['sl'].start or 0) + int(s) # crop-relative index -> dataset index
        every_position = (slice(None),) * self.n_lead
        if info['kind'] == 'cwt': return self._slices.get((name, int(k), s), lambda: info['dset'][(*every_position, int(k), s)])
        return self._slices.get((name, s), lambda: info['dset'][(*every_position, s)])

    # -------------------------------------------------------------------------
    # Coordinate helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def nearest(axis: np.ndarray, value: float) -> int:
        '''Index of the axis entry closest to value (axis may be descending).

        Parameters
        ----------
        axis : np.ndarray
            The axis values.
        value : float
            The value to look up.
        '''
        return int(np.argmin(np.abs(np.asarray(axis) - value)))

    def _position(self) -> tuple:
        '''The selected position indices, in POSITION order.'''
        return tuple(getattr(self, p) for p in self.POSITION)

    def _position_label(self) -> str:
        '''Hook: describe the selected position for plot titles, e.g. '(X, Z) = (1, 2) mm'.'''
        return str(self._position())

    @staticmethod
    def _frame_clim(values: np.ndarray) -> tuple:
        '''(min, max) of the finite values, used as the colour range of one frame; (0, 1) if there are none.'''
        finite = np.asarray(values)[np.isfinite(values)]
        if not finite.size: return (0.0, 1.0)
        lo, hi = float(finite.min()), float(finite.max())
        return (lo, hi) if lo < hi else (lo - 0.5, hi + 0.5)

    @staticmethod
    def _robust_ylim(values: np.ndarray):
        '''1-99 percentile limits so a few outliers (e.g. group delay spikes) do not flatten the plot.

        Parameters
        ----------
        values : np.ndarray
            Finite values of all curves.
        '''
        if not values.size: return (None, None)
        lo, hi = np.nanpercentile(values, [1, 99])
        pad = max((hi - lo) * 0.05, 1e-12)
        return (lo - pad, hi + pad)

    # -------------------------------------------------------------------------
    # Click handlers (plot coordinates -> indices)
    # -------------------------------------------------------------------------

    def _tap(self, handler):
        '''Tap stream that calls handler(x, y) on click. Pass it in a DynamicMap's `streams` list (not `source=`);
        a source-linked Tap on an overlay of DynamicMaps never gets attached to the Bokeh plot.

        Parameters
        ----------
        handler : callable
            Called as handler(x, y) with the clicked data coordinates.
        '''
        tap = streams.Tap(x=None, y=None)
        tap.add_subscriber(handler)
        self._taps.append(tap)
        return tap

    def _setter_s(self, name):
        '''Return a tap handler that selects the sample of dataset `name` nearest to the clicked x.'''
        axis = self.info[name]['axis']
        def set_s(x, y):
            '''Select the sample nearest to x.'''
            if x is not None: self.s_idx = self.nearest(axis, x)
        return set_s

    def _setter_sk(self, name):
        '''Return a tap handler that selects the sample (x) and CWT scale (y) of dataset `name`.'''
        axis, n_k = self.info[name]['axis'], len(self.info[name]['cwt_freqs'])
        def set_sk(x, y):
            '''Select the sample nearest to x and the scale index nearest to y.'''
            if x is None or y is None: return
            self.param.update(s_idx=self.nearest(axis, x), k_idx=int(np.clip(round(y), 0, n_k - 1)))
        return set_sk

    # -------------------------------------------------------------------------
    # 1D Line Plots at the selected position
    # -------------------------------------------------------------------------

    def _line_specs(self, name: str) -> list:
        '''Line plots drawn below the position plot for a trace dataset.

        Each spec: ylabel, curves = [(suffix, transform, line_dash)], robust (percentile y-limits).

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        '''
        info = self.info[name]
        if 'freq_hz' in info:
            freq = info['freq_hz']
            return [dict(ylabel='Magnitude (a.u.)', curves=[('', np.abs, 'solid')]),
                    dict(ylabel='Phase (rad)', curves=[('', np.angle, 'solid')]),
                    dict(ylabel='Group delay (us)', robust=True,
                         curves=[('', lambda a: 1e6 * self.db._group_delay(np.angle(a), freq), 'solid')])]
        if info['complex']:
            return [dict(ylabel='Amplitude', curves=[(' real', np.real, 'solid'), (' |h|', np.abs, 'dashed')]),
                    dict(ylabel='Inst. phase (rad)', curves=[('', np.angle, 'solid')])]
        return [dict(ylabel='Amplitude', curves=[('', np.asarray, 'solid')])]

    def _channel_scales(self, name: str, fn, n_positions: int = 16) -> np.ndarray:
        '''Typical peak magnitude of each channel: the median over up to `n_positions` evenly spread positions of
        max |fn(trace)|. Used to decide whether channels need their own y-axes.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        fn : callable
            The curve transform, e.g. np.asarray or np.abs.
        n_positions : int, optional
            Number of positions to sample, by default 16.

        Returns
        -------
        np.ndarray
            One magnitude per channel (NaN if a channel has no data at the sampled positions).
        '''
        shape = self.info[name]['dset'].shape[1:1 + len(self.POSITION)]
        flat = np.unique(np.linspace(0, math.prod(shape) - 1, min(n_positions, math.prod(shape))).astype(int))
        peaks = []
        for i in flat:
            traces = np.abs(fn(self.get_trace(name, *np.unravel_index(i, shape))))
            peaks.append([np.nanmax(t) if np.isfinite(t).any() else np.nan for t in traces])
        with np.errstate(all='ignore'): return np.nanmedian(np.array(peaks, dtype=float), axis=0)

    def _separate_axes(self, name: str, spec: dict) -> bool:
        '''True if this line plot should give each channel its own y-axis: amplitude/magnitude plots (not phase or group
        delay) whose channels' typical peaks (see `_channel_scales`) differ by more than `separate_axes_ratio`.'''
        if self.separate_axes_ratio is None or len(self.labels) < 2: return False
        if not spec['ylabel'].startswith(('Amplitude', 'Magnitude')): return False
        scales = self._channel_scales(name, spec['curves'][-1][1]) # last curve, e.g. |h| for complex data
        scales = scales[np.isfinite(scales) & (scales > 0)]
        return bool(len(scales) > 1 and scales.max() / scales.min() > self.separate_axes_ratio)

    def _line_yranges(self, name: str, spec: dict, n_positions: int = 16) -> list[tuple]:
        '''Fixed y range of each channel's curves, over up to `n_positions` evenly spread positions: min/max with 5 %
        padding, or 1-99 percentiles for robust specs. Fixed ranges (instead of framewise) keep the zoom when clicking.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        spec : dict
            One spec from `_line_specs`.
        n_positions : int, optional
            Number of positions to sample, by default 16.

        Returns
        -------
        list[tuple]
            (lo, hi) per channel, (None, None) if a channel has no finite values.
        '''
        shape = self.info[name]['dset'].shape[1:1 + len(self.POSITION)]
        flat = np.unique(np.linspace(0, math.prod(shape) - 1, min(n_positions, math.prod(shape))).astype(int))
        values = [[] for _ in self.labels]
        for i in flat:
            for w, trace in enumerate(self.get_trace(name, *np.unravel_index(i, shape))):
                for _, fn, _ in spec['curves']:
                    y = np.asarray(fn(trace), dtype=float)
                    values[w].append(y[np.isfinite(y)])
        ranges = []
        for v in values:
            v = np.concatenate(v) if v else np.array([])
            if not v.size: ranges.append((None, None)); continue
            if spec.get('robust'): ranges.append(self._robust_ylim(v)); continue
            lo, hi = float(v.min()), float(v.max())
            pad = max((hi - lo) * 0.05, 1e-12)
            ranges.append((lo - pad, hi + pad))
        return ranges

    def build_line_plot(self, name: str, spec: dict, hooks: list | None = None):
        '''All channels overlaid at the selected position, with a marker at the selected sample; click to select it.
        Channels of very different magnitude get their own y-axis (see `_separate_axes`). The y range of every channel
        is recorded in `_line_ranges`, so other plots (the scan images) can follow it.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        spec : dict
            One spec from `_line_specs`.
        hooks : list | None, optional
            HoloViews hooks for the combined plot, e.g. `RangeColorLink.line_hook`.
        '''
        info = self.info[name]
        axis = info['axis']
        kdim = hv.Dimension('sample', label=info['axis_label'])
        vdim = hv.Dimension(spec['ylabel'].split(' (')[0].replace(' ', '_').replace('.', ''), label=spec['ylabel'])
        separate = self._separate_axes(name, spec)
        # fixed y ranges (not framewise) so zooming survives clicks
        yranges = self._line_yranges(name, spec)
        finite = [r for r in yranges if r[0] is not None]
        vdim = vdim.clone(range=(min(r[0] for r in finite), max(r[1] for r in finite)) if finite else (None, None))
        # one value dimension per channel -> one y-axis per channel with multi_y
        vdims = [vdim.clone(f'{vdim.name}_{w}', label=f"{spec['ylabel']}, {label}", range=yranges[w])
                 for w, label in enumerate(self.labels)] if separate else None
        shared = vdim.range if finite else (None, None)
        self._line_ranges[(name, spec['ylabel'])] = ([yranges[w] if separate else shared for w in range(len(self.labels))],
                                                     separate, [d.name for d in vdims] if separate else [vdim.name] * len(self.labels))

        def render(**position):
            '''Curves of every channel at the selected position.'''
            traces = self.get_trace(name, *(position[p] for p in self.POSITION))
            ys = [[fn(trace) for _, fn, _ in spec['curves']] for trace in traces]
            vd = vdim # a Dimension range survives overlaying, unlike an ylim opt
            curves = []
            for w, trace in enumerate(traces):
                color = self.palette[w % len(self.palette)]
                for (suffix, _, dash), y in zip(spec['curves'], ys[w]):
                    curves.append(hv.Curve((axis, y), kdims=[kdim], vdims=[vdims[w] if separate else vd], label=f"{self.labels[w]}{suffix}")
                                  .opts(color=color, line_dash=dash, alpha=0.8))
            return hv.Overlay(curves).relabel(f"{name}: {spec['ylabel']} at {self._position_label()}")

        curves = hv.DynamicMap(render, streams=[streams.Params(self, list(self.POSITION))])
        # with separate axes the marker is tied to the first channel's axis, otherwise it would add an empty 'y' axis
        marker_kdims = [kdim, vdims[0]] if separate else None
        marker = hv.DynamicMap(lambda s_idx, x=None, y=None: hv.VLine(axis[min(s_idx, len(axis) - 1)], **({'kdims': marker_kdims} if separate else {})).opts(color='red', line_width=2),
                               streams=[streams.Params(self, ['s_idx']), self._tap(self._setter_s(name))])
        # plot-level options must go on the combined overlay; options on the inner Overlay are dropped when combining
        return (curves * marker).opts(legend_position='right', frame_width=self.width, frame_height=self.height,
                                      multi_y=separate, hooks=hooks or []) # not framewise: keep the zoom when clicking

    # -------------------------------------------------------------------------
    # CWT Scalograms at the selected position
    # -------------------------------------------------------------------------

    def _clim_group_width(self) -> int:
        '''Width (px) of one channel's colour range controls: the image width (set by aspect_ratio), at least 300.'''
        return max(self.width, 300)

    def _clim_group(self, widgets: dict):
        '''One channel's colour range controls: its label on top, then Auto, min and max.'''
        return pn.Column(pn.pane.Markdown(f"**{self._clim_titles[id(widgets)]}**", margin=(0, 10)),
                         pn.Row(widgets['auto'], widgets['lo'], widgets['hi']), width=self._clim_group_width(),
                         margin=(0, 20, 0, 0)) # gap to the next channel's group

    def _clim_widgets(self, w: int, current, name: str = '') -> dict:
        '''Colour range controls of channel w: 'auto' checkbox (per-frame min/max) and 'lo'/'hi' limits.
        Unticking 'auto' fills the limits with the range currently shown, so the plot does not jump.

        Parameters
        ----------
        w : int
            Waveform channel index.
        current : callable
            Returns the values currently shown, used to fill the limits.
        name : str, optional
            Prefix of the limit labels, e.g. 'scalogram'.
        '''
        # checkbox + two boxes + their margins (10 px per side each) fill the group
        auto_w, margin = 60, 10
        box = (self._clim_group_width() - auto_w - 6 * margin) // 2
        widgets = dict(auto=pn.widgets.Checkbox(name='Auto', value=True, align='end', width=auto_w, margin=(5, margin)),
                       lo=pn.widgets.FloatInput(name='min', value=0.0, width=box, margin=(5, margin), disabled=True),
                       hi=pn.widgets.FloatInput(name='max', value=1.0, width=box, margin=(5, margin), disabled=True))
        self._clim_titles[id(widgets)] = f'{name} {self.labels[w]}'.strip() # shown above the boxes, not in them

        def on_auto(event):
            '''Enable the limits when auto is off, starting from the current frame's range.'''
            widgets['lo'].disabled = widgets['hi'].disabled = event.new
            if event.new: return
            widgets['lo'].value, widgets['hi'].value = self._frame_clim(current())
        widgets['auto'].param.watch(on_auto, 'value')
        return widgets

    def _scalogram_clim_row(self):
        '''Scalogram colour range controls, only visible while a CWT dataset is selected.'''
        row = pn.Row(*[self._clim_group(c) for c in self.scalogram_clim_widgets])
        row.visible = self.info[self.dataset]['kind'] == 'cwt'
        self.param.watch(lambda e: setattr(row, 'visible', self.info[e.new]['kind'] == 'cwt'), 'dataset')
        return row

    def _pooled_scalogram(self, name: str, *position: int):
        '''``|CWT|`` at one position, max-pooled along time for display. Cached instead of the raw complex block (~100x smaller).

        Parameters
        ----------
        name : str
            CWT dataset name in from_group.
        *position : int
            Position indices.

        Returns
        -------
        tuple[np.ndarray, int]
            The pooled scalogram (n_waveforms, n_scales, n_cols) and the pooling block size (samples per column).
        '''
        n = self._n_samples(name)
        block = max(1, math.ceil(n / self.max_scalogram_cols))
        starts = np.arange(0, n, block)
        position = tuple(int(p) for p in position)
        pooled = self._traces.get((name, 'pooled', *position),
                                  lambda: np.maximum.reduceat(np.abs(self.get_trace_uncached(name, *position)), starts, axis=-1))
        return pooled, block

    def build_scalogram(self, name: str, w: int):
        '''``|CWT|`` of channel w at the selected position: time on X, frequency on Y. Click to select (time, scale).

        Parameters
        ----------
        name : str
            CWT dataset name in from_group.
        w : int
            Waveform channel index.
        '''
        info = self.info[name]
        axis, freqs = info['axis'], info['cwt_freqs']
        dt = axis[1] - axis[0] if len(axis) > 1 else 1.0
        freq_formatter = CustomJSTickFormatter(
            args={'freqs': [float(f) for f in freqs]},
            code="""
                const i = Math.round(tick);
                return i >= 0 && i < freqs.length ? `${freqs[i].toFixed(2)}` : "";
                """ )
        kdims = [hv.Dimension('t', label=info['axis_label']), hv.Dimension('scale', label='Frequency (MHz)')]

        def render(auto=True, lo=0.0, hi=1.0, **position):
            '''Pooled scalogram of channel w at the selected position; colour range (lo, hi) unless `auto`.'''
            pooled, block = self._pooled_scalogram(name, *(position[p] for p in self.POSITION))
            img = pooled[w][::-1] # rows top -> bottom = last scale index -> first
            t0 = axis[0] - dt / 2
            return hv.Image(img, bounds=(t0, -0.5, t0 + img.shape[1] * block * dt, len(freqs) - 0.5),
                            kdims=kdims, vdims=['|cwt|']).opts(
                title=f"{self.labels[w]} scalogram at {self._position_label()}",
                cmap='Viridis', colorbar=True, frame_width=self.width, frame_height=self.height, yformatter=freq_formatter,
                tools=['tap', 'hover'], # colour per frame or manual, axes fixed (keeps the zoom)
                clim=self._frame_clim(img) if auto or lo is None or hi is None or not lo < hi else (lo, hi),
            )

        def cursor(s_idx, k_idx, x=None, y=None):
            '''Crosshair at the selected sample and scale.'''
            style = dict(color='white', line_dash='dashed', line_width=1.5)
            return hv.VLine(axis[min(s_idx, len(axis) - 1)]).opts(**style) * hv.HLine(k_idx).opts(**style)

        clim_streams = [streams.Params(widget, ['value'], rename={'value': key}) for key, widget in self.scalogram_clim_widgets[w].items()]
        image = hv.DynamicMap(render, streams=[streams.Params(self, list(self.POSITION))] + clim_streams)
        plot = image * hv.DynamicMap(cursor, streams=[streams.Params(self, ['s_idx', 'k_idx']), self._tap(self._setter_sk(name))])
        return plot

    # -------------------------------------------------------------------------
    # Correlation with indexed parameters (e.g. matched pressure)
    # -------------------------------------------------------------------------

    def _indexed_flat(self, key: str) -> np.ndarray | None:
        '''indexed_parameters/key flattened to one float per position (P,), or None if missing or not one per position.'''
        ip = self.h5.get('indexed_parameters')
        if ip is None or key not in ip or ip[key].shape != tuple(self.shape[1:]): return None
        return np.asarray(ip[key][()], dtype=float).ravel()

    def _correlatable_parameters(self) -> dict:
        '''Numeric indexed_parameters with one value per position that vary: key -> dict(values (P,), unit, instrument).
        Instrument values (from `AcousticDatabase.match_instrument`) come first, their _dt/_n/_std helpers after them.'''
        ip = self.h5.get('indexed_parameters')
        if ip is None: return {}
        found = {}
        for key, dset in ip.items():
            if key in SKIP_INDEXED or not isinstance(dset, h5py.Dataset) or not np.issubdtype(dset.dtype, np.number): continue
            values = self._indexed_flat(key)
            if values is None or np.isfinite(values).sum() < 3 or np.nanmin(values) == np.nanmax(values): continue
            found[key] = dict(values=values, unit=str(dset.attrs.get('unit', '')), instrument=dset.attrs.get('source') == 'instrument')
        main = lambda k: found[k]['instrument'] and not k.endswith(('_dt', '_n', '_std'))
        return {k: found[k] for k in sorted(found, key=lambda k: (not main(k), not found[k]['instrument'], k))}

    def _corr_label(self, key: str) -> str:
        '''Axis label of an indexed parameter, with its unit if it has one.'''
        unit = self.corr_data[key]['unit']
        return f'{key} ({unit})' if unit else key

    def _corr_points(self) -> np.ndarray:
        '''Hook: flat position indices used for correlation. All positions by default.'''
        return np.arange(math.prod(self.shape[1:]))

    def _corr_color(self):
        '''Hook: (label, (P,) values) to colour the scatter points by, or None for one colour per channel.'''
        return None

    def _flat_position(self) -> int:
        '''The selected position as a flat index into the position axes.'''
        return int(np.ravel_multi_index(self._position(), self.shape[1:]))

    def _set_flat_position(self, p: int):
        '''Select the position with flat index p.'''
        self.param.update(**{k: int(i) for k, i in zip(self.POSITION, np.unravel_index(int(p), self.shape[1:]))})

    def _position_values(self, name: str, s_idx: int, k_idx: int, component: str) -> np.ndarray:
        '''(W, P) values at the selected sample (and CWT scale) of every position; the component for complex data.'''
        info = self.info[name]
        if info['axis'] is not None: s_idx = min(s_idx, len(info['axis']) - 1) # s_idx may belong to another dataset
        values = self.get_slice(name, s_idx, k_idx)
        if info['complex']: values = COMPONENTS[component](values)
        return np.asarray(values, dtype=float).reshape(values.shape[0], -1)

    @staticmethod
    def _corr_stats(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
        '''Pearson r, Spearman rho and the number of points where both x and y are finite (NaN if fewer than 3 or constant).'''
        ok = np.isfinite(x) & np.isfinite(y)
        n = int(ok.sum())
        if n < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0: return np.nan, np.nan, n
        return float(np.corrcoef(x[ok], y[ok])[0, 1]), float(spearmanr(x[ok], y[ok]).statistic), n

    def _sample_title(self, name: str, s_idx: int, k_idx: int) -> str:
        '''Title suffix describing the selected sample (and CWT frequency) of dataset `name`, empty for maps.'''
        info = self.info[name]
        text = f" | {info['cwt_freqs'][k_idx]:.2f} MHz" if info['kind'] == 'cwt' else ''
        if info['kind'] != 'map': text += f" | {info['axis_label']} = {info['axis'][min(s_idx, len(info['axis']) - 1)]:.3f}"
        return text

    def _watched(self, name: str) -> list:
        '''Parameters that change what a plot of dataset `name` shows at one sample.'''
        info = self.info[name]
        watched = {'trace': ['s_idx'], 'cwt': ['s_idx', 'k_idx'], 'map': []}[info['kind']]
        return watched + ['component'] if info['complex'] else watched

    def build_corr_scatter(self, name: str, key: str, w: int):
        '''Scatter of channel w's value at the selected sample against indexed parameter `key`, one point per position,
        with Pearson r and Spearman rho in the title. The selected position is marked; click a point to select it.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        key : str
            Indexed parameter, a key of `corr_data`.
        w : int
            Waveform channel index.
        '''
        info = self.info[name]
        x_all, points, color = self.corr_data[key]['values'], self._corr_points(), self._corr_color()
        kdim = hv.Dimension('corr', label=self._corr_label(key))

        def ylabel(component):
            return f"{name} ({component})" if info['complex'] else name

        def render(s_idx=0, k_idx=0, component='abs'):
            '''All positions at the selected sample.'''
            y = self._position_values(name, s_idx, k_idx, component)[w][points]
            r, rho, n = self._corr_stats(x_all[points], y)
            data = {'corr': x_all[points], 'value': y, 'position': points}
            vdims = [hv.Dimension('value', label=ylabel(component)), 'position']
            if color is not None: data['c'], vdims = color[1][points], vdims + [hv.Dimension('c', label=color[0])]
            scatter = hv.Scatter(data, kdims=[kdim], vdims=vdims).opts(
                title=f"{self.labels[w]}: r = {r:.2f}, ρ = {rho:.2f} (n = {n}){self._sample_title(name, s_idx, k_idx)}",
                size=6, tools=['hover', 'tap'], framewise=True)
            if color is not None: return scatter.opts(color='c', cmap='viridis', colorbar=True, clabel=color[0])
            return scatter.opts(color=self.palette[w % len(self.palette)])

        def on_tap(x, y):
            '''Select the position of the point nearest to the click (distances scaled by each axis' span).'''
            if x is None or y is None: return
            ys = self._position_values(name, self.s_idx, self.k_idx, self.component)[w][points]
            xs = x_all[points]
            span = lambda a: (np.nanmax(a) - np.nanmin(a)) or 1.0
            with np.errstate(invalid='ignore'): distance = ((xs - x) / span(xs))**2 + ((ys - y) / span(ys))**2
            if np.isfinite(distance).any(): self._set_flat_position(points[np.nanargmin(distance)])

        def marker(x=None, y=None, **params):
            '''Cross on the selected position's point.'''
            p = self._flat_position()
            yv = self._position_values(name, params.get('s_idx', 0), params.get('k_idx', 0), params.get('component', 'abs'))[w][p]
            return hv.Scatter([(x_all[p], yv)], kdims=[kdim], vdims=[hv.Dimension('value', label=ylabel(params.get('component', 'abs')))]).opts(
                marker='cross', size=16, color='red', line_width=2)

        watched = self._watched(name)
        scatter = hv.DynamicMap(render, streams=[streams.Params(self, watched)] if watched else [])
        selected = hv.DynamicMap(marker, streams=[streams.Params(self, list(self.POSITION) + watched), self._tap(on_tap)])
        size = max(self.height, 250)
        return (scatter * selected).opts(frame_width=int(size * 1.3), frame_height=size, framewise=True)

    def corr_profile(self, name: str, key: str, component: str) -> np.ndarray | None:
        '''Pearson correlation of every sample with indexed parameter `key`, over the positions in `_corr_points`.

        The dataset is read once in blocks along the first position axis, accumulating per sample the sums
        n, Σd, Σd², Σx, Σx², Σdx over positions where both d and x are finite; then
        r = (nΣdx - ΣdΣx) / sqrt((nΣd² - (Σd)²)(nΣx² - (Σx)²)). Memory is ~6 arrays of the sample shape, whatever
        the dataset size. Cached per (dataset, key, component, points).

        Parameters
        ----------
        name : str
            Trace or CWT dataset name in from_group.
        key : str
            Indexed parameter, a key of `corr_data`.
        component : str
            Component of complex data; 'angle' is not supported (Pearson is not valid for wrapped phase).

        Returns
        -------
        np.ndarray | None
            (W, T) for traces, (W, K, T) for CWT; NaN where fewer than 3 positions. None for maps and phase.
        '''
        info = self.info[name]
        if info['kind'] == 'map' or (info['complex'] and component == 'angle'): return None
        points = self._corr_points()
        cache_key = (name, key, component if info['complex'] else None, points.tobytes())
        if cache_key in self._profiles: return self._profiles[cache_key]

        position_shape = tuple(self.shape[1:])
        x = np.full(math.prod(position_shape), np.nan)
        x[points] = self.corr_data[key]['values'][points]
        x = (x - np.nanmean(x)).reshape(position_shape) # centred, for precision

        dset, n_w = info['dset'], self.shape[0]
        tail = dset.shape[self.n_lead:-1] + (self._n_samples(name),) # (T,) or (K, T) after crop
        sums = {k: np.zeros((n_w, *tail)) for k in ('n', 'd', 'dd', 'x', 'xx', 'dx')}
        row_bytes = dset.dtype.itemsize * n_w * math.prod(position_shape[1:]) * math.prod(dset.shape[self.n_lead:])
        step = max(1, int(64 * 2**20 // row_bytes)) # ~64 MB per block
        rest = (slice(None),) * (len(position_shape) - 1 + len(tail) - 1)
        for i in tqdm(range(0, position_shape[0], step), desc=f'Correlating {name} with {key}'):
            d = dset[(slice(None), slice(i, i + step), *rest, info['sl'])]
            if info['complex']: d = COMPONENTS[component](d)
            d = np.asarray(d, dtype=float).reshape(n_w, -1, *tail)
            xb = x[i:i + step].reshape(1, -1, *([1] * len(tail)))
            ok = np.isfinite(d) & np.isfinite(xb)
            d0, x0 = np.where(ok, d, 0.0), np.where(ok, xb, 0.0)
            for k, v in (('n', ok), ('d', d0), ('dd', d0 * d0), ('x', x0), ('xx', x0 * x0), ('dx', d0 * x0)): sums[k] += v.sum(axis=1)

        n = sums['n']
        with np.errstate(all='ignore'):
            r = (n * sums['dx'] - sums['d'] * sums['x']) / np.sqrt((n * sums['dd'] - sums['d']**2) * (n * sums['xx'] - sums['x']**2))
        r[n < 3] = np.nan
        self._profiles[cache_key] = r
        return r

    def build_corr_profile(self, name: str, key: str):
        '''Correlation with `key` at every sample of a trace dataset, one line per channel, with a marker at the selected
        sample; click to select it. Shows which part of the waveform (or which frequency) responds to `key`.

        Parameters
        ----------
        name : str
            Trace dataset name in from_group.
        key : str
            Indexed parameter, a key of `corr_data`.
        '''
        info = self.info[name]
        axis = info['axis']
        kdim = hv.Dimension('sample', label=info['axis_label'])
        vdim = hv.Dimension('r', label=f'Pearson r with {key}', range=(-1.05, 1.05))

        def render(component='abs'):
            '''r against the sample axis, all channels.'''
            profile = self.corr_profile(name, key, component)
            if profile is None:
                return hv.Curve([], kdims=[kdim], vdims=[vdim]).relabel('Correlation not available for the phase component')
            curves = [hv.Curve((axis, profile[w]), kdims=[kdim], vdims=[vdim], label=self.labels[w])
                      .opts(color=self.palette[w % len(self.palette)]) for w in range(len(profile))]
            return hv.Overlay(curves + [hv.HLine(0).opts(color='gray', line_width=1)]).relabel(f'Correlation of {name} with {key} at each sample')

        curves = hv.DynamicMap(render, streams=[streams.Params(self, ['component'])] if info['complex'] else [])
        marker = hv.DynamicMap(lambda s_idx, x=None, y=None: hv.VLine(axis[min(s_idx, len(axis) - 1)]).opts(color='red', line_width=2),
                               streams=[streams.Params(self, ['s_idx']), self._tap(self._setter_s(name))])
        return (curves * marker).opts(legend_position='right', frame_width=self.width, frame_height=self.height)

    def build_corr_cwt(self, name: str, key: str, w: int):
        '''Correlation with `key` at every (time, scale) of channel w's CWT, as an image (mean-pooled along time like the
        scalograms), with a crosshair at the selected sample and scale; click to select them.

        Parameters
        ----------
        name : str
            CWT dataset name in from_group.
        key : str
            Indexed parameter, a key of `corr_data`.
        w : int
            Waveform channel index.
        '''
        info = self.info[name]
        axis, freqs = info['axis'], info['cwt_freqs']
        dt = axis[1] - axis[0] if len(axis) > 1 else 1.0
        block = max(1, math.ceil(len(axis) / self.max_scalogram_cols))
        kdims = [hv.Dimension('t', label=info['axis_label']), hv.Dimension('scale', label='Frequency (MHz)')]
        freq_formatter = CustomJSTickFormatter(args={'freqs': [float(f) for f in freqs]},
                                               code="const i = Math.round(tick); return i >= 0 && i < freqs.length ? `${freqs[i].toFixed(2)}` : '';")

        def render(component='abs'):
            '''r over (scale, time) of channel w.'''
            profile = self.corr_profile(name, key, component)
            if profile is None: img = np.full((len(freqs), 1), np.nan)
            else:
                starts = np.arange(0, profile.shape[-1], block)
                counts = np.diff(np.r_[starts, profile.shape[-1]])
                with np.errstate(invalid='ignore'): img = np.add.reduceat(np.nan_to_num(profile[w]), starts, axis=-1) / counts
            t0 = axis[0] - dt / 2
            return hv.Image(img[::-1], bounds=(t0, -0.5, t0 + img.shape[1] * block * dt, len(freqs) - 0.5), kdims=kdims, vdims=['r']).opts(
                title=f"{self.labels[w]}: correlation with {key}", cmap='RdBu_r', clim=(-1, 1), colorbar=True,
                frame_width=self.width, frame_height=self.height, yformatter=freq_formatter, tools=['tap', 'hover'])

        def cursor(s_idx, k_idx, x=None, y=None):
            '''Crosshair at the selected sample and scale.'''
            style = dict(color='black', line_dash='dashed', line_width=1.5)
            return hv.VLine(axis[min(s_idx, len(axis) - 1)]).opts(**style) * hv.HLine(k_idx).opts(**style)

        image = hv.DynamicMap(render, streams=[streams.Params(self, ['component'])] if info['complex'] else [])
        return image * hv.DynamicMap(cursor, streams=[streams.Params(self, ['s_idx', 'k_idx']), self._tap(self._setter_sk(name))])

    def build_corr_time(self, name: str, key: str):
        '''Every channel's value at the selected sample and `key` against collection time, on two y-axes, to spot drift or
        an offset between the instrument and acoustic clocks.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        key : str
            Indexed parameter, a key of `corr_data`.
        '''
        points = self._corr_points()
        points = points[np.isfinite(self.time_collected[points])]
        points = points[np.argsort(self.time_collected[points], kind='stable')]
        t = self.time_collected[points] - self.time_collected[points][0]
        kdim = hv.Dimension('t', label='Time since first record (s)')
        other = hv.Dimension('corr', label=self._corr_label(key))

        def render(s_idx=0, k_idx=0, component='abs'):
            '''Dataset value (left axis) and key (right axis) in collection order.'''
            values = self._position_values(name, s_idx, k_idx, component)[:, points]
            vdim = hv.Dimension('value', label=f"{name} ({component})" if self.info[name]['complex'] else name)
            curves = [hv.Curve((t, values[w]), kdims=[kdim], vdims=[vdim], label=self.labels[w]).opts(color=self.palette[w % len(self.palette)])
                      for w in range(len(values))]
            curves.append(hv.Curve((t, self.corr_data[key]['values'][points]), kdims=[kdim], vdims=[other], label=key)
                          .opts(color='black', line_dash='dashed'))
            return hv.Overlay(curves).relabel(f"{name} and {key} over time{self._sample_title(name, s_idx, k_idx)}")

        watched = self._watched(name)
        return hv.DynamicMap(render, streams=[streams.Params(self, watched)] if watched else []).opts(
            multi_y=True, legend_position='right', frame_width=self.width, frame_height=self.height, framewise=True)

    def build_corr_view(self, name: str, key: str | None):
        '''Correlation tab for one dataset and indexed parameter: scatters (one per channel), correlation per sample
        (traces) or per (time, scale) (CWT), and the time view.'''
        if key is None:
            return pn.pane.Markdown('No indexed parameter with one value per position to correlate with. '
                                    'Match an instrument first, e.g. `database.match_instrument(pressure_dataset, window=1.0)`.')
        kind = self.info[name]['kind']
        parts = [pn.Row(*[self.build_corr_scatter(name, key, w) for w in range(self.shape[0])])]
        if kind == 'trace': parts.append(self.build_corr_profile(name, key))
        elif kind == 'cwt': parts.append(pn.Column(*[self.build_corr_cwt(name, key, w) for w in range(self.shape[0])]))
        if self.time_collected is not None and key != 'time_collected': parts.append(self.build_corr_time(name, key))
        return pn.Column(*parts)

    def _corr_view_key(self):
        '''Key of the built correlation layout cache.'''
        return (self._view_key(), self.corr_key)

    def corr_view(self):
        '''Current correlation layout; built on first selection and reused afterwards. Child classes wrap it with @param.depends.'''
        key = self._corr_view_key()
        if key not in self._corr_views: self._corr_views[key] = self.build_corr_view(self.dataset, self.corr_key)
        return self._corr_views[key]

    def _corr_widget(self):
        '''Dropdown for the indexed parameter of the correlation tab, hidden when there is none.'''
        widget = pn.widgets.Select.from_param(self.param.corr_key, name='Correlate with')
        widget.visible = bool(self.corr_data)
        return widget

    def _tabs(self):
        '''Data and Correlation tabs. dynamic: a tab is only rendered when shown, so correlations are computed on demand.'''
        return pn.Tabs(('Data', self.view), ('Correlation', self.corr_view), dynamic=True)

    # -------------------------------------------------------------------------
    # Dashboard
    # -------------------------------------------------------------------------

    def build_view(self, name: str): raise NotImplementedError # Hook: the layout of one dataset

    def _view_key(self):
        '''Hook: key of the built layout cache; extend it with parameters that change the layout.'''
        return self.dataset

    def view(self):
        '''Current layout; built on first selection and reused afterwards. Child classes wrap it with @param.depends.'''
        key = self._view_key()
        if key not in self._views: self._views[key] = self.build_view(self.dataset)
        return self._views[key]

    def _component_widget(self):
        '''Dropdown for the component of complex datasets, only visible while a complex dataset is selected.'''
        widget = pn.widgets.Select.from_param(self.param.component, name='Component')
        widget.visible = self.info[self.dataset]['complex']
        self.param.watch(lambda e: setattr(widget, 'visible', self.info[e.new]['complex']), 'dataset')
        return widget

    def create_dashboard(self): raise NotImplementedError # Hook: assemble the panels, called by `launch`

    #TODO: how to handle multiple devices tryign to open port on remote?
    @classmethod
    def launch(cls, port=5006, show=None, websocket_origin='*', **kwargs):
        '''Serve the dashboard on a Bokeh server until Enter is pressed.

        Clicks are handled in Python, so the browser must hold a live websocket to this server. On a remote
        machine (SSH / VS Code Remote), forward `port` to your computer (VS Code: Ports tab -> Forward a Port)
        and open http://localhost:<port> locally.

        Parameters
        ----------
        port : int
            Fixed port to serve on (0 = random). A fixed port is easier to forward.
        show : bool, optional
            Open a browser on this machine. Defaults to True only when a display is available.
        websocket_origin : str | list[str]
            Allowed browser origins. '*' accepts a forwarded port whose local number differs from `port`.
        kwargs
            Passed to the viewer constructor.
        '''
        import os
        if show is None: show = bool(os.environ.get('DISPLAY')) and not os.environ.get('SSH_CONNECTION')
        with cls(**kwargs) as visualizer:
            server = pn.serve( visualizer.create_dashboard(), port=port, address='localhost', show=show,
                               websocket_origin=websocket_origin, threaded=True, verbose=False )
            print(f"Viewer running at http://localhost:{port}  (remote: forward port {port}, then open that URL locally)")
            try: input("Use the viewer, then press Enter here to close it...")
            finally: server.stop()


class AcousticScanViewer(AcousticViewer):
    '''Interactive scan viewer for any dataset in from_group, shaped (W, X, Z, ...).

    Layout per dataset kind:
        trace (waveforms, hilbert, x_corr, fft_data): spatial images (one per channel) on top, line plots below
        map   (tof, amplitude):                        spatial images only
        cwt:                                           spatial images in the left column, scalograms in the right

    Click an image to choose (x, z); click a line plot or scalogram to choose the sample (and CWT scale).
    Built layouts are cached per dataset, so switching back in the dropdown is instant.
    TODO: multi-file scans are shaped (W, n_scans, X, Z, ...). Add a scan selector that slices [:, scan] first.
    '''
    POSITION = ('x_idx', 'z_idx')
    x_idx = param.Integer(default=0)
    z_idx = param.Integer(default=0)

    # -------------------------------------------------------------------------
    # Magic Methods
    # -------------------------------------------------------------------------

    def __init__(self, db, from_group='preprocessed_data', aspect_ratio=10, crop=None, max_scalogram_cols=2000,
                 transducer_diameter: float = 0.0, **params):
        '''
        Parameters
        ----------
        db : AcousticDatabase
            Database whose h5 file is viewed.
        from_group : str
            HDF5 group whose datasets are offered in the dropdown.
        aspect_ratio : int
            Pixels per grid point for the spatial images; line plots use the same width.
        crop : list[int], optional
            [start, stop] sample indices kept on frequency axes (fft_data).
        max_scalogram_cols : int
            Scalograms are max-pooled along time to at most this many columns before display.
        transducer_diameter : float
            Transducer diameter (mm), drawn as an empty circle around the selected position. By default 0 (cross only).
        **params : dict
            Passed to `AcousticViewer.__init__` (e.g. trace_cache_mb, slice_cache_mb) and param.Parameterized.
        '''
        super().__init__(db, from_group=from_group, crop=crop, max_scalogram_cols=max_scalogram_cols, **params)
        self.aspect_ratio = aspect_ratio
        self.transducer_diameter = float(transducer_diameter)
        self.x_axis, self.z_axis = self._spatial_axes()
        self.width = self.shape[1] * aspect_ratio            # data-area (frame) size shared by every plot, so images and
        self.height = max(self.shape[2] * aspect_ratio, 200) # line plots line up

        self.x_idx, self.z_idx = self.shape[1] // 2, self.shape[2] // 2
        self.s_idx = self._n_samples() // 2
        self.param.watch(self._on_dataset, 'dataset')
        # trace datasets: the spatial images' colour range follows the line plot's y-axis, in the browser
        self.color_link = RangeColorLink()
        # cwt and map datasets (no line plot): per channel colour ranges of the spatial images (scalograms: see the base class)
        self.clim_widgets = [self._clim_widgets(w, lambda w=w: self._image_grid(self.dataset, w, self.s_idx, self.k_idx, self.component))
                             for w in range(self.shape[0])]

    # -------------------------------------------------------------------------
    # Coordinate helpers
    # -------------------------------------------------------------------------

    def _spatial_axes(self) -> tuple:
        '''Physical X and Z coordinates (mm) for each grid index.

        Uses the unique values of indexed_parameters/X and Z, so it does not depend on how those arrays were reshaped.
        Direction comes from collection_index 0, which is always grid index (0, 0).
        Falls back to integer indices if the parameters are missing or do not match the grid.
        '''
        nx, nz = self.shape[1:3]
        try:
            ip = self.h5['indexed_parameters']
            X, Z, C = ip['X'][()], ip['Z'][()], ip['collection_index'][()]
            origin = np.argmin(C)
            axes = []
            for values, n in ((X, nx), (Z, nz)):
                axis = np.unique(values).astype(float)
                if len(axis) != n: raise ValueError
                if n > 1 and values.flat[origin] == axis[-1]: axis = axis[::-1]
                axes.append(axis)
            return tuple(axes)
        except (KeyError, ValueError):
            return np.arange(nx, dtype=float), np.arange(nz, dtype=float)

    def _position_label(self) -> str:
        '''The selected (X, Z) in mm, for plot titles.'''
        return f"(X, Z) = ({self.x_axis[self.x_idx]:g}, {self.z_axis[self.z_idx]:g}) mm"

    @staticmethod
    def _bounds(axis: np.ndarray) -> tuple:
        '''(min, max) edges of pixels centred on a regularly spaced axis.'''
        step = abs(axis[1] - axis[0]) if len(axis) > 1 else 1.0
        return axis.min() - step / 2, axis.max() + step / 2

    def _orient(self, grid: np.ndarray) -> np.ndarray:
        '''Turn an (n_x, n_z) grid into an hv.Image array: rows = z from top (max) to bottom, columns = x ascending.'''
        img = grid.T
        if len(self.z_axis) > 1 and self.z_axis[0] < self.z_axis[-1]: img = img[::-1]
        if len(self.x_axis) > 1 and self.x_axis[0] > self.x_axis[-1]: img = img[:, ::-1]
        return img

    def _set_xz(self, x, y):
        '''Tap handler for the spatial images: select the grid point nearest to the click (x, y in mm).'''
        if x is None or y is None: return
        self.param.update(x_idx=self.nearest(self.x_axis, x), z_idx=self.nearest(self.z_axis, y))

    # -------------------------------------------------------------------------
    # 2D Spatial Images
    # -------------------------------------------------------------------------

    def _crosshair(self, on_tap):
        '''Cross at the selected (x, z), inside an empty circle of the transducer diameter (if > 0); separate DynamicMap
        so moving it never re-renders the image.
        Also carries the plot's Tap stream, so a click only re-renders this cheap layer.

        Parameters
        ----------
        on_tap : callable
            Tap handler, called as on_tap(x, y).
        '''
        def render(x_idx, z_idx, x=None, y=None):
            '''Draw the cross (and transducer circle) at the selected grid point.'''
            x, z = self.x_axis[x_idx], self.z_axis[z_idx]
            marker = hv.Points([(x, z)]).opts(marker='cross', size=14, color='white', line_width=2)
            circle = hv.Ellipse(x, z, self.transducer_diameter).opts(color='white', line_width=1.5) # spec = diameter (mm)
            return circle * marker
        return hv.DynamicMap(render, streams=[streams.Params(self, ['x_idx', 'z_idx']), self._tap(on_tap)])

    def _image_grid(self, name: str, w: int, s_idx: int, k_idx: int, component: str) -> np.ndarray:
        '''The (n_x, n_z) values of channel w shown in the spatial image, using the selected component for complex data.'''
        info = self.info[name]
        if info['axis'] is not None: s_idx = min(s_idx, len(info['axis']) - 1) # s_idx may belong to another dataset
        grid = self.get_slice(name, s_idx, k_idx)[w]
        return COMPONENTS[component](grid) if info['complex'] else grid

    def _linked_spec(self, name: str, component: str) -> dict:
        '''The line plot spec whose y-axis colours the spatial images: the phase plot for the angle component,
        otherwise the amplitude/magnitude plot.'''
        specs = self._line_specs(name)
        return specs[1] if self.info[name]['complex'] and component == 'angle' and len(specs) > 1 else specs[0]

    def build_spatial_image(self, name: str, w: int, linked: bool = False):
        '''Spatial image of channel w for dataset name, with crosshair; click to select (x, z).

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        w : int
            Waveform channel index.
        linked : bool, optional
            True: the colour range follows channel w's y range in the line plot (see `RangeColorLink`); build the line
            plots first. False (default): per-frame min/max, or the Auto/min/max boxes.
        '''
        info = self.info[name]
        x0, x1 = self._bounds(self.x_axis)
        z0, z1 = self._bounds(self.z_axis)
        kdims = [hv.Dimension('x', label='X (mm)'), hv.Dimension('z', label='Z (mm)')]

        def render(s_idx=0, k_idx=0, component='abs', auto=True, lo=0.0, hi=1.0):
            '''Image at the selected sample (and scale), using the selected component for complex data. The colour
            range is the line plot's y range when linked (the browser then follows its zoom), else the frame's
            min/max when `auto`, else (lo, hi).'''
            if info['axis'] is not None: s_idx = min(s_idx, len(info['axis']) - 1) # s_idx may belong to another dataset
            grid = self._image_grid(name, w, s_idx, k_idx, component)
            if linked:
                lo, hi = self._line_ranges[(name, self._linked_spec(name, component)['ylabel'])][0][w]
                clim = (lo, hi) if lo is not None and hi is not None and lo < hi else self._frame_clim(grid)
            else: clim = self._frame_clim(grid) if auto or lo is None or hi is None or not lo < hi else (lo, hi)
            title = f"{self.labels[w]} {name}"
            if info['kind'] == 'cwt': title += f" | {info['cwt_freqs'][k_idx]:.2f} MHz"
            if info['kind'] != 'map': title += f" | {info['axis_label']} = {info['axis'][s_idx]:.3f}"
            return hv.Image(self._orient(grid), bounds=(x0, z0, x1, z1), kdims=kdims, vdims=[name]).opts(
                title=title, cmap='twilight' if info['complex'] and component == 'angle' else 'Viridis',
                colorbar=True, frame_width=self.width, frame_height=self.height, tools=['tap', 'hover'],
                clim=clim, # colour per frame, axes fixed (not framewise, keeps the zoom)
                hooks=[self.color_link.image_hook(w, lambda: self._linked_spec(name, self.component)['ylabel'])] if linked else [],
            )

        watched = self._watched(name)
        clim_streams = [] if linked else [streams.Params(widget, ['value'], rename={'value': key}) for key, widget in self.clim_widgets[w].items()]
        image = hv.DynamicMap(render, streams=([streams.Params(self, watched)] if watched else []) + clim_streams) # lazy: styled only once a backend is loaded
        plot = image * self._crosshair(self._set_xz)
        return plot

    # -------------------------------------------------------------------------
    # Dashboard
    # -------------------------------------------------------------------------

    def build_view(self, name: str):
        '''Assemble the layout for one dataset: line plots (or scalograms for CWT) on the left / images on the right,
        images only for 2D maps.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        '''
        kind = self.info[name]['kind']
        if kind in ('cwt', 'map'):
            images = pn.Column(*[self.build_spatial_image(name, w) for w in range(self.shape[0])])
            if kind == 'map': return images  # 2D maps: images only
            return pn.Row(pn.Column(*[self.build_scalogram(name, w) for w in range(self.shape[0])]), images)

        # trace: line plots first (they record their y ranges), then images whose colour range follows them
        lines = []
        for spec in self._line_specs(name):
            plot = self.build_line_plot(name, spec)
            _, separate, vdim_names = self._line_ranges[(name, spec['ylabel'])]
            lines.append(plot.opts(hooks=[self.color_link.line_hook(spec['ylabel'], separate, vdim_names)]))
        images = pn.Column(*[self.build_spatial_image(name, w, linked=True) for w in range(self.shape[0])])
        return pn.Row(pn.Column(*lines), images)

    @param.depends('dataset')
    def view(self):
        '''Current dataset's layout; built on first selection and reused afterwards.'''
        return super().view()

    @param.depends('dataset', 'corr_key')
    def corr_view(self):
        '''Current correlation layout; built on first selection and reused afterwards.'''
        return super().corr_view()

    def _image_clim_row(self):
        '''Spatial image colour range controls, only visible for CWT and map datasets (trace datasets follow the line plot).'''
        row = pn.Row(*[self._clim_group(c) for c in self.clim_widgets])
        row.visible = self.info[self.dataset]['kind'] in ('cwt', 'map')
        self.param.watch(lambda e: setattr(row, 'visible', self.info[e.new]['kind'] in ('cwt', 'map')), 'dataset')
        return row

    @param.depends('dataset', 'x_idx', 'z_idx', 's_idx', 'k_idx')
    def readout(self):
        '''Markdown line showing the selected X, Z, sample (index and value) and CWT frequency.'''
        info = self.info[self.dataset]
        text = (f"**X** = {self.x_axis[self.x_idx]:g} mm [{self.x_idx}] &nbsp;|&nbsp; "
                f"**Z** = {self.z_axis[self.z_idx]:g} mm [{self.z_idx}]")
        if info['axis'] is not None:
            s_idx = min(self.s_idx, len(info['axis']) - 1) # s_idx may belong to another dataset
            text += f" &nbsp;|&nbsp; **{info['axis_label']}** = {info['axis'][s_idx]:.3f} [{s_idx}]"
        if info['kind'] == 'cwt': text += f" &nbsp;|&nbsp; **CWT freq** = {info['cwt_freqs'][self.k_idx]:.2f} MHz"
        return pn.pane.Markdown(text)

    def create_dashboard(self):
        """Assembles dynamically computed items into an integrated control dashboard."""
        dataset_widget = pn.widgets.Select.from_param(self.param.dataset, name='Dataset')
        return pn.Column(
            pn.pane.Markdown(f"## 📊 Scanned waveform visualization: `{self.from_group}` ({self.shape[0]} channels)"),
            pn.pane.Markdown("*Click an image to move the crosshair. Click a line plot or scalogram to select the sample. "
                             "Zoom a line plot's y-axis (scroll over the axis) to set the images' colour range.*"),
            pn.Row(dataset_widget, self._component_widget(), self._corr_widget()),
            # CWT/map colour range per channel; each group as wide as an image (set by aspect_ratio), see `_clim_group_width`
            self._image_clim_row(),
            self._scalogram_clim_row(),
            self.readout,
            self._tabs(),
        )


class AcousticSweepViewer(AcousticViewer):
    '''Interactive sweep viewer for any dataset in from_group, shaped (W, S, ...).

    Layout per dataset kind:
        trace (waveforms, hilbert, x_corr, fft_data): sweep plot on top, line plots of the selected sweep point below
        map   (tof, amplitude):                        sweep plot only
        cwt:                                           sweep plot on top, one scalogram per channel below

    The sweep plot shows the value at the selected sample of every channel (color) and SQLite file (line style)
    against one swept parameter. Click it to choose the sweep point; click a line plot or scalogram to choose the sample.
    Built layouts are cached per (dataset, swept parameter, sort), so switching back is instant.
    '''
    POSITION = ('sweep_idx',)
    sweep_idx = param.Integer(default=0)
    sweep_key = param.Selector(default=None, objects=[])
    sort = param.Boolean(default=True, doc='x axis: swept value in sorted order (True) or sweep index in collection order')

    LINE_DASH = ('solid', 'dashed', 'dotted', 'dashdot') # one per SQLite file, like AcousticsSweepDatabase.LINESTYLES

    # -------------------------------------------------------------------------
    # Magic Methods
    # -------------------------------------------------------------------------

    def __init__(self, db, from_group='preprocessed_data', crop=None, width=700, height=250, **params):
        '''
        Parameters
        ----------
        db : AcousticsSweepDatabase
            Database whose h5 file is viewed.
        from_group : str
            HDF5 group whose datasets are offered in the dropdown.
        crop : list[int], optional
            [start, stop] sample indices kept on frequency axes (fft_data).
        width, height : int
            Data-area (frame) size of every plot, in pixels.
        **params : dict
            Passed to `AcousticViewer.__init__` (e.g. max_scalogram_cols, trace_cache_mb) and param.Parameterized.
        '''
        super().__init__(db, from_group=from_group, crop=crop, width=width, height=height, **params)

        # sweep metadata, read once: which sweep points belong to each swept parameter, their values, their file
        ip = self.h5['indexed_parameters']
        self.sweep_rows = db._sweep_rows()                                          # key -> (S,) bool
        self.sweep_values = {key: ip[key][()] for key in self.sweep_rows}            # key -> (S,) swept value
        self.file_index = ip['file_index'][()].astype(int)                           # (S,) SQLite file of each sweep point
        self.file_names = [Path(p).stem for p in db.parameters['source_files']]
        self.param_labels = {key: db._param_label(key) for key in self.sweep_rows}   # e.g. 'transducerFrequency (MHz)'

        self.param.sweep_key.objects = list(self.sweep_rows)
        self.sweep_key = next(iter(self.sweep_rows))
        self.sweep_idx = self._panel_points()[len(self._panel_points()) // 2]
        self.s_idx = self._n_samples() // 2
        self.param.watch(self._on_dataset, 'dataset')
        self.param.watch(self._on_sweep_key, 'sweep_key')

    def _on_sweep_key(self, event):
        '''Move the selected sweep point into the newly selected swept parameter, if it is not already in it.'''
        points = self._panel_points()
        if self.sweep_idx not in points: self.sweep_idx = int(points[len(points) // 2])

    # -------------------------------------------------------------------------
    # Coordinate helpers
    # -------------------------------------------------------------------------

    def _panel_points(self, key=None) -> np.ndarray:
        '''Sweep indices that sweep `key` (default the selected swept parameter).'''
        return np.flatnonzero(self.sweep_rows[key or self.sweep_key])

    def _sweep_x(self, key=None) -> np.ndarray:
        '''(S,) x coordinate of every sweep point: the swept value if sorted, else the sweep index.'''
        values = self.sweep_values[key or self.sweep_key]
        return values.astype(float) if self.sort else np.arange(len(values), dtype=float)

    def _position_label(self) -> str:
        '''The selected sweep point with its swept value, e.g. 's=25 (transducerFrequency=2.25 MHz)'.'''
        s = self.sweep_idx
        for key, rows in self.sweep_rows.items():
            if rows[s]:
                value = f"{self.sweep_values[key][s]:g}"
                unit = self.param_labels[key].removeprefix(key).strip(' ()')
                return f"s={s} ({key}={value}{' ' + unit if unit else ''})"
        return f"s={s}"

    def _set_sweep(self, x, y):
        '''Tap handler for the sweep plot: select the sweep point nearest to the clicked x. If several sweep points share
        that x (e.g. the same frequency in several files), take the one with a channel value nearest to the clicked y.'''
        if x is None: return
        points = self._panel_points()
        distance = np.abs(self._sweep_x()[points] - x)
        candidates = points[distance == distance.min()]
        if len(candidates) > 1 and y is not None and getattr(self, '_last_sweep_values', None) is not None:
            closeness = np.nanmin(np.abs(self._last_sweep_values[:, candidates] - y), axis=0)
            if np.isfinite(closeness).any(): candidates = candidates[[np.nanargmin(closeness)]]
        self.sweep_idx = int(candidates[0])

    # -------------------------------------------------------------------------
    # Sweep plot
    # -------------------------------------------------------------------------

    def _sweep_slice(self, name: str, s_idx: int, k_idx: int, component: str) -> tuple[np.ndarray, str]:
        '''(W, S) values plotted in the sweep plot, and their y label.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        s_idx, k_idx : int
            Selected sample and CWT scale (ignored for maps).
        component : str
            Component of complex data, a key of COMPONENTS.
        '''
        info = self.info[name]
        if info['axis'] is not None: s_idx = min(s_idx, len(info['axis']) - 1) # s_idx may belong to another dataset
        values = self.get_slice(name, s_idx, k_idx)
        if info['complex']: values = COMPONENTS[component](values)
        ylabel = f"{name} ({component})" if info['complex'] else name
        return np.asarray(values, dtype=float), ylabel

    def build_sweep_plot(self, name: str):
        '''Value at the selected sample of every channel against the selected swept parameter, with a marker at the
        selected sweep point; click to select it. Color = channel, line style = SQLite file.

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        '''
        info = self.info[name]
        key, sort = self.sweep_key, self.sort   # fixed for this layout: the view is rebuilt when they change
        points = self._panel_points(key)
        xs = self._sweep_x(key)
        files = np.unique(self.file_index[points])
        kdim = hv.Dimension('sweep', label=self.param_labels[key] if sort else 'Sweep index (collection order)')

        def render(s_idx=0, k_idx=0, component='abs'):
            '''One curve per channel and file, through the sweep points of the swept parameter.'''
            values, ylabel = self._sweep_slice(name, s_idx, k_idx, component)
            self._last_sweep_values = values   # for picking between sweep points that share an x in `_set_sweep`
            vdim = hv.Dimension('value', label=ylabel)
            curves = []
            for w in range(values.shape[0]):
                color = self.palette[w % len(self.palette)]
                for f in files:
                    in_file = points[self.file_index[points] == f]
                    if sort: in_file = in_file[np.argsort(xs[in_file], kind='stable')]   # connect points in swept-value order
                    label = self.labels[w] + (f" | {self.file_names[f]}" if len(files) > 1 else '')
                    dash = self.LINE_DASH[f % len(self.LINE_DASH)]
                    curves.append(hv.Curve((xs[in_file], values[w, in_file]), kdims=[kdim], vdims=[vdim], label=label)
                                  .opts(color=color, line_dash=dash, alpha=0.8, framewise=True))
                    curves.append(hv.Scatter((xs[in_file], values[w, in_file]), kdims=[kdim], vdims=[vdim], label=label)
                                  .opts(color=color, size=4, framewise=True))
            title = f"{ylabel} vs {key}"
            if info['kind'] == 'cwt': title += f" | {info['cwt_freqs'][k_idx]:.2f} MHz"
            if info['kind'] != 'map': title += f" | {info['axis_label']} = {info['axis'][min(s_idx, len(info['axis']) - 1)]:.3f}"
            return hv.Overlay(curves).relabel(title)

        watched = {'trace': ['s_idx'], 'cwt': ['s_idx', 'k_idx'], 'map': []}[info['kind']]
        if info['complex']: watched = watched + ['component']
        curves = hv.DynamicMap(render, streams=[streams.Params(self, watched)] if watched else [])
        marker = hv.DynamicMap(lambda sweep_idx, x=None, y=None: hv.VLine(xs[sweep_idx]).opts(color='red', line_width=2),
                               streams=[streams.Params(self, ['sweep_idx']), self._tap(self._set_sweep)])
        return (curves * marker).opts(legend_position='right', frame_width=self.width, frame_height=self.height,
                                      tools=['tap', 'hover'], framewise=True)

    # -------------------------------------------------------------------------
    # Dashboard
    # -------------------------------------------------------------------------

    def build_view(self, name: str):
        '''Assemble the layout for one dataset: sweep plot on top, then line plots (trace), scalograms (cwt) or nothing (map).

        Parameters
        ----------
        name : str
            Dataset name in from_group.
        '''
        kind = self.info[name]['kind']
        top = self.build_sweep_plot(name)
        if kind == 'cwt':
            return pn.Column(top, *[self.build_scalogram(name, w) for w in range(self.shape[0])])
        if kind == 'map':
            return top
        return pn.Column(top, *[self.build_line_plot(name, spec) for spec in self._line_specs(name)])

    def _view_key(self):
        '''The sweep plot's x axis depends on the swept parameter and the sort order, so they are part of the key.'''
        return (self.dataset, self.sweep_key, self.sort)

    @param.depends('dataset', 'sweep_key', 'sort')
    def view(self):
        '''Current layout; built on first selection and reused afterwards.'''
        return super().view()

    def _corr_points(self) -> np.ndarray:
        '''Correlate within the selected swept parameter's sweep points only: pressure and the swept value both change
        over time, so mixing swept parameters would mostly show the sweep itself.'''
        return self._panel_points()

    def _corr_color(self):
        '''Colour the scatter points by the swept value, so trends from the sweep itself stay visible.'''
        return self.param_labels[self.sweep_key], self.sweep_values[self.sweep_key].astype(float)

    @param.depends('dataset', 'sweep_key', 'sort', 'corr_key')
    def corr_view(self):
        '''Current correlation layout; built on first selection and reused afterwards.'''
        return super().corr_view()

    @param.depends('dataset', 'sweep_idx', 's_idx', 'k_idx')
    def readout(self):
        '''Markdown line showing the selected sweep point, sample and CWT frequency.'''
        info = self.info[self.dataset]
        text = f"**Sweep point** {self._position_label()} &nbsp;|&nbsp; file `{self.file_names[self.file_index[self.sweep_idx]]}`"
        if info['axis'] is not None: text += f" &nbsp;|&nbsp; **{info['axis_label']}** = {info['axis'][min(self.s_idx, len(info['axis']) - 1)]:.3f}"
        if info['kind'] == 'cwt': text += f" &nbsp;|&nbsp; **CWT freq** = {info['cwt_freqs'][self.k_idx]:.2f} MHz"
        return pn.pane.Markdown(text)

    def create_dashboard(self):
        """Assembles dynamically computed items into an integrated control dashboard."""
        dataset_widget = pn.widgets.Select.from_param(self.param.dataset, name='Dataset')
        key_widget = pn.widgets.Select.from_param(self.param.sweep_key, name='Swept parameter')
        key_widget.visible = len(self.sweep_rows) > 1
        sort_widget = pn.widgets.Checkbox.from_param(self.param.sort, name='Sort by swept value')
        return pn.Column(
            pn.pane.Markdown(f"## 📈 Swept parameter visualization: `{self.from_group}` "
                             f"({self.shape[0]} channels, {self.shape[1]} sweep points, {len(self.file_names)} files)"),
            pn.pane.Markdown("*Click the sweep plot to select the sweep point. Click a line plot or scalogram to select the sample.*"),
            pn.Row(dataset_widget, self._component_widget(), key_widget, sort_widget, self._corr_widget()),
            self._scalogram_clim_row(),
            self.readout,
            self._tabs(),
        )
