'''Interactive HoloViz (panel / holoviews) viewers for the transfer matrix model (TMM).

One dashboard with two tabs (or either tab alone, see `launch_layers` / `launch_paths`)::

    TMMViewer(model)    TransferMatrixModel, input pulse, direction (forward / reverse)
    |-- Layers tab      stack diagram (click a layer)
    |                   waterfall: the wave at the exit of every layer, offset by layer
    |                   selected layer: right-going, left-going and total wave, with its theoretical first arrival
    |-- Paths tab       stack diagram with the selected acoustic path
                        input, transmitted and reflected waveforms with TMM envelope peaks and the theoretical
                        path times (selected path in red), like tmm_np.plot_path_waveforms_theoretical_v_tmm_time_delays
                        path slider, and a table matching every theoretical time to the nearest TMM peak

Wave inside the stack: the TMM relates the amplitudes at the input to those at the exit of layer l,
``[1, R]^T = Phi T_l [A_l, B_l]^T`` with ``T_l`` the cumulative transfer matrix after layer l
(`TransferMatrixModel.layer_transfer_matrices`). Solving for ``A_l`` (right-going) and ``B_l`` (left-going) at every
frequency and transforming back gives the waveforms, including all multiple reflections and defect elements.

Serving on the web (the same pattern as `AcousticViewer.launch`):
- ``TMMViewer.launch(model=model)``: Bokeh server on a fixed port; forward the port when working remotely.
- ``panel serve tmm_viewers.py``: serves the demo SSB stack (`demo_model`).
- ``TMMViewer(model).servable()``: inside your own script, served with ``panel serve script.py``.
'''
import math

import numpy as np
import pandas as pd
import torch
from scipy import signal as sp_signal

import param
import panel as pn
import holoviews as hv
from holoviews import streams

from ultrasonic_ml.models.tmm import TransferMatrixModel
from ultrasonic_ml.models.tmm_config import stack_from_names, SignalConfig, AcquisitionConfig, MATERIALS


PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
COLORS = dict(input='#1f77b4', transmitted='#ff7f0e', reflected='#2ca02c', current='red', right='#1f77b4',
              left='#d62728', total='#7f7f7f', measured='#444444')


def demo_model(dt=4e-9, n_samples=15000, f0=2.25e6, device='cpu'):
    '''Example SSB stack: WearPlate | rubber | steel rod | LPSCl | NMC | steel rod | rubber | WearPlate.

    Parameters
    ----------
    dt : float, optional
        Sample interval (s). Default 4 ns.
    n_samples : int, optional
        Record length. Default 15000 (60 us, enough for the rod back-wall echoes).
    f0 : float, optional
        Pulse centre frequency (Hz). Default 2.25 MHz.
    device : str, optional
        Torch device.

    Returns
    -------
    TransferMatrixModel
    '''
    wp = MATERIALS['WearPlate'].replace(thickness=0.0)
    rubber = MATERIALS['Buna-N 50A'].replace(thickness=2.5e-3, alpha0=150.0, alpha_power=1.0, f_ref=f0)
    rod_a = MATERIALS['Steel_top'].replace(thickness=20e-3, alpha0=5.0, alpha_power=1.0, f_ref=f0)
    rod_b = MATERIALS['Steel_bottom'].replace(thickness=20e-3, alpha0=5.0, alpha_power=1.0, f_ref=f0)
    se = MATERIALS['Li_6 P S_5 Cl'].replace(thickness=0.6e-3, alpha0=100.0, alpha_power=1.0, f_ref=f0)
    cathode = MATERIALS['Li Ni_0.6 Mn_0.2 Co_0.2 O_2'].replace(thickness=0.3e-3, alpha0=100.0, alpha_power=1.0, f_ref=f0)
    signal = SignalConfig(dt=dt, n_samples=n_samples, f0=f0, sigma=0.25e-6, t0=2e-6, pad_after=n_samples)
    return TransferMatrixModel([wp, rubber, rod_a, se, cathode, rod_b, rubber, wp], signal, AcquisitionConfig(), device=device)


class TMMViewer(param.Parameterized):
    '''Viewer of one TMM stack: the wave through each layer (Layers tab) and TMM peaks vs theoretical time of flight
    (Paths tab).

    All waveforms are computed once per direction (and per reflection order for the paths) on the CPU in float64 and
    cached, so moving the sliders only redraws.
    '''
    direction = param.Selector(default='forward', objects=['forward', 'reverse'])
    layer = param.Integer(default=0, bounds=(0, None))        # selected layer (Layers tab)
    path_idx = param.Integer(default=0, bounds=(0, None))     # selected acoustic path, sorted by arrival time (Paths tab)
    max_order = param.Integer(default=1, bounds=(0, 3))       # maximum number of reflections per acoustic path
    stack_scale = param.Selector(default='equal', objects=['equal', 'thickness'])
    show_envelope = param.Boolean(default=True)

    # -------------------------------------------------------------------------
    # Magic Methods
    # -------------------------------------------------------------------------

    def __init__(self, model=None, waveform=None, measured=None, time_range=None, width=900, height=260,
                 stack_height=170, max_points=6000, peak_prominence=0.01, max_paths=5000, **params):
        '''
        Parameters
        ----------
        model : TransferMatrixModel, optional
            Stack to view (copied to CPU / float64; the original is not changed). Default `demo_model()`.
        waveform : array_like, optional
            Input waveform on the model's time axis (e.g. a mother / reference waveform). Default the model's Morlet
            pulse (`TransferMatrixModel.morlet_pulse`).
        measured : dict[str, array_like], optional
            Measured waveforms on the model's time axis, overlaid on the Paths tab. Keys like
            ``'transmission_forward'``, ``'echo_reverse'``.
        time_range : tuple[float, float], optional
            Displayed time range (us). Default: from the start of the record to the latest path arrival plus 4 pulse widths.
        width, height : int
            Frame size of the waveform plots (pixels).
        stack_height : int
            Frame height of the stack diagrams (pixels).
        max_points : int
            Waveforms are decimated to at most this many points for display.
        peak_prominence : float
            Minimum envelope peak prominence, relative to the envelope maximum.
        max_paths : int
            At most this many acoustic paths are kept (earliest first).
        '''
        super().__init__(**params)
        model = demo_model() if model is None else model
        self.model = model.substack(slice(None)).to('cpu', 'float64')     # private copy
        self.n_layers = len(self.model.layers)
        self.param.layer.bounds = (0, self.n_layers - 1)
        self.waveform = None if waveform is None else np.asarray(waveform, dtype=float)
        self.measured = {k: np.asarray(v, dtype=float) for k, v in (measured or {}).items()}
        self.width, self.height, self.stack_height = width, height, stack_height
        self.max_points, self.peak_prominence, self.max_paths = max_points, peak_prominence, max_paths
        self._time_range = time_range
        self._models, self._fields, self._paths = {}, {}, {}
        self._taps = []                                                    # keep stream references alive
        self.param.watch(self._on_paths_changed, ['direction', 'max_order'])
        self._on_paths_changed()

    # -------------------------------------------------------------------------
    # Computation (cached)
    # -------------------------------------------------------------------------

    def model_for(self, direction: str) -> TransferMatrixModel:
        '''The stack as seen from the input side of `direction`: the reversed stack (mirrored defect elements and
        swapped half-space phases) for 'reverse'.'''
        if direction not in self._models:
            m = self.model
            if direction == 'forward':
                self._models[direction] = m
            else:
                L = len(m.layers)
                self._models[direction] = TransferMatrixModel(
                    m.layers[::-1], m.signal, m.acquisition, m.device, m.dtype, m.dispersion,
                    (m.half_space_phase['reverse'], m.half_space_phase['forward']),
                    (m.half_space_delay['reverse'], m.half_space_delay['forward']),
                    {L - l: e.copy() for l, e in m.interfaces.items()},
                    {L - 1 - l: e.copy() for l, e in m.damage.items()})
        return self._models[direction]

    def _input(self, m: TransferMatrixModel) -> torch.Tensor:
        '''Input waveform on the model's time axis.'''
        return m.as_tensor(self.waveform) if self.waveform is not None else m.morlet_pulse()

    def fields(self, direction: str) -> dict:
        '''Waveforms of one direction.

        Returns
        -------
        dict
            ``time`` (us), ``input``, ``transmitted``, ``reflected`` and their envelopes ``env_*``, ``right`` / ``left``
            (n_layers, n_samples): right- and left-going wave at the exit of every layer, ``exit_times`` (s): theoretical
            first arrival at the exit of every layer, ``t_ref`` (s): input envelope peak (time zero of the paths).
        '''
        if direction in self._fields: return self._fields[direction]
        m = self.model_for(direction)
        x = self._input(m)
        n = m.signal.n_total
        X = torch.fft.rfft(m.pad_signal(x), n=n)
        band = X.abs() > 1e-9 * X.abs().max()                 # skip bins without input energy (avoids overflow at high f)
        f = m.freqs[band]

        T_l = m.layer_transfer_matrices(freqs=f)               # (L, Fb, 2, 2), includes Phi and defect elements
        T = T_l[-1]
        R = T[..., 1, 0] / T[..., 0, 0]
        rhs = torch.stack([torch.ones_like(R), R], -1)[..., None].expand(T_l.shape[0], -1, 2, 1)
        amps = torch.linalg.solve(T_l, rhs)[..., 0]             # (L, Fb, 2): A_l, B_l at the exit of layer l
        amps = torch.nan_to_num(amps)

        def to_time(H):
            '''Waveform(s) for a response on the band bins, shape (..., n_samples).'''
            full = torch.zeros(H.shape[:-1] + X.shape, dtype=X.dtype)
            full[..., band] = H * X[band]
            return m.unpad_signal(torch.fft.irfft(full, n=n))

        right, left = to_time(amps[..., 0]), to_time(amps[..., 1])
        H_t = 1 / T[..., 0, 0]
        out = dict(time=m.signal.time * 1e6, input=m.to_numpy(m.unpad_signal(m.pad_signal(x))),
                   transmitted=m.to_numpy(to_time(H_t)), reflected=m.to_numpy(to_time(R)),
                   right=m.to_numpy(right), left=m.to_numpy(left))
        for k in ('input', 'transmitted', 'reflected'): out[f'env_{k}'] = m.to_numpy(m.envelope(m.as_tensor(out[k])))
        out['t_ref'] = float(m.signal.time[int(np.argmax(out['env_input']))])
        tof = np.array([layer.thickness / layer.sound_speed for layer in m.layers])
        out['exit_times'] = out['t_ref'] + np.cumsum(tof)
        self._fields[direction] = out
        return out

    def paths(self, direction: str, max_order: int) -> list[dict]:
        '''Acoustic paths sorted by arrival time: dicts with ``kind``, ``order``, ``path`` and ``time`` (s, absolute).'''
        key = (direction, max_order)
        if key not in self._paths:
            m, t_ref = self.model_for(direction), self.fields(direction)['t_ref']
            raw = m.generate_acoustic_paths(self.n_layers, max_order)
            items = [dict(kind=k, path=p, order=o, time=t_ref + m.theoretical_path_time((k, p, o))) for k, p, o in raw]
            self._paths[key] = sorted(items, key=lambda d: (d['time'], d['kind']))[:self.max_paths]
        return self._paths[key]

    def peaks(self, envelope: np.ndarray) -> np.ndarray:
        '''Indices of envelope peaks above `peak_prominence` x the envelope maximum.'''
        return sp_signal.find_peaks(envelope, prominence=self.peak_prominence * max(float(envelope.max()), 1e-30))[0]

    def peak_table(self, direction: str = None, max_order: int = None) -> pd.DataFrame:
        '''Every unique theoretical path time with the nearest TMM envelope peak.

        Returns
        -------
        pandas.DataFrame
            kind, theoretical (us), TMM peak (us), difference (ns), matched (|difference| < pulse width sigma),
            number of paths arriving at that time. Unmatched rows are usually paths that overlap (thin layers) or
            peaks from paths with more reflections than `max_order`.
        '''
        direction = direction or self.direction
        max_order = self.max_order if max_order is None else max_order
        fl = self.fields(direction)
        rows = []
        for kind, env in (('Transmission', fl['env_transmitted']), ('Reflection', fl['env_reflected'])):
            times = np.array([p['time'] for p in self.paths(direction, max_order) if p['kind'] == kind])
            if not times.size: continue
            unique, counts = np.unique(np.round(times, 10), return_counts=True)
            peak_t = fl['time'][self.peaks(env)] / 1e6
            for t, c in zip(unique, counts):
                nearest = peak_t[np.argmin(np.abs(peak_t - t))] if peak_t.size else np.nan
                rows.append(dict(kind=kind, theoretical_us=t * 1e6, tmm_peak_us=nearest * 1e6,
                                 difference_ns=(nearest - t) * 1e9, matched=bool(abs(nearest - t) < self.model.signal.sigma),
                                 n_paths=int(c)))
        return pd.DataFrame(rows)

    # -------------------------------------------------------------------------
    # Display helpers
    # -------------------------------------------------------------------------

    def _decimate(self, *arrays):
        '''Every k-th sample so at most `max_points` are drawn.'''
        k = max(1, int(math.ceil(len(arrays[0]) / self.max_points)))
        return [a[..., ::k] for a in arrays]

    def time_range(self, direction: str = None) -> tuple:
        '''Displayed time range (us).'''
        if self._time_range is not None: return self._time_range
        fl = self.fields(direction or self.direction)
        late = max([p['time'] for p in self.paths(direction or self.direction, self.max_order)] + [fl['exit_times'][-1]])
        return (float(fl['time'][0]), min(float(fl['time'][-1]), (late + 4 * self.model.signal.sigma) * 1e6))

    def edges(self, direction: str = None) -> np.ndarray:
        '''Drawn layer boundaries (x of the stack diagram): equal widths, or thickness in mm (half-spaces drawn at 3 %).'''
        m = self.model_for(direction or self.direction)
        if self.stack_scale == 'equal': widths = np.ones(self.n_layers)
        else:
            d = np.array([layer.thickness for layer in m.layers]) * 1e3
            widths = np.maximum(d, 0.03 * max(d.sum(), 1e-6))
        return np.concatenate(([0.0], np.cumsum(widths)))

    def _stack_plot(self, direction: str, highlight: int | None = None, title: str = 'Layer stack'):
        '''Stack diagram: one rectangle per layer (half-spaces faded), names, optional red outline on one layer.'''
        m, e = self.model_for(direction), self.edges(direction)
        rects = [(e[i], 0, e[i + 1], 1, PALETTE[i % len(PALETTE)], 0.15 if layer.thickness == 0 else 0.45)
                 for i, layer in enumerate(m.layers)]
        boxes = hv.Rectangles(rects, vdims=['color', 'alpha']).opts(color='color', fill_alpha='alpha', line_color='black')
        labels = [((e[i] + e[i + 1]) / 2, 0.5, f"{layer.name}\n{layer.thickness * 1e3:.3g} mm" if layer.thickness else f"{layer.name}\n(half-space)")
                  for i, layer in enumerate(m.layers)]
        text = hv.Labels(labels).opts(text_font_size='8pt', angle=90 if self.n_layers > 6 else 0, text_color='black')
        xlabel = 'Layer (not to scale)' if self.stack_scale == 'equal' else 'Depth (mm, half-spaces widened)'
        plot = boxes * text
        if highlight is not None:
            plot = plot * hv.Rectangles([(e[highlight], 0, e[highlight + 1], 1)]).opts(fill_alpha=0, line_color='red', line_width=3)
        return plot.opts(hv.opts.Rectangles(frame_width=self.width, frame_height=self.stack_height, xlim=(e[0], e[-1]),
                                            ylim=(0, 1), yaxis=None, xlabel=xlabel, title=title, tools=['tap']))

    def _layer_at(self, x) -> int | None:
        '''Layer index under a clicked x of the stack diagram.'''
        if x is None: return None
        return int(np.clip(np.searchsorted(self.edges(), x) - 1, 0, self.n_layers - 1))

    def _tap(self, handler):
        '''Tap stream that calls handler(x, y) on click (see `AcousticViewer._tap`).'''
        tap = streams.Tap(x=None, y=None)
        tap.add_subscriber(handler)
        self._taps.append(tap)
        return tap

    def _set_layer_from_tap(self, x, y):
        '''Select the clicked layer.'''
        layer = self._layer_at(x)
        if layer is not None: self.layer = layer

    # -------------------------------------------------------------------------
    # Layers tab: the wave through each layer
    # -------------------------------------------------------------------------

    def _render_layer_stack(self, direction, stack_scale, layer, x=None, y=None):
        '''Stack diagram with the selected layer outlined.'''
        return self._stack_plot(direction, layer, f'Layer stack ({direction}); click a layer')

    def _render_waterfall(self, direction, layer):
        '''Right-going (solid) and left-going (dashed) wave at the exit of every layer, one row per layer, normalized
        to the largest wave; ticks mark the theoretical first arrival at each layer exit.'''
        fl, m = self.fields(direction), self.model_for(direction)
        t, right, left = self._decimate(fl['time'], fl['right'], fl['left'])
        scale = 0.45 / max(float(np.abs(fl['right']).max()), float(np.abs(fl['left']).max()), 1e-30)
        overlay = []
        for l in range(self.n_layers):
            row = -l
            lw = 2.5 if l == layer else 1.0
            color = PALETTE[l % len(PALETTE)]
            overlay.append(hv.Curve((t, row + scale * right[l]), 'Time (us)', 'row').opts(color=color, line_width=lw))
            overlay.append(hv.Curve((t, row + scale * left[l]), 'Time (us)', 'row').opts(color=color, line_width=lw, line_dash='dashed'))
        ticks = hv.Segments([(fl['exit_times'][l] * 1e6, -l - 0.45, fl['exit_times'][l] * 1e6, -l + 0.45) for l in range(self.n_layers)])
        overlay.append(ticks.opts(color='black', line_dash='dotted'))
        yticks = [(-l, f"{l}: {layer_.name}") for l, layer_ in enumerate(m.layers)]
        return hv.Overlay(overlay).opts(
            hv.opts.Curve(frame_width=self.width, frame_height=max(self.height, 34 * self.n_layers), xlim=self.time_range(direction),
                          ylim=(-self.n_layers + 0.4, 0.6), yticks=yticks, ylabel='', show_legend=False,
                          title='Wave at the exit of every layer: right-going (solid), left-going (dashed); dotted = first arrival',
                          tools=['hover']))

    def _render_layer_detail(self, direction, layer, show_envelope):
        '''Selected layer: right-going, left-going and total (pressure) wave at its exit, and the first arrival.'''
        fl, m = self.fields(direction), self.model_for(direction)
        right, left = fl['right'][layer], fl['left'][layer]
        t, r, lft, tot = self._decimate(fl['time'], right, left, right + left)
        curves = [hv.Curve((t, r), 'Time (us)', 'Amplitude', label='right-going').opts(color=COLORS['right']),
                  hv.Curve((t, lft), 'Time (us)', 'Amplitude', label='left-going').opts(color=COLORS['left']),
                  hv.Curve((t, tot), 'Time (us)', 'Amplitude', label='total').opts(color=COLORS['total'], line_width=0.8, alpha=0.7)]
        if show_envelope:
            for wave, key in ((right, 'right'), (left, 'left')):
                env = self._decimate(m.to_numpy(m.envelope(m.as_tensor(wave))))[0]
                curves.append(hv.Curve((t, env), 'Time (us)', 'Amplitude').opts(color=COLORS[key], line_dash='dashed', line_width=1))
        arrival = hv.VLine(fl['exit_times'][layer] * 1e6).opts(color='black', line_dash='dotted')
        name = m.layers[layer].name
        lim = 1.1 * max(float(np.abs(right).max()), float(np.abs(left).max()), 1e-30)
        return hv.Overlay(curves + [arrival]).opts(
            hv.opts.Curve(frame_width=self.width, frame_height=self.height, xlim=self.time_range(direction), ylim=(-lim, lim),
                          title=f"Layer {layer} ({name}), at its exit; dotted = theoretical first arrival "
                                f"{fl['exit_times'][layer] * 1e6:.3f} us", tools=['hover']),
            hv.opts.Overlay(legend_position='right'))

    def layers_view(self):
        '''Layers tab: stack (click to select), waterfall of all layers, detail of the selected layer.'''
        stack = hv.DynamicMap(self._render_layer_stack, streams=[streams.Params(self, ['direction', 'stack_scale', 'layer']),
                                                                 self._tap(self._set_layer_from_tap)])
        waterfall = hv.DynamicMap(self._render_waterfall, streams=[streams.Params(self, ['direction', 'layer'])])
        detail = hv.DynamicMap(self._render_layer_detail, streams=[streams.Params(self, ['direction', 'layer', 'show_envelope'])])
        slider = pn.widgets.IntSlider.from_param(self.param.layer, name='Layer', width=self.width)
        return pn.Column(pn.pane.HoloViews(stack), slider, pn.pane.HoloViews(detail), pn.pane.HoloViews(waterfall))

    # -------------------------------------------------------------------------
    # Paths tab: TMM peaks vs theoretical time of flight
    # -------------------------------------------------------------------------

    def _on_paths_changed(self, *events):
        '''Keep the path slider within the number of paths of the current direction and order.'''
        n = len(self.paths(self.direction, self.max_order))
        self.param.path_idx.bounds = (0, max(n - 1, 0))
        if self.path_idx > n - 1: self.path_idx = max(n - 1, 0)

    def _path_segments(self, direction, path) -> list[tuple]:
        '''Arrow segments (x0, y0, x1, y1) of one path over the stack diagram; y climbs with every segment.'''
        e = self.edges(direction)
        steps = [s for s in path['path'][:-1]]
        n_seg = max(sum(isinstance(s, (int, np.integer)) for s in steps), 1)
        segments, sign, k = [], 1, 0
        for s in steps:
            if isinstance(s, (int, np.integer)):
                x0, x1 = (e[s], e[s + 1]) if sign == 1 else (e[s + 1], e[s])
                y0, y1 = 0.08 + 0.84 * k / n_seg, 0.08 + 0.84 * (k + 1) / n_seg
                if x0 != x1: segments.append((x0, y0, x1, y1))
                k += 1
            elif isinstance(s, str) and s.startswith('R'):
                sign *= -1
        return segments

    def _describe_path(self, path) -> str:
        '''One-line description of a path.'''
        names = [str(s) for s in path['path']]
        return f"{path['kind']} | order {path['order']} | {' → '.join(names)} | arrival {path['time'] * 1e6:.3f} us"

    def _render_path_stack(self, direction, stack_scale, path_idx, max_order):
        '''Stack diagram with the selected acoustic path drawn as arrows.'''
        paths = self.paths(direction, max_order)
        plot = self._stack_plot(direction, title=f'Acoustic path {path_idx} of {len(paths)} ({direction})')
        if not paths: return plot
        path = paths[min(path_idx, len(paths) - 1)]
        segs = self._path_segments(direction, path)
        color = COLORS['transmitted'] if path['kind'] == 'Transmission' else COLORS['reflected']
        if segs:
            heads = [(x1, y1, 0.0 if x1 > x0 else math.pi) for x0, y0, x1, y1 in segs]
            plot = plot * hv.Segments(segs).opts(color=color, line_width=3) * hv.Points(heads, vdims=['angle']).opts(
                marker='triangle', angle=hv.dim('angle') - math.pi / 2, size=12, color=color, line_color=color)
        return plot

    def _render_waveforms(self, direction, max_order, show_envelope):
        '''Input, transmitted and reflected waveforms, theoretical path times and TMM envelope peaks.'''
        fl = self.fields(direction)
        t, x, tr, rf = self._decimate(fl['time'], fl['input'], fl['transmitted'], fl['reflected'])
        items = [hv.Curve((t, x), 'Time (us)', 'Amplitude', label='Input').opts(color=COLORS['input']),
                 hv.Curve((t, tr), 'Time (us)', 'Amplitude', label='Transmitted').opts(color=COLORS['transmitted']),
                 hv.Curve((t, rf), 'Time (us)', 'Amplitude', label='Reflected').opts(color=COLORS['reflected'])]
        for kind in ('transmission', 'echo'):
            y = self.measured.get(f'{kind}_{direction}')
            if y is not None:
                tm, ym = self._decimate(fl['time'][:len(y)], y[:len(fl['time'])])
                items.append(hv.Curve((tm, ym), 'Time (us)', 'Amplitude', label=f'Measured {kind}').opts(
                    color=COLORS['measured'], line_dash='dotdash', line_width=1))
        lim = 1.1 * max(float(np.abs(fl['input']).max()), float(np.abs(fl['reflected']).max()), 1e-30)
        if show_envelope:
            for key in ('input', 'transmitted', 'reflected'):
                env = self._decimate(fl[f'env_{key}'])[0]
                items.append(hv.Curve((t, env), 'Time (us)', 'Amplitude').opts(color=COLORS[key], line_dash='dashed', line_width=1))
        # theoretical path times (unique) as vertical segments over the full y range
        paths = self.paths(direction, max_order)
        for kind, color in (('Transmission', COLORS['transmitted']), ('Reflection', COLORS['reflected'])):
            times = np.unique(np.round([p['time'] * 1e6 for p in paths if p['kind'] == kind], 6))
            if times.size:
                items.append(hv.Segments([(tt, -lim, tt, lim) for tt in times], label=f'Theor. {kind.lower()} times').opts(
                    color=color, line_dash='dotted', line_width=1))
        # TMM envelope peaks
        for key, label in (('transmitted', 'TMM peaks'), ('reflected', '')):
            idx = self.peaks(fl[f'env_{key}'])
            if idx.size:
                items.append(hv.Scatter((fl['time'][idx], fl[f'env_{key}'][idx]), 'Time (us)', 'Amplitude', label=label).opts(
                    color='black', marker='x', size=9))
        return hv.Overlay(items).opts(
            hv.opts.Curve(frame_width=self.width, frame_height=self.height + 60, xlim=self.time_range(direction), ylim=(-lim, lim),
                          tools=['hover']),
            hv.opts.Overlay(legend_position='right', title='Waveforms: TMM peaks vs theoretical path times'))

    def _render_current_path(self, direction, path_idx, max_order):
        '''Red vertical line at the arrival time of the selected path.'''
        paths = self.paths(direction, max_order)
        t = paths[min(path_idx, len(paths) - 1)]['time'] * 1e6 if paths else 0.0
        return hv.VLine(t, label='Current path').opts(color=COLORS['current'], line_width=1.5)

    def _path_text(self, direction, path_idx, max_order):
        '''Markdown description of the selected path.'''
        paths = self.paths(direction, max_order)
        return '' if not paths else f"**{self._describe_path(paths[min(path_idx, len(paths) - 1)])}**"

    def _peak_table_view(self, direction, max_order):
        '''Table: every theoretical time with the nearest TMM peak.'''
        df = self.peak_table(direction, max_order).round({'theoretical_us': 4, 'tmm_peak_us': 4, 'difference_ns': 1})
        return pn.pane.DataFrame(df, index=False, max_rows=200, sizing_mode='stretch_width', height=260)

    def paths_view(self):
        '''Paths tab: stack with the selected path / waveforms with peaks and path times / path slider and peak table.'''
        stack = hv.DynamicMap(self._render_path_stack,
                              streams=[streams.Params(self, ['direction', 'stack_scale', 'path_idx', 'max_order'])])
        waves = hv.DynamicMap(self._render_waveforms, streams=[streams.Params(self, ['direction', 'max_order', 'show_envelope'])])
        current = hv.DynamicMap(self._render_current_path, streams=[streams.Params(self, ['direction', 'path_idx', 'max_order'])])
        slider = pn.widgets.IntSlider.from_param(self.param.path_idx, name='Select acoustic path (sorted by arrival time)', width=self.width)
        text = pn.bind(lambda d, i, o: pn.pane.Markdown(self._path_text(d, i, o)), self.param.direction, self.param.path_idx, self.param.max_order)
        table = pn.bind(self._peak_table_view, self.param.direction, self.param.max_order)
        return pn.Column(pn.pane.HoloViews(stack), text, pn.pane.HoloViews(waves * current), slider,
                         pn.pane.Markdown('**Theoretical path times vs nearest TMM envelope peak**'), table)

    # -------------------------------------------------------------------------
    # Dashboard
    # -------------------------------------------------------------------------

    def controls(self):
        '''Shared controls: direction, reflection order, stack scale, envelopes.'''
        return pn.Row(pn.widgets.RadioButtonGroup.from_param(self.param.direction, button_type='default'),
                      pn.widgets.IntInput.from_param(self.param.max_order, name='Max reflections per path', width=170),
                      pn.widgets.Select.from_param(self.param.stack_scale, name='Stack drawn', width=130),
                      pn.widgets.Checkbox.from_param(self.param.show_envelope, name='Envelopes'))

    def create_dashboard(self, tabs=('layers', 'paths')):
        '''Dashboard with the requested tabs ('layers', 'paths'); a single tab is shown without the tab bar.

        Parameters
        ----------
        tabs : tuple[str]
            Tabs to include, in order.
        '''
        builders = {'layers': ('Layers', self.layers_view), 'paths': ('Paths', self.paths_view)}
        unknown = [t for t in tabs if t not in builders]
        if unknown: raise ValueError(f"unknown tabs {unknown}; use 'layers' and/or 'paths'")
        header = pn.pane.Markdown(f"## TMM viewer: {' | '.join(layer.name for layer in self.model.layers)}")
        body = (builders[tabs[0]][1]() if len(tabs) == 1 else
                pn.Tabs(*[(builders[t][0], builders[t][1]()) for t in tabs], dynamic=True))
        return pn.Column(header, self.controls(), body)

    def servable(self, tabs=('layers', 'paths'), title='TMM viewer'):
        '''Mark the dashboard servable, for ``panel serve <script>.py``.'''
        pn.extension()
        return self.create_dashboard(tabs).servable(title=title)

    @classmethod
    def launch(cls, port=5006, show=None, websocket_origin='*', tabs=('layers', 'paths'), **kwargs):
        '''Serve the dashboard on a Bokeh server until Enter is pressed (as `AcousticViewer.launch`).

        On a remote machine (SSH / VS Code Remote), forward `port` to your computer (VS Code: Ports tab -> Forward a
        Port) and open http://localhost:<port> locally.

        Parameters
        ----------
        port : int
            Fixed port to serve on (0 = random).
        show : bool, optional
            Open a browser on this machine. Defaults to True only when a display is available.
        websocket_origin : str | list[str]
            Allowed browser origins. '*' accepts a forwarded port whose local number differs from `port`.
        tabs : tuple[str]
            Tabs to show ('layers', 'paths').
        kwargs
            Passed to the viewer constructor (model, waveform, measured, ...).
        '''
        import os
        if show is None: show = bool(os.environ.get('DISPLAY')) and not os.environ.get('SSH_CONNECTION')
        pn.extension()
        viewer = cls(**kwargs)
        server = pn.serve(viewer.create_dashboard(tabs), port=port, address='localhost', show=show,
                          websocket_origin=websocket_origin, threaded=True, verbose=False, title='TMM viewer')
        print(f"TMM viewer running at http://localhost:{port}  (remote: forward port {port}, then open that URL locally)")
        try: input("Use the viewer, then press Enter here to close it...")
        finally: server.stop()


def launch_layers(model=None, port=5006, **kwargs):
    '''Serve only the Layers tab (the wave through each layer). See `TMMViewer.launch`.'''
    TMMViewer.launch(port=port, tabs=('layers',), model=model, **kwargs)


def launch_paths(model=None, port=5006, **kwargs):
    '''Serve only the Paths tab (TMM peaks vs theoretical time of flight). See `TMMViewer.launch`.'''
    TMMViewer.launch(port=port, tabs=('paths',), model=model, **kwargs)


if __name__.startswith('bokeh'):      # panel serve tmm_viewers.py -> demo SSB stack
    TMMViewer(demo_model()).servable()
