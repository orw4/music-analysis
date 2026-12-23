"""Fast, independent plot windows for the instrument-analysis GUI."""

from __future__ import annotations

import tkinter as tk
import time
from tkinter import ttk
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import RectangleSelector, SpanSelector
from matplotlib.lines import Line2D
from scipy import signal
from scipy.fft import fft, fftfreq, rfft, rfftfreq
from scipy.signal import get_window
from scipy.signal import hilbert

from gui_theme import THEME
from gui_models import Recording

PLOT_TYPES = (
    "Spectrogram", "Power spectrum (dB/Hz)", "Complex spectrum", "Real",
    "Amplitude envelope", "Phase (wrapped)", "Phase (unwrapped)",
    "Instant frequency", "Frequency difference", "Correlation",
)


class PlotWindow:
    """One movable Toplevel with immediate plot-type changes and selection."""

    def __init__(self, app: Any, recording: Recording, title: str | None = None):
        self.app = app
        self.recording = recording
        self.window = tk.Toplevel(app.root)
        self.window.title(title or recording.name)
        self.window.geometry("900x620")
        self.window.minsize(520, 360)
        self.kind = tk.StringVar(value="Spectrogram")
        self.fft_size = tk.IntVar(value=1024)
        self.overlap = tk.DoubleVar(value=0.75)
        self.window_type = tk.StringVar(value="hann")
        self.status = tk.StringVar(value="Drag to select a time range. Use the toolbar to pan and zoom.")
        self._selection_callback = None
        self.selection: tuple[float, float] | None = None
        self.frequency_selection: tuple[float, float] | None = None
        self.clicked_frequency: float | None = None
        self.cutoff_artists: list[Line2D] = []
        self._drag_cutoff: Line2D | None = None
        self.draw_mode = tk.StringVar(value="Off")
        self.draw_color = tk.StringVar(value="#ff5f7a")
        self.draw_width = tk.DoubleVar(value=2.0)
        self.anchor_mode = tk.StringVar(value="Data")
        self.drawn_artists: list[Any] = []
        self._drawing_points: list[tuple[float, float]] = []
        self._last_brush_draw = 0.0
        self._build()
        self._render()
        self.window.bind("<Escape>", self._on_escape)
        self.window.protocol("WM_DELETE_WINDOW", self.close)

    def _build(self) -> None:
        bar = ttk.Frame(self.window, style="Surface.TFrame", padding=7)
        bar.pack(fill=tk.X)
        ttk.Label(bar, text=self.recording.name).pack(side=tk.LEFT, padx=(0, 8))
        chooser = ttk.Combobox(bar, textvariable=self.kind, values=PLOT_TYPES, state="readonly", width=25)
        chooser.pack(side=tk.LEFT, padx=4)
        chooser.bind("<<ComboboxSelected>>", lambda _event: self._render())
        ttk.Label(bar, text="FFT").pack(side=tk.LEFT, padx=(8, 2))
        size = ttk.Entry(bar, textvariable=self.fft_size, width=8)
        size.pack(side=tk.LEFT)
        size.bind("<Return>", lambda _event: self._render())
        ttk.Label(bar, text="Overlap").pack(side=tk.LEFT, padx=(8, 2))
        overlap = ttk.Entry(bar, textvariable=self.overlap, width=7)
        overlap.pack(side=tk.LEFT)
        overlap.bind("<Return>", lambda _event: self._render())
        window_menu = ttk.Combobox(bar, textvariable=self.window_type, values=("hann", "hamming", "blackman", "bartlett", "boxcar"), state="readonly", width=10)
        window_menu.pack(side=tk.LEFT, padx=5)
        window_menu.bind("<<ComboboxSelected>>", lambda _event: self._render())
        ttk.Button(bar, text="Reset zoom", command=self.reset_zoom).pack(side=tk.LEFT, padx=5)
        ttk.Button(bar, text="Fit initial", command=self.fit_initial).pack(side=tk.LEFT, padx=5)
        ttk.Button(bar, text="Play range", command=lambda: self.app.play_window(self)).pack(side=tk.LEFT, padx=3)
        ttk.Button(bar, text="Correlate", command=lambda: self.app.correlate_window(self)).pack(side=tk.LEFT, padx=3)
        ttk.Button(bar, text="Filter", command=lambda: self.app.filter_from_window(self)).pack(side=tk.LEFT, padx=3)
        ttk.Button(bar, text="Mix frequency", command=lambda: self.app.mix_from_window(self)).pack(side=tk.LEFT, padx=3)
        ttk.Button(bar, text="Fullscreen", command=self._toggle_fullscreen).pack(side=tk.RIGHT, padx=3)

        drawbar = ttk.Frame(self.window, style="Surface.TFrame", padding=(7, 2))
        drawbar.pack(fill=tk.X)
        ttk.Label(drawbar, text="Draw").pack(side=tk.LEFT)
        tools = ttk.Combobox(drawbar, textvariable=self.draw_mode, values=("Off", "Point", "Line", "Brush"), state="readonly", width=9)
        tools.pack(side=tk.LEFT, padx=3)
        tools.bind("<<ComboboxSelected>>", lambda _event: self._set_draw_mode())
        ttk.Label(drawbar, text="Color").pack(side=tk.LEFT, padx=(7, 2))
        ttk.Entry(drawbar, textvariable=self.draw_color, width=10).pack(side=tk.LEFT)
        ttk.Label(drawbar, text="Width").pack(side=tk.LEFT, padx=(7, 2))
        ttk.Entry(drawbar, textvariable=self.draw_width, width=5).pack(side=tk.LEFT)
        ttk.Combobox(drawbar, textvariable=self.anchor_mode, values=("Data", "Screen"), state="readonly", width=8).pack(side=tk.LEFT, padx=4)
        ttk.Button(drawbar, text="Stop drawing", command=self.stop_drawing).pack(side=tk.LEFT, padx=3)
        ttk.Button(drawbar, text="Undo", command=self.undo_drawing).pack(side=tk.LEFT, padx=3)
        ttk.Button(drawbar, text="Clear", command=self.clear_drawing).pack(side=tk.LEFT, padx=3)

        self.figure, self.axes = plt.subplots(figsize=(9, 5), constrained_layout=True)
        self.figure.patch.set_facecolor(THEME["background"])
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.window)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.window, pack_toolbar=False)
        self.toolbar.pack(fill=tk.X)
        ttk.Label(self.window, textvariable=self.status, style="Muted.TLabel", anchor="w").pack(fill=tk.X, padx=6, pady=3)
        self.canvas.mpl_connect("button_press_event", self._on_plot_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_plot_motion)
        self.canvas.mpl_connect("button_release_event", self._on_plot_release)

    def _render(self) -> None:
        try:
            self._draw()
        except (ValueError, TypeError, IndexError) as exc:
            self.status.set(str(exc))

    def _draw(self) -> None:
        nfft = self.fft_size.get()
        overlap = self.overlap.get()
        if nfft < 16 or not 0 <= overlap < 1:
            raise ValueError("FFT size must be at least 16 and overlap must be in [0, 1).")
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        self.cutoff_artists = []
        self.axes.set_facecolor(THEME["plot"])
        self.axes.tick_params(colors=THEME["muted"], labelsize=10)
        for spine in self.axes.spines.values():
            spine.set_color(THEME["border"])
        record = self.recording
        data = record.mono.astype(np.float64, copy=False)
        fs = float(record.sample_rate)
        t = np.arange(len(data)) / fs
        kind = self.kind.get()
        self.axes.set_title(f"{record.name} — {kind}")

        if kind == "Spectrogram":
            segment = min(nfft, len(data))
            if segment < 16:
                raise ValueError("Recording is too short for a spectrogram.")
            cache = self.app.spectrogram_cache
            key = (id(record), segment, round(overlap, 4), self.window_type.get())
            if key in cache:
                times, frequencies, db = cache[key]
            else:
                max_columns, max_rows = 1400, 700
                natural_hop = max(1, int(segment * (1 - overlap)))
                full_count = max(1, 1 + (len(data) - segment) // natural_hop)
                count = min(max_columns, max(1, 4_000_000 // segment), full_count)
                starts = np.linspace(0, max(0, len(data) - segment), count).astype(np.int64)
                frames = data[starts[:, None] + np.arange(segment)[None, :]]
                taper = get_window(self.window_type.get(), segment, fftbins=True)
                z = rfft(frames * taper, axis=1).T / max(float(taper.sum()), 1.0)
                frequencies = rfftfreq(segment, 1 / fs)
                times = (starts + segment / 2) / fs
                if len(frequencies) > max_rows:
                    keep = np.linspace(0, len(frequencies) - 1, max_rows).astype(int)
                    frequencies, z = frequencies[keep], z[keep]
                db = 20 * np.log10(np.maximum(np.abs(z), 1e-10))
                if len(cache) >= 6:
                    cache.pop(next(iter(cache)))
                cache[key] = (times, frequencies, db)
            mesh = self.axes.pcolormesh(times, frequencies, db, shading="auto", cmap="magma", vmin=max(-100, float(np.max(db)) - 80), vmax=float(np.max(db)))
            self.axes.set(xlabel="Time (s)", ylabel="Frequency (Hz)")
            self.initial_limits = ((0, min(record.duration, max(0.1, nfft * 12 / fs))), (0, min(fs / 2, fs * 32 / nfft)))
            self.figure.colorbar(mesh, ax=self.axes, label="Magnitude (dB)")
        elif kind == "Power spectrum (dB/Hz)":
            segment = min(nfft, len(data))
            frequencies, power = signal.welch(data, fs=fs, window=self.window_type.get(), nperseg=segment, noverlap=min(segment - 1, int(segment * overlap)))
            self.axes.plot(frequencies, 10 * np.log10(np.maximum(power, 1e-20)), color="#64d7c8", linewidth=1)
            self.axes.set(xlabel="Frequency (Hz)", ylabel="Power (dB/Hz)", xlim=(0, fs / 2))
            self.initial_limits = ((0, fs / 2), self.axes.get_ylim())
        elif kind == "Complex spectrum":
            values = fft(data)
            frequencies = fftfreq(len(data), 1 / fs)
            visible = frequencies >= 0
            self.axes.plot(frequencies[visible], values.real[visible], label="Real", linewidth=0.8)
            self.axes.plot(frequencies[visible], values.imag[visible], label="Imaginary", linewidth=0.8)
            self.axes.set(xlabel="Frequency (Hz)", ylabel="FFT coefficient", title="Complex FFT = real component + i × imaginary component")
            self.axes.legend()
            self.initial_limits = ((0, fs / 2), self.axes.get_ylim())
        elif kind in ("Real", "Amplitude envelope", "Phase (wrapped)", "Phase (unwrapped)", "Instant frequency", "Frequency difference"):
            analytic = hilbert(data)
            phase = np.angle(analytic)
            if kind == "Real":
                values, ylabel = data, "Amplitude"
            elif kind == "Amplitude envelope":
                values, ylabel = np.abs(analytic), "Amplitude"
            elif kind == "Phase (wrapped)":
                values, ylabel = phase, "Phase (radians, wrapped)"
                self.axes.set_ylim(-np.pi, np.pi)
            elif kind == "Phase (unwrapped)":
                values, ylabel = np.unwrap(phase), "Phase (radians)"
            else:
                inst_frequency = np.gradient(np.unwrap(phase)) * fs / (2 * np.pi)
                values = np.gradient(inst_frequency) * fs if kind == "Frequency difference" else inst_frequency
                ylabel = "Frequency difference (Hz/s)" if kind == "Frequency difference" else "Frequency (Hz)"
            stride = max(1, int(np.ceil(len(t) / 100000)))
            self.axes.plot(t[::stride], values[::stride], color="#64d7c8", linewidth=0.8)
            self.axes.set(xlabel="Time (s)", ylabel=ylabel)
            self.initial_limits = ((0, record.duration), self.axes.get_ylim())
        elif kind == "Correlation":
            lag = record.fields.get("lag_seconds")
            if lag is not None:
                stride = max(1, int(np.ceil(len(lag) / 100000)))
                self.axes.plot(lag[::stride], data[::stride], color="#64d7c8", linewidth=0.8)
            else:
                self.axes.text(0.5, 0.55, "Cross-correlation value versus lag.\nThe tallest peak estimates the time offset\nbetween the selected clip and the recording.", transform=self.axes.transAxes, ha="center", color=THEME["foreground"])
            self.axes.set(xlabel="Lag (s)", ylabel="Cross-correlation", title="Peak lag estimates alignment / delay")
            self.initial_limits = (self.axes.get_xlim(), self.axes.get_ylim())

        if kind == "Spectrogram":
            self.axes.set_xlim(*self.initial_limits[0])
            self.axes.set_ylim(*self.initial_limits[1])
        self.canvas.draw_idle()
        self._apply_drawn_artists()
        if self._selection_callback:
            self._selection_callback.disconnect_events()
        if kind == "Spectrogram":
            self._selection_callback = RectangleSelector(self.axes, self._on_rectangle, useblit=True, props={"facecolor": "#49c5b6", "edgecolor": "#64d7c8", "alpha": 0.2})
        elif kind in ("Power spectrum (dB/Hz)", "Complex spectrum"):
            self._selection_callback = SpanSelector(self.axes, self._on_frequency_select, "horizontal", useblit=True, props={"facecolor": "#e6a64c", "alpha": 0.25})
        elif kind != "Correlation":
            self._selection_callback = SpanSelector(self.axes, self._on_select, "horizontal", useblit=True, props={"facecolor": "#49c5b6", "alpha": 0.2})

    def _on_select(self, start: float, end: float) -> None:
        self.selection = (min(start, end), max(start, end))
        self.app.set_selection(self, *self.selection)

    def _on_frequency_select(self, start: float, end: float) -> None:
        self.frequency_selection = (min(start, end), max(start, end))
        self.status.set(f"Frequency selection: {self.frequency_selection[0]:.3f}–{self.frequency_selection[1]:.3f} Hz")
        self._set_cutoff_handles(*self.frequency_selection)

    def _on_rectangle(self, press: Any, release: Any) -> None:
        if press.xdata is None or release.xdata is None or press.ydata is None or release.ydata is None:
            return
        self.selection = (min(press.xdata, release.xdata), max(press.xdata, release.xdata))
        self.frequency_selection = (min(press.ydata, release.ydata), max(press.ydata, release.ydata))
        self._set_cutoff_handles(*self.frequency_selection)
        self.app.set_selection(self, *self.selection)
        self.status.set(f"Selected {self.selection[0]:.4g}–{self.selection[1]:.4g} s, {self.frequency_selection[0]:.4g}–{self.frequency_selection[1]:.4g} Hz")

    def _toggle_fullscreen(self) -> None:
        self.window.state("normal" if self.window.state() == "zoomed" else "zoomed")

    def _on_plot_press(self, event: Any) -> None:
        if event.inaxes is not self.axes or event.xdata is None or event.ydata is None:
            return
        if getattr(self.toolbar, "mode", ""):
            return
        if self.draw_mode.get() != "Off":
            x, y = self._draw_coordinates(event)
            self._drawing_points = [(x, y)]
            if self.draw_mode.get() == "Point":
                artist, = self.axes.plot([x], [y], marker="o", linestyle="none", color=self.draw_color.get(), markersize=max(2, self.draw_width.get() * 2), transform=self._draw_transform())
                artist._gui_mode = "Point"
                artist._gui_anchor = self.anchor_mode.get()
                self.drawn_artists.append(artist)
                self._save_drawings()
            else:
                artist, = self.axes.plot([x], [y], color=self.draw_color.get(), linewidth=max(0.5, self.draw_width.get()), transform=self._draw_transform())
                artist._gui_mode = self.draw_mode.get()
                artist._gui_anchor = self.anchor_mode.get()
                self.drawn_artists.append(artist)
                self._drawing_artist = artist
            self.canvas.draw_idle()
            return
        if self.cutoff_artists:
            if self.kind.get() == "Spectrogram":
                value, span = event.ydata, np.ptp(self.axes.get_ylim())
                get_position = lambda line: line.get_ydata()[0]
            else:
                value, span = event.xdata, np.ptp(self.axes.get_xlim())
                get_position = lambda line: line.get_xdata()[0]
            nearest = min(self.cutoff_artists, key=lambda line: abs(value - get_position(line)))
            if abs(value - get_position(nearest)) <= 0.02 * max(span, 1e-9):
                self._drag_cutoff = nearest
                return
        if self.kind.get() in ("Power spectrum (dB/Hz)", "Complex spectrum"):
            self.clicked_frequency = float(event.xdata)
            self.status.set(f"Clicked frequency: {self.clicked_frequency:.4f} Hz")

    def _on_plot_motion(self, event: Any) -> None:
        if self._drag_cutoff is not None and event.inaxes is self.axes and event.xdata is not None:
            if self.kind.get() == "Spectrogram" and event.ydata is not None:
                self._drag_cutoff.set_ydata([event.ydata, event.ydata])
            elif event.xdata is not None:
                self._drag_cutoff.set_xdata([event.xdata, event.xdata])
            values = sorted(line.get_ydata()[0] if self.kind.get() == "Spectrogram" else line.get_xdata()[0] for line in self.cutoff_artists)
            self.frequency_selection = (values[0], values[1])
            self.status.set(f"Filter handles: {values[0]:.3f}–{values[1]:.3f} Hz")
            self.canvas.draw_idle()
        elif self.draw_mode.get() in ("Line", "Brush") and getattr(self, "_drawing_artist", None) is not None and event.inaxes is self.axes and event.xdata is not None and event.ydata is not None:
            if self.draw_mode.get() == "Brush" and time.monotonic() - self._last_brush_draw < 0.025:
                return
            self._last_brush_draw = time.monotonic()
            point = self._draw_coordinates(event)
            if self.draw_mode.get() == "Line":
                self._drawing_points = [self._drawing_points[0], point]
            elif not self._drawing_points or abs(point[0] - self._drawing_points[-1][0]) + abs(point[1] - self._drawing_points[-1][1]) > 1e-4:
                self._drawing_points.append(point)
            xs, ys = zip(*self._drawing_points)
            self._drawing_artist.set_data(xs, ys)
            self._drawing_artist._gui_points = tuple(self._drawing_points)
            self.canvas.draw_idle()

    def _on_plot_release(self, _event: Any) -> None:
        self._drag_cutoff = None
        if getattr(self, "_drawing_artist", None) is not None:
            self._save_drawings()
            self._drawing_artist = None
            self._drawing_points = []

    def _draw_coordinates(self, event: Any) -> tuple[float, float]:
        if self.anchor_mode.get() == "Screen":
            return tuple(self.axes.transAxes.inverted().transform((event.x, event.y)))
        return float(event.xdata), float(event.ydata)

    def _draw_transform(self) -> Any:
        return self.axes.transAxes if self.anchor_mode.get() == "Screen" else self.axes.transData

    def _save_drawings(self) -> None:
        self._saved_drawings = []
        for artist in self.drawn_artists:
            points = getattr(artist, "_gui_points", tuple(zip(artist.get_xdata(), artist.get_ydata())))
            mode = getattr(artist, "_gui_mode", "Point" if artist.get_marker() == "o" else "Line")
            anchor = getattr(artist, "_gui_anchor", self.anchor_mode.get())
            self._saved_drawings.append((mode, artist.get_color(), artist.get_linewidth(), anchor, points))

    def _apply_drawn_artists(self) -> None:
        saved = getattr(self, "_saved_drawings", [])
        self.drawn_artists = []
        for mode, color, width, anchor, points in saved:
            transform = self.axes.transAxes if anchor == "Screen" else self.axes.transData
            xs, ys = zip(*points)
            artist, = self.axes.plot(xs, ys, marker="o" if mode == "Point" else None, linestyle="none" if mode == "Point" else "-", color=color, linewidth=width, markersize=max(2, width * 2), transform=transform)
            artist._gui_mode, artist._gui_anchor, artist._gui_points = mode, anchor, points
            self.drawn_artists.append(artist)

    def stop_drawing(self) -> None:
        self.draw_mode.set("Off")
        self._drawing_points = []
        self._drawing_artist = None
        self.status.set("Drawing stopped.")

    def _on_escape(self, _event: Any) -> str:
        if self.draw_mode.get() != "Off":
            self.stop_drawing()
        else:
            self.close()
        return "break"

    def _set_cutoff_handles(self, low: float, high: float) -> None:
        for artist in self.cutoff_artists:
            artist.remove()
        if self.kind.get() == "Spectrogram":
            self.cutoff_artists = [self.axes.axhline(value, color="#ffbe55", linestyle="--", linewidth=1.5) for value in (low, high)]
        else:
            self.cutoff_artists = [self.axes.axvline(value, color="#ffbe55", linestyle="--", linewidth=1.5) for value in (low, high)]
        self.canvas.draw_idle()

    def undo_drawing(self) -> None:
        if self.drawn_artists:
            self.drawn_artists.pop().remove()
            self._save_drawings()
            self.canvas.draw_idle()

    def clear_drawing(self) -> None:
        for artist in self.drawn_artists:
            artist.remove()
        self.drawn_artists.clear()
        self._saved_drawings = []
        self.canvas.draw_idle()

    def reset_zoom(self) -> None:
        self.axes.set_xlim(0, self.recording.duration if self.kind.get() not in ("Power spectrum (dB/Hz)", "Complex spectrum") else self.recording.sample_rate / 2)
        if self.kind.get() == "Spectrogram":
            self.axes.set_ylim(0, self.recording.sample_rate / 2)
        else:
            self.axes.relim()
            self.axes.autoscale_view(scalex=False, scaley=True)
        self.canvas.draw_idle()

    def fit_initial(self) -> None:
        if hasattr(self, "initial_limits"):
            self.axes.set_xlim(*self.initial_limits[0])
            self.axes.set_ylim(*self.initial_limits[1])
            self.canvas.draw_idle()

    def close(self) -> None:
        self.app.close_plot(self)
