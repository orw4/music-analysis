"""Interactive instrument-recording comparison GUI.

Run ``python instrument_analysis_gui.py`` from the project environment. The
interface uses Tkinter (included with most Python installations), Matplotlib,
NumPy, and SciPy. It opens several recordings, displays multiple plot panels,
and provides basic analysis, filtering, selection, correlation, markers,
shortcuts, and derived-signal tools. No audio is analyzed until the user opens
it in this GUI.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import io
import json
import threading
import subprocess
import tkinter as tk
import wave
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.ticker import FuncFormatter
from matplotlib.widgets import SpanSelector
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert

from change_speed_tone_amp import AmplitudeMode, AmplitudeRule, change_amplitude, change_speed, change_tone
from constants import (
    DEFAULT_SPECTROGRAM_FFT_SIZE,
    DEFAULT_SPEED_OVERLAP,
    DEFAULT_SPEED_WINDOW_SIZE,
    SEMITONES_PER_OCTAVE,
    DEFAULT_TONE_OVERLAP,
    DEFAULT_TONE_WINDOW_SIZE,
    DEFAULT_WINDOW_OVERLAP,
    DEFAULT_WINDOW_TYPE,
)
from read_write import read


SHORTCUTS_FILE = Path(__file__).with_name("instrument_gui_shortcuts.json")
DEFAULT_SHORTCUTS = {
    "open_files": "Ctrl+O", "new_panel": "Ctrl+N", "close_panel": "Ctrl+W",
    "play_selection": "Ctrl+Return",
    "plot_selection": "Ctrl+Shift+P", "add_marker": "M", "toggle_marker_persistence": "P",
    "help": "F1", "search_shortcuts": "Ctrl+K", "move_panel_up": "Alt+Up",
    "move_panel_down": "Alt+Down", "draw_line": "L", "correlate_selection": "Ctrl+R",
}
PLOT_TYPES = ("Spectrogram", "Power spectrum", "Complex spectrum", "Real", "AM", "Phase", "Frequency", "Frequency difference", "Correlation")
WINDOWS = ("hann", "hamming", "blackman", "bartlett", "boxcar", "kaiser")


@dataclass
class Recording:
    name: str
    path: str
    samples: np.ndarray
    sample_rate: float
    fields: dict[str, np.ndarray] = field(default_factory=dict)
    markers: list[tuple[str, str, float, float]] = field(default_factory=list)

    @property
    def mono(self) -> np.ndarray:
        return self.samples if self.samples.ndim == 1 else self.samples.mean(axis=1)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


class PlotPanel:
    """One independently configurable plot with interactive annotations."""

    def __init__(self, app: "InstrumentAnalysisApp", parent: ttk.Frame, index: int):
        self.app, self.index = app, index
        self.frame = ttk.LabelFrame(parent, text=f"Display {index + 1}", padding=5)
        self.record_list = tk.Listbox(self.frame, selectmode=tk.EXTENDED, height=3, exportselection=False)
        self.record_list.grid(row=0, column=0, columnspan=16, sticky="ew")
        self.kind = tk.StringVar(value="Spectrogram")
        ttk.Combobox(self.frame, textvariable=self.kind, values=PLOT_TYPES, state="readonly", width=22).grid(row=0, column=3, sticky="ew")
        self.fft_size = tk.IntVar(value=DEFAULT_SPECTROGRAM_FFT_SIZE)
        self.overlap = tk.DoubleVar(value=DEFAULT_WINDOW_OVERLAP)
        self.window = tk.StringVar(value=DEFAULT_WINDOW_TYPE)
        self.power = tk.DoubleVar(value=2.0)
        ttk.Label(self.frame, text="FFT").grid(row=1, column=0, sticky="e")
        ttk.Entry(self.frame, textvariable=self.fft_size, width=8).grid(row=1, column=1)
        ttk.Label(self.frame, text="Overlap").grid(row=1, column=2, sticky="e")
        ttk.Entry(self.frame, textvariable=self.overlap, width=8).grid(row=1, column=3, sticky="w")
        ttk.Label(self.frame, text="Window").grid(row=1, column=4, sticky="e")
        ttk.Combobox(self.frame, textvariable=self.window, values=WINDOWS, state="readonly", width=9).grid(row=1, column=5, sticky="w")
        ttk.Label(self.frame, text="Power").grid(row=1, column=6, sticky="e")
        ttk.Entry(self.frame, textvariable=self.power, width=6).grid(row=1, column=7, sticky="w")
        self.cmap = tk.StringVar(value="magma")
        ttk.Label(self.frame, text="Color map").grid(row=1, column=8, sticky="e")
        ttk.Combobox(self.frame, textvariable=self.cmap, values=plt.colormaps(), state="readonly", width=11).grid(row=1, column=9, sticky="w")
        self.color_by = tk.StringVar(value="Amplitude")
        ttk.Label(self.frame, text="Color by").grid(row=1, column=12, sticky="e")
        ttk.Combobox(self.frame, textvariable=self.color_by, values=("Amplitude", "Frequency", "Time", "X modulo", "Y modulo"), state="readonly", width=11).grid(row=1, column=13, sticky="w")
        self.modulo = tk.DoubleVar(value=12.0)
        ttk.Label(self.frame, text="Modulo").grid(row=1, column=14, sticky="e")
        ttk.Entry(self.frame, textvariable=self.modulo, width=7).grid(row=1, column=15, sticky="w")
        self.share_x = tk.BooleanVar(value=False)
        self.share_y = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.frame, text="Link X", variable=self.share_x, command=self.app.link_axes).grid(row=1, column=10)
        ttk.Checkbutton(self.frame, text="Link Y", variable=self.share_y, command=self.app.link_axes).grid(row=1, column=11)
        controls = ttk.Frame(self.frame)
        controls.grid(row=2, column=0, columnspan=16, sticky="ew")
        for label, action in (("Plot", self.draw), ("Play selection", lambda: app.open_playback_dialog(self)), ("↑", lambda: app.move_panel(self, -1)), ("↓", lambda: app.move_panel(self, 1)), ("Close", self.close), ("Selection → plot", lambda: app.plot_selection(self)), ("Correlate selection", lambda: app.correlate(self))):
            ttk.Button(controls, text=label, command=action).pack(side=tk.LEFT, padx=2)
        self.figure, self.ax = plt.subplots(figsize=(8, 3.2), constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.frame)
        self.canvas.get_tk_widget().grid(row=3, column=0, columnspan=16, sticky="nsew")
        self.toolbar_frame = ttk.Frame(self.frame)
        self.toolbar_frame.grid(row=4, column=0, columnspan=16, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.toolbar_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.grid(row=0, column=0, sticky="ew")
        self.selector: SpanSelector | None = None
        self.selection: tuple[float, float] | None = None
        self.annotations: list[Any] = []
        self.persistent = tk.BooleanVar(value=False)
        self.freeze_grid = tk.BooleanVar(value=False)
        self.keep_marks = tk.BooleanVar(value=False)
        self._drag_guide: tuple[Any, str] | None = None
        ttk.Button(controls, text="Add grid", command=self.create_grid).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(controls, text="Freeze grid", variable=self.freeze_grid).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(controls, text="Keep marks with recording", variable=self.keep_marks).pack(side=tk.LEFT, padx=4)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(3, weight=1)
        self.refresh_recordings()

    def refresh_recordings(self) -> None:
        selected = set(self.selected_indices())
        self.record_list.delete(0, tk.END)
        for rec in self.app.recordings:
            self.record_list.insert(tk.END, rec.name)
        for i in selected:
            if i < self.record_list.size():
                self.record_list.selection_set(i)
        if not selected and self.record_list.size():
            self.record_list.selection_set(0)

    def selected_indices(self) -> list[int]:
        return list(self.record_list.curselection())

    def draw(self) -> None:
        indices = self.selected_indices()
        if not indices:
            messagebox.showinfo("Choose a recording", "Select one or more recordings for this display.")
            return
        try:
            self._draw_selected(indices)
        except (ValueError, TypeError, IndexError) as exc:
            messagebox.showerror("Cannot draw display", str(exc))

    def _draw_selected(self, indices: list[int]) -> None:
        self.app._axis_callbacks.discard(id(self.ax))
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self._color_mappable = None
        self.ax.set_title(f"{self.kind.get()} — " + ", ".join(self.app.recordings[i].name for i in indices))
        kind = self.kind.get()
        if not np.isfinite(self.power.get()) or self.power.get() <= 0:
            raise ValueError("The power exponent must be finite and greater than 0.")
        for i in indices:
            rec = self.app.recordings[i]
            data = rec.mono.astype(float, copy=False)
            t = np.arange(len(data)) / rec.sample_rate
            label = rec.name
            if kind == "Spectrogram":
                nfft = self._valid_fft_size()
                segment_size = min(nfft, len(data))
                noverlap = min(int(segment_size * self.overlap.get()), segment_size - 1)
                frequencies, times, z = signal.stft(data, fs=rec.sample_rate, window=self._window(), nperseg=segment_size, noverlap=noverlap, boundary=None)
                mode = self.color_by.get()
                if mode == "Amplitude":
                    color_values = np.abs(z) ** self.power.get()
                elif mode == "Frequency":
                    color_values = np.broadcast_to(frequencies[:, np.newaxis], z.shape)
                elif mode == "Time":
                    color_values = np.broadcast_to(times[np.newaxis, :], z.shape)
                elif mode == "X modulo":
                    color_values = np.broadcast_to(np.mod(times[np.newaxis, :], self._modulo_value()), z.shape)
                else:
                    color_values = np.broadcast_to(np.mod(frequencies[:, np.newaxis], self._modulo_value()), z.shape)
                mesh = self.ax.pcolormesh(times, frequencies, color_values, shading="auto", cmap=self.cmap.get(), alpha=1.0 if len(indices) == 1 else 0.55)
                self._color_mappable = mesh
                continue
            if kind == "Power spectrum":
                nfft = self._valid_fft_size()
                segment_size = min(nfft, len(data))
                freq, pxx = signal.welch(data, fs=rec.sample_rate, window=self._window(), nperseg=segment_size, noverlap=min(int(segment_size * self.overlap.get()), segment_size - 1))
                self._plot_colored(freq, pxx ** (self.power.get() / 2), label, frequency=freq)
            elif kind == "Complex spectrum":
                values = fft(data)
                freq = fftfreq(len(data), 1 / rec.sample_rate)
                mask = freq >= 0
                self._plot_colored(freq[mask], values.real[mask], f"{label} real", frequency=freq[mask])
                self._plot_colored(freq[mask], values.imag[mask], f"{label} imag", frequency=freq[mask])
            elif kind == "Real":
                self._plot_colored(t, data, label)
            elif kind == "AM":
                self._plot_colored(t, np.abs(hilbert(data)), label)
            elif kind == "Phase":
                analytic = hilbert(data)
                self._plot_colored(t, np.unwrap(np.angle(analytic)), label)
            elif kind in ("Frequency", "Frequency difference"):
                frequency = np.gradient(np.unwrap(np.angle(hilbert(data)))) * rec.sample_rate / (2 * np.pi)
                if kind == "Frequency difference":
                    frequency = np.gradient(frequency) * rec.sample_rate
                    self.ax.set_ylabel("Hz/s")
                else:
                    self.ax.set_ylabel("Hz (instantaneous estimate)")
                self._plot_colored(t, frequency, label, frequency=frequency)
            elif kind == "Correlation":
                self._plot_colored(np.arange(len(data)) / rec.sample_rate, data, label)
        self.ax.set_xlabel("Time (s)" if kind not in ("Power spectrum", "Complex spectrum") else "Frequency (Hz)")
        self.ax.grid(True, alpha=0.25)
        self._apply_modulo_axes()
        self.annotations.clear()
        for i in indices:
            for marker_kind, plot_kind, x, y in self.app.recordings[i].markers:
                if plot_kind == kind:
                    self._render_marker(marker_kind, x, y)
        if len(indices) > 1 or kind != "Spectrogram":
            self.ax.legend(loc="upper right")
        if kind == "Spectrogram":
            self.ax.set_ylabel("Frequency (Hz)")
            color_label = f"Amplitude^{self.power.get():g}" if self.color_by.get() == "Amplitude" else self.color_by.get()
            self.figure.colorbar(self._color_mappable, ax=self.ax, label=color_label)
        elif self._color_mappable is not None:
            self.figure.colorbar(self._color_mappable, ax=self.ax, label=self.color_by.get())
        self.canvas.draw_idle()
        self.app.link_axes()
        if self.selector:
            self.selector.disconnect_events()
        if kind not in ("Power spectrum", "Complex spectrum"):
            self.selector = SpanSelector(self.ax, self._on_select, "horizontal", useblit=True, props={"alpha": 0.2, "facecolor": "tab:orange"})

    def _valid_fft_size(self) -> int:
        n = self.fft_size.get()
        overlap = self.overlap.get()
        if n < 2 or not 0 <= overlap < 1:
            raise ValueError("FFT size must be at least 2 and overlap must be from 0 inclusive to 1 exclusive.")
        return n

    def _plot_colored(self, x: np.ndarray, y: np.ndarray, label: str, frequency: np.ndarray | None = None) -> None:
        stride = max(1, int(np.ceil(len(x) / 100000)))
        x, y = x[::stride], y[::stride]
        if frequency is not None:
            frequency = frequency[::stride]
        mode = self.color_by.get()
        if mode == "Amplitude":
            colors = np.abs(y)
        elif mode == "Frequency":
            colors = frequency if frequency is not None else x
        elif mode == "Time":
            colors = x
        elif mode == "X modulo":
            colors = np.mod(x, self._modulo_value())
        else:
            colors = np.mod(y, self._modulo_value())
        self._color_mappable = self.ax.scatter(x, y, c=colors, cmap=self.cmap.get(), s=2, label=label, rasterized=True)

    def _modulo_value(self) -> float:
        value = self.modulo.get()
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Modulo must be finite and greater than 0.")
        return value

    def _apply_modulo_axes(self) -> None:
        mode = self.color_by.get()
        if mode == "X modulo":
            modulus = self._modulo_value()
            self.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value % modulus:g}"))
        elif mode == "Y modulo":
            modulus = self._modulo_value()
            self.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value % modulus:g}"))

    def _window(self) -> Any:
        name = self.window.get()
        if name == "kaiser":
            return ("kaiser", 8.6)
        return name

    def _on_select(self, xmin: float, xmax: float) -> None:
        self.selection = (min(xmin, xmax), max(xmin, xmax))
        self.app.status.set(f"Selection: {self.selection[0]:.6f}–{self.selection[1]:.6f} s")

    def add_marker(self, x: float | None = None, y: float | None = None, vertical: bool = True) -> None:
        if x is None or y is None:
            if not self.ax.has_data():
                return
            x = self.ax.get_xlim()[0] + 0.5 * (self.ax.get_xlim()[1] - self.ax.get_xlim()[0])
            y = self.ax.get_ylim()[0] + 0.5 * (self.ax.get_ylim()[1] - self.ax.get_ylim()[0])
        marker_kind = "vertical" if vertical else "horizontal"
        self._render_marker(marker_kind, x, y)
        if self.keep_marks.get():
            for index in self.selected_indices():
                self.app.recordings[index].markers.append((marker_kind, self.kind.get(), x, y))
        self.canvas.draw_idle()
        self.app.status.set(f"Marker coordinates: x={x:.8g}, y={y:.8g}")

    def _render_marker(self, marker_kind: str, x: float, y: float) -> None:
        if marker_kind == "vertical":
            artist = self.ax.axvline(x, color="cyan", linewidth=1.2)
        elif marker_kind == "horizontal":
            artist = self.ax.axhline(y, color="cyan", linewidth=1.2)
        else:
            artist = self.ax.scatter([x], [y], color="cyan", s=30, zorder=10)
        annotation = self.ax.annotate(f"x={x:.6g}, y={y:.6g}", (x, y), xytext=(5, 6), textcoords="offset points", color="cyan", fontsize=8)
        self.annotations.extend([artist, annotation])

    def create_grid(self) -> None:
        columns = simpledialog.askinteger("Grid", "Number of vertical cells:", parent=self.frame, initialvalue=4, minvalue=1, maxvalue=40)
        if columns is None:
            return
        rows = simpledialog.askinteger("Grid", "Number of horizontal cells:", parent=self.frame, initialvalue=3, minvalue=1, maxvalue=40)
        if rows is None:
            return
        for line in list(self.ax.lines):
            if getattr(line, "_instrument_grid_guide", False):
                line.remove()
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        for fraction in np.linspace(0, 1, columns + 1)[1:-1]:
            line = self.ax.axvline(x0 + fraction * (x1 - x0), color="white", alpha=0.75, linewidth=0.8)
            line._instrument_grid_guide = True
        for fraction in np.linspace(0, 1, rows + 1)[1:-1]:
            line = self.ax.axhline(y0 + fraction * (y1 - y0), color="white", alpha=0.75, linewidth=0.8)
            line._instrument_grid_guide = True
        self.canvas.mpl_connect("button_press_event", self._grid_press)
        self.canvas.mpl_connect("motion_notify_event", self._grid_motion)
        self.canvas.mpl_connect("button_release_event", self._grid_release)
        self.canvas.draw_idle()

    def _grid_press(self, event: Any) -> None:
        if self.freeze_grid.get() or event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        for line in self.ax.lines:
            if not getattr(line, "_instrument_grid_guide", False):
                continue
            if line.get_xdata()[0] == line.get_xdata()[-1]:
                if abs(event.xdata - line.get_xdata()[0]) <= 0.025 * np.ptp(self.ax.get_xlim()):
                    self._drag_guide = (line, "x")
                    return
            elif abs(event.ydata - line.get_ydata()[0]) <= 0.025 * np.ptp(self.ax.get_ylim()):
                self._drag_guide = (line, "y")
                return

    def _grid_motion(self, event: Any) -> None:
        if self._drag_guide is None or event.inaxes is not self.ax:
            return
        line, direction = self._drag_guide
        if direction == "x" and event.xdata is not None:
            line.set_xdata([event.xdata, event.xdata])
        elif direction == "y" and event.ydata is not None:
            line.set_ydata([event.ydata, event.ydata])
        self.canvas.draw_idle()

    def _grid_release(self, _event: Any) -> None:
        self._drag_guide = None

    def close(self) -> None:
        self.app.remove_panel(self)


class InstrumentAnalysisApp:
    """Main window and recording collection."""

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Music Instrument Analysis")
        root.geometry("1500x950")
        self.recordings: list[Recording] = []
        self.panels: list[PlotPanel] = []
        self._axis_callbacks: set[int] = set()
        self._syncing_axes = False
        self._playback_thread: threading.Thread | None = None
        self._playback_backend: str | None = None
        self.shortcuts = self._load_shortcuts()
        self.status = tk.StringVar(value="Open audio files to begin. Select plot ranges by dragging across a panel.")
        self._build_layout()
        self._bind_shortcuts()

    def _build_layout(self) -> None:
        toolbar = ttk.Frame(self.root, padding=5)
        toolbar.pack(fill=tk.X)
        actions = (("Open recordings", self.open_files), ("New display", self.add_panel), ("Filter selected", self.filter_recording), ("Transform copy", self.transform_copy), ("Derived field", self.derived_field), ("Draw on screen", self.toggle_screen_drawing), ("Shortcuts", self.show_shortcuts), ("Save audio", self.save_recording))
        for label, action in actions:
            ttk.Button(toolbar, text=label, command=action).pack(side=tk.LEFT, padx=2)
        ttk.Label(toolbar, text="Display order: use ↑ and ↓ in each panel").pack(side=tk.RIGHT, padx=8)
        pane = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True)
        collection_frame = ttk.LabelFrame(pane, text="Recordings", padding=5)
        pane.add(collection_frame, weight=0)
        self.collection = tk.Listbox(collection_frame, selectmode=tk.EXTENDED, width=27, exportselection=False)
        self.collection.pack(fill=tk.BOTH, expand=True)
        ttk.Label(collection_frame, text="Double click to rename").pack(fill=tk.X)
        self.collection.bind("<Double-Button-1>", self.rename_recording)
        display_frame = ttk.Frame(pane)
        pane.add(display_frame, weight=1)
        self.panel_canvas = tk.Canvas(display_frame, highlightthickness=0)
        self.panel_canvas.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(display_frame, orient=tk.VERTICAL, command=self.panel_canvas.yview)
        self.panel_canvas.configure(yscrollcommand=scroll.set)
        scroll.grid(row=0, column=1, sticky="ns")
        display_frame.rowconfigure(0, weight=1)
        display_frame.columnconfigure(0, weight=1)
        self.panel_host = ttk.Frame(self.panel_canvas)
        self.panel_canvas_window = self.panel_canvas.create_window((0, 0), window=self.panel_host, anchor="nw")
        self.panel_host.bind("<Configure>", lambda _e: self.panel_canvas.configure(scrollregion=self.panel_canvas.bbox("all")))
        self.panel_canvas.bind("<Configure>", lambda e: self.panel_canvas.itemconfigure(self.panel_canvas_window, width=e.width))
        self.root.bind_all("<MouseWheel>", lambda e: self.panel_canvas.yview_scroll(int(-e.delta / 120), "units"))
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN, anchor="w").pack(fill=tk.X, side=tk.BOTTOM)
        self.add_panel()

    def open_files(self) -> None:
        paths = filedialog.askopenfilenames(title="Open audio recordings", filetypes=[("Audio files", "*.wav *.flac *.ogg *.oga *.aiff *.aif *.au *.mp3 *.aac *.m4a *.mp4 *.opus *.wma"), ("All files", "*.*")])
        for path in paths:
            try:
                audio = read(path, change_to_1d_array=False)
                self.recordings.append(Recording(Path(path).name, path, audio, _audio_sample_rate(path)))
            except Exception as exc:
                messagebox.showerror("Could not open recording", f"{path}\n\n{exc}")
        self.refresh_recordings()
        self.status.set(f"Opened {len(paths)} file(s). Sample rates were read from file metadata.")

    def refresh_recordings(self) -> None:
        self.collection.delete(0, tk.END)
        for rec in self.recordings:
            self.collection.insert(tk.END, rec.name)
        for panel in self.panels:
            panel.refresh_recordings()

    def add_panel(self) -> PlotPanel:
        panel = PlotPanel(self, self.panel_host, len(self.panels))
        self.panels.append(panel)
        self._repack_panels()
        return panel

    def remove_panel(self, panel: PlotPanel) -> None:
        if len(self.panels) <= 1:
            messagebox.showinfo("Display required", "Keep at least one display open.")
            return
        self.panels.remove(panel)
        self._axis_callbacks.discard(id(panel.ax))
        panel.figure.clear()
        panel.frame.destroy()
        self._repack_panels()

    def move_panel(self, panel: PlotPanel, direction: int) -> None:
        i = self.panels.index(panel)
        j = i + direction
        if 0 <= j < len(self.panels):
            self.panels[i], self.panels[j] = self.panels[j], self.panels[i]
            self._repack_panels()

    def _repack_panels(self) -> None:
        for i, panel in enumerate(self.panels):
            panel.index = i
            panel.frame.configure(text=f"Display {i + 1}")
            panel.frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def link_axes(self) -> None:
        for panel in self.panels:
            axis_id = id(panel.ax)
            if axis_id not in self._axis_callbacks:
                panel.ax.callbacks.connect("xlim_changed", lambda _ax, p=panel: self._sync_axis(p, "x"))
                panel.ax.callbacks.connect("ylim_changed", lambda _ax, p=panel: self._sync_axis(p, "y"))
                self._axis_callbacks.add(axis_id)
        for dimension in ("x", "y"):
            linked = [p for p in self.panels if (p.share_x if dimension == "x" else p.share_y)]
            if len(linked) < 2:
                continue
            self._syncing_axes = True
            try:
                limits = linked[0].ax.get_xlim() if dimension == "x" else linked[0].ax.get_ylim()
                for panel in linked[1:]:
                    (panel.ax.set_xlim if dimension == "x" else panel.ax.set_ylim)(limits)
                    panel.canvas.draw_idle()
            finally:
                self._syncing_axes = False

    def _sync_axis(self, source: PlotPanel, dimension: str) -> None:
        enabled = source.share_x if dimension == "x" else source.share_y
        if self._syncing_axes or not enabled:
            return
        self._syncing_axes = True
        try:
            limits = source.ax.get_xlim() if dimension == "x" else source.ax.get_ylim()
            for panel in self.panels:
                linked = panel.share_x if dimension == "x" else panel.share_y
                if panel is not source and linked:
                    (panel.ax.set_xlim if dimension == "x" else panel.ax.set_ylim)(limits)
                    panel.canvas.draw_idle()
        finally:
            self._syncing_axes = False

    def plot_selection(self, source: PlotPanel) -> None:
        if source.selection is None:
            messagebox.showinfo("Select a range", "Drag across a time-domain or spectrogram display first.")
            return
        indices = source.selected_indices()
        if not indices:
            return
        lo, hi = source.selection
        new_panel = self.add_panel()
        new_panel.kind.set("Real")
        for i in indices:
            rec = self.recordings[i]
            new_panel.record_list.selection_clear(0, tk.END)
            new_panel.record_list.selection_set(i)
            start, end = max(0, int(lo * rec.sample_rate)), min(len(rec.samples), int(hi * rec.sample_rate))
            if end <= start:
                raise ValueError("The selected range contains no samples.")
            copy = Recording(f"{rec.name} [{lo:.3f}–{hi:.3f}s]", rec.path, rec.samples[start:end].copy(), rec.sample_rate)
            self.recordings.append(copy)
        self.refresh_recordings()
        new_panel.record_list.selection_clear(0, tk.END)
        for i in range(len(self.recordings) - len(indices), len(self.recordings)):
            new_panel.record_list.selection_set(i)
        new_panel.draw()

    def correlate(self, panel: PlotPanel) -> None:
        if panel.selection is None or not panel.selected_indices():
            messagebox.showinfo("Select a range", "Select one recording and drag a time range first.")
            return
        rec = self.recordings[panel.selected_indices()[0]]
        start, end = (int(v * rec.sample_rate) for v in panel.selection)
        clip = rec.mono[max(0, start):min(len(rec.mono), end)]
        if len(clip) < 2:
            raise ValueError("The selected range is too short to correlate.")
        semitones = simpledialog.askfloat("Correlation preparation", "Change the selected segment by this many semitones (0 leaves its tone unchanged):", initialvalue=0.0)
        if semitones is None:
            return
        gain = simpledialog.askfloat("Correlation preparation", "Amplitude multiplier for the selected segment:", initialvalue=1.0)
        if gain is None:
            return
        shift_hz = simpledialog.askfloat("Correlation preparation", "Additional frequency shift in Hz (0 leaves frequencies unchanged):", initialvalue=0.0)
        if shift_hz is None:
            return
        if semitones:
            clip = change_tone(clip, semitones)
        if gain != 1.0:
            clip = change_amplitude(clip, [AmplitudeRule(mode=AmplitudeMode.LINEAR, amount=gain)], sample_rate=rec.sample_rate)
        if shift_hz:
            time = np.arange(len(clip)) / rec.sample_rate
            clip = np.real(clip * np.exp(2j * np.pi * shift_hz * time))
        target = rec.mono
        result = signal.correlate(target, clip, mode="full", method="fft")
        lags = signal.correlation_lags(len(target), len(clip), mode="full") / rec.sample_rate
        new = self.add_panel()
        new.kind.set("Correlation")
        new.ax.plot(lags, result)
        new.ax.set(xlabel="Lag (s)", ylabel="Correlation", title=f"Correlation of selection from {rec.name}")
        new.canvas.draw_idle()
        corr_rec = Recording(f"Correlation: {rec.name}", rec.path, result, rec.sample_rate)
        self.recordings.append(corr_rec)
        self.refresh_recordings()
        new.record_list.selection_clear(0, tk.END)
        new.record_list.selection_set(len(self.recordings) - 1)

    def open_playback_dialog(self, panel: PlotPanel) -> None:
        indices = panel.selected_indices()
        if not indices:
            messagebox.showinfo("Choose a recording", "Select one recording, or two recordings to mix, in this display.")
            return
        if len(indices) > 2:
            messagebox.showinfo("Select at most two", "Playback supports one recording or a mix of two recordings at a time.")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Play selected audio")
        dialog.geometry("680x430")
        dialog.transient(self.root)
        ttk.Label(dialog, text="Choose a separate time window for each selected recording.").grid(row=0, column=0, columnspan=6, sticky="w", padx=10, pady=8)
        ttk.Label(dialog, text="Recording").grid(row=1, column=0, padx=8, sticky="w")
        ttk.Label(dialog, text="Start (s)").grid(row=1, column=2, padx=4)
        ttk.Label(dialog, text="End (s)").grid(row=1, column=4, padx=4)
        time_fields: list[tuple[int, tk.StringVar, tk.StringVar]] = []
        for row, index in enumerate(indices, start=2):
            rec = self.recordings[index]
            selection = panel.selection
            start = max(0.0, selection[0]) if selection else 0.0
            end = min(rec.duration, selection[1]) if selection else rec.duration
            if end <= start:
                start, end = 0.0, rec.duration
            ttk.Label(dialog, text=rec.name, width=36).grid(row=row, column=0, columnspan=2, sticky="w", padx=8, pady=4)
            start_var, end_var = tk.StringVar(value=f"{start:.6g}"), tk.StringVar(value=f"{end:.6g}")
            ttk.Entry(dialog, textvariable=start_var, width=12).grid(row=row, column=2, padx=4)
            ttk.Entry(dialog, textvariable=end_var, width=12).grid(row=row, column=4, padx=4)
            time_fields.append((index, start_var, end_var))

        next_row = len(indices) + 2
        apply_filter = tk.BooleanVar(value=False)
        ttk.Checkbutton(dialog, text="Apply frequency filter first", variable=apply_filter).grid(row=next_row, column=0, columnspan=3, sticky="w", padx=8, pady=(12, 3))
        low_var, high_var = tk.StringVar(), tk.StringVar()
        ttk.Label(dialog, text="Low cutoff (Hz, optional)").grid(row=next_row + 1, column=0, sticky="w", padx=8)
        ttk.Entry(dialog, textvariable=low_var, width=12).grid(row=next_row + 1, column=1, sticky="w")
        ttk.Label(dialog, text="High cutoff (Hz, optional)").grid(row=next_row + 1, column=2, sticky="w", padx=8)
        ttk.Entry(dialog, textvariable=high_var, width=12).grid(row=next_row + 1, column=3, sticky="w")
        ttk.Label(dialog, text="Enter one cutoff for a high/low pass, or both for a band pass.").grid(row=next_row + 2, column=0, columnspan=6, sticky="w", padx=8)

        apply_changes = tk.BooleanVar(value=False)
        ttk.Checkbutton(dialog, text="Then apply project tone, speed, and amplitude functions", variable=apply_changes).grid(row=next_row + 3, column=0, columnspan=6, sticky="w", padx=8, pady=(12, 3))
        semitone_var, speed_var, gain_var = tk.StringVar(value="0"), tk.StringVar(value="1"), tk.StringVar(value="1")
        for column, label, variable in ((0, "Semitones", semitone_var), (2, "Speed multiplier", speed_var), (4, "Amplitude gain", gain_var)):
            ttk.Label(dialog, text=label).grid(row=next_row + 4, column=column, sticky="e", padx=4)
            ttk.Entry(dialog, textvariable=variable, width=10).grid(row=next_row + 4, column=column + 1, sticky="w")
        normalize_mix = tk.BooleanVar(value=len(indices) == 2)
        ttk.Checkbutton(dialog, text="Normalize two-recording mix to avoid clipping", variable=normalize_mix).grid(row=next_row + 5, column=0, columnspan=6, sticky="w", padx=8)

        def play() -> None:
            try:
                ranges = [(index, float(start.get()), float(end.get())) for index, start, end in time_fields]
                cutoffs = (float(low_var.get()) if low_var.get().strip() else None,
                           float(high_var.get()) if high_var.get().strip() else None)
                changes = (
                    float(semitone_var.get()),
                    float(speed_var.get()),
                    float(gain_var.get()),
                ) if apply_changes.get() else (0.0, 1.0, 1.0)
                samples, sample_rate, normalized = self._prepare_playback(
                    ranges, apply_filter.get(), cutoffs, changes, normalize_mix.get(),
                )
                self._start_playback(samples, sample_rate)
                extra = " The mix was normalized to avoid clipping." if normalized else ""
                self.status.set(f"Playing {len(samples) / sample_rate:.2f} seconds.{extra}")
            except Exception as exc:
                messagebox.showerror("Cannot play selection", str(exc), parent=dialog)

        buttons = ttk.Frame(dialog)
        buttons.grid(row=next_row + 6, column=0, columnspan=6, sticky="e", padx=8, pady=12)
        ttk.Button(buttons, text="Play", command=play).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Stop", command=self.stop_playback).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Close", command=dialog.destroy).pack(side=tk.LEFT, padx=4)

    def _prepare_playback(
        self,
        ranges: list[tuple[int, float, float]],
        apply_filter: bool,
        cutoffs: tuple[float | None, float | None],
        changes: tuple[float, float, float],
        normalize_mix: bool,
    ) -> tuple[np.ndarray, int, bool]:
        low_hz, high_hz = cutoffs
        if apply_filter and low_hz is None and high_hz is None:
            raise ValueError("Enter at least one frequency cutoff or turn off the filter option.")
        prepared: list[tuple[np.ndarray, int]] = []
        semitones, speed, gain = changes
        for index, start, end in ranges:
            rec = self.recordings[index]
            if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end <= start or end > rec.duration:
                raise ValueError(f"The time range for {rec.name} must satisfy 0 <= start < end <= {rec.duration:.6g} seconds.")
            first, last = int(start * rec.sample_rate), min(len(rec.samples), int(end * rec.sample_rate))
            source = np.asarray(rec.samples, dtype=np.float64)
            if apply_filter:
                nyquist = rec.sample_rate / 2
                if low_hz is not None and high_hz is not None:
                    if not 0 < low_hz < high_hz < nyquist:
                        raise ValueError(f"Band limits for {rec.name} must satisfy 0 < low < high < {nyquist:g} Hz.")
                    cutoff, filter_type = (low_hz, high_hz), "bandpass"
                elif low_hz is not None:
                    if not 0 < low_hz < nyquist:
                        raise ValueError(f"High-pass cutoff for {rec.name} must be between 0 and {nyquist:g} Hz.")
                    cutoff, filter_type = low_hz, "highpass"
                else:
                    if not 0 < high_hz < nyquist:
                        raise ValueError(f"Low-pass cutoff for {rec.name} must be between 0 and {nyquist:g} Hz.")
                    cutoff, filter_type = high_hz, "lowpass"
                sos = signal.butter(4, cutoff, btype=filter_type, fs=rec.sample_rate, output="sos")
                source = signal.sosfiltfilt(sos, source, axis=0)
            clip = source[first:last].copy()
            if len(clip) < 2:
                raise ValueError(f"The selected range in {rec.name} contains fewer than two samples.")
            if semitones != 0:
                tone_ratio = 2 ** (semitones / SEMITONES_PER_OCTAVE)
                tone_window = min(DEFAULT_TONE_WINDOW_SIZE, max(2, int(len(clip) / max(1.0, tone_ratio))))
                clip = change_tone(clip, semitones, window_size=tone_window, overlap=DEFAULT_TONE_OVERLAP)
            if speed != 1:
                speed_window = min(DEFAULT_SPEED_WINDOW_SIZE, max(2, int(len(clip) / max(1.0, speed))))
                clip = change_speed(clip, speed, window_size=speed_window, overlap=DEFAULT_SPEED_OVERLAP)
            if gain != 1:
                clip = change_amplitude(clip, [AmplitudeRule(mode=AmplitudeMode.LINEAR, amount=gain)], sample_rate=rec.sample_rate)
            prepared.append((clip, int(round(rec.sample_rate))))

        output_rate = max(rate for _clip, rate in prepared)
        converted: list[np.ndarray] = []
        for clip, source_rate in prepared:
            if source_rate != output_rate:
                ratio = Fraction(output_rate, source_rate).limit_denominator(1000)
                clip = signal.resample_poly(clip, ratio.numerator, ratio.denominator, axis=0)
            converted.append(_to_stereo_or_mono(clip))
        channels = max(clip.shape[1] if clip.ndim == 2 else 1 for clip in converted)
        converted = [_match_channels(clip, channels) for clip in converted]
        output_length = max(len(clip) for clip in converted)
        mixed = np.zeros((output_length, channels), dtype=np.float64)
        for clip in converted:
            mixed[:len(clip)] += clip
        peak = float(np.max(np.abs(mixed)))
        normalized = len(converted) > 1 and normalize_mix and peak > 0.98
        if normalized:
            mixed *= 0.98 / peak
        if channels == 1:
            mixed = mixed[:, 0]
        return mixed, output_rate, normalized

    def _start_playback(self, samples: np.ndarray, sample_rate: int) -> None:
        self.stop_playback()
        try:
            import sounddevice as sd
        except ImportError:
            import winsound
            wav_bytes = _samples_to_wav_bytes(samples, sample_rate)
            self._playback_backend = "winsound"
            self._playback_thread = threading.Thread(
                target=lambda: winsound.PlaySound(wav_bytes, winsound.SND_MEMORY),
                daemon=True,
            )
        else:
            self._playback_backend = "sounddevice"
            self._playback_thread = threading.Thread(
                target=lambda: sd.play(samples.astype(np.float32), samplerate=sample_rate, blocking=True),
                daemon=True,
            )
        self._playback_thread.start()

    def stop_playback(self) -> None:
        if self._playback_backend == "sounddevice":
            try:
                import sounddevice as sd
                sd.stop()
            except ImportError:
                pass
        elif self._playback_backend == "winsound":
            try:
                import winsound
                winsound.PlaySound(None, 0)
            except ImportError:
                pass
        self._playback_backend = None

    def filter_recording(self) -> None:
        indices = self.collection.curselection()
        if not indices:
            messagebox.showinfo("Choose recording", "Select a recording in the collection first.")
            return
        low = simpledialog.askfloat("Filter", "Low cutoff in Hz (leave blank to omit):")
        high = simpledialog.askfloat("Filter", "High cutoff in Hz (leave blank to omit):")
        if low is None and high is None:
            return
        order = simpledialog.askinteger("Filter", "Butterworth order:", initialvalue=4, minvalue=1, maxvalue=20)
        if order is None:
            return
        for i in indices:
            rec = self.recordings[i]
            nyquist = rec.sample_rate / 2
            if low is not None and high is not None:
                wn, btype = [low / nyquist, high / nyquist], "bandpass"
            elif low is not None:
                wn, btype = low / nyquist, "highpass"
            else:
                wn, btype = high / nyquist, "lowpass"
            if (isinstance(wn, list) and (wn[0] <= 0 or wn[1] >= 1 or wn[0] >= wn[1])) or (not isinstance(wn, list) and not 0 < wn < 1):
                raise ValueError("Cutoff frequencies must be above 0 and below Nyquist.")
            sos = signal.butter(order, wn, btype=btype, output="sos")
            filtered = signal.sosfiltfilt(sos, rec.samples, axis=0)
            self.recordings.append(Recording(f"{rec.name} [filtered]", rec.path, filtered, rec.sample_rate))
        self.refresh_recordings()

    def transform_copy(self) -> None:
        indices = self.collection.curselection()
        if not indices:
            messagebox.showinfo("Choose recording", "Select a recording to transform.")
            return
        choice = simpledialog.askstring("Transform recording", "Enter tone, speed, or amplitude:", initialvalue="tone")
        if not choice:
            return
        for i in indices:
            rec = self.recordings[i]
            try:
                if choice.lower() == "tone":
                    value = simpledialog.askfloat("Tone", "Change in semitones (negative lowers pitch):", initialvalue=0.0)
                    if value is None:
                        return
                    transformed = change_tone(rec.samples, value)
                elif choice.lower() == "speed":
                    value = simpledialog.askfloat("Speed", "Speed multiplier (0 < value):", initialvalue=1.0)
                    if value is None:
                        return
                    transformed = change_speed(rec.samples, value)
                elif choice.lower() == "amplitude":
                    value = simpledialog.askfloat("Amplitude", "Linear gain:", initialvalue=1.0)
                    if value is None:
                        return
                    transformed = change_amplitude(rec.samples, [AmplitudeRule(mode=AmplitudeMode.LINEAR, amount=value)], sample_rate=rec.sample_rate)
                else:
                    raise ValueError("Choose tone, speed, or amplitude.")
                self.recordings.append(Recording(f"{rec.name} [{choice} {value:g}]", rec.path, transformed, rec.sample_rate))
            except Exception as exc:
                messagebox.showerror("Transform failed", str(exc))
                return
        self.refresh_recordings()

    def derived_field(self) -> None:
        expression = simpledialog.askstring("Derived field", "Create a new field with an expression, e.g. a + b. Available names: a, b (first two selected recordings), time, sample_index. Use NumPy functions such as np.abs(...).")
        indices = self.collection.curselection()
        if not expression or len(indices) < 2:
            messagebox.showinfo("Select recordings", "Select at least two recordings and enter an expression.")
            return
        a, b = (self.recordings[i].mono for i in indices[:2])
        n = min(len(a), len(b))
        env = {"a": a[:n], "b": b[:n], "np": np, "time": np.arange(n) / self.recordings[indices[0]].sample_rate, "sample_index": np.arange(n)}
        value = np.asarray(_safe_expression(expression, env))
        if value.ndim == 0:
            value = np.full(n, value.item())
        elif value.shape != (n,):
            raise ValueError("The expression must return one value per sample point.")
        name = simpledialog.askstring("Field name", "Name for this derived field:", initialvalue="abdj")
        if not name or not name.isidentifier() or name in env:
            raise ValueError("Field name must be a new valid Python identifier.")
        rec = Recording(name, "derived", np.asarray(value), self.recordings[indices[0]].sample_rate)
        rec.fields[name] = rec.samples
        self.recordings.append(rec)
        self.refresh_recordings()

    def rename_recording(self, event: tk.Event) -> None:
        i = self.collection.nearest(event.y)
        if not 0 <= i < len(self.recordings):
            return
        name = simpledialog.askstring("Rename recording", "Display name:", initialvalue=self.recordings[i].name)
        if name:
            self.recordings[i].name = name
            self.refresh_recordings()

    def save_recording(self) -> None:
        indices = self.collection.curselection()
        if len(indices) != 1:
            messagebox.showinfo("Choose one recording", "Select exactly one recording to save.")
            return
        rec = self.recordings[indices[0]]
        path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav"), ("FLAC", "*.flac"), ("MP3", "*.mp3")])
        if not path:
            return
        from read_write import write
        write(rec.samples, path, type=None, change_to_1d_array=False)

    def toggle_screen_drawing(self) -> None:
        panel = self.panels[-1]
        self.status.set("Click a plot to place an annotation; press L to draw a straight line between the next two clicks. These marks stay on the display until it is redrawn.")
        state = {"points": []}
        def click(event: Any) -> None:
            if event.inaxes is not panel.ax or event.xdata is None or event.ydata is None:
                return
            state["points"].append((event.xdata, event.ydata))
            if len(state["points"]) == 1:
                point = panel.ax.scatter([event.xdata], [event.ydata], color="cyan", s=30, zorder=10)
                label = panel.ax.annotate(f"x={event.xdata:.6g}, y={event.ydata:.6g}", (event.xdata, event.ydata), xytext=(5, 6), textcoords="offset points", color="cyan", fontsize=8)
                panel.annotations.extend([point, label])
                panel.canvas.draw_idle()
            else:
                (x1, y1), (x2, y2) = state["points"][-2:]
                line, = panel.ax.plot([x1, x2], [y1, y2], color="cyan", marker="o")
                panel.annotations.append(line)
                self.status.set(f"Line endpoints: (x={x1:.6g}, y={y1:.6g}) → (x={x2:.6g}, y={y2:.6g}); Δx={x2-x1:.6g}, Δy={y2-y1:.6g}")
                panel.canvas.draw_idle()
        panel.canvas.mpl_connect("button_press_event", click)

    def _load_shortcuts(self) -> dict[str, str]:
        try:
            data = json.loads(SHORTCUTS_FILE.read_text(encoding="utf-8"))
            return {**DEFAULT_SHORTCUTS, **data}
        except (OSError, json.JSONDecodeError):
            return DEFAULT_SHORTCUTS.copy()

    def _bind_shortcuts(self) -> None:
        actions = {"open_files": self.open_files, "new_panel": self.add_panel, "close_panel": lambda: self.panels[-1].close(), "plot_selection": lambda: self.panels[-1].draw(), "play_selection": lambda: self.open_playback_dialog(self.panels[-1]), "add_marker": lambda: self.panels[-1].add_marker(), "toggle_marker_persistence": self.toggle_persistence, "help": self.show_shortcuts, "search_shortcuts": self.search_shortcuts, "move_panel_up": lambda: self.move_panel(self.panels[-1], -1), "move_panel_down": lambda: self.move_panel(self.panels[-1], 1), "draw_line": self.toggle_screen_drawing, "correlate_selection": lambda: self.correlate(self.panels[-1])}
        for name, sequence in self.shortcuts.items():
            if name in actions:
                self.root.bind_all("<" + _tk_sequence(sequence) + ">", lambda _e, fn=actions[name]: fn())

    def toggle_persistence(self) -> None:
        panel = self.panels[-1]
        if panel.annotations:
            for artist in panel.annotations:
                artist.set_visible(not artist.get_visible())
            panel.canvas.draw_idle()
        else:
            self.status.set("No marks on this display yet. Use M or click Draw on screen.")

    def search_shortcuts(self) -> None:
        query = simpledialog.askstring("Search shortcuts", "Search action names or key combinations:")
        if query is None:
            return
        hits = [(name.replace("_", " "), key) for name, key in self.shortcuts.items() if query.lower() in name.lower() or query.lower() in key.lower()]
        messagebox.showinfo("Shortcut search", "\n".join(f"{name}: {key}" for name, key in hits) or "No matching shortcut.")

    def show_shortcuts(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("Keyboard shortcuts")
        window.geometry("540x480")
        query = tk.StringVar()
        ttk.Label(window, text="Search and edit shortcuts. Examples: Ctrl+O, F1, Alt+Up.").pack(anchor="w", padx=8, pady=5)
        ttk.Entry(window, textvariable=query).pack(fill=tk.X, padx=8)
        listing = ttk.Treeview(window, columns=("key",), show="headings")
        listing.heading("key", text="Shortcut")
        listing.pack(fill=tk.BOTH, expand=True, padx=8, pady=5)
        def populate(*_args: Any) -> None:
            listing.delete(*listing.get_children())
            for name, key in self.shortcuts.items():
                if query.get().lower() in name.lower() or query.get().lower() in key.lower():
                    listing.insert("", tk.END, iid=name, values=(key,), text=name)
        listing.configure(show="tree headings")
        listing.heading("#0", text="Action")
        query.trace_add("write", populate)
        populate()
        def edit(_event: Any = None) -> None:
            selected = listing.selection()
            if not selected:
                return
            name = selected[0]
            key = simpledialog.askstring("Change shortcut", f"New key for {name.replace('_', ' ')}:", initialvalue=self.shortcuts[name], parent=window)
            if key:
                self.shortcuts[name] = key
                SHORTCUTS_FILE.write_text(json.dumps(self.shortcuts, indent=2), encoding="utf-8")
                messagebox.showinfo("Restart required", "Shortcut saved. Restart this window for the new binding to take effect.", parent=window)
                populate()
        listing.bind("<Double-Button-1>", edit)
        ttk.Button(window, text="Edit selected", command=edit).pack(pady=5)


def _safe_expression(expression: str, names: dict[str, Any]) -> Any:
    """Evaluate arithmetic and selected NumPy calls without builtins or attributes beyond np."""
    tree = ast.parse(expression, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd, ast.Name, ast.Load, ast.Call, ast.Attribute, ast.Constant)
    if any(not isinstance(node, allowed) for node in ast.walk(tree)):
        raise ValueError("Expression supports arithmetic, arrays, and np.abs/sqrt/log/exp/sin/cos only.")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (not isinstance(node.value, ast.Name) or node.value.id != "np" or node.attr not in {"abs", "sqrt", "log", "log10", "exp", "sin", "cos", "maximum", "minimum"}):
            raise ValueError("Only selected np functions are allowed.")
        if isinstance(node, ast.Name) and node.id not in names and node.id != "np":
            raise ValueError(f"Unknown name: {node.id}")
    return eval(compile(tree, "<derived-field>", "eval"), {"__builtins__": {}}, names)


def _audio_sample_rate(path: str) -> float:
    """Read the source rate from SoundFile, FFprobe, or pydub metadata."""
    try:
        import soundfile as sf
        return float(sf.info(path).samplerate)
    except Exception:
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "default=noprint_wrappers=1:nokey=1", path],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            return float(result.stdout.strip())
        except Exception as exc:
            try:
                from pydub import AudioSegment
                return float(AudioSegment.from_file(path).frame_rate)
            except Exception:
                raise RuntimeError(
                    "The recording was decoded, but its sample rate could not be read. "
                    "Install soundfile, or make FFmpeg/ffprobe available."
                ) from exc


def _to_stereo_or_mono(samples: np.ndarray) -> np.ndarray:
    """Keep mono/stereo samples and downmix larger layouts to stereo."""
    if samples.ndim == 1:
        return samples[:, np.newaxis]
    if samples.shape[1] == 1:
        return samples
    if samples.shape[1] == 2:
        return samples
    left = samples[:, 0::2].mean(axis=1)
    right = samples[:, 1::2].mean(axis=1)
    return np.column_stack((left, right))


def _match_channels(samples: np.ndarray, channel_count: int) -> np.ndarray:
    if samples.shape[1] == channel_count:
        return samples
    if samples.shape[1] == 1 and channel_count == 2:
        return np.repeat(samples, 2, axis=1)
    if channel_count == 1:
        return samples.mean(axis=1, keepdims=True)
    raise ValueError("The selected recordings have incompatible channel layouts.")


def _samples_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode float samples as 16-bit PCM WAV in memory for Windows playback."""
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, np.newaxis]
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("Playback output must be mono or stereo.")
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(pcm.shape[1])
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _tk_sequence(shortcut: str) -> str:
    parts = shortcut.split("+")
    key = parts[-1]
    modifiers = {part.lower() for part in parts[:-1]}
    prefix = "".join(("Control-" if "ctrl" in modifiers or "control" in modifiers else "", "Shift-" if "shift" in modifiers else "", "Alt-" if "alt" in modifiers else ""))
    return prefix + key


def main() -> None:
    root = tk.Tk()
    InstrumentAnalysisApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
