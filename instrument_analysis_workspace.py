"""Main window for the modular instrument-analysis workspace."""

from __future__ import annotations

import json
import io
import threading
import tkinter as tk
import wave
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq

from gui_audio_actions import correlation, filtered_copy, mix_frequency, phase_slope_frequency
from gui_models import Recording
from gui_plot_view import PlotWindow
from gui_theme import THEME, apply_theme
from read_write import read

SHORTCUTS_PATH = Path(__file__).with_name("instrument_gui_shortcuts.json")
DEFAULT_SHORTCUTS = {"open": "Ctrl+O", "new_display": "Ctrl+N", "fit": "Ctrl+0", "text_larger": "Ctrl+plus", "text_smaller": "Ctrl+minus", "help": "F1"}


class InstrumentAnalysisWorkspace:
    """Recording collection and independent movable plot subwindows."""

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Music Instrument Analysis")
        root.geometry("1500x950")
        self.style = apply_theme(root)
        self.recordings: list[Recording] = []
        self.plot_windows: list[PlotWindow] = []
        self.selection: tuple[float, float] | None = None
        self.frequency_scale = 1.0
        self.spectrogram_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._play_buffer: bytes | None = None
        self._play_backend: Any = None
        self.shortcuts = self._load_shortcuts()
        self.status = tk.StringVar(value="Open recordings. Each plot opens in its own movable window.")
        self._build()
        self._bind_shortcuts()

    def _build(self) -> None:
        toolbar = ttk.Frame(self.root, style="Surface.TFrame", padding=8)
        toolbar.pack(fill=tk.X)
        for label, action in (("Open recordings", self.open_files), ("New display", self.new_display), ("Play selected", self.play_selected), ("Tile vertically", lambda: self.tile("vertical")), ("Tile horizontally", lambda: self.tile("horizontal")), ("Restore layout", self.restore_layout), ("Derived field", self.derived_field), ("Shortcuts", self.show_shortcuts), ("Stop audio", self.stop_audio)):
            ttk.Button(toolbar, text=label, command=action).pack(side=tk.LEFT, padx=3)
        self.record_list = tk.Listbox(self.root, selectmode=tk.EXTENDED, height=6, background=THEME["surface_alt"], foreground=THEME["foreground"], selectbackground=THEME["selection"], font=("Segoe UI", 11), relief=tk.FLAT, borderwidth=0)
        self.record_list.pack(fill=tk.X, padx=8, pady=5)
        actions = ttk.Frame(self.root, style="Surface.TFrame", padding=6)
        actions.pack(fill=tk.X)
        for label, action in (("Open plot", self.open_selected), ("Filter copy", self.filter_selected), ("Remove recording", self.remove_recording), ("Correlation help", self.explain_correlation)):
            ttk.Button(actions, text=label, command=action).pack(side=tk.LEFT, padx=3)
        ttk.Label(self.root, textvariable=self.status, style="Muted.TLabel", anchor="w").pack(fill=tk.X, side=tk.BOTTOM, padx=8, pady=4)
        self.root.bind_all("<Control-plus>", lambda _e: self._scale_if_not_editing(1))
        self.root.bind_all("<Control-minus>", lambda _e: self._scale_if_not_editing(-1))

    def open_files(self) -> None:
        paths = filedialog.askopenfilenames(title="Open recordings", filetypes=[("Audio", "*.wav *.flac *.ogg *.oga *.aiff *.aif *.au *.mp3 *.aac *.m4a *.mp4 *.opus *.wma"), ("All files", "*.*")])
        added: list[Recording] = []
        for path in paths:
            try:
                samples = read(path, change_to_1d_array=False)
                sample_rate = self._sample_rate(path)
                record = Recording(Path(path).name, path, samples, sample_rate)
                self.recordings.append(record)
                added.append(record)
            except Exception as exc:
                messagebox.showerror("Could not open recording", f"{path}\n\n{exc}")
        self._refresh()
        for record in added:
            self.open_plot(record)
        if len(added) == 2:
            self.tile("vertical")
        elif len(added) > 2:
            self.tile("vertical")
        self.status.set(f"Opened {len(added)} recording(s); spectrogram windows are visible now.")

    @staticmethod
    def _sample_rate(path: str) -> float:
        try:
            import soundfile as sf
            return float(sf.info(path).samplerate)
        except Exception:
            import subprocess
            result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "default=noprint_wrappers=1:nokey=1", path], capture_output=True, text=True, check=True, timeout=15)
            return float(result.stdout.strip())

    def _refresh(self) -> None:
        self.record_list.delete(0, tk.END)
        for record in self.recordings:
            self.record_list.insert(tk.END, f"{record.name} | {record.sample_rate:g} Hz | {record.duration:.2f} s")

    def open_plot(self, record: Recording) -> PlotWindow:
        view = PlotWindow(self, record)
        self.plot_windows.append(view)
        self.restore_layout()
        return view

    def open_selected(self) -> None:
        indices = self.record_list.curselection()
        for index in indices:
            self.open_plot(self.recordings[index])
        if len(indices) == 2:
            self.tile("vertical")

    def new_display(self) -> None:
        indices = self.record_list.curselection()
        if not indices:
            messagebox.showinfo("Choose a recording", "Select a recording first.")
            return
        for index in indices:
            self.open_plot(self.recordings[index])

    def close_plot(self, view: PlotWindow) -> None:
        if len(self.plot_windows) == 1:
            if not messagebox.askokcancel("Close last display?", "This closes the last plot window. You can open another one from the main window. Close it?", parent=view.window):
                return
        if view in self.plot_windows:
            self.plot_windows.remove(view)
        view.window.destroy()

    def tile(self, direction: str) -> None:
        views = [view for view in self.plot_windows if view.window.winfo_exists()]
        if not views:
            return
        width, height = self.root.winfo_screenwidth(), self.root.winfo_screenheight() - 100
        count = len(views)
        for index, view in enumerate(views):
            if direction == "vertical":
                x, y = 0, int(height * index / count)
                w, h = width, int(height / count)
            else:
                x, y = int(width * index / count), 0
                w, h = int(width / count), height
            view.window.state("normal")
            view.window.geometry(f"{max(520,w)}x{max(360,h)}+{x}+{y}")

    def restore_layout(self) -> None:
        for index, view in enumerate(self.plot_windows):
            view.window.state("normal")
            view.window.geometry(f"900x620+{40 + index * 35}+{60 + index * 30}")

    def set_selection(self, _view: PlotWindow, start: float, end: float) -> None:
        self.selection = (start, end)
        self.status.set(f"Selected time: {start:.6g} to {end:.6g} seconds")

    def filter_selected(self) -> None:
        indices = self.record_list.curselection()
        if not indices:
            messagebox.showinfo("Choose recording", "Select one or more recordings.")
            return
        low = simpledialog.askfloat("Filter copy", "Low cutoff Hz (optional):", parent=self.root)
        high = simpledialog.askfloat("Filter copy", "High cutoff Hz (optional):", parent=self.root)
        if low is None and high is None:
            return
        for index in indices:
            try:
                filtered = filtered_copy(self.recordings[index], low, high)
                self.recordings.append(filtered)
                self.open_plot(filtered)
            except Exception as exc:
                messagebox.showerror("Filter failed", str(exc), parent=self.root)
        self._refresh()

    def filter_from_window(self, view: PlotWindow) -> None:
        low = view.frequency_selection[0] if view.frequency_selection else None
        high = view.frequency_selection[1] if view.frequency_selection else None
        low = simpledialog.askfloat("Filter selected band", "Low cutoff Hz:", initialvalue=low, parent=view.window)
        high = simpledialog.askfloat("Filter selected band", "High cutoff Hz:", initialvalue=high, parent=view.window)
        if low is None and high is None:
            return
        try:
            result = filtered_copy(view.recording, low, high)
            self.recordings.append(result)
            self._refresh()
            self.open_plot(result)
        except Exception as exc:
            messagebox.showerror("Filter failed", str(exc), parent=view.window)

    def play_window(self, view: PlotWindow) -> None:
        interval = view.selection or (0.0, view.recording.duration)
        start, end = interval
        try:
            clip = view.recording.samples[int(start * view.recording.sample_rate):int(end * view.recording.sample_rate)]
            if view.frequency_selection:
                low, high = view.frequency_selection
                played = filtered_copy(view.recording, low, high)
                clip = played.samples[int(start * view.recording.sample_rate):int(end * view.recording.sample_rate)]
            if messagebox.askyesno("Apply transforms?", "Apply tone, speed, and amplitude changes after filtering before playback?", parent=view.window):
                from tkinter import simpledialog
                semitones = simpledialog.askfloat("Tone", "Semitone change:", initialvalue=0.0, parent=view.window)
                speed = simpledialog.askfloat("Speed", "Speed multiplier:", initialvalue=1.0, parent=view.window)
                gain = simpledialog.askfloat("Amplitude", "Gain multiplier:", initialvalue=1.0, parent=view.window)
                if semitones is None or speed is None or gain is None:
                    return
                from gui_audio_actions import transform
                temp = Recording(view.recording.name, view.recording.path, clip, view.recording.sample_rate)
                clip = transform(temp, semitones, speed, gain).samples
            self._play(clip, int(view.recording.sample_rate))
            self.status.set(f"Playing {len(clip) / view.recording.sample_rate:.2f} seconds from {view.recording.name}.")
        except Exception as exc:
            messagebox.showerror("Playback failed", str(exc), parent=view.window)

    def play_selected(self) -> None:
        from tkinter import simpledialog
        indices = self.record_list.curselection()
        if not 1 <= len(indices) <= 2:
            messagebox.showinfo("Choose audio", "Select one or two recordings to play.", parent=self.root)
            return
        views = [view for view in self.plot_windows if view.recording is self.recordings[indices[0]]]
        selected_range = views[-1].selection if views else None
        apply_filter = messagebox.askyesno("Filter first?", "Apply a frequency filter before cropping and mixing the selected ranges?", parent=self.root)
        low_hz = high_hz = None
        if apply_filter:
            low_hz = simpledialog.askfloat("Filter range", "Low cutoff Hz (optional):", minvalue=0, parent=self.root)
            high_hz = simpledialog.askfloat("Filter range", "High cutoff Hz (optional):", minvalue=0, parent=self.root)
            if low_hz is None and high_hz is None:
                messagebox.showerror("Filter range", "Enter at least one cutoff.", parent=self.root)
                return
        apply_changes = messagebox.askyesno("Apply transforms?", "Then apply tone, speed, and amplitude changes to each clip?", parent=self.root)
        semitones, speed, gain = 0.0, 1.0, 1.0
        if apply_changes:
            semitones = simpledialog.askfloat("Tone", "Semitone change:", initialvalue=0.0, parent=self.root)
            speed = simpledialog.askfloat("Speed", "Speed multiplier:", initialvalue=1.0, minvalue=0.01, parent=self.root)
            gain = simpledialog.askfloat("Amplitude", "Gain multiplier:", initialvalue=1.0, parent=self.root)
            if semitones is None or speed is None or gain is None:
                return
        clips: list[tuple[np.ndarray, int]] = []
        for index in indices:
            rec = self.recordings[index]
            start = simpledialog.askfloat("Playback range", f"Start seconds for {rec.name}:", initialvalue=selected_range[0] if selected_range else 0.0, minvalue=0, parent=self.root)
            if start is None:
                return
            end = simpledialog.askfloat("Playback range", f"End seconds for {rec.name}:", initialvalue=min(rec.duration, selected_range[1]) if selected_range else rec.duration, minvalue=0, parent=self.root)
            if end is None or end <= start or end > rec.duration:
                messagebox.showerror("Invalid range", f"Use 0 <= start < end <= {rec.duration:.6g} seconds.", parent=self.root)
                return
            source = rec
            if apply_filter:
                try:
                    source = filtered_copy(rec, low_hz, high_hz)
                except Exception as exc:
                    messagebox.showerror("Filter failed", str(exc), parent=self.root)
                    return
            samples = source.samples[int(start * rec.sample_rate):int(end * rec.sample_rate)]
            if apply_changes:
                try:
                    from gui_audio_actions import transform
                    samples = transform(Recording(rec.name, rec.path, samples, rec.sample_rate), semitones, speed, gain).samples
                except Exception as exc:
                    messagebox.showerror("Transform failed", str(exc), parent=self.root)
                    return
            clips.append((samples, int(rec.sample_rate)))
        output_rate = max(rate for _samples, rate in clips)
        aligned: list[np.ndarray] = []
        for samples, rate in clips:
            samples = samples if samples.ndim == 2 else samples[:, None]
            if rate != output_rate:
                from fractions import Fraction
                ratio = Fraction(output_rate, rate).limit_denominator(1000)
                samples = signal.resample_poly(samples, ratio.numerator, ratio.denominator, axis=0)
            if samples.shape[1] > 2:
                samples = np.column_stack((samples[:, 0::2].mean(axis=1), samples[:, 1::2].mean(axis=1)))
            aligned.append(samples)
        channel_count = max(samples.shape[1] for samples in aligned)
        if channel_count == 2:
            aligned = [np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples for samples in aligned]
        total = np.zeros((max(len(samples) for samples in aligned), channel_count), dtype=np.float64)
        for samples in aligned:
            total[:len(samples)] += samples
        peak = float(np.max(np.abs(total)))
        if len(aligned) == 2 and peak > 0.98:
            total *= 0.98 / peak
        if channel_count == 1:
            total = total[:, 0]
        self._play(total, output_rate)

    def _play(self, samples: np.ndarray, sample_rate: int) -> None:
        try:
            import sounddevice as sd
            self._play_backend = sd
            sd.play(np.asarray(samples, dtype=np.float32), sample_rate, blocking=False)
        except ImportError:
            import winsound
            audio = np.asarray(samples, dtype=np.float64)
            if audio.ndim == 1:
                audio = audio[:, None]
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as wav:
                wav.setnchannels(pcm.shape[1])
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(pcm.tobytes())
            self._play_buffer = buffer.getvalue()
            self._play_backend = winsound
            winsound.PlaySound(self._play_buffer, winsound.SND_MEMORY | winsound.SND_ASYNC)

    def stop_audio(self) -> None:
        if self._play_backend is None:
            return
        try:
            if hasattr(self._play_backend, "stop"):
                self._play_backend.stop()
            else:
                self._play_backend.PlaySound(None, 0)
        except Exception:
            pass
        self._play_backend = None
        self._play_buffer = None

    def correlate_window(self, view: PlotWindow) -> None:
        if view.selection is None:
            messagebox.showinfo("Select a time range", "Drag across the plot to select a clip to correlate.", parent=view.window)
            return
        start, end = view.selection
        first, last = int(start * view.recording.sample_rate), int(end * view.recording.sample_rate)
        clip = view.recording.samples[first:last]
        lag, values = correlation(view.recording, clip)
        result = Recording(f"Correlation: {view.recording.name}", "derived", values, view.recording.sample_rate)
        result.fields["lag_seconds"] = lag
        self.recordings.append(result)
        self._refresh()
        plot = self.open_plot(result)
        plot.kind.set("Correlation")
        plot._render()

    def mix_from_window(self, view: PlotWindow) -> None:
        default = ""
        if view.clicked_frequency is not None:
            default = str(view.clicked_frequency)
        elif view.frequency_selection:
            default = str((view.frequency_selection[0] + view.frequency_selection[1]) / 2)
        elif view.selection and view.kind.get().startswith("Phase"):
            data = view.recording.mono
            first = max(0, int(view.selection[0] * view.recording.sample_rate))
            last = min(len(data), int(view.selection[1] * view.recording.sample_rate))
            default = str(phase_slope_frequency(np.angle(signal.hilbert(data[first:last])), view.recording.sample_rate))
        value = simpledialog.askfloat("Mix frequency", "Frequency in Hz (from selected frequency range or phase slope):", initialvalue=float(default) if default else None, parent=view.window)
        if value is None:
            return
        mixed = mix_frequency(view.recording, value)
        self.recordings.append(mixed)
        self._refresh()
        phase_view = self.open_plot(mixed)
        phase_view.kind.set("Phase (wrapped)")
        phase_view._render()
        unwrapped_view = self.open_plot(mixed)
        unwrapped_view.kind.set("Phase (unwrapped)")
        unwrapped_view._render()

    def derived_field(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("Create derived field")
        dialog.geometry("850x650")
        ttk.Label(dialog, text="Field name").pack(anchor="w", padx=10, pady=(10, 2))
        name = tk.StringVar(value="new_field")
        ttk.Entry(dialog, textvariable=name).pack(fill=tk.X, padx=10)
        ttk.Label(dialog, text="Use recordings[name] for source objects or arrays[name] for mono arrays aligned by the selected policy. Assign the output to result.").pack(anchor="w", padx=10, pady=(10, 2))
        code = tk.Text(dialog, height=15, background=THEME["surface_alt"], foreground=THEME["foreground"], insertbackground=THEME["foreground"], font=("Consolas", 11), undo=True)
        code.insert("1.0", "# Available: recordings, aligned mono arrays, sample_rate, np\nresult = arrays[next(iter(arrays))].copy()\n")
        code.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        policy = tk.StringVar(value="Require same sample rate and length")
        ttk.Label(dialog, text="How to align source arrays:").pack(anchor="w", padx=10, pady=(5, 2))
        ttk.Combobox(dialog, textvariable=policy, values=("Require same sample rate and length", "Truncate to shortest (same rate)", "Pad with zeros (same rate)", "Resample to first rate, then truncate"), state="readonly", width=48).pack(anchor="w", padx=10)
        ttk.Label(dialog, text="Selected recordings are exposed by display name. Code runs in this local desktop app.", style="Muted.TLabel").pack(anchor="w", padx=10)
        def create() -> None:
            indices = self.record_list.curselection()
            if not name.get().isidentifier():
                messagebox.showerror("Invalid name", "Use a valid Python identifier.", parent=dialog)
                return
            if not indices:
                messagebox.showinfo("Choose recordings", "Select at least one recording in the main window.", parent=dialog)
                return
            mapping: dict[str, Recording] = {}
            for index in indices:
                record = self.recordings[index]
                key = record.name
                if key in mapping:
                    key = f"{key} [#{index + 1}]"
                mapping[key] = record
            try:
                target_rate = mapping[next(iter(mapping))].sample_rate
                mono_arrays: dict[str, np.ndarray] = {}
                for key, item in mapping.items():
                    samples = item.mono
                    if item.sample_rate != target_rate:
                        if policy.get() != "Resample to first rate, then truncate":
                            raise ValueError("Selected sample rates differ. Choose the resample policy or select files with matching rates.")
                        from fractions import Fraction
                        ratio = Fraction(target_rate, item.sample_rate).limit_denominator(1000)
                        samples = signal.resample_poly(samples, ratio.numerator, ratio.denominator)
                    mono_arrays[key] = samples
                lengths = [len(array) for array in mono_arrays.values()]
                if policy.get() == "Require same sample rate and length" and len(set(lengths)) > 1:
                    raise ValueError("Selected lengths differ. Choose truncate, pad, or use recordings of equal length.")
                if policy.get().startswith("Truncate") or policy.get().startswith("Resample"):
                    count = min(lengths)
                    mono_arrays = {key: value[:count] for key, value in mono_arrays.items()}
                elif policy.get().startswith("Pad"):
                    count = max(lengths)
                    mono_arrays = {key: np.pad(value, (0, count - len(value))) for key, value in mono_arrays.items()}
                namespace: dict[str, Any] = {"np": np, "recordings": mapping, "arrays": mono_arrays, "sample_rate": target_rate}
                exec(code.get("1.0", tk.END), {"__builtins__": __builtins__}, namespace)
                samples = np.asarray(namespace["result"])
                if samples.ndim not in (1, 2) or not np.isrealobj(samples) or not np.all(np.isfinite(samples)):
                    raise ValueError("result must be a finite real 1D or 2D sample array.")
                record = Recording(name.get(), "derived", samples, target_rate)
                self.recordings.append(record)
                self._refresh()
                self.open_plot(record)
                dialog.destroy()
            except Exception as exc:
                messagebox.showerror("Could not create field", str(exc), parent=dialog)
        ttk.Button(dialog, text="Create field", command=create).pack(anchor="e", padx=10, pady=10)

    def remove_recording(self) -> None:
        indices = list(self.record_list.curselection())
        if not indices:
            return
        for index in reversed(indices):
            del self.recordings[index]
        self._refresh()

    def explain_correlation(self) -> None:
        messagebox.showinfo("Correlation display", "Cross-correlation compares a selected clip with the recording at every time offset. The x-axis is lag in seconds; the tallest peak indicates the most likely alignment, and its lag estimates the delay.", parent=self.root)

    def scale_text(self, step: int) -> None:
        self.frequency_scale = float(np.clip(self.frequency_scale + step * 0.1, 0.8, 1.8))
        size = round(11 * self.frequency_scale)
        self.style.configure("TLabel", font=("Segoe UI", size))
        self.style.configure("TButton", font=("Segoe UI Semibold", size), padding=(round(11 * self.frequency_scale), round(7 * self.frequency_scale)))
        for view in self.plot_windows:
            view.axes.title.set_fontsize(size + 2)
            view.axes.xaxis.label.set_fontsize(size)
            view.axes.yaxis.label.set_fontsize(size)
            view.axes.tick_params(labelsize=max(8, size - 1))
            view.canvas.draw_idle()
        self.status.set(f"Interface text size: {size} pt. Use Ctrl+plus and Ctrl+minus to change it.")

    def _scale_if_not_editing(self, step: int) -> str | None:
        focus = self.root.focus_get()
        if isinstance(focus, (tk.Entry, tk.Text, ttk.Entry, ttk.Combobox)):
            return None
        self.scale_text(step)
        return "break"

    def _load_shortcuts(self) -> dict[str, str]:
        try:
            return {**DEFAULT_SHORTCUTS, **json.loads(SHORTCUTS_PATH.read_text(encoding="utf-8"))}
        except Exception:
            return DEFAULT_SHORTCUTS.copy()

    def _bind_shortcuts(self) -> None:
        actions = {"open": self.open_files, "new_display": self.new_display, "fit": self.restore_layout, "text_larger": lambda: self.scale_text(1), "text_smaller": lambda: self.scale_text(-1), "help": self.show_shortcuts}
        for action, key in self.shortcuts.items():
            if action in actions:
                sequence = self._tk_key_sequence(key)
                self.root.bind_all(f"<{sequence}>", lambda event, fn=actions[action]: self._shortcut_if_not_editing(event, fn))

    @staticmethod
    def _tk_key_sequence(shortcut: str) -> str:
        parts = shortcut.split("+")
        key = parts[-1]
        modifiers = {part.lower() for part in parts[:-1]}
        prefix = "".join(("Control-" if "ctrl" in modifiers or "control" in modifiers else "", "Shift-" if "shift" in modifiers else "", "Alt-" if "alt" in modifiers else ""))
        return prefix + key

    def _shortcut_if_not_editing(self, event: Any, action: Any) -> str | None:
        focus = self.root.focus_get()
        if isinstance(focus, (tk.Entry, tk.Text, ttk.Entry, ttk.Combobox)):
            return None
        action()
        return "break"

    def show_shortcuts(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("Shortcut search and editing")
        dialog.geometry("500x420")
        query = tk.StringVar()
        ttk.Entry(dialog, textvariable=query).pack(fill=tk.X, padx=8, pady=8)
        tree = ttk.Treeview(dialog, columns=("key",), show="headings")
        tree.heading("key", text="Shortcut")
        tree.pack(fill=tk.BOTH, expand=True, padx=8)
        def refresh(*_args: Any) -> None:
            tree.delete(*tree.get_children())
            for action, key in self.shortcuts.items():
                if query.get().lower() in action.lower() or query.get().lower() in key.lower():
                    tree.insert("", tk.END, iid=action, values=(key,), text=action)
        tree.configure(show="tree headings")
        tree.heading("#0", text="Action")
        query.trace_add("write", refresh)
        refresh()
        def edit(_event: Any = None) -> None:
            selected = tree.selection()
            if not selected:
                return
            action = selected[0]
            key = simpledialog.askstring("Change shortcut", f"New shortcut for {action}:", initialvalue=self.shortcuts[action], parent=dialog)
            if key:
                self.shortcuts[action] = key
                SHORTCUTS_PATH.write_text(json.dumps(self.shortcuts, indent=2), encoding="utf-8")
                messagebox.showinfo("Saved", "Shortcut saved. Restart the GUI to apply it.", parent=dialog)
                refresh()
        tree.bind("<Double-Button-1>", edit)
        ttk.Button(dialog, text="Edit selected", command=edit).pack(pady=8)


def main() -> None:
    root = tk.Tk()
    InstrumentAnalysisWorkspace(root)
    root.mainloop()
