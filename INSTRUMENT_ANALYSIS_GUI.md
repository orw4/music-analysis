# Instrument analysis GUI

Start it from the project interpreter:

```text
python instrument_analysis_gui.py
```

The application uses Tkinter, NumPy, SciPy, and Matplotlib. Tkinter is included
with the Windows Python installer. Reading files needs the audio decoder
packages used by `read_write.py`: `soundfile` for common WAV/FLAC/OGG/AIFF
files and `pydub` plus FFmpeg for MP3/AAC/M4A/Opus/WMA. On Python 3.13 or newer,
`pydub` may need `audioop-lts`. FFprobe (distributed with FFmpeg) supplies sample
rate metadata for formats SoundFile cannot inspect. Windows playback uses the
built-in `winsound`; other systems need `sounddevice`.

## Workspace and displays

- Opening recordings makes a spectrogram window for each one immediately. Two
  recordings open as separate windows tiled vertically.
- Plot windows can be moved and resized with the operating system, maximized,
  closed, tiled vertically or horizontally, or restored to a default layout.
  Closing the last plot asks for confirmation; the main window remains open.
- Changing the plot type redraws it immediately. Use Matplotlib's toolbar for
  pan and zoom. **Fit initial** restores the useful opening view; **Reset zoom**
  shows the whole recording. Spectrogram values are capped and cached for
  responsive display while the recording array stays full resolution.
- Select one or two recordings in the main list and choose **Open plot** to
  create independent views. Use **Ctrl+plus/minus** for larger/smaller UI text.

## Plot and selection types

Plot types are a dB magnitude spectrogram, one-sided Welch power spectrum in
dB/Hz, real and imaginary FFT coefficients, real waveform, amplitude envelope,
wrapped phase, unwrapped phase, instantaneous frequency, frequency difference,
and correlation. The correlation graph plots cross-correlation versus lag; the
largest peak estimates the alignment and its x coordinate is the likely delay
in seconds.

Drag across a time plot to select a time interval, across a spectrum to select
a frequency band, or draw a rectangle on a spectrogram to select both time and
frequency. **Filter** uses a selected frequency interval as initial cutoffs and
shows draggable cutoff handles. It adds the filtered copy as a new recording.
Filtering uses the complete recording before cropping so selection boundaries
do not become filter start edges.

**Play range** plays the selected time interval. When a spectrogram rectangle
or frequency range is selected, it filters to that band first. You can then
choose whether to run tone, speed, and amplitude functions before playback.
**Play selected** in the main window accepts one or two recordings and asks for
separate time intervals, an optional filter, and optional transforms. Two clips
are aligned at the starts of their selected ranges, summed, and padded with
silence to match the longer clip. Windows mixes are normalized when needed to
avoid clipping. **Stop audio** interrupts the
active playback. A frequency value can be typed in **Mix frequency**; a
frequency selection or a phase-plot time interval supplies a suggested value.
Mixing creates a new recording and opens wrapped and unwrapped phase views.
Clicking a spectrum also provides an exact frequency value for mixing.

## Derived fields and drawings

**Derived field** opens a multiline Python editor. Set a field name and write
code that uses `recordings` (a dictionary from selected display names to
`Recording` objects) and `np`; assign the final one- or two-dimensional finite
real array to `result`. Single or multiple recordings are available. Example:

```python
guitar = recordings["guitar.wav"].mono
violin = recordings["violin.wav"].mono
length = min(len(guitar), len(violin))
result = guitar[:length] + violin[:length]
```

The sample rate is assigned from the first selected recording. Choose whether
aligned mono arrays require the same rate and length, truncate to shortest,
pad with zeros, or resample to the first rate and truncate. Code runs in the
local application, so only use code you trust. Results are added to the
recording list and shown immediately.

Markers can be attached to a recording. Plot drawing includes Point, Line, and
Brush modes, Stop/Escape, color and width, Data or Screen anchoring, Undo, and
Clear. Correlation can compare a selected section to the whole recording. Use
the Matplotlib toolbar for pan and zoom.

## Modules

- `instrument_analysis_gui.py` is the launcher.
- `instrument_analysis_workspace.py` owns the collection, subwindows, tiling,
  dialogs, playback, processing actions, and shortcut editor.
- `gui_plot_view.py` draws one independent plot window and handles selections.
- `gui_models.py` stores recordings and marker state.
- `gui_audio_actions.py` contains filtering, transforms, correlation, and
  frequency-mixing helpers.
- `gui_theme.py` defines the shared dark palette and larger widget styling.
- `GUI_RECREATION_GUIDE.md` describes the architecture and implementation
  details for rebuilding the application.

The current version uses independent native subwindows, not dockable panels.
Window placement and size can be changed directly or through the tile and
restore controls. Linked zoom/pan between windows, a persistent workspace
layout, and richer derived-result previews are not implemented.
