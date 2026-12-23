# Recreate the music analysis GUI from zero

This document is a practical rebuild specification for the modular Tkinter
application in this folder. It covers the pieces needed to reproduce the
current version and identifies features that are still future work.

## Environment

Use Python 3.10 or newer with these packages:

```text
numpy
scipy
matplotlib
```

Tkinter comes with the Windows Python installer when the Tcl/Tk feature is
selected. Keep audio dependencies aligned with `read_write.py`: SoundFile for
common uncompressed formats; pydub and FFmpeg for MP3/AAC/M4A/Opus/WMA; and
`audioop-lts` for pydub on Python versions where `audioop` is absent. Use
FFprobe to read source sample rates when SoundFile does not provide metadata.
Windows playback uses `winsound`; a cross-platform build can use `sounddevice`.

Run the finished app with `python instrument_analysis_gui.py`.

## Files and responsibilities

```text
instrument_analysis_gui.py       # small launcher
instrument_analysis_workspace.py # main collection and actions
gui_plot_view.py                 # one Toplevel plot window
gui_models.py                    # Recording model
gui_audio_actions.py             # filtering, transform, mix, correlation
gui_theme.py                     # dark palette and larger controls
read_write.py                    # project audio I/O
change_speed_tone_amp.py         # existing project transforms
constants.py                     # shared algorithm constants
```

The main window owns the ordered recording collection, open plot windows,
shortcut settings, and status line. A `Recording` owns a sample array, sample
rate, name, source path, and optional marker metadata. A `PlotWindow` owns one
native `Toplevel`, its recording, plot type, FFT controls, Matplotlib axes,
selection state, and toolbar. Native subwindows provide operating-system move,
resize, minimize, and maximize behavior. The main window offers vertical and
horizontal tiling and a reset layout action.

## Main window and default flow

Create a resizable Tk root. Place a top action bar, recording list, secondary
actions, and a status label. Opening one or more audio files should call
`read(path, change_to_1d_array=False)` and separately obtain sample rate from
SoundFile metadata or FFprobe. Create one spectrogram window for each recording
without a second Plot action. For two new files, tile the two windows vertically
so each can be inspected immediately. Keep sample rate with the recording;
never assume all source audio is 44100 Hz.

Plot type controls should redraw immediately. Each plot window should be
independent and resizable. Closing a plot removes it from workspace state. If
it is the last plot, ask the user to confirm; keep the main window open so a
new display can still be opened.

## Rendering and performance

Keep original samples untouched. Use a mono average only for the displays that
need one trace. Use SciPy FFT calls (`scipy.fft`) for Fourier data and
`scipy.signal` for STFT, Welch, filtering, and correlation.

Bound plot work by display size. The current spectrogram implementation builds
at most about 1400 time columns and 700 frequency rows using selected frames
and a SciPy real FFT. Plot time signals with a stride that keeps no more than
about 100000 points visible. For longer-term scaling, cache spectrogram data
by recording identity and `(FFT size, overlap, window)`; invalidate only when
those settings or samples change. Use a debounce timer for rapid control
changes. Retain Matplotlib toolbar zoom and pan in every plot window, and call
`draw_idle()` instead of forcing repeated full synchronous redraws.

Recommended plot behavior:

- Spectrogram: magnitude in dB, frequency in Hz, time in seconds, clear magma
  palette and labeled colorbar. Use a rectangular selector for time/frequency.
- Power spectrum: one-sided Welch PSD in dB/Hz. Use the frequency array
  returned by `scipy.signal.welch`, with user-selected window, FFT length, and
  overlap.
- Complex spectrum: plot the real and imaginary parts of the FFT coefficients
  separately. Explain that `FFT = real + i * imaginary`; this is not the
  magnitude or phase display.
- Real, amplitude envelope, wrapped phase, unwrapped phase, instantaneous
  frequency, and frequency difference: plot against seconds. Use `hilbert`
  and unwrapped phase to estimate instantaneous frequency.
- Correlation: plot cross-correlation against lag. Label seconds or samples;
  the strongest peak's lag estimates the delay/alignment.

Wrap plotting code in clear helpers. Validate FFT size, overlap, and filter
cutoffs in the GUI and show concise messages instead of allowing callback
exceptions to close the interface.

## Selection and audio actions

Use a horizontal `SpanSelector` on time and spectrum plots, and a
`RectangleSelector` on a spectrogram. Convert time seconds to frames using
that recording's sample rate; frequency selections remain in Hz. Keep time and
frequency selections as distinct values on each window.

For filtering, accept typed low/high cutoff values and use the selected
spectrum range as editable initial values. Show two draggable cutoff handles:
vertical on frequency spectra and horizontal on spectrograms. A low edge alone
is high-pass, a high edge alone is low-pass, and both are band-pass. Validate
against each recording's Nyquist frequency. Filter the full recording before
cropping a selected time range to avoid filter edge transients. Store filtered
audio as a new `Recording`.

For playback, crop a selected time interval, optionally filter to a selected
frequency range, then optionally call project tone, speed, and amplitude
functions. Keep playback off the Tk event loop. For a two-recording mix, ask
for independent ranges, resample both to one sample rate, align their selected
starts, convert to compatible mono/stereo layouts, pad the shorter one, and
sum. Offer normalization to avoid clipping. Keep a stop action connected to
the active playback backend.

For frequency mixing, allow a typed frequency, an exact clicked spectrum
coordinate, or an estimate from a selected frequency band or phase interval.
On a phase interval, unwrap phase and compute
the least-squares slope in radians per second; convert with `f = slope / (2π)`.
Preview the estimate for correction. Multiply samples by
`exp(2π i f t)`, retain the real signal, add it as a new recording, and show
wrapped plus unwrapped phase plots.

For correlation, take a time selection and compute `scipy.signal.correlate`
against the complete recording. Use `scipy.signal.correlation_lags` to map the
result to seconds. Explain that the maximum peak is the likely alignment and
its lag is the estimated time offset.

## Derived field editor

Use a `Toplevel` containing a field-name entry, multiline `tk.Text` editor, a
visible recording/field list, Create and Cancel buttons, and a result/error
area. Accept any number of selected recordings and allow a single input. Expose
them in a `recordings` dictionary keyed by their names, aligned mono arrays in
`arrays`, the chosen `sample_rate`, and NumPy as `np`.
User code can define helpers and should assign its final array to `result`.
Because this executes user-authored Python, explain that only trusted local
code should be entered. Validate finite real one- or two-dimensional output.
Offer require-equal, truncate-to-shortest, pad-with-zeros, or resample-to-first-
rate-then-truncate policies for the `arrays` mapping. Show useful Python
exceptions in the editor dialog.

## Draw tools

Put drawing tools in a small toolbar inside each plot: point, line, freehand,
color, width, data/screen anchoring, Stop, Undo, and Clear. Escape stops drawing;
when drawing is off Escape uses the normal window close path. Store annotation
data separately from audio and reapply it after plotting. Freehand updates are
throttled and update the existing line artist instead of rebuilding the axes.

Data-anchored annotations use sample/frequency coordinates and move when axes
pan. Screen-anchored annotations use axes-fraction or figure-fraction
coordinates and keep their screen-relative location during data navigation.

## Theme, shortcuts, and future improvements

Centralize dark colors and fonts in `gui_theme.py`. Apply them before widget
construction to ttk styles, native listboxes/entries, figures, axes, ticks,
colorbars, legends, and navigation toolbars. Increase labels to roughly 11pt,
headings to 12–13pt, and button padding to around `(11, 7)`.

Persist searchable shortcuts in JSON. Bind only shortcuts that do not capture
ordinary typing when a text editor or entry has focus. Ctrl plus/minus changes
the UI text size; Ctrl+0 restores the default. F1 opens the searchable
shortcut editor.

Current implementation limitations to address in future iterations: linked
zoom/pan across separate plot windows, persistent workspace layout, playback
filter/transforms in the main two-recording mix dialog, and a richer
derived-result preview. Exact spectrum clicking, draggable filter bounds,
several drawing modes, and a derived-array alignment policy are implemented.
