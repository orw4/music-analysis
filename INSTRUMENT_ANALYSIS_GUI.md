# Instrument analysis GUI

Start the interface from this project’s Python environment with:

```text
python instrument_analysis_gui.py
```

It uses Tkinter from Python’s standard library and the project’s NumPy,
SciPy, and Matplotlib packages. Opening the audio formats supported by
`read_write.py` also needs the same decoder packages as that module: typically
`soundfile` for WAV/FLAC/OGG/AIFF, and `pydub` plus FFmpeg for MP3 and other
FFmpeg formats. On Python 3.13 or newer, `pydub` may also need `audioop-lts`.
The GUI reads sample-rate metadata from SoundFile or FFprobe (included with
FFmpeg); pydub is a final fallback.

## Workspace

- **Open recordings** adds multiple files to the collection. Select one or more
  files inside a display’s recording list to compare them on the same axes.
- **New display** adds another independently configurable panel. Use its up
  and down buttons to change display order. Each panel has its own plot type,
  FFT length, overlap, window, power exponent, and color map. Colors can show
  amplitude, frequency, time, or either coordinate modulo a chosen positive
  number; modulo views also wrap the matching axis labels.
- Plot types include spectrogram, Welch power spectrum, real and imaginary
  Fourier spectrum, real waveform, analytic-signal amplitude envelope (AM),
  unwrapped phase, instantaneous frequency, frequency difference, and
  correlation.
- Drag over a time plot or spectrogram to select a time range. **Selection →
  plot** creates a new recording from that part; **Correlate selection** can
  first change its semitone pitch, amplitude, and frequency offset, then
  correlate it with the selected recording.
- **Filter selected** applies a Butterworth low-pass, high-pass, or band-pass
  filter and adds the filtered result as a new recording. **Transform copy**
  makes a pitch, speed, or amplitude changed copy using the project functions.
- **Derived field** evaluates a restricted arithmetic expression on the first
  two selected recordings. For example, `a + b` creates the requested combined
  sample field. Inputs are aligned from sample zero and truncated to the
  shorter recording. Supported NumPy calls include `np.abs`, `np.sqrt`,
  `np.log`, `np.log10`, `np.exp`, `np.sin`, `np.cos`, `np.maximum`, and
  `np.minimum`.
- **Add grid** divides the visible axes into movable cells; drag a guide to
  reposition it and check **Freeze grid** to stop moving guides. Matplotlib’s
  navigation toolbar supports zooming and panning. The toolbar grid is separate
  from the movable guides.
- Press **M** to add a vertical marker at the center of the current view. If
  **Keep marks with recording** is checked, the marker is stored with selected
  recordings for that display type. Press **P** to hide/show marks on the
  current display. Coordinate labels show the marker’s x and y values.
- **Draw on screen** lets you click to add coordinate annotations and draw
  straight segments. Endpoint coordinates and their Δx/Δy appear in the status
  line. Screen drawings stay visible until the display is replotted.

## Shortcuts

Open **Shortcuts** or press F1 to search shortcuts by action or key. Double
click a row (or select it and choose Edit) to change its key. Changes are saved
to `instrument_gui_shortcuts.json`; restart the interface for changed bindings
to take effect. Edit that JSON file directly to customize shortcuts before
starting the GUI.

| Action | Default shortcut |
| --- | --- |
| Open recordings | Ctrl+O |
| New display | Ctrl+N |
| Close last display | Ctrl+W |
| Plot current display | Ctrl+Shift+P |
| Add marker | M |
| Toggle marker visibility | P |
| Move last display up/down | Alt+Up / Alt+Down |
| Draw on screen | L |
| Correlate selected range | Ctrl+R |
| Search shortcuts | Ctrl+K |
| Show shortcut help | F1 |

## Notes

The GUI displays audio as mono for analysis by averaging channels; transformed
and saved recordings retain their channels when the underlying operation does.
`read_write.read()` returns samples but not their sample rate, so this GUI
obtains the rate separately from file metadata. Derived recordings use the
first selected recording’s sample rate. FFT-based frequency estimates and
filter settings depend on that metadata being available.
