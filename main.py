import math

from scipy import fft
import matplotlib.pyplot as plt
from constants import *
from read_write import *
from change_speed_tone_amp import *

guitar_path = (r"C:\Users\or\Projects\music processing\test "
               r"recordings\original\guitar_asturias_00430638.mp3")
violin_path = (r"C:\Users\or\Projects\music processing\test "
               r"recordings\original\violin_John_Harrison_with_the_Wichita_State_University_Chamber_Players_-_05_-_Summer_Mvt_2_Adagio.mp3")
violin_new_path = (
    r"C:\Users\or\Projects\music processing\test recordings\tone, speed, "
    r"amp "
    r"changes"
    r"\tone_4_semitones_violin_John_Harrison_with_the_Wichita_State_University_Chamber_Players_"
    r"-_05_-_Summer_Mvt_2_Adagio.mp3"
)
guitar_new_path = (r"C:\Users\or\Projects\music processing\test "
                   r"recordings\tone, speed, "
                   r"amp changes\12_semitones_guitar_asturias_00430638.mp3")

if __name__ == '__main__':
    print("start")

    record_guitar = read(guitar_path)
    # guitar_changed = change_speed(record_guitar, 0.75)
    guitar_changed = change_tone(record_guitar, 12)
    fig, ax = plt.subplots(1, 2, sharex=True, sharey=True)
    ax[0].specgram(
        record_guitar,
        NFFT=DEFAULT_SPECTROGRAM_FFT_SIZE,
        Fs=DEFAULT_OUTPUT_SAMPLE_RATE,
    )
    ax[1].specgram(
        guitar_changed,
        NFFT=DEFAULT_SPECTROGRAM_FFT_SIZE,
        Fs=DEFAULT_OUTPUT_SAMPLE_RATE,
    )
    plt.show()

    write(guitar_changed, filepath=guitar_new_path)

    print("end")
