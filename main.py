import math

from scipy import fft
import matplotlib.pyplot as plt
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
    r"\tone_4_half_tones_violin_John_Harrison_with_the_Wichita_State_University_Chamber_Players_"
    r"-_05_-_Summer_Mvt_2_Adagio.mp3"
)
guitar_new_path = (r"C:\Users\or\Projects\music processing\test "
                   r"recordings\tone, speed, "
                   r"amp changes\speed_0_5_guitar_asturias_00430638.mp3")

if __name__ == '__main__':
    print("start")

    record_guitar = read(guitar_path)
    guitar_changed = change_speed(record_guitar, 0.5)
    fig, ax = plt.subplots(1, 2, sharex=True, sharey=True)
    ax[0].specgram(record_guitar, NFFT=1024, Fs=44100)
    ax[1].specgram(guitar_changed, NFFT=1024, Fs=44100)
    plt.show()

    write(guitar_changed, filepath=guitar_new_path)

    print("end")
