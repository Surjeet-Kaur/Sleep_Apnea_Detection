import pyedflib
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, medfilt
import argparse
import os

def clean_breathing_signal(signal):
    # Remove NaNs / inf
    signal = np.nan_to_num(signal)

    # Remove DC offset
    signal = signal - np.mean(signal)

    return signal

def clean_spo2(spo2):
    spo2 = spo2.copy()

    # Step 1: Remove impossible values
    spo2[spo2 < 50] = np.nan
    spo2[spo2 > 100] = np.nan

    # Step 2: Interpolate missing values
    spo2 = pd.Series(spo2).interpolate(method='linear')

    # Step 3: Fill edges
    spo2 = spo2.bfill().ffill()

    return spo2.values # Pandas series to numpy array

def bandpass_filter(signal, lowcut=0.05, highcut=0.5, fs=8, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq

    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

def smooth_spo2(spo2):
    return medfilt(spo2, kernel_size=3)

# To bring all 3 signals in the same scale so that
# one is not considered more important than the other by ML model
def normalize(signal):
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)




def load_signals(rec_file):
    with pyedflib.EdfReader(rec_file) as f:

        labels = f.getSignalLabels()

        flow_idx = labels.index("Flow")
        rib_idx = labels.index("ribcage")
        spo2_idx = labels.index("SpO2")

        flow = np.array(f.readSignal(flow_idx))
        rib = np.array(f.readSignal(rib_idx))
        spo2 = np.array(f.readSignal(spo2_idx))

        fs_flow = f.getSampleFrequency(flow_idx)
        fs_rib = f.getSampleFrequency(rib_idx)
        fs_spo2 = f.getSampleFrequency(spo2_idx)

    return flow, rib, spo2, fs_flow, fs_rib, fs_spo2


def preprocess_signals(flow, rib, spo2, fs_flow, fs_rib, fs_spo2):

    # ---- CLEANING ----
    flow = clean_breathing_signal(flow)
    rib = clean_breathing_signal(rib)
    spo2 = clean_spo2(spo2)

    # ---- FILTERING ----
    flow = bandpass_filter(flow, fs=fs_flow)
    rib = bandpass_filter(rib, fs=fs_rib)
    spo2 = smooth_spo2(spo2)


    # ---- NORMALIZATION ----
    flow = normalize(flow)
    rib = normalize(rib)
    spo2 = normalize(spo2)

    return flow, rib, spo2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-name", type=str, required=True,
                        help="Path to participant folder")

    args = parser.parse_args()
    folder_path = args.name

    print(f"[INFO] Processing: {folder_path}")

    try:
        participants = sorted(os.listdir(folder_path))

        for participant in participants:
            participant_path = os.path.join(folder_path, participant)

            if not os.path.isdir(participant_path):
                    continue
            if participant.startswith("."):
                    continue
            print(f"\n[INFO] Processing: {participant}")
            rec_file = os.path.join(participant_path,participant+".rec")

            flow, rib, spo2, fs_flow, fs_rib, fs_spo2 = load_signals(rec_file)

            flow, rib, spo2 = preprocess_signals(
                  flow, rib, spo2,
                  fs_flow, fs_rib, fs_spo2
              )

        print("Preprocessing done!")
    except Exception as e:
        print(f"[ERROR] {e}")
        
if __name__ == "__main__":
    main()



