import os
import argparse
import numpy as np
from collections import Counter

# import only preprocessing functions
from preprocessing import load_signals, preprocess_signals


# =========================
# LABEL ENCODING (binary)
# =========================
def encode_label(label):
    return 0 if label == "NORMAL" else 1


# =========================
# FIX LENGTH FUNCTION
# =========================
def fix_length(signal, target_len):
    if len(signal) > target_len:
        return signal[:target_len]
    elif len(signal) < target_len:
        pad_width = target_len - len(signal)
        return np.pad(signal, (0, pad_width), mode='constant')
    return signal


# =========================
# WINDOW CREATION
# =========================
def create_windows(flow, rib, fs, window_sec=30):

    windows = []

    window_size = int(window_sec * fs)
    step_size = window_size // 2  # 50% overlap

    for start in range(0, len(flow) - window_size, step_size):
        end = start + window_size

        f = flow[start:end]
        r = rib[start:end]

        windows.append((f, r))

    return windows


# =========================
# TIME PARSING
# =========================
def time_to_sec(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


# =========================
# LOAD EVENTS
# =========================
def load_events_txt(event_file):

    events = []

    with open(event_file, "r") as f:
        lines = f.readlines()

    for line in lines:

        if not line.strip():
            continue
        if "Time" in line or "Respiratory" in line:
            continue

        parts = line.split()

        if len(parts) < 3:
            continue

        try:
            start_time = parts[0]
            event_type = parts[1]
            duration = float(parts[2])

            start_sec = time_to_sec(start_time)
            end_sec = start_sec + duration

            events.append({
                "start": start_sec,
                "end": end_sec,
                "event": event_type
            })

        except:
            continue

    return events


# =========================
# LABEL MAPPING
# =========================
def map_event(event):

    if event.startswith("APNEA"):
        return "APNEA"
    elif event.startswith("HYP"):
        return "HYPOPNEA"
    else:
        return "IGNORE"


# =========================
# OVERLAP FUNCTION
# =========================
def compute_overlap(a_start, a_end, b_start, b_end):
    return max(0, min(a_end, b_end) - max(a_start, b_start))


# =========================
# LABEL WINDOWS
# =========================
def label_windows(windows, events, window_sec=30):

    labeled_data = []

    step_sec = window_sec / 2

    for i, (f, r) in enumerate(windows):

        win_start = i * step_sec
        win_end = win_start + window_sec

        best_overlap = 0
        best_label = "NORMAL"

        for ev in events:

            overlap = compute_overlap(
                win_start, win_end,
                ev["start"], ev["end"]
            )

            overlap_ratio = overlap / window_sec

            if overlap_ratio > 0.5:

                label = map_event(ev["event"])

                if label == "IGNORE":
                    continue

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_label = label

        labeled_data.append((f, r, best_label))

    return labeled_data


# =========================
# MAIN PIPELINE
# =========================
def create_dataset(in_dir, out_dir):

    participants = sorted(os.listdir(in_dir))

    for participant in participants:

        participant_path = os.path.join(in_dir, participant)

        if not os.path.isdir(participant_path):
            continue
        if participant.startswith("."):
            continue

        print(f"\n[INFO] Processing: {participant}")

        X_flow, X_rib, y = [], [], []

        try:
            rec_file = os.path.join(participant_path, participant + ".rec")
            event_file = os.path.join(participant_path, participant + "_respevt.txt")

            flow, rib, spo2, fs_flow, fs_rib, fs_spo2 = load_signals(rec_file)

            flow, rib, spo2 = preprocess_signals(
                flow, rib, spo2,
                fs_flow, fs_rib, fs_spo2
            )

            windows = create_windows(flow, rib, fs_flow)

            events = load_events_txt(event_file)

            labeled_windows = label_windows(windows, events)

            flow_len = int(fs_flow * 30)
            rib_len = int(fs_rib * 30)

            for f, r, label in labeled_windows:

                f = fix_length(f, flow_len)
                r = fix_length(r, rib_len)

                X_flow.append(f)
                X_rib.append(r)
                y.append(encode_label(label))

            # convert to numpy
            X_flow = np.array(X_flow)
            X_rib = np.array(X_rib)
            y = np.array(y)

            # save per participant
            os.makedirs(out_dir, exist_ok=True)

            save_path = os.path.join(out_dir, f"{participant}.npz")

            np.savez(save_path,
                     X_flow=X_flow,
                     X_rib=X_rib,
                     y=y)

            print(f"Saved: {participant}")
            print("Flow Shape:", X_flow.shape)
            print("Rib Shape:", X_rib.shape)
            print("Label distribution:", Counter(y))

        except Exception as e:
            print(f"[ERROR] {participant}: {e}")


# =========================
# CLI ENTRY
# =========================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--in_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    args = parser.parse_args()

    create_dataset(args.in_dir, args.out_dir)

if __name__ == "__main__":
   main()

