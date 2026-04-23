import pyedflib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
import os


# =========================
# 1. FILE HANDLING
# =========================
def get_valid_pair(folder_path):
    files = os.listdir(folder_path)

    rec_files = [f for f in files if f.endswith(".rec")]

    if len(rec_files) == 0:
        raise FileNotFoundError("No .rec file found")

    if len(rec_files) > 1:
        raise ValueError("Multiple .rec files found")

    rec_file_name = rec_files[0]
    base_name = rec_file_name.replace(".rec", "")

    rec_file = os.path.join(folder_path, rec_file_name)
    annot_file = os.path.join(folder_path, base_name + "_respevt.txt")

    if not os.path.exists(annot_file):
        raise FileNotFoundError("Annotation file missing")

    return rec_file, annot_file

# =========================
# 2. LOAD SIGNALS
# =========================
def load_signals(rec_file):
    f = pyedflib.EdfReader(rec_file)

    labels = f.getSignalLabels()

    flow_idx = labels.index("Flow")
    rib_idx = labels.index("ribcage")
    spo2_idx = labels.index("SpO2")

    flow = np.array(f.readSignal(flow_idx))
    rib = np.array(f.readSignal(rib_idx))
    spo2 = np.array(f.readSignal(spo2_idx))

    fs = f.getSampleFrequency(flow_idx)

    t = np.arange(len(flow)) / fs

    return flow, rib, spo2, t, fs


# =========================
# 3. LOAD ANNOTATIONS
# =========================
def load_annotations(file_path):
    annotations = []

    with open(file_path, "r") as f:
        lines = f.readlines()

    for idx, line in enumerate(lines):
        if idx >= 3:
            parts = line.split()
            if len(parts) < 2:
                continue

            time = parts[0]
            event = parts[1]

            # normalize event names
            if event == 'PB':
              event = 'POSSIBLE'
            
            # extract duration (if exists)
            duration = None
            if len(parts) > 2:
                try:
                    duration = float(parts[2])
                except:
                    duration = None

            annotations.append((time, event, duration))

    return annotations


def time_to_seconds(t):
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def convert_annotations(annotations):
    converted = []
    
    for t, e, d in annotations:
        start = time_to_seconds(t)
        
        if d is not None:
            end = start + d
        else:
            end = start
        
        converted.append((start, end, e))
    
    return converted

EVENT_COLORS = {
    'APNEA-O': 'red',
    'APNEA-C': 'darkred',
    'APNEA-M': 'orange',
    'HYP-O': 'pink',
    'HYP-C': 'green',
    'HYP-M': 'purple',
    'POSSIBLE': 'gray'
}
def get_event_colors(annotations_sec):
    event_colors = {}
    
    for _, _, event in annotations_sec:
        if event in EVENT_COLORS:
            event_colors[event] = EVENT_COLORS[event]
        else:
            event_colors[event] = 'black'  # fallback
    
    return event_colors

# =========================
# 4. FULL PLOT
# =========================
def plot_full(flow, rib, spo2, t, annotations_sec,save_path=None):
    plt.figure(figsize=(15, 10))
    event_colors = get_event_colors(annotations_sec)
    legend_elements = [
    Line2D([0], [0], color=color, lw=2, label=event)
    for event, color in event_colors.items()
]

    plt.figlegend(handles=legend_elements, loc='upper center', ncol=4)

    # Flow
    plt.subplot(3, 1, 1)
    plt.plot(t, flow)
    for start, end, event_type in annotations_sec:
        color = event_colors.get(event_type, 'black')
        plt.axvspan(start, end, color=color, alpha=0.3)
    plt.title("Flow with Events")

    # Ribcage
    plt.subplot(3, 1, 2)
    plt.plot(t, rib)
    for start, end, event_type in annotations_sec:
        color = event_colors.get(event_type, 'black')
        plt.axvspan(start, end, color=color, alpha=0.3)
    plt.title("Ribcage with Events")

    # SpO2
    plt.subplot(3, 1, 3)
    plt.plot(t, spo2)
    for start, end, event_type in annotations_sec:
        color = event_colors.get(event_type, 'black')
        plt.axvspan(start, end, color=color, alpha=0.3)
    plt.title("SpO2 with Events")

    plt.xlabel("Time (seconds)")

  
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    if save_path:
      plt.savefig(save_path)
    plt.show()


# =========================
# 5. MAIN
# =========================
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-name", type=str, required=True,
                        help="Path to participant folder")

    args = parser.parse_args()
    folder_path = args.name

    print(f"[INFO] Processing: {folder_path}")

    try:
        rec_file, annot_file = get_valid_pair(folder_path)

        flow, rib, spo2, t, fs = load_signals(rec_file)

        annotations = load_annotations(annot_file)
        annotations_sec = convert_annotations(annotations)

        # create output folder
        BASE_DIR = Path(__file__).resolve().parent.parent
        output_dir = os.path.join(BASE_DIR, "Visualizations")
        os.makedirs(output_dir, exist_ok=True)

        participant_name = os.path.basename(folder_path.rstrip("/"))
        
        # File path for saving visualizations generated
        full_path = os.path.join(output_dir, f"{participant_name}_visualization.pdf")

        # Full plot
        plot_full(flow, rib, spo2, t, annotations_sec, save_path=full_path)
       
    except Exception as e:
        print(f"[ERROR] {e}")

if __name__ == "__main__":
    main()