import os
import shutil
import zipfile
import argparse


# =========================
# 1. UNZIP DATASET
# =========================
def unzip_dataset(zip_path, extract_to):
    if os.path.exists(extract_to) and os.listdir(extract_to):
        print("[INFO] Dataset already extracted. Skipping unzip.")
        return

    print("[INFO] Extracting dataset...")

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

    print("[INFO] Extraction complete.")


# =========================
# 2. ORGANIZE DATASET
# =========================
def organize_dataset(folder_path):
    files = os.listdir(folder_path)
    rec_files = [f for f in files if f.endswith(".rec")]

    for rec_file in rec_files:
        base_name = rec_file.replace(".rec", "")

        rec_path = os.path.join(folder_path, rec_file)

        annot_file = base_name + "_respevt.txt"
        annot_path = os.path.join(folder_path, annot_file)

        lifecard_file = base_name + "_lifecard.edf"
        lifecard_path = os.path.join(folder_path, lifecard_file)

        stage_file = base_name + "_stage.txt"
        stage_path = os.path.join(folder_path, stage_file)

        participant_folder = os.path.join(folder_path, base_name)
        os.makedirs(participant_folder, exist_ok=True)

        shutil.move(rec_path, os.path.join(participant_folder, rec_file))
        print(f"[MOVED] {rec_file}")

        if os.path.exists(annot_path):
            shutil.move(annot_path, os.path.join(participant_folder, annot_file))
            print(f"[MOVED] {annot_file}")
        else:
            print(f"[WARNING] Missing annotation for {base_name}")

        if os.path.exists(lifecard_path):
            shutil.move(lifecard_path, os.path.join(participant_folder, lifecard_file))

        if os.path.exists(stage_path):
            shutil.move(stage_path, os.path.join(participant_folder, stage_file))

    print("[INFO] Organization complete.")


# =========================
# 3. MAIN PIPELINE
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-zip", type=str, required=True,
                        help="Path to zip file")
    parser.add_argument("-out", type=str, required=True,
                        help="Output folder for dataset")

    args = parser.parse_args()

    zip_path = args.zip
    output_folder = args.out

    # Step 1: unzip
    unzip_dataset(zip_path, output_folder)

    # Step 2: organize
    organize_dataset(output_folder)


if __name__ == "__main__":
    main()