import bz2
import sys
from pathlib import Path

# tqdm is used for progress bars. If you don't have it, install with:
# pip install tqdm
from tqdm import tqdm

# --- Configuration ---
# The building block IDs we are searching for
TARGET_IDS = ["158181", "66702"]

# Get the base directory of the project
base_dir = Path(__file__).resolve().parents[1]

# Define the path to the large Enamine data file
enamine_dir = base_dir / "data" / "datasets" / "enamine"
enamine_file = enamine_dir / "2024.07_Enamine_REAL_HAC_11_21_894M_CXSMILES.cxsmiles.bz2"

# --- Main Script ---
if not enamine_file.exists():
    print(f"Error: Enamine file not found at {enamine_file}")
    sys.exit(1)

print("Starting search for molecules with specified building blocks...")

# Create and open output files for each target ID
output_files = {
    target_id: open(base_dir / f"{target_id}_molecules.tsv", "w")  # noqa: SIM115
    for target_id in TARGET_IDS
}

try:
    # Write the simplified header to all output files
    header = "smiles\tid\n"
    for f in output_files.values():
        f.write(header)

    with bz2.open(enamine_file, "rt") as bz2f:
        # Skip the original header line in the input file
        _ = bz2f.readline()

        # Process the file line by line with a progress bar
        for line in tqdm(bz2f, desc="Processing lines", unit=" lines", unit_scale=True):
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue  # Skip malformed lines

            smiles = parts[0]
            mol_id = parts[1]
            id_components = mol_id.split("_")

            # Check if the line contains any of the target building block IDs
            for target_id in TARGET_IDS:
                if target_id in id_components:
                    output_files[target_id].write(f"{smiles}\t{mol_id}\n")

finally:
    # Ensure all files are closed properly
    for f in output_files.values():
        f.close()

print("Search complete.")
print("Output files created:")
for target_id in TARGET_IDS:
    print(f"- {base_dir / f'{target_id}_molecules.tsv'}")
