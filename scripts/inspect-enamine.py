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

# Define output path and create directory.
# A single file is generally better for easier analysis and management.
output_dir = base_dir / "data" / "processed" / "enamine"
output_dir.mkdir(exist_ok=True)
output_file_path = output_dir / "enamine_extractions.tsv"

try:
    with open(output_file_path, "w") as output_file, bz2.open(enamine_file, "rt") as bz2f:
        output_file.write("smiles\tid\tmatched_id\n")

        # Skip header in the input file
        _ = bz2f.readline()

        # Process the file line by line
        for line in tqdm(bz2f, desc="Processing lines", unit=" lines", unit_scale=True):
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue  # Skip malformed lines

            smiles = parts[0]
            mol_id = parts[1]
            id_components = mol_id.split("_")

            # Check for target building block IDs
            for target_id in TARGET_IDS:
                if target_id in id_components:
                    output_file.write(f"{smiles}\t{mol_id}\t{target_id}\n")

except OSError as e:
    print(f"Error during file processing: {e}", file=sys.stderr)
    sys.exit(1)

print("Search complete.")
print(f"Output file created: {output_file_path}")
