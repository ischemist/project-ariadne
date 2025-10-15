# """
# Usage:
#     uv run scripts/curation/enamine/process-enamine.py [--hac {21-30}] [--canonicalize] [--output OUTPUT] [--limit LIMIT]

# e.g.
# uv run scripts/curation/enamine/process-enamine.py --hac 21 --limit 1000
# """

# import argparse
# import gzip
# import sys
# from pathlib import Path

# from tqdm import tqdm

# from directmultistep.data.curation.enamine import process_enamine_file
# from directmultistep.logging import logger

# # Get the base directory of the project
# base_dir = Path(__file__).resolve().parents[3]

# # Define the path to the large Enamine data file
# enamine_dir = base_dir / "data" / "datasets" / "enamine"

# enamine_files = {
#     21: ("2024.07_Enamine_REAL_HAC_11_21_894M_CXSMILES.cxsmiles.bz2", 895e6),
#     23: ("2024.07_Enamine_REAL_HAC_22_23_896M_CXSMILES.cxsmiles.bz2", 897e6),
#     24: ("2024.07_Enamine_REAL_HAC_24_757M_CXSMILES.cxsmiles.bz2", 758e6),
#     25: ("2024.07_Enamine_REAL_HAC_25_1B_CXSMILES.cxsmiles.bz2", 1.1e9),
#     26: ("2024.07_Enamine_REAL_HAC_26_1.2B_CXSMILES.cxsmiles.bz2", 1.3e9),
#     27: ("2024.07_Enamine_REAL_HAC_27_1.4B_CXSMILES.cxsmiles.bz2", 1.5e9),
#     28: ("2024.07_Enamine_REAL_HAC_28_1.3B_CXSMILES.cxsmiles.bz2", 1.4e9),
#     29: ("2024.07_Enamine_REAL_HAC_29_38_2.1B_Part_1_CXSMILES.cxsmiles.bz2", 1.1e9),
#     30: ("2024.07_Enamine_REAL_HAC_29_38_2.1B_Part_2_CXSMILES.cxsmiles.bz2", 1.1e9),
# }


# def main() -> None:
#     parser = argparse.ArgumentParser(description="Process Enamine data file.")
#     parser.add_argument("--hac", type=int, choices=range(21, 31), default=21, help="HAC file number to process (1-9)")
#     parser.add_argument("--canonicalize", action="store_true", help="Canonicalize SMILES strings")
#     parser.add_argument("--output", default=None, help="Output file path (default: auto-generated)")
#     parser.add_argument("--limit", type=int, default=None, help="Maximum number of records to process (default: all)")
#     args = parser.parse_args()

#     # Select the appropriate file based on HAC
#     if args.hac not in enamine_files:
#         logger.error(f"Invalid HAC number: {args.hac}. Must be 21-30.")
#         sys.exit(1)

#     file_name, estimated_lines = enamine_files[args.hac]
#     enamine_file = enamine_dir / file_name

#     if not enamine_file.exists():
#         logger.error(f"Enamine file not found at {enamine_file}")
#         sys.exit(1)

#     logger.info(f"Starting processing of Enamine file: {file_name}")

#     # Define output path and create directory.
#     output_dir = base_dir / "data" / "processed" / "enamine"
#     output_dir.mkdir(exist_ok=True)
#     if args.output:
#         output_file_path = Path(args.output)
#     else:
#         suffix = "_canonical" if args.canonicalize else ""
#         lim = f"_l={args.limit}" if args.limit else ""
#         output_file_path = output_dir / f"enamine_hac_{args.hac}{lim}{suffix}.tsv.gz"
#         output_meta_path = output_dir / f"enamine_hac_{args.hac}{lim}{suffix}.meta.pkl"

#     # Determine total for tqdm
#     total_for_tqdm = estimated_lines if args.limit is None else min(args.limit, estimated_lines)
#     s_bb1, s_bb2, s_rid, m_bb1, m_bb2, m_rid = set(), set(), set(), set(), set(), set()

#     try:
#         with gzip.open(output_file_path, "wt") as output_file:
#             output_file.write("smiles\treac_id\tbb_id1\tbb_id2\ttype\n")

#             # Process lines using the curation module
#             for record in tqdm(
#                 process_enamine_file(str(enamine_file), args.canonicalize, args.limit),
#                 total=total_for_tqdm,
#                 desc="Processing lines",
#                 unit=" lines",
#                 unit_scale=True,
#                 dynamic_ncols=True,
#             ):
#                 output_file.write(
#                     f"{record.smiles}\t{record.reac_id}\t{record.bb_id1}\t{record.bb_id2}\t{record.type}\n"
#                 )
#                 if record.type == "S":
#                     s_bb1.add(record.bb_id1)
#                     s_bb2.add(record.bb_id2)
#                     s_rid.add(record.reac_id)
#                 elif record.type == "M":
#                     m_bb1.add(record.bb_id1)
#                     m_bb2.add(record.bb_id2)
#                     m_rid.add(record.reac_id)

#     except OSError as e:
#         logger.error(f"Error during file processing: {e}")
#         sys.exit(1)

#     # save the sets
#     import pickle

#     print(f"Found {len(s_bb1)=}, {len(s_bb2)=}, {len(s_rid)=}, {len(m_bb1)=}, {len(m_bb2)=}, {len(m_rid)=}")
#     with open(output_meta_path, "wb") as output_meta_file:
#         pickle.dump((s_bb1, s_bb2, s_rid, m_bb1, m_bb2, m_rid), output_meta_file)

#     logger.info("Processing complete.")
#     logger.info(f"Output file created: {output_file_path}")


# if __name__ == "__main__":
#     main()
