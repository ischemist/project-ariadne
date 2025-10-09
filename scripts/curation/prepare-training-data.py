# # scripts/prepare_training_data.py
# import argparse
# import gzip
# import random
# from pathlib import Path

# from sklearn.model_selection import train_test_split
# from tqdm import tqdm

# from directmultistep.data.prompt import SynthesisSpec, build_training_sequence
# from directmultistep.data.representation import RouteNode

# # this is a placeholder for your actual augmentation logic
# def get_augmented_variations(route: RouteNode, k: int) -> list[RouteNode]:
#     """
#     generates k augmented variations of a route via stochastic permutation.
#     placeholder implementation - you will implement the real logic.
#     """
#     if k == 0:
#         return []
#     # the first variant is always the canonical one
#     variations = [route]
#     for _ in range(k - 1):
#         # you would implement RouteNode.get_randomly_permuted_variant() here
#         # variations.append(route.get_randomly_permuted_variant())
#         pass  # placeholder
#     return variations


# def create_spec_variations(route: RouteNode) -> list[SynthesisSpec]:
#     """creates multiple conditioning specs for a single route."""
#     target = route.smiles
#     sms = route.starting_materials
#     length = route.route_length
#     return [
#         SynthesisSpec(target=target),
#         SynthesisSpec(target=target, route_length=length),
#         SynthesisSpec(target=target, required_sms=sms),
#         SynthesisSpec(target=target, route_length=length, required_sms=sms),
#     ]


# def process_split(routes: list[RouteNode], output_path: Path, k_augment: int):
#     """processes a list of routes and writes them to a gzipped file."""
#     print(f"processing {len(routes)} routes for {output_path}...")
#     with gzip.open(output_path, "wt", encoding="utf-8") as f:
#         for route in tqdm(routes, desc=f"writing to {output_path.name}"):
#             augmented_routes = get_augmented_variations(route, k=k_augment)
#             for aug_route in augmented_routes:
#                 specs = create_spec_variations(aug_route)
#                 for spec in specs:
#                     sequence = build_training_sequence(aug_route, spec)
#                     # remove special tokens as they are added back by tokenizer.encode later
#                     sequence = sequence.replace("<sos>", "").replace("<eos>", "").strip()
#                     f.write(sequence + "\n")


# def main(args):
#     # 1. load all canonical routes from the source file
#     print(f"loading canonical routes from {args.input_file}...")
#     all_routes = []
#     with gzip.open(args.input_file, "rt", encoding="utf-8") as f:
#         for line in f:
#             all_routes.append(RouteNode.from_s_expr(line.strip()))
#     print(f"loaded {len(all_routes)} routes.")
#     random.seed(args.seed)
#     random.shuffle(all_routes)

#     # 2. split into train and validation sets
#     train_routes, val_routes = train_test_split(
#         all_routes, test_size=args.val_split, random_state=args.seed
#     )
#     print(f"split into {len(train_routes)} train and {len(val_routes)} validation routes.")

#     # 3. process each split
#     args.output_dir.mkdir(parents=True, exist_ok=True)
#     process_split(train_routes, args.output_dir / "train.txt.gz", args.k_augment)
#     process_split(val_routes, args.output_dir / "val.txt.gz", args.k_augment)

#     print("data preparation complete.")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="prepare training data for dms v2.")
#     parser.add_argument("--input-file", type=Path, required=True, help="path to canonical routes.txt.gz")
#     parser.add_argument("--output-dir", type=Path, required=True, help="directory to save processed data")
#     parser.add_argument("--k-augment", type=int, default=3, help="number of augmented variations per route")
#     parser.add_argument("--val-split", type=float, default=0.05, help="fraction of data to use for validation")
#     parser.add_argument("--seed", type=int, default=42, help="random seed for splitting")
#     args = parser.parse_args()
#     main(args)
