"""
generic dataset loading utilities for probing experiments.

handles loading molecular property datasets from tab-separated files,
with automatic filtering of molecules containing salts/dots.
"""

from pathlib import Path
from typing import Literal

import numpy as np

from directmultistep.logging import logger


class DatasetInfo:
    """container for dataset metadata."""

    def __init__(
        self,
        *,
        n_molecules: int,
        task_type: Literal["classification", "regression"],
        **kwargs,
    ):
        self.n_molecules = n_molecules
        self.task_type = task_type
        self.__dict__.update(kwargs)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def load_dataset(
    path: Path,
    *,
    task_type: Literal["classification", "regression"],
) -> tuple[list[str], np.ndarray, list[str], DatasetInfo]:
    """
    load molecular property dataset from tab-separated file.

    args:
        path: path to .tab file with format: Drug_ID, Drug (SMILES), Y (label)
        task_type: 'classification' for binary labels, 'regression' for continuous

    returns:
        tuple of:
        - smiles_list: list of SMILES strings (salts/dots filtered)
        - labels: numpy array of labels (int for classification, float for regression)
        - drug_ids: list of drug identifiers
        - info: DatasetInfo object with metadata
    """
    logger.info(f"Loading dataset from {path}")

    smiles_list = []
    labels = []
    drug_ids = []
    skipped_salts = 0
    skipped_invalid = 0

    with open(path) as f:
        lines = f.readlines()

    # skip header line
    for line_num, line in enumerate(lines[1:], start=2):
        line = line.strip()
        if not line:
            continue

        parts = line.split("\t")
        if len(parts) != 3:
            logger.warning(f"Skipping malformed line {line_num}: {line[:80]}")
            skipped_invalid += 1
            continue

        drug_id = parts[0].strip('"')
        smiles = parts[1].strip('"')
        label_str = parts[2].strip('"')

        # parse label based on task type
        try:
            if task_type == "classification":
                # handle both "0"/"1" and "0.0"/"1.0" formats
                label_float = float(label_str)
                label_int = int(label_float)
                if label_int not in (0, 1):
                    logger.warning(f"Skipping molecule {drug_id} with invalid binary label: {label_str}")
                    skipped_invalid += 1
                    continue
                label = label_int
            else:  # regression
                label = float(label_str)
        except ValueError:
            logger.warning(f"Skipping molecule {drug_id} with unparseable label: {label_str}")
            skipped_invalid += 1
            continue

        # skip molecules with dots (salts/hydrates/counter-ions)
        # these contain characters not in the model's vocabulary
        if "." in smiles:
            skipped_salts += 1
            continue

        smiles_list.append(smiles)
        labels.append(label)
        drug_ids.append(drug_id)

    # convert labels to numpy array
    if task_type == "classification":
        labels_array = np.array(labels, dtype=np.int64)
    else:
        labels_array = np.array(labels, dtype=np.float64)

    # log statistics
    if skipped_salts > 0:
        logger.info(f"Skipped {skipped_salts} molecules containing salts/dots")
    if skipped_invalid > 0:
        logger.warning(f"Skipped {skipped_invalid} molecules with invalid data")

    # build dataset info
    info_dict = {
        "n_molecules": len(smiles_list),
        "task_type": task_type,
        "skipped_salts": skipped_salts,
        "skipped_invalid": skipped_invalid,
    }

    if task_type == "classification":
        n_positive = int(labels_array.sum())
        n_negative = len(labels_array) - n_positive
        info_dict.update(
            {
                "n_positive": n_positive,
                "n_negative": n_negative,
                "positive_ratio": float(labels_array.mean()),
            }
        )
        logger.info(
            f"Loaded {len(smiles_list)} molecules: "
            f"{n_positive} positive ({100 * labels_array.mean():.1f}%), "
            f"{n_negative} negative"
        )
    else:  # regression
        info_dict.update(
            {
                "label_min": float(labels_array.min()),
                "label_max": float(labels_array.max()),
                "label_mean": float(labels_array.mean()),
                "label_std": float(labels_array.std()),
            }
        )
        logger.info(
            f"Loaded {len(smiles_list)} molecules: "
            f"label range [{labels_array.min():.2f}, {labels_array.max():.2f}], "
            f"mean {labels_array.mean():.2f} ± {labels_array.std():.2f}"
        )

    info = DatasetInfo(
        n_molecules=len(smiles_list),
        task_type=task_type,
        **{k: v for k, v in info_dict.items() if k not in ("n_molecules", "task_type")},
    )
    return smiles_list, labels_array, drug_ids, info
