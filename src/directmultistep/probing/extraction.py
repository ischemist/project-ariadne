"""
feature extraction from trained models with smart caching.

extracts internal representations (embeddings) from model checkpoints
for downstream correlation analysis. implements hash-based caching
to avoid redundant computation.
"""

import json
from datetime import datetime
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from directmultistep.data.io import load_vocab_config
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.exceptions import TokenizationError
from directmultistep.features import extract_embeddings_batch
from directmultistep.logging import logger
from directmultistep.model.config import ModelConfig
from directmultistep.model.utils import load_model_for_inference
from directmultistep.probing.config import ProbingConfig


def _load_metadata(metadata_path: Path) -> dict | None:
    """load existing metadata if present."""
    if not metadata_path.exists():
        return None
    try:
        with open(metadata_path) as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load metadata from {metadata_path}: {e}")
        return None


def _should_skip_extraction(config: ProbingConfig, metadata_path: Path) -> bool:
    """
    check if extraction can be skipped based on cached metadata.

    returns True if:
    - metadata exists
    - config hash matches (no relevant config changes)
    - all expected layer files exist
    """
    metadata = _load_metadata(metadata_path)
    if metadata is None:
        return False

    # check config hash
    stored_hash = metadata.get("extraction_config", {}).get("config_hash")
    current_hash = config.compute_config_hash()
    if stored_hash != current_hash:
        logger.info("Config hash changed, re-extracting features")
        return False

    # check if all layer files exist
    layers_extracted = metadata.get("extraction_config", {}).get("layers_extracted", [])
    for layer_name in layers_extracted:
        layer_file = config.features_dir / f"layer_{layer_name}.pt"
        if not layer_file.exists():
            logger.warning(f"Layer file missing: {layer_file}, re-extracting")
            return False

    logger.info("Using cached features (config unchanged)")
    return True


def extract_features(config: ProbingConfig, *, smiles_list: list[str], labels: list, drug_ids: list[str]) -> None:
    """
    extract features from all specified layers for a dataset.

    implements smart caching: skips extraction if config hash matches
    and all layer files exist. otherwise, extracts features for all
    specified layers and saves them along with metadata.

    args:
        config: probing configuration
        smiles_list: list of SMILES strings
        labels: list of labels (must match length of smiles_list)
        drug_ids: list of drug identifiers
    """
    config.features_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = config.features_dir / "metadata.json"

    # check if we can skip extraction
    if _should_skip_extraction(config, metadata_path):
        return

    # load model configuration
    logger.info(f"Loading model config from {config.model_config_path}")
    with open(config.model_config_path) as f:
        train_config_dict = yaml.safe_load(f)
    model_config = ModelConfig.model_validate(train_config_dict["model"])

    # resolve layers to extract
    if config.extraction.layers == "all":
        layers_to_extract = list(range(model_config.n_layers)) + [-1]
    else:
        layers_to_extract = config.extraction.layers

    logger.info(
        f"Model: {model_config.n_layers} layers, {model_config.hid_dim} dim, "
        f"checkpoint at {config.checkpoint_tokens} tokens"
    )
    logger.info(
        f"Extracting features from {len(layers_to_extract)} layers "
        f"with {config.extraction.pooling_strategy} pooling (batch_size={config.extraction.batch_size})"
    )

    # initialize model and tokenizer
    logger.info("Loading model...")
    model = load_model_for_inference(model_config, config.checkpoint_path, device=config.extraction.device)
    model.eval()

    tokenizer = SExpressionTokenizer()
    vocab_config = load_vocab_config(config.vocab_version)
    tokenizer.set_vocab(vocab_config)
    assert tokenizer.vocab is not None
    pad_token_id = tokenizer.vocab[tokenizer.pad_token]
    logger.info("Model and tokenizer ready")

    # track skipped molecules (same across all layers)
    skipped_indices: set[int] = set()
    n_batches = (len(smiles_list) + config.extraction.batch_size - 1) // config.extraction.batch_size

    # extract features for each layer with progress bar
    for layer_progress, layer_idx in enumerate(
        tqdm(layers_to_extract, desc="Extracting features", unit="layer"), start=1
    ):
        layer_name = "final" if layer_idx == -1 else str(layer_idx)

        all_embeddings = []

        for i in range(0, len(smiles_list), config.extraction.batch_size):
            batch_smiles = smiles_list[i : i + config.extraction.batch_size]

            try:
                embeddings_BD = extract_embeddings_batch(
                    smiles_list=batch_smiles,
                    model=model,
                    tokenizer=tokenizer,
                    layer_index=layer_idx,
                    pooling=config.extraction.pooling_strategy,
                    device=config.extraction.device,
                    pad_token_id=pad_token_id,
                )
                # move to CPU to avoid GPU memory issues
                all_embeddings.append(embeddings_BD.cpu())
            except TokenizationError as e:
                logger.warning(f"Skipping batch starting at index {i} due to tokenization error: {e}")
                skipped_indices.update(range(i, min(i + config.extraction.batch_size, len(smiles_list))))
            except Exception as e:
                logger.error(f"Error processing batch starting at index {i}: {e}")
                raise

        # concatenate all batches for this layer
        features_tensor = torch.cat(all_embeddings, dim=0)

        # save features for this layer
        layer_path = config.features_dir / f"layer_{layer_name}.pt"
        torch.save(features_tensor, layer_path)

    # remove skipped molecules from metadata (once, for all layers)
    if skipped_indices:
        logger.warning(f"Skipped {len(skipped_indices)} molecules due to errors")
        smiles_list = [s for i, s in enumerate(smiles_list) if i not in skipped_indices]
        labels = [l for i, l in enumerate(labels) if i not in skipped_indices]
        drug_ids = [d for i, d in enumerate(drug_ids) if i not in skipped_indices]

    # save metadata
    metadata = {
        "smiles": smiles_list,
        "labels": labels,
        "drug_ids": drug_ids,
        "extraction_config": {
            "checkpoint": f"tokens_{config.checkpoint_tokens}",
            "logbook_dir": str(config.logbook_dir),
            "layers_extracted": ["final" if idx == -1 else str(idx) for idx in layers_to_extract],
            "n_layers": model_config.n_layers,
            "pooling_strategy": config.extraction.pooling_strategy,
            "hidden_dim": model_config.hid_dim,
            "vocab_version": config.vocab_version,
            "config_hash": config.compute_config_hash(),
            "timestamp": datetime.now().isoformat(),
        },
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # format output path
    try:
        output_path = config.features_dir.relative_to(Path.cwd())
    except ValueError:
        output_path = config.features_dir

    logger.info(
        f"Extraction complete: {len(smiles_list)} molecules, {len(layers_to_extract)} layers saved to {output_path}"
    )
