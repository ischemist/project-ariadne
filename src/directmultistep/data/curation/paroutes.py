"""Processing functions for paroutes data."""

import gzip
import json
from pathlib import Path

import yaml
from tqdm import tqdm

from directmultistep.configs import SpecialTokensConfig, VocabConfig
from directmultistep.data.prompt import SynthesisSpec, build_training_sequence
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.exceptions import DMSException, FileFormatError, FileIOError
from directmultistep.logging import logger


def process_paroutes_file(input_path: str | Path, output_path: str | Path) -> None:
    """
    Process a paroutes JSON file by:
    1. Loading the JSON data
    2. Converting each route to RouteNode format
    3. Canonicalizing all SMILES
    4. Saving as S-expressions with gzip compression

    Args:
        input_path: Path to input JSON file (may be .gz compressed)
        output_path: Path to output S-expression file (.gz will be added if not present)

    Raises:
        FileIOError: If file cannot be read or written
        FileFormatError: If file content is invalid
        DMSException: If processing fails
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    # Ensure output has .gz extension
    if output_path.suffix != ".gz":
        output_path = output_path.with_suffix(output_path.suffix + ".gz")

    try:
        # Load JSON data (handle both compressed and uncompressed)
        if input_path.suffix == ".gz":
            with gzip.open(input_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            with open(input_path, encoding="utf-8") as f:
                data = json.load(f)

        if not isinstance(data, list):
            raise FileFormatError(f"Expected list of routes, got {type(data).__name__}")

        processed_routes = []
        for i, route_data in tqdm(
            enumerate(data), total=len(data), desc="Processing routes", unit="route", dynamic_ncols=True
        ):
            try:
                # Convert from paroutes format to RouteNode
                route = RouteNode.from_paroutes_dict(route_data)

                # Canonicalize all SMILES
                canonical_route = route.canonicalize()

                # Convert to S-expression
                sexpr = canonical_route.to_s_expr()
                processed_routes.append(sexpr)

            except Exception as e:
                logger.warning(f"Failed to process route {i}: {e}")

        # Save as compressed S-expressions
        with gzip.open(output_path, "wt", encoding="utf-8") as f:
            for sexpr in processed_routes:
                f.write(sexpr + "\n")

    except FileNotFoundError as e:
        raise FileIOError(f"Input file not found: {input_path}") from e
    except json.JSONDecodeError as e:
        raise FileFormatError(f"Invalid JSON in {input_path}: {e}") from e
    except (FileIOError, FileFormatError):
        raise
    except Exception as e:
        raise DMSException(f"Unexpected error processing {input_path}: {e}") from e


def load_processed_paroutes(file_path: str | Path) -> list[RouteNode]:
    """
    Load processed paroutes from S-expression file.

    Args:
        file_path: Path to processed S-expression file

    Returns:
        List of RouteNode objects

    Raises:
        FileIOError: If file cannot be read
        DMSException: If parsing fails
    """
    file_path = Path(file_path)

    try:
        # Read S-expressions (one per line)
        sexprs = []
        if file_path.suffix == ".gz":
            with gzip.open(file_path, "rt", encoding="utf-8") as f:
                sexprs = [line.strip() for line in f if line.strip()]
        else:
            with open(file_path, encoding="utf-8") as f:
                sexprs = [line.strip() for line in f if line.strip()]

        # Parse each S-expression into RouteNode
        routes = []
        for i, sexpr in enumerate(sexprs):
            try:
                route = RouteNode.from_s_expr(sexpr)
                routes.append(route)
            except Exception as e:
                raise DMSException(f"Failed to parse route {i}: {e}") from e

        return routes

    except FileNotFoundError as e:
        raise FileIOError(f"File not found: {file_path}") from e
    except FileIOError:
        raise
    except Exception as e:
        raise DMSException(f"Unexpected error loading {file_path}: {e}") from e


def create_vocabulary_from_paroutes(
    *,
    input_files: list[str | Path],
    output_path: str | Path,
    version: float,
    description: str,
) -> None:
    """
    Load processed paroutes, generate training sequences with different conditioning,
    tokenize all sequences, and create vocabulary with metadata.

    Args:
        input_files: Paths to processed paroutes files
        output_path: Path to save vocabulary YAML file
        version: Vocabulary version number
        description: Description of the vocabulary
    """
    unique_tokens: set[str] = set()

    # Use static tokenize_sexpr method for tokenization
    # Minimal vocab config for SynthesisSpec instantiation
    min_voc = VocabConfig(
        version=0,
        description="minimal vocab for testing",
        special_tokens=SpecialTokensConfig(sos_token="<sos>", eos_token="<eos>", pad_token="<pad>"),
        vocab=dict(),
    )

    # Track max sequence lengths for different conditioning scenarios
    max_lengths = {
        "target_only": 0,
        "target_sm": 0,
        "target_length": 0,
        "target_length_sm": 0,
    }

    for file_path in input_files:
        routes = load_processed_paroutes(file_path)

        for route in tqdm(routes, desc=f"Processing {Path(file_path).name}", unit="route", dynamic_ncols=True):
            # Create different conditioning scenarios
            target = route.smiles
            route_length = route.route_length
            deepest_sm = route.get_deepest_leaf()

            # 1. Target only
            spec1 = SynthesisSpec(target=target, tokenizer=SExpressionTokenizer(min_voc))
            seq1 = build_training_sequence(route, spec1)
            tokens1 = SExpressionTokenizer.tokenize_sexpr(seq1)
            max_lengths["target_only"] = max(max_lengths["target_only"], len(tokens1))
            unique_tokens.update(tokens1)

            # 2. Target + SM
            spec2 = SynthesisSpec(target=target, tokenizer=SExpressionTokenizer(min_voc), required_sms=[deepest_sm])
            seq2 = build_training_sequence(route, spec2)
            tokens2 = SExpressionTokenizer.tokenize_sexpr(seq2)
            max_lengths["target_sm"] = max(max_lengths["target_sm"], len(tokens2))
            unique_tokens.update(tokens2)

            # 3. Target + length
            spec3 = SynthesisSpec(target=target, tokenizer=SExpressionTokenizer(min_voc), route_length=route_length)
            seq3 = build_training_sequence(route, spec3)
            tokens3 = SExpressionTokenizer.tokenize_sexpr(seq3)
            max_lengths["target_length"] = max(max_lengths["target_length"], len(tokens3))
            unique_tokens.update(tokens3)

            # 4. Target + length + SM
            spec4 = SynthesisSpec(
                target=target,
                tokenizer=SExpressionTokenizer(min_voc),
                route_length=route_length,
                required_sms=[deepest_sm],
            )
            seq4 = build_training_sequence(route, spec4)
            tokens4 = SExpressionTokenizer.tokenize_sexpr(seq4)
            max_lengths["target_length_sm"] = max(max_lengths["target_length_sm"], len(tokens4))
            unique_tokens.update(tokens4)

    special_tokens = {
        "sos_token": "<sos>",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
    }

    vocab_dict = {}
    idx = 0

    for special_token in special_tokens.values():
        vocab_dict[special_token] = idx
        idx += 1

    for keyword in sorted(SExpressionTokenizer.KEYWORDS):
        vocab_dict[keyword] = idx
        idx += 1

    for token in sorted(unique_tokens):
        if token not in vocab_dict:
            vocab_dict[token] = idx
            idx += 1

    vocab_config = {
        "version": version,
        "description": description,
        "special_tokens": special_tokens,
        "vocab": vocab_dict,
        "metadata": {
            "max_sequence_lengths": max_lengths,
            "conditioning_scenarios": {
                "target_only": "Training sequence with only target molecule",
                "target_sm": "Training sequence with target + one deepest starting material",
                "target_length": "Training sequence with target + route length",
                "target_length_sm": "Training sequence with target + route length + one deepest starting material",
            },
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        yaml.dump(vocab_config, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Created vocabulary with {len(vocab_dict)} tokens at {output_path}")
    logger.info(f"Max sequence lengths: {max_lengths}")
