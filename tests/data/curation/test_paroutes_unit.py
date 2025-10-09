"""Unit tests for paroutes processing functionality."""

import gzip
import json
import tempfile
from pathlib import Path

import pytest
import yaml

from directmultistep.data.curation.paroutes import (
    create_vocabulary_from_paroutes,
    process_paroutes_file,
)
from directmultistep.data.io import load_routes_from_sexpr
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.exceptions import DMSException, FileFormatError, FileIOError, VocabularyError


@pytest.mark.unit
class TestProcessParoutesFile:
    """Test process_paroutes_file function."""

    def test_process_single_route(self, paroutes_route_1):
        """Test processing a single route."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "input.json"
            output_file = Path(tmpdir) / "output"

            # Write test data
            with open(input_file, "w") as f:
                json.dump([paroutes_route_1], f)

            # Process the file
            process_paroutes_file(input_file, output_file)

            # Check output file exists and has .gz extension
            expected_output = output_file.with_suffix(output_file.suffix + ".gz")
            assert expected_output.exists()

            # Load and verify processed data
            routes = load_routes_from_sexpr(expected_output)
            assert len(routes) == 1

            route = routes[0]
            # Should have the canonical target SMILES
            assert route.smiles == "CNc1nc(Nc2cnn3c2N(C)CC3)ncc1C(F)(F)F"
            # Reaction nodes are flattened, so we get 2 reactants directly
            assert len(route.children) == 2

    def test_process_multiple_routes(self, paroutes_routes):
        """Test processing multiple routes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "input.json"
            output_file = Path(tmpdir) / "output"

            # Write test data
            with open(input_file, "w") as f:
                json.dump(paroutes_routes, f)

            # Process the file
            process_paroutes_file(input_file, output_file)

            # Check output
            expected_output = output_file.with_suffix(output_file.suffix + ".gz")
            routes = load_routes_from_sexpr(expected_output)
            assert len(routes) == 2  # Two routes in test data

    def test_process_compressed_input(self, paroutes_route_1):
        """Test processing compressed input file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "input.json.gz"
            output_file = Path(tmpdir) / "output"

            # Write compressed test data
            with gzip.open(input_file, "wt") as f:
                json.dump([paroutes_route_1], f)

            # Process the file
            process_paroutes_file(input_file, output_file)

            # Check output
            expected_output = output_file.with_suffix(output_file.suffix + ".gz")
            routes = load_routes_from_sexpr(expected_output)
            assert len(routes) == 1

    def test_invalid_json_input(self):
        """Test error handling for invalid JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "invalid.json"
            output_file = Path(tmpdir) / "output"

            # Write invalid JSON
            with open(input_file, "w") as f:
                f.write("invalid json content")

            with pytest.raises(FileFormatError, match="Invalid JSON"):
                process_paroutes_file(input_file, output_file)

    def test_non_list_input(self):
        """Test error handling for non-list input."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "input.json"
            output_file = Path(tmpdir) / "output"

            # Write non-list JSON
            with open(input_file, "w") as f:
                json.dump({"not": "a list"}, f)

            with pytest.raises(FileFormatError, match="Expected list of routes"):
                process_paroutes_file(input_file, output_file)

    def test_missing_input_file(self):
        """Test error handling for missing input file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "missing.json"
            output_file = Path(tmpdir) / "output"

            with pytest.raises(FileIOError, match="Input file not found"):
                process_paroutes_file(input_file, output_file)

    def test_route_processing_error(self, caplog):
        """Test error handling when route processing fails."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "input.json"
            output_file = Path(tmpdir) / "output"

            # Write data with invalid route
            invalid_route = {"type": "mol"}  # Missing SMILES
            with open(input_file, "w") as f:
                json.dump([invalid_route], f)

            # Should not raise, but log a warning
            process_paroutes_file(input_file, output_file)

            # Check that warning was logged
            assert "Failed to process route 0" in caplog.text

            # Output file should exist but be empty (no valid routes)
            expected_output = output_file.with_suffix(output_file.suffix + ".gz")
            assert expected_output.exists()
            routes = load_routes_from_sexpr(expected_output)
            assert len(routes) == 0


@pytest.mark.unit
class TestLoadProcessedParoutes:
    """Test load_routes_from_sexpr function."""

    def test_load_compressed_file(self, paroutes_route_1):
        """Test loading from compressed S-expression file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "test.gz"

            # Create a RouteNode and save its S-expression
            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(output_file, "wt") as f:
                f.write(sexpr + "\n")

            # Load it back
            routes = load_routes_from_sexpr(output_file)
            assert len(routes) == 1

            loaded_route = routes[0]
            assert loaded_route.smiles == canonical_route.smiles
            assert len(loaded_route.children) == len(canonical_route.children)

    def test_load_uncompressed_file(self, paroutes_route_1):
        """Test loading from uncompressed S-expression file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "test.txt"

            # Create a RouteNode and save its S-expression
            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with open(output_file, "w") as f:
                f.write(sexpr + "\n")

            # Load it back
            routes = load_routes_from_sexpr(output_file)
            assert len(routes) == 1

    def test_load_multiple_routes(self, paroutes_routes):
        """Test loading multiple routes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "test.gz"

            sexprs = []
            for route_data in paroutes_routes:
                route = RouteNode.from_paroutes_dict(route_data)
                canonical_route = route.canonicalize()
                sexprs.append(canonical_route.to_s_expr())

            with gzip.open(output_file, "wt") as f:
                for sexpr in sexprs:
                    f.write(sexpr + "\n")

            # Load them back
            routes = load_routes_from_sexpr(output_file)
            assert len(routes) == 2

    def test_load_empty_file(self):
        """Test loading from empty file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "empty.gz"

            # Create empty compressed file
            with gzip.open(output_file, "wt"):
                pass

            routes = load_routes_from_sexpr(output_file)
            assert len(routes) == 0

    def test_load_missing_file(self):
        """Test error handling for missing file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_file = Path(tmpdir) / "missing.gz"

            with pytest.raises(FileIOError, match="File not found"):
                load_routes_from_sexpr(missing_file)

    def test_load_invalid_sexpr(self):
        """Test error handling for invalid S-expression."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "invalid.gz"

            # Write invalid S-expression
            with gzip.open(output_file, "wt") as f:
                f.write("invalid sexpr\n")

            with pytest.raises(DMSException, match="Failed to parse route on line 0"):
                load_routes_from_sexpr(output_file)


@pytest.mark.unit
class TestCreateVocabularyFromParoutes:
    """Test create_vocabulary_from_paroutes function."""

    def test_creates_valid_vocabulary_file(self, paroutes_route_1):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "processed.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(processed_file, "wt") as f:
                f.write(sexpr + "\n")

            create_vocabulary_from_paroutes(
                input_files=[processed_file],
                output_path=vocab_file,
                version=1.0,
                description="Test vocabulary",
            )

            assert vocab_file.exists()

            with open(vocab_file) as f:
                vocab_data = yaml.safe_load(f)

            assert vocab_data["version"] == 1.0
            assert vocab_data["description"] == "Test vocabulary"
            assert "special_tokens" in vocab_data
            assert "vocab" in vocab_data
            assert "metadata" in vocab_data

    def test_vocabulary_contains_special_tokens(self, paroutes_route_1):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "processed.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(processed_file, "wt") as f:
                f.write(sexpr + "\n")

            create_vocabulary_from_paroutes(
                input_files=[processed_file], output_path=vocab_file, version=1.0, description="Test"
            )

            with open(vocab_file) as f:
                vocab_data = yaml.safe_load(f)

            special_tokens = vocab_data["special_tokens"]
            assert special_tokens == ["<sos>", "<eos>", "<pad>"]

            vocab = vocab_data["vocab"]
            assert "<sos>" in vocab
            assert "<eos>" in vocab
            assert "<pad>" in vocab
            assert vocab["<sos>"] == 0
            assert vocab["<eos>"] == 1
            assert vocab["<pad>"] == 2

    def test_vocabulary_contains_keywords(self, paroutes_route_1):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "processed.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(processed_file, "wt") as f:
                f.write(sexpr + "\n")

            create_vocabulary_from_paroutes(
                input_files=[processed_file], output_path=vocab_file, version=1.0, description="Test"
            )

            with open(vocab_file) as f:
                vocab_data = yaml.safe_load(f)

            vocab = vocab_data["vocab"]

            for keyword in SExpressionTokenizer.KEYWORDS:
                assert keyword in vocab

            expected_keywords = sorted(SExpressionTokenizer.KEYWORDS)
            for idx, keyword in enumerate(expected_keywords, start=3):
                assert vocab[keyword] == idx

    def test_vocabulary_contains_smiles_tokens(self, paroutes_route_1):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "processed.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(processed_file, "wt") as f:
                f.write(sexpr + "\n")

            create_vocabulary_from_paroutes(
                input_files=[processed_file], output_path=vocab_file, version=1.0, description="Test"
            )

            with open(vocab_file) as f:
                vocab_data = yaml.safe_load(f)

            vocab = vocab_data["vocab"]

            assert "C" in vocab
            assert "N" in vocab
            assert "F" in vocab

    def test_vocabulary_with_multiple_files(self, paroutes_routes):
        with tempfile.TemporaryDirectory() as tmpdir:
            file1 = Path(tmpdir) / "file1.gz"
            file2 = Path(tmpdir) / "file2.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            route1 = RouteNode.from_paroutes_dict(paroutes_routes[0])
            canonical1 = route1.canonicalize()

            route2 = RouteNode.from_paroutes_dict(paroutes_routes[1])
            canonical2 = route2.canonicalize()

            with gzip.open(file1, "wt") as f:
                f.write(canonical1.to_s_expr() + "\n")

            with gzip.open(file2, "wt") as f:
                f.write(canonical2.to_s_expr() + "\n")

            create_vocabulary_from_paroutes(
                input_files=[file1, file2], output_path=vocab_file, version=2.0, description="Multi-file test"
            )

            with open(vocab_file) as f:
                vocab_data = yaml.safe_load(f)

            assert vocab_data["version"] == 2.0
            vocab = vocab_data["vocab"]

            assert len(vocab) > 3 + len(SExpressionTokenizer.KEYWORDS)

    def test_vocabulary_tracks_max_sequence_lengths(self, paroutes_route_1):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "processed.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(processed_file, "wt") as f:
                f.write(sexpr + "\n")

            create_vocabulary_from_paroutes(
                input_files=[processed_file], output_path=vocab_file, version=1.0, description="Test"
            )

            with open(vocab_file) as f:
                vocab_data = yaml.safe_load(f)

            metadata = vocab_data["metadata"]
            assert "max_sequence_lengths" in metadata

            max_lengths = metadata["max_sequence_lengths"]
            assert "target_only" in max_lengths
            assert "target_sm" in max_lengths
            assert "target_length" in max_lengths
            assert "target_length_sm" in max_lengths

            assert all(length > 0 for length in max_lengths.values())

    def test_vocabulary_indices_are_unique(self, paroutes_route_1):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "processed.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(processed_file, "wt") as f:
                f.write(sexpr + "\n")

            create_vocabulary_from_paroutes(
                input_files=[processed_file], output_path=vocab_file, version=1.0, description="Test"
            )

            with open(vocab_file) as f:
                vocab_data = yaml.safe_load(f)

            vocab = vocab_data["vocab"]
            indices = list(vocab.values())

            assert len(indices) == len(set(indices))

    def test_vocabulary_indices_are_sequential(self, paroutes_route_1):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "processed.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(processed_file, "wt") as f:
                f.write(sexpr + "\n")

            create_vocabulary_from_paroutes(
                input_files=[processed_file], output_path=vocab_file, version=1.0, description="Test"
            )

            with open(vocab_file) as f:
                vocab_data = yaml.safe_load(f)

            vocab = vocab_data["vocab"]
            indices = sorted(vocab.values())

            assert indices == list(range(len(vocab)))

    def test_vocabulary_creates_parent_directories(self, paroutes_route_1):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "processed.gz"
            vocab_file = Path(tmpdir) / "nested" / "dir" / "vocab.yaml"

            route = RouteNode.from_paroutes_dict(paroutes_route_1)
            canonical_route = route.canonicalize()
            sexpr = canonical_route.to_s_expr()

            with gzip.open(processed_file, "wt") as f:
                f.write(sexpr + "\n")

            create_vocabulary_from_paroutes(
                input_files=[processed_file], output_path=vocab_file, version=1.0, description="Test"
            )

            assert vocab_file.exists()
            assert vocab_file.parent.exists()

    def test_vocabulary_with_empty_input_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            processed_file = Path(tmpdir) / "empty.gz"
            vocab_file = Path(tmpdir) / "vocab.yaml"

            with gzip.open(processed_file, "wt"):
                pass

            with pytest.raises(VocabularyError, match="Special tokens missing from training sequences"):
                create_vocabulary_from_paroutes(
                    input_files=[processed_file], output_path=vocab_file, version=1.0, description="Empty test"
                )
