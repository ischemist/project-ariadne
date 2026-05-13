"""Unit tests for paroutes processing functionality."""

import gzip
import json
import tempfile
from pathlib import Path

import pytest

from directmultistep.data.curation.paroutes import _extract_patent_ids_from_paroutes_dict, process_paroutes_file
from directmultistep.data.io import load_routes_from_sexpr
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import DMSException, FileFormatError, FileIOError


@pytest.mark.unit
class TestPatentExtraction:
    def test_extract_patent_ids_single_patent(self, paroutes_route_1):
        """tests that all reaction steps from the same patent are collected into a set of size 1."""
        # 1. arrange
        # this fixture contains two reaction nodes, both from 'US20150051201A1'
        expected = {"US20150051201A1"}

        # 2. act
        result = _extract_patent_ids_from_paroutes_dict(paroutes_route_1)

        # 3. assert
        assert result == expected

    def test_extract_patent_ids_mixed_patents(self):
        """tests that mixed patent ids are correctly identified."""
        # 1. arrange
        route_data = {
            "smiles": "TARGET",
            "type": "mol",
            "children": [
                {
                    "type": "reaction",
                    "metadata": {"ID": "PATENT_A;0;1"},
                    "children": [
                        {"smiles": "A", "type": "mol"},
                        {
                            "smiles": "B",
                            "type": "mol",
                            "children": [
                                {
                                    "type": "reaction",
                                    "metadata": {"ID": "PATENT_B;0;2"},
                                    "children": [{"smiles": "C", "type": "mol"}],
                                }
                            ],
                        },
                    ],
                }
            ],
        }
        expected = {"PATENT_A", "PATENT_B"}

        # 2. act
        result = _extract_patent_ids_from_paroutes_dict(route_data)

        # 3. assert
        assert result == expected

    def test_extract_patent_ids_no_id_present(self):
        """tests that routes with missing metadata or ID keys are handled gracefully."""
        # 1. arrange
        route_data = {
            "smiles": "TARGET",
            "type": "mol",
            "children": [
                {
                    "type": "reaction",
                    "metadata": {"some_other_key": "value"},
                    "children": [{"smiles": "A", "type": "mol"}],
                }
            ],
        }
        expected = set()

        # 2. act
        result = _extract_patent_ids_from_paroutes_dict(route_data)

        # 3. assert
        assert result == expected

    def test_extract_patent_ids_leaf_node(self):
        """tests that a leaf molecule node with no reactions returns an empty set."""
        # 1. arrange
        route_data = {"smiles": "LEAF", "type": "mol", "in_stock": True}
        expected = set()

        # 2. act
        result = _extract_patent_ids_from_paroutes_dict(route_data)

        # 3. assert
        assert result == expected

    def test_extract_patent_ids_on_real_data(self, paroutes_routes: list[dict]):
        """uses the full conftest fixture to check against real data."""
        # 1. arrange
        expected_patents = ["US20150051201A1", "US08242133B2"]
        assert len(paroutes_routes) == len(expected_patents), "test is out of sync with fixture"

        # 2. act & 3. assert
        for i, route_data in enumerate(paroutes_routes):
            patent_ids = _extract_patent_ids_from_paroutes_dict(route_data)
            assert patent_ids == {expected_patents[i]}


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
            # Should have the canonical query/root SMILES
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

            with pytest.raises(FileFormatError, match="Invalid JSON") as exc_info:
                process_paroutes_file(input_file, output_file)
            assert exc_info.value.code == "io.json_invalid"
            assert exc_info.value.context == {"path": str(input_file)}

    def test_non_list_input(self):
        """Test error handling for non-list input."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "input.json"
            output_file = Path(tmpdir) / "output"

            # Write non-list JSON
            with open(input_file, "w") as f:
                json.dump({"not": "a list"}, f)

            with pytest.raises(FileFormatError, match="Expected list of routes") as exc_info:
                process_paroutes_file(input_file, output_file)
            assert exc_info.value.code == "io.paroutes_invalid_top_level"
            assert exc_info.value.context == {
                "input_path": str(input_file),
                "actual_type": "dict",
            }

    def test_missing_input_file(self):
        """Test error handling for missing input file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "missing.json"
            output_file = Path(tmpdir) / "output"

            with pytest.raises(FileIOError, match="Input file not found") as exc_info:
                process_paroutes_file(input_file, output_file)
            assert exc_info.value.code == "io.not_found"
            assert exc_info.value.context == {"path": str(input_file)}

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
