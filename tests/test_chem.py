from unittest.mock import patch

import pytest

from directmultistep.chem import canonicalize_smiles
from directmultistep.exceptions import ChemRuntimeError, InvalidSmilesError


@pytest.mark.unit
def test_canonicalize_smiles_valid_non_canonical() -> None:
    """Tests that a valid, non-canonical SMILES is correctly canonicalized."""
    # 1. Arrange
    non_canonical_smiles = "C(C)O"  # Ethanol
    expected_canonical = "CCO"

    # 2. Act
    result = canonicalize_smiles(non_canonical_smiles)

    # 3. Assert
    assert result == expected_canonical
    assert isinstance(result, str)


@pytest.mark.unit
def test_canonicalize_smiles_already_canonical() -> None:
    """Tests that an already-canonical SMILES string remains unchanged."""
    # 1. Arrange
    canonical_smiles = "CCO"

    # 2. Act
    result = canonicalize_smiles(canonical_smiles)

    # 3. Assert
    assert result == canonical_smiles
    assert isinstance(result, str)


@pytest.mark.unit
def test_canonicalize_smiles_with_stereochemistry() -> None:
    """Tests that stereochemical information is preserved."""
    # 1. Arrange
    chiral_smiles = "C[C@H](O)C(=O)O"  # (R)-Lactic acid
    # RDKit's canonical form for this might vary, but it should be consistent
    # and contain stereochemical markers. Let's find out what it is.
    expected_canonical = "C[C@H](O)C(=O)O"

    # 2. Act
    result = canonicalize_smiles(chiral_smiles)

    # 3. Assert
    assert result == expected_canonical
    assert isinstance(result, str)


@pytest.mark.unit
def test_canonicalize_smiles_invalid_raises_error() -> None:
    """
    Tests that passing a chemically invalid string raises InvalidSmilesError.
    """
    # 1. Arrange
    invalid_smiles = "this is definitely not a valid smiles string C(C)O"

    # 2. Act / Assert
    with pytest.raises(InvalidSmilesError) as exc_info:
        canonicalize_smiles(invalid_smiles)

    # 3. Assert
    assert "Invalid SMILES string" in str(exc_info.value)
    assert exc_info.value.code == "chem.invalid_smiles"
    assert exc_info.value.context == {"smiles": invalid_smiles}


@pytest.mark.parametrize("bad_input", ["", None, 123])
@pytest.mark.unit
def test_canonicalize_smiles_bad_input_type_raises_error(bad_input) -> None:
    """
    Tests that non-string or empty inputs raise InvalidSmilesError.
    """
    # 1. Arrange (done by parametrize)

    # 2. Act / Assert
    with pytest.raises(InvalidSmilesError) as exc_info:
        canonicalize_smiles(bad_input)

    # 3. Assert
    assert "SMILES input must be a non-empty string" in str(exc_info.value)
    assert exc_info.value.code == "chem.invalid_smiles_input"
    assert exc_info.value.context == {"value_type": type(bad_input).__name__}


@pytest.mark.unit
def test_canonicalize_smiles_remove_mapping() -> None:
    """Tests that remove_mapping parameter works correctly."""
    # 1. Arrange
    smiles_with_maps = "C([C:1])O"
    expected = "[C]CO"

    # 2. Act
    result = canonicalize_smiles(smiles_with_maps, remove_mapping=True)

    # 3. Assert
    assert result == expected
    assert isinstance(result, str)


@pytest.mark.unit
def test_canonicalize_smiles_unexpected_error_raises_runtime_error() -> None:
    """Tests that unexpected RDKit errors are wrapped in ChemRuntimeError."""
    # 1. Arrange
    valid_smiles = "CCO"

    # 2. Act / Assert
    with patch("directmultistep.chem.Chem.MolToSmiles", side_effect=Exception("unexpected error")):  # noqa: SIM117
        with pytest.raises(ChemRuntimeError) as exc_info:
            canonicalize_smiles(valid_smiles)

    # 3. Assert
    assert "unexpected error during SMILES processing" in str(exc_info.value)
    assert exc_info.value.code == "chem.runtime_error"
    assert exc_info.value.context == {
        "smiles": valid_smiles,
        "remove_mapping": False,
        "cause_type": "Exception",
        "cause_message": "unexpected error",
    }
    assert isinstance(exc_info.value.__cause__, Exception)
