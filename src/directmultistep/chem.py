import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator

from directmultistep.exceptions import DMSException, InvalidSmilesError
from directmultistep.logging import logger
from directmultistep.types import SmilesStr

rdBase.DisableLog("rdApp.error")


def canonicalize_smiles(smiles: str, remove_mapping: bool = False) -> SmilesStr:
    """
    Converts a SMILES string to its canonical form using RDKit.

    Args:
        smiles: The input SMILES string.

    Returns:
        The canonical SMILES string.

    Raises:
        InvalidSmilesError: If the input SMILES is malformed or cannot be parsed by RDKit.
        UrsaException: For any other unexpected errors during processing.
    """
    if not isinstance(smiles, str) or not smiles:
        logger.error("Provided SMILES is not a valid string or is empty.")
        raise InvalidSmilesError("SMILES input must be a non-empty string.")

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # this is rdkit's sad, C-style way of saying "parse failed"
            logger.debug(f"RDKit failed to parse SMILES: '{smiles}'")
            raise InvalidSmilesError(f"Invalid SMILES string: {smiles}")
        if remove_mapping:
            for atom in mol.GetAtoms():  # type: ignore
                atom.SetAtomMapNum(0)

        # we do a round trip to sanitize and be EXTRA sure.
        # some things parse but don't write. kekw.
        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        return SmilesStr(canonical_smiles)

    except InvalidSmilesError:
        # This is our own specific, expected exception. Let it pass through untouched.
        raise

    except Exception as e:
        logger.error(f"An unexpected RDKit error occurred for SMILES '{smiles}': {e}")
        # wrap the unknown error so the rest of the app doesn't need to know about rdkit specifics
        raise DMSException(f"An unexpected error occurred during SMILES processing: {e}") from e


def smiles_to_morgan_fingerprint(
    smiles: str,
    *,
    radius: int = 2,
    n_bits: int = 2048,
    use_features: bool = False,
) -> np.ndarray | None:
    """
    Convert a SMILES string to a Morgan (ECFP) fingerprint bit vector.

    Uses the modern RDKit fingerprint generator API (rdFingerprintGenerator)
    introduced in 2018 to replace the deprecated AllChem functions.

    Args:
        smiles: The input SMILES string.
        radius: Morgan fingerprint radius (ECFP4 = radius 2, ECFP6 = radius 3).
        n_bits: Number of bits in the folded fingerprint (default: 2048).
        use_features: Whether to use feature-based Morgan fingerprints (FCFP).
                      If True, uses GetMorganGenerator with feature atoms.
                      If False, uses standard atom-type based ECFP.

    Returns:
        numpy array of shape (n_bits,) with dtype int8, or None if parsing fails.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # create Morgan fingerprint generator with modern API
        # Note: useFeatures in old API -> different atom invariants generator
        # For feature-based (FCFP), we need to use different approach
        if use_features:
            # Feature-based fingerprints use pharmacophoric atom types
            generator = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius,
                countSimulation=True,
                includeChirality=False,
                useBondTypes=True,
                fpSize=n_bits,
                # For FCFP, need to set atom invariants to use features
                atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
            )
        else:
            # Standard ECFP uses connectivity invariants
            generator = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius,
                countSimulation=True,
                includeChirality=False,
                useBondTypes=True,
                fpSize=n_bits,
            )

        # get bit vector fingerprint
        fp = generator.GetFingerprint(mol)

        # convert to numpy array
        fp_array = np.zeros((n_bits,), dtype=np.int8)
        for bit_idx in fp.GetOnBits():
            fp_array[bit_idx] = 1

        return fp_array

    except Exception as e:
        logger.debug(f"Failed to generate Morgan fingerprint for SMILES '{smiles}': {e}")
        return None
