from rdkit import Chem
from tqdm import tqdm

sdf_file = "Enamine_Building_Blocks_1582933cmpd_20250910.sdf"
# sdf_file = "Enamine_Building_Blocks_Stock_499106cmpd_20250910.sdf"
# sdf_file = "Enamine_Rush-Delivery_Building_Blocks-US_271709cmpd_20250910.sdf"
# sdf_file = "Enamine_Rush-Delivery_Building_Blocks-EU_185056cmpd_20250910.sdf"
suppl = Chem.SDMolSupplier("data/datasets/enamine/" + sdf_file)

print("dumping all properties for the first 5 molecules:")
bb_smiles = "CCON"
bb_good = {"CCON", "NOCC", "CCO[NH2]", "[NH2]OCC", "C[CH2]O[NH2]", "Cl.CCON"}
for i, mol in tqdm(enumerate(suppl), total=len(suppl)):
    if mol is None:
        continue

    # --- let's see EVERYTHING for this molecule ---

    # this includes the title line ('_Name') and any data fields
    properties = mol.GetPropsAsDict()
    # print(properties)

    # also generate smiles so we know what we're looking at
    smiles = mol.GetProp("smiles")
    # smiles = Chem.MolToSmiles(mol)
    if smiles in bb_good:
        print(f"Found building block {bb_smiles} at index {i}")
        print(properties)
        break
    # smiles = Chem.MolToSmiles(mol)
