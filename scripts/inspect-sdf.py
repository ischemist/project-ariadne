from rdkit import Chem

sdf_file = "data/datasets/enamine/Enamine_Building_Blocks_1582933cmpd_20250910.sdf"
suppl = Chem.SDMolSupplier(sdf_file)

print("dumping all properties for the first 5 molecules:")
for i, mol in enumerate(suppl):
    if i >= 5:
        break
    if mol is None:
        continue

    # --- let's see EVERYTHING for this molecule ---

    # this includes the title line ('_Name') and any data fields
    properties = mol.GetPropsAsDict()

    # also generate smiles so we know what we're looking at
    smiles = mol.GetProp("smiles")
    # smiles = Chem.MolToSmiles(mol)

    print(f"--- Molecule {i + 1} ---")
    print(f"SMILES: {smiles}")

    if not properties:
        print("  └─ No data properties found for this record AT ALL.")
    else:
        print("  Properties:")
        for key, value in properties.items():
            print(f"    └─ '{key}': '{value}'")
    print()  # extra newline for readability
