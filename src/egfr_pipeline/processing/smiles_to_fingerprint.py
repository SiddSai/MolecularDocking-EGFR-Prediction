import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

# Smiles to morgan fingerprint conversion
def smiles_to_fingerprint(smiles: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    fingerprints = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            # Handle invalid SMILES by appending a zero vector
            fingerprints.append(np.zeros((n_bits,), dtype=np.int8))
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.int8)
        Chem.DataStructs.ConvertToNumpyArray(fp, arr)
        fingerprints.append(arr)

    return np.array(fingerprints)
