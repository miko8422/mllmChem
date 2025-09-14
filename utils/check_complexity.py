from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.GraphDescriptors import BertzCT
import json

from utils.gen_images import selfies2smiles
from utils.extract_instructions import extract_instructions

def bertz(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise {"error": f"Invalid SMILES: {smiles}"}
    mol_h = Chem.AddHs(mol)
    bertz_complexity = BertzCT(mol_h)
    return bertz_complexity

if __name__ == "__main__":
    train_source=f"./datasets/source/mol-instruction"

    with open(f"{train_source}/train_forward_reaction_prediction.json", 'r', encoding='utf-8') as f:
        FRP_dataset = json.loads(f.read())
        print(len(FRP_dataset))

        for line in FRP_dataset:
            smiles = selfies2smiles(line['output'])
            bertz_score = bertz(smiles)
            if bertz_score <= 200:
                pass