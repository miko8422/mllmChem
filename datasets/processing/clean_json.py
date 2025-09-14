#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/3/27 16:50
# @Author  : Neroism
# @File    : clean_json.py
# @Software: PyCharm
# @Description: Clean non-SMILES format strings from JSON file

import json
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

def is_valid_smiles(smile_info):
    """
    Check if a SMILES string is valid using RDKit
    Returns (is_valid, cleaned_smiles)
    """
    try:
        # Try to create a molecule from SMILES
        mol = Chem.MolFromSmiles(smile_info['smile'])
        if mol is None:
            return False, None
        
        # Convert back to SMILES to get a canonical form
        canonical_smiles = Chem.MolFromSmiles(mol, isomericSmiles=True)
        if canonical_smiles:
            return True, canonical_smiles
        return False, None
    except Exception as e:
        print(f"Error processing SMILES {smile_info['id']}: {str(e)}")
        return False, None

if __name__ == '__main__':
    # smiles_info = {'id': 0, 'smile': 'CN1CCNCC1.OCl(=O)(O)O'}
    smiles_info = {'id': 0, 'smile': 'COC1=C(C=C2C(=C1)CCOC2(C[N+](=O)[O-])C3=CC=CC=C3)OC'}
    print(is_valid_smiles(smiles_info))