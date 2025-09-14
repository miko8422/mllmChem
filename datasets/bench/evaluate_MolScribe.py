# DECIMER was a image to graph model that could translate a molecular image to its chemical structure.
# From paper: https://pubs.acs.org/doi/10.1021/acs.jcim.2c01480

import json
from tqdm import tqdm
import torch
import os
from molscribe import MolScribe
from huggingface_hub import hf_hub_download

def molscribe_image_to_smiles(image_path, return_confidence=True, return_details=False):
    """
    Convert chemical structure image to SMILES using MolScribe.
    
    Args:
        image_path (str): Path to the chemical structure image
        return_confidence (bool): Whether to return confidence score
        return_details (bool): Whether to return atom/bond details
        
    Returns:
        str or dict: SMILES string or detailed dictionary
    """
    # Download model automatically from Hugging Face
    ckpt_path = hf_hub_download('yujieq/MolScribe', 'swin_base_char_aux_1m.pth')
    
    # Initialize model (use 'cuda' if you have GPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MolScribe(ckpt_path, device=device)
    
    # Predict
    output = model.predict_image_file(
        image_path, 
        return_atoms_bonds=return_details,
        return_confidence=return_confidence
    )
    
    if return_details:
        return output
    else:
        return output['smiles']
    
# # Simple usage
# smiles = molscribe_image_to_smiles('molecule.png', return_confidence=False)
# print(f"SMILES: {smiles}")

# # Detailed usage
# result = molscribe_image_to_smiles('molecule.png', return_details=True)
# print(f"SMILES: {result['smiles']}")
# print(f"Confidence: {result['confidence']}")
# print(f"Number of atoms: {len(result['atoms'])}")

if __name__ == "__main__":
    eval_path = "./datasets/trainingset/trainingset/Few-Shot-Examples-Additional-Info/test_OCSR.json"
    eval_image_path = f"./datasets/trainingset/images"
    prediction_path = f"./datasets/predictions/MolScribe"
    with open(eval_path, 'r', encoding='utf-8') as f:
        eval_data = json.loads(f.read())
    for line in tqdm(eval_data):
        smile_images = [f"{eval_image_path}/{i}" for i in line['images']]

        results = []
        for image in smile_images:
            smiles = molscribe_image_to_smiles(image, return_confidence=False)
            results.append(smiles)

        # Use "." for concatenation
        final_prediction = '.'.join(results)
        line['prediction'] = final_prediction
    
    # Create directory if it doesn't exist
    os.makedirs(prediction_path, exist_ok=True)
    
    with open(f"{prediction_path}/test_OCSR.json", 'w', encoding='utf-8') as f:
        f.write(json.dumps(eval_data, indent=2))