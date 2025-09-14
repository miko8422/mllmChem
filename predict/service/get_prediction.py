import requests
import io
import json
import os
from tqdm import tqdm
import random

from PIL import Image
from typing import List

def get_model_prediction(image_paths: List[str], prompt: str, url: str = "http://47.129.40.235:7860/predict"):
    files = []
    for path in image_paths:
        with open(path, 'rb') as f:
            files.append(('images', (path, f.read(), 'image/png')))
    
    data = {'prompt': prompt}
    response = requests.post(url, files=files, data=data)
    
    result = response.json()
    return result['model_prediction']

def generate_model_prediction(task_name, save_prediction_path, url = "http://47.129.40.235:7860/predict", print_result=False):
    os.makedirs(os.path.dirname(task_name), exist_ok=True)
    with open(task_name, 'r', encoding='utf-8') as f:
        dataset = json.loads(f.read())

    prediction_dataset = []
    for idx, line in tqdm(enumerate(dataset)):
        prediction = get_model_prediction([f"./datasets/testset/{i}" for i in line['images']], line['messages'][0]['content'])   # For now, later we can add multiple img
        line['prediction'] = prediction
        prediction_dataset.append(line)

    with open(save_prediction_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(prediction_dataset))

if __name__ == "__main__":
    # image_path = './dataset/subimg1/1.png'
    # prompt = "What is the SELFIES formula?"
    tasks = [
        {'task_name': 'test_OCSR.json', 'prompt': 'You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> What is the SELFIES formula of this molecule?'},
        {'task_name': 'test_molecular_description_generation.json', 'prompt': 'You are a chemical assistant that understands molecular structures, properties, and applications. Analyze the provided  to describe this molecule concisely, including its key structural features, physical/chemical traits, uses, and safety considerations. <image> Describe this molecule.'},
        {'task_name': 'test_forward_reaction_prediction.json', 'prompt': 'You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> Given the reactants and reagents provided, what is a possible product that can be formed?'},
        {'task_name': 'test_retrosynthesis.json', 'prompt': 'You are a chemical assistant that understands synthesis pathways. Analyze the input to suggest reactants for this product, including reaction types, reagents, conditions, and feasibility.  <image> Please suggest possible reactants for the given product.'},
        {'task_name': 'test_reagent_prediction.json', 'prompt': 'You are a chemical assistant that understands synthesis pathways. Analyze the input to suggest reactants for this product, including reaction types, reagents, conditions, and feasibility. <image> Given the reactants and reagents provided, what is a possible product that can be formed?'},
        {'task_name': 'test_property_prediction.json', 'prompt': 'You are a chemical assistant that analyzes molecular structures and provides precise calculations for HOMO-LUMO gap energy. <image> I need to know the HOMO-LUMO gap energy of this molecule, could you please provide it?'}
    ]

    task_name = "OCSR0_MDG0_FRP0_RT0_RP60_PP0_202505212010"

    # TODO: all prediction
    for line in tasks:
        # print(line)
        save_prediction_path = f'./datasets/predictions/{task_name}/prediction_{line["task_name"]}'
        os.makedirs(os.path.dirname(save_prediction_path), exist_ok=True)
        print(generate_model_prediction(f"./datasets/testset/testset/{line['task_name']}", save_prediction_path, print_result = True))
