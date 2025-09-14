
import random
import json

from utils.extract_instructions import extract_instructions

# Extract instructions
OCSR_prompts = extract_instructions("all_datasets.json")
MDG_prompts = extract_instructions("train_molecular_description_generation.json")
FRP_prompts = extract_instructions("train_forward_reaction_prediction.json")
RT_prompts = extract_instructions("train_retrosynthesis.json")
RP_prompts = extract_instructions("train_reagent_prediction.json")
PP_prompts = extract_instructions("train_property_prediction.json")

tasks = [
    {'task_name': 'test_OCSR.json', 'prompt': [f"You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> {i}" for i in OCSR_prompts]},
    {'task_name': 'test_molecular_description_generation.json', 'prompt': [f"You are a molecular description assistant. Output ONLY one sentence describing the molecule's source or availability. Do not include structural analysis, properties, or safety information. Maximum 15 words. <image> {i}" for i in MDG_prompts]},
    {'task_name': 'test_forward_reaction_prediction.json', 'prompt': [f"You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> {i}" for i in FRP_prompts]},
    {'task_name': 'test_retrosynthesis.json', 'prompt': [f"You are a retrosynthesis assistant. Analyze the product in the image and output ONLY the reaction in SELFIES format. Format: reactant1.reactant2>>product. No explanations or additional text. <image> {i}" for i in RT_prompts]},
    {'task_name': 'test_reagent_prediction.json', 'prompt': [f"You are a chemical synthesis assistant. Analyze the reaction in the image and output ONLY the reagent SELFIES separated by periods. Do not include any explanation, analysis, or other text. Output format: SELFIES.SELFIES.SELFIES <image> {i}" for i in RP_prompts]},
    {'task_name': 'test_property_prediction.json', 'prompt': [f"You are a molecular property predictor. Output ONLY the LUMO energy value as a decimal number. No units, explanations, or additional text. Format: X.XXXX <image> {i}" for i in PP_prompts]}
]

testset_path = f'./datasets/testset/testset'

for line in tasks:
    task_path = f"{testset_path}/{line['task_name']}"
    with open(task_path, 'r', encoding='utf-8') as f:
        dataset = json.loads(f.read())
    for data in dataset:
        data['messages'][0]['content'] = random.choice(line['prompt'])
    
    with open(task_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(dataset, indent=2))