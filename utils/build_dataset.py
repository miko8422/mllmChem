import os
import json
import random
from datasets import load_dataset
from tqdm import tqdm
import selfies

# from utils.json_gen import img_gen, gen_img_FRP, gen_img_RP
# from utils.mol_image import selfies2smiles
from utils.extract_instructions import extract_instructions

from utils.gen_images import selfies2smiles, img_gen, normalize_smiles, smiles2selfies
from utils.check_complexity import bertz
from utils.additional_info import generate_molecular_prompt

def build_dataset(image_path, train_dir, task_name):
    """
       For initial dataset we use Mol-Instructions dataset.
       The dataset is from https://huggingface.co/datasets/zjunlp/Mol-Instructions
       This just target at the dataset itself first. To align with task 1, here we use same input, for output we just keep it.

       Dataset Tasks(In our order):
       - molecular_description_generation
       - forward_reaction_prediction
       - retrosynthesis
       - reagent_prediction
       - property_prediction

       They use two symbols to split the SELFES formula, one is '.' for split Molecules, one is '>>' for reaction.
    """
    tasks = [
        'OCSR',
        "molecular_description_generation",
        "forward_reaction_prediction",
        "retrosynthesis",
        "reagent_prediction",
        "property_prediction",
        "HWMR",
        "CDU"
    ]   # For now we ignore task 6, 7
        # For debug, we do OCSR only

    json_data_train = []
    for task in tasks:
        if task in ['HWMR', 'CDU']:
            print(f"Skipping ignored task: {task}")
            continue
            
        print(f"Processing task: {task}")

        # json_data = image_gen(task, sample_complexity=(0, 200), img_path=image_path, num_lines=100, additional_info=False)
        json_data = image_gen(task, sample_complexity=None, img_path=image_path, num_lines=10000, additional_info=False)
        json_data_train.extend(json_data)
    
    with open(f'{train_dir}/{task_name}.json', 'w', encoding='utf-8') as f:
        f.write(json.dumps(json_data_train, indent=2))

def get_last_image_id(img_dir):
    """
        Get the last image ID from a directory containing {id}.png files
        Returns 0 if no images found
    """
    if not os.path.exists(img_dir):
        print(f"File doesn't exists, last_id set to 0.")
        return 0
        
    # Get all png files and extract their IDs
    image_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
    if not image_files:
        return 0
        
    # Extract IDs and convert to integers
    ids = []
    for fname in image_files:
        try:
            id_str = fname.split('.')[0]
            ids.append(int(id_str))
        except ValueError:
            continue
            
    return max(ids) if ids else 0

def image_gen(task, sample_complexity=None, img_path='./dataset/images', num_lines = 10000, train_source=f"./datasets/source/mol-instruction", additional_info=True):
    """
        Generate json prompts for each task. 
        Goal is to generate images

    """
    # Check which task it was and get last ID
    last_id = get_last_image_id(img_path)
    random.seed(42)

    # Extract instructions
    OCSR_prompts = extract_instructions("all_datasets.json")
    MDG_prompts = extract_instructions("train_molecular_description_generation.json")
    FRP_prompts = extract_instructions("train_forward_reaction_prediction.json")
    RT_prompts = extract_instructions("train_retrosynthesis.json")
    RP_prompts = extract_instructions("train_reagent_prediction.json")
    PP_prompts = extract_instructions("train_property_prediction.json")
      
    if task == 'OCSR':
        # prompt = "You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> What is the SELFIES formula of this molecule?"
        prompt = [f"You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> {i}" for i in OCSR_prompts]
        # prompt = f"<image> {random.choice(list(OCSR_prompts))}"

        assistant_prompts = []
        OCSR_dataset_path = f'./datasets/source/PubChem/all_datasets.json'
        with open(OCSR_dataset_path, 'r', encoding='utf-8') as f:
            OCSR_dataset = json.loads(f.read())
            # OCSR_dataset = random.sample(OCSR_dataset, num_lines)
        random.shuffle(OCSR_dataset)

        sampled_dataset = []
        for idx, i in enumerate(OCSR_dataset):
            smiles = normalize_smiles(i['smiles'])
            if len(sampled_dataset) == num_lines:
                break
            if sample_complexity != None: 
                try:
                    bertz_score = bertz(smiles)
                except TypeError: continue
                # If outside bound, ignore
                if bertz_score < sample_complexity[0] and bertz_score >= sample_complexity[1]:
                    continue
            try:
                assistant_prompts.append(smiles2selfies(smiles))
            except selfies.exceptions.EncoderError as e:
                print(f"{e}; {smiles} can't encode to selfies...")
                continue
            sampled_dataset.append({'id': last_id + 1 + idx, 'smile': smiles, 'selfies': smiles})

            # OCSR_dataset = [{'id': last_id + 1 + idx, 'smile': normalize_smiles(i['smiles'])} for idx, i in enumerate(OCSR_dataset)]      # because we random sample, so we re-index it.
            # assistant_prompts = [smiles2selfies(i['smile']) for idx, i in enumerate(OCSR_dataset)]
        # return img_gen(OCSR_dataset, img_path, prompt, assistant_prompt, num_data=30000)
        return img_gen(sampled_dataset, task, img_path, prompt, assistant_prompts, bond_line_width=3.0, mol_size=(640, 640), padding=0.05, num_data=None, additional_info=additional_info, seq_info=True)

    
    elif task == 'molecular_description_generation':
        # prompt = "You are a chemical assistant that understands molecular structures, properties, and applications. Analyze the provided  to describe this molecule concisely, including its key structural features, physical/chemical traits, uses, and safety considerations. <image> Describe this molecule."
        prompt = [f"You are a chemical assistant that understands molecular structures, properties, and applications. Analyze the provided molecule graph to describe this molecule concisely, including its key structural features, physical/chemical traits, uses, and safety considerations. <image> {i}" for i in MDG_prompts]
        # prompt = f"<image> {random.choice(list(MDG_prompts))}"
        assistant_prompts = []

        with open(f"{train_source}/train_molecular_description_generation.json", 'r', encoding='utf-8') as f:
            MDG_dataset = json.loads(f.read())

        random.shuffle(MDG_dataset)
        # MDG_dataset = random.sample(MDG_dataset, num_lines)

        sampled_dataset = []
        idx = 0
        for line in MDG_dataset:
            if len(sampled_dataset) == num_lines:
                break
            try:
                smiles = selfies2smiles(line['input'])
            except Exception: continue

            if sample_complexity != None: 
                try:
                    bertz_score = bertz(smiles)
                except TypeError: continue
                # If outside bound, ignore
                if bertz_score < sample_complexity[0] and bertz_score >= sample_complexity[1]:
                    continue
            sampled_dataset.append({'id': last_id + 1 + idx, 'smile': smiles, "selfies": line['input']})
            assistant_prompts.append(line['output'])

            idx += 1

        # assistant_prompts.extend([i['output'] for idx, i in enumerate(MDG_dataset)])
        # MDG_dataset = [{'id': last_id + 1 + idx, 'smile': selfies2smiles(i['input'])} for idx, i in enumerate(MDG_dataset)]
        # return img_gen(MDG_dataset, img_path, prompt, assistant_prompts)
        return img_gen(sampled_dataset, task, img_path, prompt, assistant_prompts, bond_line_width=3.0, mol_size=(640, 640), padding=0.05, num_data=None, additional_info=additional_info, seq_info=True)
    
    elif task == 'forward_reaction_prediction':
        # prompt = "You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> Given the reactants and reagents provided, what is a possible product that can be formed?"
        prompt = [f"You are a chemical assistant that outputs SELFIES notation for molecular graphs. When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations or additional text. <image> {i}" for i in FRP_prompts]
        # prompt = f"<image> {random.choice(list(FRP_prompts))}"
        assistant_prompts = []

        with open(f"{train_source}/train_forward_reaction_prediction.json", 'r', encoding='utf-8') as f:
            FRP_dataset = json.loads(f.read())

        random.shuffle(FRP_dataset)
        # FRP_dataset = random.sample(FRP_dataset, num_lines)

        sampled_dataset = []
        idx = 0
        for line in FRP_dataset:
            if len(sampled_dataset) == num_lines:
                break
            for sub_selfies in line['input'].split('.'):
                try: 
                    smiles = selfies2smiles(sub_selfies)
                except Exception: break
                if sample_complexity != None: 
                    try:
                        bertz_score = bertz(smiles)
                    except TypeError: continue
                    # If outside bound, ignore
                    if bertz_score < sample_complexity[0] and bertz_score >= sample_complexity[1]:
                        continue
            else:
                sampled_dataset.append({'id': last_id + 1 + idx, 'smile': '.'.join([selfies2smiles(i) for i in line['input'].split('.')]), "selfies": line['input']})
                assistant_prompts.append(line['output'])

            idx += 1

        # assistant_prompts.extend([i['output'] for idx, i in enumerate(FRP_dataset)])
        # FRP_dataset = [{'id': last_id + 1 + idx, 'smile': '.'.join([selfies2smiles(i) for i in line['input'].split('.')])} for idx, line in enumerate(FRP_dataset)]
        # return gen_img_FRP(FRP_dataset, img_path, prompt, assistant_prompts)
        return img_gen(sampled_dataset, task, img_path, prompt, assistant_prompts, bond_line_width=3.0, mol_size=(640, 640), padding=0.05, num_data=None, additional_info=additional_info, seq_info=True)
    
    elif task == 'retrosynthesis':
        # prompt = "You are a chemical assistant that understands synthesis pathways. Analyze the input to suggest reactants for this product, including reaction types, reagents, conditions, and feasibility.  <image> Please suggest possible reactants for the given product."
        prompt = [f"You are a chemical assistant that understands synthesis pathways. Predict reagents for the reaction shown in the image. Output in SELFIES format: concatenate reactant SELFIES with '.' and separate from product SELFIES with '>>'. <image> {i}" for i in RT_prompts]
        # prompt = f"<image> {random.choice(list(RT_prompts))}"
        assistant_prompts = []

        with open(f"{train_source}/train_retrosynthesis.json", 'r', encoding='utf-8') as f:
            RT_dataset = json.loads(f.read())
        
        random.shuffle(RT_dataset)
        # RT_dataset = random.sample(RT_dataset, num_lines)

        sampled_dataset = []
        idx = 0
        for line in RT_dataset:
            if len(sampled_dataset) == num_lines:
                break
            for sub_selfies in line['input'].split('.'):
                try: 
                    smiles = selfies2smiles(sub_selfies)
                except Exception: break
                if sample_complexity != None: 
                    try:
                        bertz_score = bertz(smiles)
                    except TypeError: continue
                    # If outside bound, ignore
                    if bertz_score < sample_complexity[0] and bertz_score >= sample_complexity[1]:
                        continue
            else:
                sampled_dataset.append({'id': last_id + 1 + idx, 'smile': '.'.join([selfies2smiles(i) for i in line['input'].split('.')]), "selfies": line['input']})
                assistant_prompts.append(line['output'])

            idx += 1

        # assistant_prompts.extend([i['output'] for idx, i in enumerate(RT_dataset)])
        # RT_dataset = [{'id': last_id + 1 + idx, 'smile': '.'.join([selfies2smiles(i) for i in line['input'].split('.')])} for idx, line in enumerate(RT_dataset)]
        # return img_gen(RT_dataset, img_path, prompt, assistant_prompts)
        return img_gen(sampled_dataset, task, img_path, prompt, assistant_prompts, bond_line_width=3.0, mol_size=(640, 640), padding=0.05, num_data=None, additional_info=additional_info, seq_info=True)
    
    elif task == 'reagent_prediction':
        # prompt = "You are a chemical assistant that understands synthesis pathways. Analyze the input to suggest reactants for this product, including reaction types, reagents, conditions, and feasibility. <image> Given the reactants and reagents provided, what is a possible product that can be formed?"
        prompt = [f"You are a chemical assistant that understands synthesis pathways. Analyze the input image to suggest reactants for this product, reply with '.' to separate SELFIES molecules that could form this product. <image> {i}" for i in RP_prompts]
        # prompt = f"<image> {random.choice(list(RP_prompts))}"
        assistant_prompts = []

        with open(f"{train_source}/train_reagent_prediction.json", 'r', encoding='utf-8') as f:
            RP_dataset = json.loads(f.read())
        random.shuffle(RP_dataset)

        sampled_dataset = []
        idx = 0
        for line in RP_dataset:
            if len(sampled_dataset) == num_lines:
                break
            _line = line['input'].split('>>')
            smile_cache = []

            for i in _line:
                for sub_selfies in i.split('.'):
                    try: 
                        smiles = selfies2smiles(sub_selfies)
                    except Exception: break
                    if sample_complexity != None: 
                        try:
                            bertz_score = bertz(smiles)
                        except TypeError: continue
                        # If outside bound, ignore
                        if bertz_score < sample_complexity[0] and bertz_score >= sample_complexity[1]:
                            continue
                else:
                    smile_cache.append('.'.join([selfies2smiles(j) for j in i.split('.')]))
            
            if len(smile_cache) != len(_line):
                continue

            sampled_dataset.append({'id': last_id + 1 + idx, 'smile': '>>'.join(smile_cache), "selfies": line['input']})
            assistant_prompts.append(line['output'])      

            idx += 1
        return img_gen(sampled_dataset, task, img_path, prompt, assistant_prompts, bond_line_width=3.0, mol_size=(640, 640), padding=0.05, num_data=None, additional_info=additional_info, seq_info=True)
    elif task == 'property_prediction':
        # prompt = "You are a chemical assistant that analyzes molecular structures and provides precise calculations for HOMO-LUMO gap energy. <image> I need to know the HOMO-LUMO gap energy of this molecule, could you please provide it?"
        prompt = [f"You are a chemical assistant that analyzes molecular structures and provides precise calculations for HOMO-LUMO gap energy. <image> {i}" for i in PP_prompts]
        # prompt = f"<image> {random.choice(list(PP_prompts))}"
        assistant_prompts = []
        
        with open(f"{train_source}/train_property_prediction.json", 'r', encoding='utf-8') as f:
            PP_dataset = json.loads(f.read())
        # PP_dataset = random.sample(PP_dataset, num_lines)
        random.shuffle(PP_dataset)
        
        sampled_dataset = []
        idx = 0
        for line in PP_dataset:
            if len(sampled_dataset) == num_lines:
                break
            try:
                smiles = selfies2smiles(line['input'])
            except Exception: continue

            if sample_complexity != None: 
                try:
                    bertz_score = bertz(smiles)
                except TypeError: continue
                # If outside bound, ignore
                if bertz_score < sample_complexity[0] and bertz_score >= sample_complexity[1]:
                    continue
            sampled_dataset.append({'id': last_id + 1 + idx, 'smile': smiles, "selfies": line['input']})
            assistant_prompts.append(line['output'])

            idx += 1
            
        return img_gen(sampled_dataset, task, img_path, prompt, assistant_prompts, bond_line_width=3.0, mol_size=(640, 640), padding=0.05, num_data=None, additional_info=additional_info, seq_info=True)
    elif task == 'HWMR':
        pass
    elif task == 'CDU':
        pass
    else:
        raise Exception("Task Not exist.")

 

if __name__ == '__main__':    
    train_dataset = [
        "train_molecular_description_generation.json",
        "train_forward_reaction_prediction.json",
        "train_retrosynthesis.json"
        "train_reagent_prediction.json",
        "train_property_prediction.json",
    ]
    
    task_name = 'OCSR10_MDG10_FRP10_RT10_RP10_PP10_202506190047_IS'  # OCSR10_MDG10_FRP10_RT10_RP10_PP10_cx0-200_202505240001

    image_path = f"./datasets/trainingset/images/{task_name}"
    train_dir = f"./datasets/trainingset/trainingset/{task_name}"

    if not os.path.exists(train_dir):
        os.makedirs(train_dir)
    
    build_dataset(image_path, train_dir, task_name)

    # Test New Instruction Extraction
    # image_gen('OCSR', img_path='./dataset/images', num_lines = 10000, train_source=f"./datasets/source/mol-instruction")