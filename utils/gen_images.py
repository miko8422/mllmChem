# !/usr/bin/env python
# -*- coding: utf-8 -*-
# @Description: Improved molecule image generation with better line thickness control

import os
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
import io
from PIL import Image, ImageDraw, ImageFont
import selfies
from tqdm import tqdm
import random
import selfies as sf
import numpy as np
from rdkit.Chem import rdDepictor

from utils.additional_info import generate_molecular_prompt


def normalize_smiles(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is not None:
        canonical_smiles = Chem.MolToSmiles(molecule, isomericSmiles=False, canonical=True)
        return canonical_smiles
    else:
        try:
            print(f"Smile can't be normalized! Smile: {smiles}. Try smile2selfies2smile")
            raise
            return sf.decoder(sf.encoder(smiles))
        except Exception as e:
            print(f"Normalization Failed: {e}")
            return smiles

def selfies2smiles(selfies):
    return sf.decoder(selfies)

def smiles2selfies(smiles):
    try:
        return sf.encoder(smiles)
    except selfies.exceptions.EncoderError as e:
        # print(smiles)
        raise e

def crop_whitespace(img, padding_px=10):
    """Remove excess whitespace from an image, keeping only a small padding"""
    img_array = np.array(img)
    non_white = np.any(img_array != [255, 255, 255], axis=2)
    
    # Find bounding box of non-white pixels
    coords = np.argwhere(non_white)
    if len(coords) == 0:
        return img
    
    # Get bounding box
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    
    # Add padding
    height, width = img_array.shape[:2]
    y_min = max(0, y_min - padding_px)
    y_max = min(height, y_max + padding_px)
    x_min = max(0, x_min - padding_px)
    x_max = min(width, x_max + padding_px)
    
    # Crop the image
    cropped = img.crop((x_min, y_min, x_max, y_max))
    return cropped

def draw_molecule_from_smiles(smiles, bond_line_width=2.0, mol_size=(400, 300), padding=0.1):
    """Draw a single molecule from SMILES string"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
    
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(*mol_size)
    opts = drawer.drawOptions()
    opts.bondLineWidth = bond_line_width
    opts.addStereoAnnotation = True
    
    # Reduce padding around molecule
    opts.padding = padding
    
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    
    png_data = drawer.GetDrawingText()
    return Image.open(io.BytesIO(png_data))

def draw_combined_molecules(molecules, bond_line_width=2.0, mol_size=(400, 300), padding=0.1):
    """Draw multiple molecules side by side in one image"""
    if len(molecules) == 1:
        mol_img = draw_molecule_from_smiles(molecules[0], bond_line_width=bond_line_width, 
                                          mol_size=mol_size, padding=padding)
        return crop_whitespace(mol_img, padding_px=10)
    
    # Each molecule gets equal width, full height
    individual_width = mol_size[0] // len(molecules)
    individual_height = mol_size[1]
    individual_size = (individual_width, individual_height)
    
    # Draw and crop each molecule individually
    mol_imgs = []
    for mol_smiles in molecules:
        try:
            mol_img = draw_molecule_from_smiles(mol_smiles, bond_line_width=bond_line_width, 
                                              mol_size=individual_size, padding=padding)
            cropped_img = crop_whitespace(mol_img, padding_px=5)
            mol_imgs.append(cropped_img)
        except Exception as e:
            print(f"Warning: Could not draw molecule {mol_smiles}: {e}")
            # continue
            raise e
        
    if not mol_imgs:
        return Image.new('RGB', mol_size, 'white')
    
    max_height = max(img.height for img in mol_imgs)
    total_width = sum(img.width for img in mol_imgs) + (len(mol_imgs) - 1) * 10  # 10px spacing
    spacing = 10
    combined_img = Image.new('RGB', (total_width, max_height), 'white')
    
    current_x = 0
    for img in mol_imgs:
        y = (max_height - img.height) // 2
        combined_img.paste(img, (current_x, y))
        current_x += img.width + spacing
    
    return combined_img

def draw_molecules_with_plus(molecules, bond_line_width=2.0, mol_size=(400, 300), padding=0.1):
    """Draw multiple molecules connected with + signs"""
    if len(molecules) == 1:
        mol_img = draw_molecule_from_smiles(molecules[0], bond_line_width=bond_line_width, 
                                          mol_size=mol_size, padding=padding)
        return crop_whitespace(mol_img, padding_px=5)
    
    # Calculate individual molecule size
    plus_width = 30
    num_plus = len(molecules) - 1
    total_plus_width = num_plus * plus_width
    available_mol_width = mol_size[0] - total_plus_width
    individual_width = available_mol_width // len(molecules)
    individual_height = mol_size[1]
    individual_size = (individual_width, individual_height)
    
    # Draw and crop each molecule
    mol_imgs = []
    for mol_smiles in molecules:
        try:
            mol_img = draw_molecule_from_smiles(mol_smiles, bond_line_width=bond_line_width, 
                                              mol_size=individual_size, padding=padding)
            cropped_img = crop_whitespace(mol_img, padding_px=5)
            mol_imgs.append(cropped_img)
        except Exception as e:
            print(f"Warning: Could not draw molecule {mol_smiles}: {e}")
            # continue
            raise e
    
    if not mol_imgs:
        return Image.new('RGB', (100, 100), 'white')
    

    max_height = max(img.height for img in mol_imgs)
    total_width = sum(img.width for img in mol_imgs) + num_plus * plus_width
    combined_img = Image.new('RGB', (total_width, max_height), 'white')
    draw = ImageDraw.Draw(combined_img)
    
    current_x = 0
    for i, img in enumerate(mol_imgs):
        y = (max_height - img.height) // 2
        combined_img.paste(img, (current_x, y))
        current_x += img.width
        
        if i < len(mol_imgs) - 1:
            plus_x = current_x + plus_width // 2
            plus_y = max_height // 2
            # Draw + sign
            draw.line([(plus_x-10, plus_y), (plus_x+10, plus_y)], fill='black', width=3)
            draw.line([(plus_x, plus_y-10), (plus_x, plus_y+10)], fill='black', width=3)
            current_x += plus_width
    
    return combined_img

def draw_reaction_from_smiles(reaction_smiles, bond_line_width=2.0, mol_size=(600, 300), padding=0.1):
    """Draw a reaction with arrow for reagent_prediction task"""
    # Split on '>>' to get reactants and products
    parts = reaction_smiles.split('>>')
    
    # If no '>>', treat as single molecule
    if len(parts) != 2:
        
        return draw_molecule_from_smiles(reaction_smiles, bond_line_width=bond_line_width, 
                                       mol_size=mol_size, padding=padding)
    
    reactants_smiles, products_smiles = parts
    reactants = reactants_smiles.split('.') if reactants_smiles else []
    products = products_smiles.split('.') if products_smiles else []
    
    side_width = int(mol_size[0] * 0.4)
    side_height = mol_size[1]
    side_size = (side_width, side_height)

    reactant_img = None
    if reactants:
        reactant_img = draw_molecules_with_plus(reactants, bond_line_width=bond_line_width, 
                                              mol_size=side_size, padding=padding)
    

    product_img = None
    if products:
        product_img = draw_molecules_with_plus(products, bond_line_width=bond_line_width, 
                                             mol_size=side_size, padding=padding)
    
    # Calculate the final image size
    arrow_width = 80
    margin = 20
    reactant_width = reactant_img.width if reactant_img else 0
    product_width = product_img.width if product_img else 0
    total_width = margin + reactant_width + arrow_width + product_width + margin
    
    reactant_height = reactant_img.height if reactant_img else 0
    product_height = product_img.height if product_img else 0
    max_height = max(reactant_height, product_height)
    total_height = max_height + 40
    reaction_img = Image.new('RGB', (total_width, total_height), 'white')
    
    current_x = margin
    
    # Paste reactants
    if reactant_img:
        y = (total_height - reactant_img.height) // 2
        reaction_img.paste(reactant_img, (current_x, y))
        current_x += reactant_img.width
    
    # Draw arrow
    draw = ImageDraw.Draw(reaction_img)
    arrow_start_x = current_x + 15
    arrow_end_x = arrow_start_x + arrow_width - 30
    arrow_y = total_height // 2
    draw.line([(arrow_start_x, arrow_y), (arrow_end_x, arrow_y)], fill='black', width=3)
    draw.polygon([(arrow_end_x, arrow_y), (arrow_end_x-12, arrow_y-6), (arrow_end_x-12, arrow_y+6)], fill='black')
    
    current_x = arrow_start_x + arrow_width
    
    # Paste products
    if product_img:
        y = (total_height - product_img.height) // 2
        reaction_img.paste(product_img, (current_x, y))
    
    return reaction_img

def draw_forward_reaction_smiles(smiles, bond_line_width=2.0, mol_size=(400, 300), padding=0.1):
    """Handle forward_reaction_prediction by replacing '.' with '+' representation"""
    # For forward_reaction_prediction, we want to show molecules connected with +
    molecules = smiles.split('.')
    
    if len(molecules) == 1:
        mol_img = draw_molecule_from_smiles(smiles, bond_line_width=bond_line_width, 
                                          mol_size=mol_size, padding=padding)
        return crop_whitespace(mol_img, padding_px=10)
    
    plus_width = 30
    num_plus = len(molecules) - 1
    total_plus_width = num_plus * plus_width
    available_mol_width = mol_size[0] - total_plus_width
    individual_width = available_mol_width // len(molecules)
    individual_height = mol_size[1]
    individual_size = (individual_width, individual_height)
    
    # Draw and crop each molecule
    mol_imgs = []
    for mol_smiles in molecules:
        try:
            mol_img = draw_molecule_from_smiles(mol_smiles, bond_line_width=bond_line_width, 
                                              mol_size=individual_size, padding=padding)
            cropped_img = crop_whitespace(mol_img, padding_px=5)
            mol_imgs.append(cropped_img)
        except Exception as e:
            print(f"Warning: Could not draw molecule {mol_smiles}: {e}")
            # continue
            raise e
    
    if not mol_imgs:
        return Image.new('RGB', mol_size, 'white')
    
    # Calculate final image size
    max_height = max(img.height for img in mol_imgs)
    total_width = sum(img.width for img in mol_imgs) + num_plus * plus_width
    combined_img = Image.new('RGB', (total_width, max_height), 'white')
    draw = ImageDraw.Draw(combined_img)
    
    current_x = 0
    for i, img in enumerate(mol_imgs):
        y = (max_height - img.height) // 2
        combined_img.paste(img, (current_x, y))
        current_x += img.width
        
        # Draw + sign if not the last molecule
        if i < len(mol_imgs) - 1:
            plus_x = current_x + plus_width // 2
            plus_y = max_height // 2
            # Draw + sign
            draw.line([(plus_x-10, plus_y), (plus_x+10, plus_y)], fill='black', width=3)
            draw.line([(plus_x, plus_y-10), (plus_x, plus_y+10)], fill='black', width=3)
            current_x += plus_width
    
    return combined_img

def generate_molecule_images(dataset, task, img_path='./dataset/images', 
                           bond_line_width=2.0, mol_size=(400, 300), padding=0.1):
    """
    Generate molecule images based on task type
    
    Args:
        dataset: List of dicts with 'id' and 'smile' keys
        task: One of ['OCSR', 'molecular_description_generation', 'forward_reaction_prediction', 
              'retrosynthesis', 'reagent_prediction', 'property_prediction']
        img_path: Directory to save images
        bond_line_width: Width of bonds in the molecular structure drawings (default: 2.0)
        mol_size: Tuple of (width, height) for the output image size (default: (400, 300))
        padding: Padding around molecules as fraction of image size (default: 0.1, smaller = less blank space)
    
    Returns:
        List of generated image paths
    """
    
    if not os.path.exists(img_path):
        os.makedirs(img_path)
    
    generated_paths = []
    
    valid_tasks = ['OCSR', 'molecular_description_generation', 'forward_reaction_prediction', 
                   'retrosynthesis', 'reagent_prediction', 'property_prediction']
    
    if task not in valid_tasks:
        raise ValueError(f"Invalid task: {task}. Must be one of {valid_tasks}")
    
    for item in dataset:
        smile = item['smile']
        img_id = item['id']
        img_filename = f"{img_id}.png"
        img_filepath = os.path.join(img_path, img_filename)
        
        try:
            # Handle case by case
            if task in ['OCSR', 'molecular_description_generation', 'retrosynthesis', 'property_prediction']:
                # For these tasks, concatenate molecules if "." exists, don't replace with "+"
                if '.' in smile:
                    # Multiple molecules - combine into one graph
                    molecules = smile.split('.')
                    img = draw_combined_molecules(molecules, bond_line_width=bond_line_width, 
                                                mol_size=mol_size, padding=padding)
                else:
                    # Single molecule - crop to remove excess whitespace
                    mol_img = draw_molecule_from_smiles(smile, bond_line_width=bond_line_width, 
                                                      mol_size=mol_size, padding=padding)
                    img = crop_whitespace(mol_img, padding_px=10)
                
                img.save(img_filepath)
                
            elif task == 'forward_reaction_prediction':
                # Replace "." with "+" in the graph representation
                img = draw_forward_reaction_smiles(smile, bond_line_width=bond_line_width, 
                                                 mol_size=mol_size, padding=padding)
                img.save(img_filepath)
                
            elif task == 'reagent_prediction':
                # Handle ">>" by creating reaction image with arrow "→"
                img = draw_reaction_from_smiles(smile, bond_line_width=bond_line_width, 
                                              mol_size=mol_size, padding=padding)
                img.save(img_filepath)
                
            generated_paths.append(img_filepath)
            # print(f"Generated image for {img_id}: {img_filepath}")
            
        except Exception as e:
            print(f"Error generating image for {img_id}: {e}")
            # continue
            raise e
    
    return generated_paths

def gen_single_smile_img(item, task, img_path, bond_line_width=2.0, mol_size=(400, 300), padding=0.1):
    """
    Generate a single molecule image using our refined function
    
    Args:
        item: Dict with 'id' and 'smile' keys
        task: Task type for image generation
        img_path: Directory to save images
        bond_line_width: Width of bonds (default: 2.0)
        mol_size: Tuple of (width, height) for image size (default: (400, 300))
        padding: Padding around molecules (default: 0.1)
    
    Returns:
        Path to generated image
    """
    single_dataset = [item]
    generated_paths = generate_molecule_images(
        single_dataset, 
        task, 
        img_path, 
        bond_line_width=bond_line_width, 
        mol_size=mol_size, 
        padding=padding
    )

    return generated_paths[0] if generated_paths else None

def img_gen(dataset, task, img_path, prompts, assistant_prompts, num_data=None, 
           bond_line_width=2.0, mol_size=(400, 300), padding=0.1, additional_info=False,
           seq_info=False):
    """
    Generate task-specific images, dataset needs to be loaded first, in format {'id': id, 'smile': smile}
    
    Args:
        dataset: List of dicts with 'id' and 'smile' keys
        task: One of ['OCSR', 'molecular_description_generation', 'forward_reaction_prediction', 
              'retrosynthesis', 'reagent_prediction', 'property_prediction']
        img_path: Directory to save images
        prompt: User prompt for the conversation
        assistant_prompts: List of assistant responses
        num_data: Number of data points to sample (optional)
        bond_line_width: Width of bonds in molecular drawings (default: 2.0)
        mol_size: Tuple of (width, height) for output image size (default: (400, 300))
        padding: Padding around molecules as fraction of image size (default: 0.1)
    
    Returns:
        List of JSON data for the conversation format
    """

    json_data = []

    if len(dataset) != len(assistant_prompts):
        raise Exception(f"Dataset Length doesn't match, please check you dataset has the same amount of output with input!")
    
    start_id = dataset[0]['id']
    if num_data is not None:
        combined_data = list(zip(dataset, assistant_prompts))
        random.shuffle(combined_data)
        combined_data = combined_data[:num_data]
        dataset_sample, assistant_prompts_sample = zip(*combined_data)
        dataset = []
        for idx, (data_point, _) in enumerate(zip(dataset_sample, assistant_prompts_sample)):
            if additional_info:
                dataset.append({
                    'id': start_id + idx,
                    'smile': data_point['smile'],
                    'additional_info': f"{random.choice(prompts)} Additional Information: {generate_molecular_prompt(data_point['smile'], feature_ratio=0.1)}",
                    'selfies': data_point['selfies']
                })
            else:
                dataset.append({
                    'id': start_id + idx,
                    'smile': data_point['smile'],
                    'additional_info': random.choice(prompts),
                    'selfies': data_point['selfies']
                })
        assistant_prompts = list(assistant_prompts_sample)

    for line, assistant_prompt in tqdm(zip(dataset, assistant_prompts)):
        try:
            # Replace gen_smile_img with our refined function
            img_path_generated = gen_single_smile_img(
                line, 
                task, 
                img_path, 
                bond_line_width=bond_line_width, 
                mol_size=mol_size, 
                padding=padding
            )

            # Add additional info
            if additional_info:
                line['additional_info'] = f"{random.choice(prompts)} Additional Information: {generate_molecular_prompt(line['smile'], feature_ratio=0.1)}"
            else:
                line['additional_info'] = random.choice(prompts)

            if num_data == None:
                if seq_info:
                    try:
                        line['additional_info'] = f"{line['additional_info']} The compound SELFIES sequence is: {smiles2selfies(line['selfies'])}"
                    except:
                        line['additional_info'] = f"{line['additional_info']} The compound SELFIES sequence is: {line['selfies']}"
                json_data.append(
                    {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": f"{line['additional_info']}"
                                },
                                {
                                    "role": "assistant",
                                    "content": f"{assistant_prompt}"
                                }
                            ],
                            "images": [
                                f"{img_path.rstrip('/').split('/')[-1]}/{line['id']}.png"   # Use last dir
                            ]
                        }
                )
            else:
                if seq_info:
                    line['additional_info'] = f"{line['additional_info']} The compound SELFIES sequence is: {line['selfies']}"
                json_data.append(
                    {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": f"{line['additional_info']}"
                                },
                                {
                                    "role": "assistant",
                                    "content": f"{smiles2selfies(assistant_prompt)}"
                                }
                            ],
                            "images": [
                                f"{img_path.rstrip('/').split('/')[-1]}/{line['id']}.png"   # Use last dir
                            ]
                        }
                )
        except Exception as e:
            print(f"Error happened on {line}. Error: {e}")
            pass

    if len(json_data) != len(dataset):
        print(f"Missing smiles! Missing: {len(json_data) - len(dataset)}, Total: {len(dataset)}")
        return json_data
    else:
        return json_data


if __name__ == "__main__":
    import os
    import json
    import random
    import selfies as sf

    img_path='./dataset/images'
    if not os.path.exists(img_path):
        os.makedirs(img_path)

    

    last_id = 0
    num_lines = 10
    prompt = "You are a chemical assistant that understands synthesis pathways. Analyze the input to suggest reactants for this product, including reaction types, reagents, conditions, and feasibility. <image> Given the reactants and reagents provided, what is a possible product that can be formed?"

    assistant_prompts = []
    with open(f"./datasets/source/mol-instruction/train_reagent_prediction.json", 'r', encoding='utf-8') as f:
        RP_dataset = json.loads(f.read())
    RP_dataset = random.sample(RP_dataset, num_lines)
    print(RP_dataset)

    assistant_prompts.extend([i['output'] for idx, i in enumerate(RP_dataset)])

    # Need to deal with the ">>"
    clean_dataset = []
    for line in RP_dataset:
        line = line['input'].split('>>')
        smile = []
        for i in line:
            smile.append('.'.join([selfies2smiles(j) for j in i.split('.')]))
        clean_dataset.append('>>'.join(smile))

    RP_dataset = [{'id': last_id + 1 + idx, 'smile': line} for idx, line in enumerate(clean_dataset)]
    
    
    image_paths = generate_molecule_images(RP_dataset, 'reagent_prediction', img_path, 
                                        bond_line_width=3.0, mol_size=(600, 400), padding=0.05)

    # Reagent prediction 
    json_data = img_gen(RP_dataset, 'reagent_prediction', img_path, prompt, assistant_prompts,
                       bond_line_width=3.0, mol_size=(600, 400), padding=0.05)

    # Forward reaction prediction
    # json_data = img_gen(dataset, 'forward_reaction_prediction', img_path, prompt, assistant_prompts,
    #                    bond_line_width=2.0, mol_size=(500, 350), padding=0.1)

    # Molecular description generation
    # json_data = img_gen(dataset, 'molecular_description_generation', img_path, prompt, assistant_prompts,
    #                    bond_line_width=2.0, mol_size=(400, 300), padding=0.1)

    # Retrosynthesis
    # json_data = img_gen(dataset, 'retrosynthesis', img_path, prompt, assistant_prompts,
    #                    bond_line_width=2.0, mol_size=(400, 300), padding=0.1)

    # Property prediction
    # json_data = img_gen(dataset, 'property_prediction', img_path, prompt, assistant_prompts,
    #                    bond_line_width=2.0, mol_size=(400, 300), padding=0.1)
