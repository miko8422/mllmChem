import json
import os
import numpy as np
import Levenshtein
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from nltk.translate.meteor_score import meteor_score
from rdkit import Chem
from rdkit.Chem import MACCSkeys, AllChem
from rdkit import DataStructs
from rdkit import RDLogger
import re
from tqdm import tqdm
from transformers import BertTokenizerFast, RobertaTokenizerFast
from Levenshtein import distance as levenshtein_distance
    
# Disable RDKit logging
RDLogger.DisableLog('rdApp.*')

# ===== SMILES Canonicalization Functions =====
def check_smiles_validity(smiles: str) -> bool:
    """
    Check if valid smiles
    """
    m = Chem.MolFromSmiles(smiles, sanitize=False)
    if m is None:
        return False
    return True

def convert_to_canonical_smiles(smiles):
    """
    Use canonical smiles as other paper did.
    """
    if smiles is None:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is not None:
        canonical_smiles = Chem.MolToSmiles(molecule, isomericSmiles=False, canonical=True)
        return canonical_smiles
    else:
        return None

def canonicalize_concatenated_smiles(smiles_string):
    """
    Handle SMILES strings that may be concatenated with dots.
    Split by '.', canonicalize each part, then rejoin.
    """
    if not isinstance(smiles_string, str) or not smiles_string:
        return smiles_string
    
    smiles_string = smiles_string.replace(' ', '')
    
    # Split by dot
    parts = smiles_string.split('.')
    
    # Canonicalize each part
    canonical_parts = []
    for part in parts:
        if part:  # Skip empty parts
            canonical = convert_to_canonical_smiles(part)
            if canonical:
                canonical_parts.append(canonical)
            else:
                # If canonicalization fails, keep original
                canonical_parts.append(part)
    
    # Rejoin with dots
    return '.'.join(canonical_parts) if canonical_parts else smiles_string

# ===== Function to Canonicalize SMILES in Data =====
def canonicalize_smiles_in_data(prediction_data):
    """
    Canonicalizes SMILES in prediction data in-place.
    
    Args:
        prediction_data (list): The loaded prediction data.
        
    Returns:
        int: Number of canonicalizations performed.
    """
    canonicalizations = 0
    
    for entry in tqdm(prediction_data, desc="Canonicalizing SMILES"):
        # Canonicalize target output
        original_target = entry['messages'][1]['content']
        canonical_target = canonicalize_concatenated_smiles(original_target)
        if canonical_target != original_target:
            entry['messages'][1]['content'] = canonical_target
            canonicalizations += 1
            
        # Canonicalize model prediction
        original_pred = entry['prediction']
        canonical_pred = canonicalize_concatenated_smiles(original_pred)
        if canonical_pred != original_pred:
            entry['prediction'] = canonical_pred
            canonicalizations += 1
            
    if canonicalizations > 0:
        print(f"Canonicalized {canonicalizations} SMILES strings")
        
    return canonicalizations

# ===== Accuracy (Exact Match) Metric =====
def calculate_accuracy(prediction_data):
    """
    Calculates the exact match ratio for SMILES strings.
    
    Args:
        prediction_data (list): The loaded prediction data.
        
    Returns:
        float: The exact match ratio (matches / total_samples).
    """
    # Check if data is empty
    if not prediction_data:
        raise ValueError("Warning: Prediction data is empty.")
        
    # Initialize counters
    num_exact = 0
    bad_mols = 0
    total_samples = len(prediction_data)
    
    # Process each prediction
    for i, entry in enumerate(tqdm(prediction_data, desc="Calculating SMILES exact match")):
        target_output = entry['messages'][1]['content']
        model_prediction = entry['prediction']
        
        # Try to convert SMILES to molecules and compare
        try:
            m_out = Chem.MolFromSmiles(model_prediction)
            m_gt = Chem.MolFromSmiles(target_output)
            
            if m_out is not None and m_gt is not None:
                if Chem.MolToInchi(m_out) == Chem.MolToInchi(m_gt):     # This is fking good.
                    num_exact += 1
            else:
                bad_mols += 1
        except:
            bad_mols += 1
    
    if bad_mols > 0:
        print(f"Warning: Failed to convert {bad_mols}/{total_samples} SMILES to molecules for exact match.")
            
    # Calculate exact match score
    exact_match_score = num_exact / total_samples
    
    return exact_match_score

# ===== MAE Metric =====
def extract_number(text):
    """
    Extracts the first floating point number from a text.
    
    Args:
        text (str): Text containing a number.
        
    Returns:
        float or None: The extracted number or None if no number found.
    """
    # Pattern to match floating point numbers (handles negative numbers and scientific notation)
    pattern = r'-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?'
    matches = re.findall(pattern, text)
    
    if matches:
        return float(matches[0])
    return None

def calculate_mae(prediction_data):
    """
    Calculates the Mean Absolute Error (MAE) metric.
    
    Args:
        prediction_data (list): The loaded prediction data.
        
    Returns:
        float: The MAE score (average absolute difference between predictions and targets).
    """
    if not prediction_data:
        raise ValueError("Error: Prediction data is empty.")

    total_absolute_error = 0
    valid_samples = 0
    skipped_samples = 0
    total_samples = len(prediction_data)

    for idx, entry in tqdm(enumerate(prediction_data), desc="Calculating MAE", total=total_samples):
        target_output = entry['messages'][1]['content']
        model_prediction = entry['prediction']

        # Extract numerical values from text
        target_value = extract_number(target_output)
        predicted_value = extract_number(model_prediction)
        
        # Skip entries where we couldn't extract numbers
        if target_value is None or predicted_value is None:
            skipped_samples += 1
            continue
            
        # Calculate absolute error
        absolute_error = abs(target_value - predicted_value)
        total_absolute_error += absolute_error
        valid_samples += 1
    
    if valid_samples > 0:
        mae = total_absolute_error / valid_samples
        print(f"Processed {valid_samples} valid samples out of {total_samples} total samples.")
        print(f"Skipped {skipped_samples} samples due to missing numerical values.")
    else:
        raise Exception(f"No valid samples for MAE calculation. All samples were skipped due to missing numerical values.")
    
    return mae

# ===== ROUGE Metric =====
def calculate_rouge(prediction_data):
    """
    Calculates ROUGE-1, ROUGE-2, and ROUGE-L metrics.
    
    Args:
        prediction_data (list): The loaded prediction data.
            
    Returns:
        dict: Dictionary containing ROUGE scores with keys 'rouge1', 'rouge2', 'rougeL'.
    """
    # Initialize the rouge scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'])
    
    if not prediction_data:
        raise ValueError("Error: Prediction data is empty.")
    
    total_samples = len(prediction_data)
    
    # Dictionary to collect all scores
    all_scores = {
        'rouge1': [],
        'rouge2': [],
        'rougeL': []
    }
    
    for idx, entry in tqdm(enumerate(prediction_data), 
                          desc="Calculating ROUGE",
                          total=total_samples):
        target_output = entry['messages'][1]['content']
        model_prediction = entry['prediction']
        
        # Calculate ROUGE scores for this pair
        rs = scorer.score(target_output, model_prediction)  # Note: reference first, then hypothesis
        
        # Collect F-measure scores
        all_scores['rouge1'].append(rs['rouge1'].fmeasure)
        all_scores['rouge2'].append(rs['rouge2'].fmeasure)
        all_scores['rougeL'].append(rs['rougeL'].fmeasure)
    
    # Calculate average scores
    avg_scores = {
        'rouge1': np.mean(all_scores['rouge1']),
        'rouge2': np.mean(all_scores['rouge2']), 
        'rougeL': np.mean(all_scores['rougeL'])
    }
    
    print(f"ROUGE scores calculated on {total_samples} samples.")
    print(f"ROUGE-1: {avg_scores['rouge1']:.4f}")
    print(f"ROUGE-2: {avg_scores['rouge2']:.4f}")
    print(f"ROUGE-L: {avg_scores['rougeL']:.4f}")
    
    return avg_scores

# ===== BLEU Metric =====
def calculate_bleu(prediction_data, n_gram=4, text_model='allenai/scibert_scivocab_uncased', text_trunc_length=512):
    """
    Calculates the corpus BLEU-n score.
    
    Args:
        prediction_data (list): The loaded prediction data.
        n_gram (int): The 'n' for BLEU-n (e.g., 2 for BLEU-2, 4 for BLEU-4).
        text_model (str): The model name for tokenizer (default: 'allenai/scibert_scivocab_uncased').
        text_trunc_length (int): Maximum token length for tokenization (default: 512).
        
    Returns:
        float: The corpus-level BLEU-n score.
    """
    if not prediction_data:
        raise Exception("Warning: Prediction data is empty.")

    # Load the tokenizer from the specified model
    text_tokenizer = BertTokenizerFast.from_pretrained(text_model)
    # text_tokenizer = RobertaTokenizerFast.from_pretrained(
    #     "seyonec/PubChem10M_SMILES_BPE_450k")
    
    # Weights based on n_gram
    if n_gram == 2:
        weights = (0.5, 0.5)  # BLEU-2 weighting
    elif n_gram == 4:
        weights = (0.25, 0.25, 0.25, 0.25)  # BLEU-4 weighting
    else:
        weights = tuple(1.0 / n_gram for _ in range(n_gram))
    
    # Prepare references and hypotheses for corpus BLEU
    all_references = []
    all_hypotheses = []

    for i, entry in enumerate(tqdm(prediction_data, desc=f"Calculating BLEU-{n_gram}")):
        target_output = entry['messages'][1]['content']
        model_prediction = entry['prediction']
        
        # Using the same tokenization approach as the reference code
        gt_tokens = text_tokenizer.tokenize(target_output, truncation=True, max_length=text_trunc_length,
                                          padding='max_length')
        
        gt_tokens = list(filter(('<pad>').__ne__, gt_tokens))

        gt_tokens = list(filter(('[PAD]').__ne__, gt_tokens))
        gt_tokens = list(filter(('[CLS]').__ne__, gt_tokens))
        gt_tokens = list(filter(('[SEP]').__ne__, gt_tokens))
        
        out_tokens = text_tokenizer.tokenize(model_prediction, truncation=True, max_length=text_trunc_length,
                                           padding='max_length')
        
        out_tokens = list(filter(('<pad>').__ne__, out_tokens))

        out_tokens = list(filter(('[PAD]').__ne__, out_tokens))
        out_tokens = list(filter(('[CLS]').__ne__, out_tokens))
        out_tokens = list(filter(('[SEP]').__ne__, out_tokens))
            
        all_references.append([gt_tokens])
        all_hypotheses.append(out_tokens)
    
    # Calculate corpus BLEU without smoothing
    if not all_hypotheses:
        raise Exception("Error: No valid hypotheses found for BLEU calculation.")
    
    bleu_score = corpus_bleu(all_references, all_hypotheses, weights=weights)
    
    return bleu_score

# ===== Levenshtein Metric =====
def calculate_levenshtein(prediction_data):
    """
    Calculates the average Levenshtein distance.
    
    Args:
        prediction_data (list): The loaded prediction data.
        
    Returns:
        float: The average Levenshtein distance.
    """    
    # Check if data is empty
    if not prediction_data:
        raise ValueError("Warning: Prediction data is empty.")
        
    # Initialize list for Levenshtein distances
    levenshtein_distances = []
    
    # Process each prediction
    for i, entry in enumerate(tqdm(prediction_data, desc="Calculating Levenshtein distance")):
        target_output = entry['messages'][1]['content']
        model_prediction = entry['prediction']
        
        # Calculate Levenshtein distance between prediction and target
        lev_distance = levenshtein_distance(model_prediction, target_output)
        levenshtein_distances.append(lev_distance)
        
    # Calculate and return average Levenshtein distance
    avg_levenshtein = np.mean(levenshtein_distances)
    return avg_levenshtein

# ===== Molecular Metrics =====
def calculate_fingerprint_similarity(prediction_data, morgan_r=2):
    """
    Calculates molecular fingerprint similarity metrics (MACCS, RDK, Morgan)
    between predicted and reference SMILES strings.
    
    Args:
        prediction_data (list): The loaded prediction data.
        morgan_r (int): Radius for Morgan fingerprint calculation (default: 2).
        
    Returns:
        dict: Dictionary with similarity metrics and validity score
    """  
    # Check if data is empty
    if not prediction_data:
        raise Exception("Warning: Prediction data is empty.")

    # Store valid molecule pairs
    outputs = []
    bad_mols = 0
    
    # Process each prediction
    for entry in tqdm(prediction_data, desc="Processing molecules for fingerprint similarity"):
        target_output = entry['messages'][1]['content']
        model_prediction = entry['prediction']
        
        try:
            # Create molecules from SMILES strings
            gt_m = Chem.MolFromSmiles(target_output)
            ot_m = Chem.MolFromSmiles(model_prediction)
            
            # Check that BOTH molecules are valid before adding to outputs
            if gt_m is None or ot_m is None:
                raise ValueError('One or both molecules are invalid')
                
            outputs.append(('prediction', gt_m, ot_m))
        except Exception as e:
            bad_mols += 1
    
    total_molecules = len(prediction_data)
    print(f"Valid molecule pairs: {len(outputs)}/{total_molecules}")
    print(f"Invalid molecules: {bad_mols}/{total_molecules}")
    
    # Calculate validity score
    validity_score = len(outputs)/total_molecules if total_molecules > 0 else 0.0
    
    # If no valid pairs, return zeros
    if not outputs:
        print("No valid molecule pairs found. Returning zeros.")
        return {
            'validity': validity_score,
            'maccs_sim': 0.0, 
            'rdk_sim': 0.0,
            'morgan_sim': 0.0
        }
    
    # Initialize similarity lists
    MACCS_sims = []
    RDK_sims = []
    morgan_sims = []
    
    # Calculate similarities for each valid molecule pair
    for i, (desc, gt_m, ot_m) in enumerate(outputs):
        try:    
            MACCS_sims.append(DataStructs.FingerprintSimilarity(
                MACCSkeys.GenMACCSKeys(gt_m), 
                MACCSkeys.GenMACCSKeys(ot_m), 
                metric=DataStructs.TanimotoSimilarity
            ))
            
            RDK_sims.append(DataStructs.FingerprintSimilarity(
                Chem.RDKFingerprint(gt_m), 
                Chem.RDKFingerprint(ot_m), 
                metric=DataStructs.TanimotoSimilarity
            ))
            
            morgan_sims.append(DataStructs.TanimotoSimilarity(
                AllChem.GetMorganFingerprint(gt_m, morgan_r), 
                AllChem.GetMorganFingerprint(ot_m, morgan_r)
            ))
        except Exception as e:
            print(f"Error calculating fingerprints for molecule {i}: {str(e)}")

    # Calculate average similarities
    maccs_avg = np.mean(MACCS_sims) if MACCS_sims else 0.0
    rdk_avg = np.mean(RDK_sims) if RDK_sims else 0.0
    morgan_avg = np.mean(morgan_sims) if morgan_sims else 0.0
    
    print(f"Average similarities:")
    print(f"MACCS: {maccs_avg:.4f}")
    print(f"RDK: {rdk_avg:.4f}")
    print(f"Morgan: {morgan_avg:.4f}")

    # Return results as a dictionary
    return {
        'validity': validity_score,
        'maccs_sim': maccs_avg,
        'rdk_sim': rdk_avg,
        'morgan_sim': morgan_avg
    }

# ===== METEOR Metric =====
def calculate_meteor(prediction_data):
    """
    Calculates the METEOR score.
    
    Args:
        prediction_data (list): The loaded prediction data.
        
    Returns:
        float: The average METEOR score.
    """
    if not prediction_data:
        print("Warning: Prediction data is empty.")
        return 0.0
        
    meteor_scores = []
    
    for entry in tqdm(prediction_data, desc="Calculating METEOR"):
        target_output = entry['messages'][1]['content']
        model_prediction = entry['prediction']
        
        # Tokenize
        reference_tokens = target_output.split()
        prediction_tokens = model_prediction.split()
            
        score = meteor_score([reference_tokens], prediction_tokens)
        meteor_scores.append(score)
        
    average_meteor = np.mean(meteor_scores) if meteor_scores else 0.0
    return average_meteor

# ===== Exact Match for Molecules =====
def calculate_exact_inchi_match(prediction_data):
    """
    Calculates the exact match score based on InChI representation.
    
    Args:
        prediction_data (list): The loaded prediction data.
        
    Returns:
        float: The fraction of exact InChI matches.
    """
    if not prediction_data:
        print("Warning: Prediction data is empty.")
        return 0.0
        
    num_exact = 0
    processed = 0
    
    for entry in tqdm(prediction_data, desc="Calculating InChI exact matches"):
        target_output = entry['messages'][1]['content']
        model_prediction = entry['prediction']
        
        try:
            # Convert to molecules and then to InChI
            m_gt = Chem.MolFromSmiles(target_output)
            m_pred = Chem.MolFromSmiles(model_prediction)
            
            if m_gt is None or m_pred is None:
                continue
                
            # Compare InChI representations for exact matching
            if Chem.MolToInchi(m_gt) == Chem.MolToInchi(m_pred):
                num_exact += 1
                
            processed += 1
        except:
            continue
            
    exact_match_score = num_exact / processed if processed > 0 else 0.0
    return exact_match_score

# ===== Updated Evaluation Function =====
def evaluate_predictions(prediction_file_path, metrics=None, morgan_radius=2, task_name=None):
    """
    Evaluates predictions using multiple metrics.
    
    Args:
        prediction_file_path (str): Path to the JSON file containing predictions.
        metrics (list): List of metrics to calculate.
        morgan_radius (int): Radius for Morgan fingerprint calculation.
        task_name (str): Name of the task for task-specific preprocessing.
        
    Returns:
        dict: Dictionary containing the calculated metrics.
    """
    if not os.path.exists(prediction_file_path):
        raise FileNotFoundError(f"Error: Prediction file not found at {prediction_file_path}")
        
    # If metrics not specified, use all available
    if metrics is None:
        metrics = ['accuracy', 'mae', 'rouge', 'levenshtein', 'bleu2', 'bleu4', 'meteor', 'molecular', 'inchi_match']
    
    # Load the data
    with open(prediction_file_path, 'r', encoding='utf-8') as f:
        prediction_data = json.load(f)
    
    # Canonicalize all SMILES in the data
    print(f"Canonicalizing SMILES for task: {task_name}")
    num_canonicalizations = canonicalize_smiles_in_data(prediction_data)
    print(f"Performed {num_canonicalizations} SMILES canonicalizations")
    
    # Calculate metrics using the processed data
    results = {}
    
    if 'accuracy' in metrics:
        results['accuracy'] = calculate_accuracy(prediction_data)
        
    if 'mae' in metrics:
        results['mae'] = calculate_mae(prediction_data)
        
    if 'rouge' in metrics:
        rouge_results = calculate_rouge(prediction_data)
        results.update(rouge_results)
        
    if 'levenshtein' in metrics:
        results['levenshtein'] = calculate_levenshtein(prediction_data)
        
    if 'bleu2' in metrics:
        results['bleu2'] = calculate_bleu(prediction_data, n_gram=2)
        
    if 'bleu4' in metrics:
        results['bleu4'] = calculate_bleu(prediction_data, n_gram=4)
        
    if 'meteor' in metrics:
        results['meteor'] = calculate_meteor(prediction_data)
        
    if 'molecular' in metrics:
        molecular_metrics = calculate_fingerprint_similarity(prediction_data, morgan_radius)
        results.update(molecular_metrics)
        
    if 'inchi_match' in metrics:
        results['inchi_match'] = calculate_exact_inchi_match(prediction_data)
        
    return results

# ===== LaTeX Output Function =====
def print_latex_results(task_name, results, model_name):
    """
    Prints results in LaTeX format based on the task type.
    
    Args:
        task_name (str): Name of the task
        results (dict): Results dictionary containing metrics
        model_name (str): Name of the model for the LaTeX table
    """
    if 'OCSR' in task_name or 'forward_reaction' in task_name or 'retrosynthesis' in task_name or 'reagent_prediction' in task_name:
        # Table 1 format: OCSR, Reagent Prediction, Forward Reaction, Retrosynthesis
        exact_match = results.get('accuracy', 0.0)
        bleu = results.get('bleu4', 0.0)  # Using BLEU-4 as the BLEU measure
        levenshtein = results.get('levenshtein', 0.0)
        rdk_sim = results.get('rdk_sim', 0.0)
        maccs_sim = results.get('maccs_sim', 0.0)
        morgan_sim = results.get('morgan_sim', 0.0)
        validity = results.get('validity', 0.0)
        
        latex_line = f"{model_name} & {exact_match:.3f} & {bleu:.3f} & {levenshtein:.3f} & {rdk_sim:.3f} & {maccs_sim:.3f} & {morgan_sim:.3f} & {validity:.3f} \\\\"
        print("\nLaTeX format for Table 1:")
        print(latex_line)
        
    elif 'molecular_description' in task_name:
        # Table 2 format: Molecular Description Generation
        bleu2 = results.get('bleu2', 0.0)
        bleu4 = results.get('bleu4', 0.0)
        rouge1 = results.get('rouge1', 0.0)
        rouge2 = results.get('rouge2', 0.0)
        rougeL = results.get('rougeL', 0.0)
        meteor = results.get('meteor', 0.0)
        
        latex_line = f"{model_name} & {bleu2:.3f} & {bleu4:.3f} & {rouge1:.3f} & {rouge2:.3f} & {rougeL:.3f} & {meteor:.3f} \\\\"
        print("\nLaTeX format for Table 2:")
        print(latex_line)
        
    elif 'property_prediction' in task_name:
        # Table 3 format: Property Prediction
        mae = results.get('mae', 0.0)
        
        latex_line = f"{model_name} & {mae:.3f} \\\\"
        print("\nLaTeX format for Table 3:")
        print(latex_line)

# ===== Main Function =====
if __name__ == "__main__":
    print(f"**************************************************************************************")
    # Define the tasks to evaluate
    tasks = [
        'test_OCSR',
        'test_molecular_description_generation',
        'test_forward_reaction_prediction',
        'test_retrosynthesis',
        'test_reagent_prediction',
        'test_property_prediction'
    ]

    # Define metrics per task
    task_metrics_map = {
        # 'test_OCSR': ['accuracy', 'bleu2', 'bleu4', 'levenshtein', 'molecular', 'inchi_match'],
        # 'test_molecular_description_generation': ['bleu2', 'bleu4', 'rouge', 'meteor'],
        'test_forward_reaction_prediction': ['accuracy', 'bleu2', 'bleu4', 'levenshtein', 'molecular', 'inchi_match'],
        # 'test_retrosynthesis': ['accuracy', 'bleu2', 'bleu4', 'levenshtein', 'molecular', 'inchi_match'],
        # 'test_reagent_prediction': ['accuracy', 'bleu2', 'bleu4', 'levenshtein', 'molecular', 'inchi_match'],
        # 'test_property_prediction': ['mae']
    }

    # 20250605_023321  Text Blank space
    # 20250604_130418 Image
    # 20250605_014206 Text no blank space
    # 

    prediction_folder = "claude-3-haiku-20240307/Debug/20250605_124931_AddInfo"
    # prediction_folder = "DECIMER" 
    # prediction_folder = "MolScribe"
    
    print("\n=== Unified Metrics Evaluation ===")
    all_results = {}

    for task_name in tasks:
        # Construct the path to the prediction file
        prediction_file = f'./datasets/predictions/{prediction_folder}/{task_name}.json'
        print(f"\n--- Evaluating {task_name} ---")
        print(f"Using file: {prediction_file}")

        # Get the specific metrics for this task
        metrics_to_run = task_metrics_map.get(task_name, [])
        if not metrics_to_run:
            print(f"Warning: No metrics defined for task '{task_name}'. Skipping.")
            continue
        
        print(f"Metrics to run: {', '.join(metrics_to_run)}")

        # Calculate the requested metrics with task_name
        try:
            results = evaluate_predictions(prediction_file, metrics=metrics_to_run, task_name=task_name)

            if results:
                all_results[task_name] = results

                # Print results in standard format
                print(f"\n=== Results for {task_name} ===")

                # Print in LaTeX format
                model_name = prediction_folder.replace("_", r"\_")  # Escape underscores for LaTeX
                print_latex_results(task_name, results, model_name)
            else:
                print(f"No results calculated for {task_name} with the specified metrics.")
        except Exception as e:
            print(f"Error evaluating {task_name}: {str(e)}")
            continue