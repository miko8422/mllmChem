# DECIMER was a OCSR model specifically for chemical structure identification, segmentation and recognition
# From paper: https://www.nature.com/articles/s41467-023-40782-0

from DECIMER import predict_SMILES
import os
from PIL import Image
import numpy as np
import json
from tqdm import tqdm

def image_to_smiles(image_path):
    """
    Convert a chemical structure image to SMILES string using DECIMER.
    
    Args:
        image_path (str): Path to the chemical structure image file
        
    Returns:
        str: Predicted SMILES string, or None if prediction fails
        
    Raises:
        FileNotFoundError: If the image file doesn't exist
        ValueError: If the image format is not supported
    """
    
    # Check if file exists
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Check file extension
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    file_ext = os.path.splitext(image_path)[1].lower()
    if file_ext not in valid_extensions:
        raise ValueError(f"Unsupported image format: {file_ext}. Supported formats: {valid_extensions}")
    
    try:
        # Verify the image can be opened
        with Image.open(image_path) as img:
            # Convert to RGB if necessary (DECIMER works best with RGB)
            if img.mode != 'RGB':
                # Create a temporary RGB version
                rgb_img = img.convert('RGB')
                temp_path = image_path + '_temp_rgb.png'
                rgb_img.save(temp_path)
                image_path = temp_path
                cleanup_temp = True
            else:
                cleanup_temp = False
        
        # Predict SMILES using DECIMER
        smiles = predict_SMILES(image_path)
        
        # Clean up temporary file if created
        if cleanup_temp:
            os.remove(image_path)
            
        return smiles
        
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return None

# Batch processing function
def batch_image_to_smiles(image_paths, verbose=True):
    """
    Convert multiple chemical structure images to SMILES strings.
    
    Args:
        image_paths (list): List of paths to chemical structure image files
        verbose (bool): Whether to print progress information
        
    Returns:
        dict: Dictionary mapping image paths to predicted SMILES strings
    """
    results = {}
    
    for i, image_path in enumerate(image_paths):
        if verbose:
            print(f"Processing image {i+1}/{len(image_paths)}: {os.path.basename(image_path)}")
        
        try:
            smiles = image_to_smiles(image_path)
            results[image_path] = smiles
            
            if verbose and smiles:
                print(f"  → SMILES: {smiles}")
                
        except Exception as e:
            results[image_path] = None
            if verbose:
                print(f"  → Error: {str(e)}")
    
    return results

# Function with additional options
def image_to_smiles_advanced(image_path, preprocess=True, return_confidence=False):
    """
    Advanced version with preprocessing options.
    
    Args:
        image_path (str): Path to the chemical structure image
        preprocess (bool): Whether to preprocess the image (resize, enhance contrast)
        return_confidence (bool): DECIMER doesn't provide confidence scores by default
        
    Returns:
        str or tuple: SMILES string, or (SMILES, None) if return_confidence=True
    """
    
    if preprocess:
        from PIL import Image, ImageEnhance
        
        # Open and preprocess image
        with Image.open(image_path) as img:
            # Convert to RGB
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize if too large (DECIMER works well with reasonable sizes)
            max_size = 1024
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # Enhance contrast slightly
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.2)
            
            # Save preprocessed image
            temp_path = 'temp_preprocessed.png'
            img.save(temp_path)
            
        try:
            smiles = predict_SMILES(temp_path)
            os.remove(temp_path)
        except Exception as e:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise e
    else:
        smiles = predict_SMILES(image_path)
    
    if return_confidence:
        # DECIMER doesn't provide confidence scores
        return smiles, None
    return smiles

if __name__ == "__main__":
    eval_path = "./datasets/trainingset/trainingset/Few-Shot-Examples-Additional-Info/test_OCSR.json"
    eval_image_path = f"./datasets/trainingset/images"
    prediction_path = f"./datasets/predictions/DECIMER"
    with open(eval_path, 'r', encoding='utf-8') as f:
        eval_data = json.loads(f.read())
    for line in tqdm(eval_data):
        smile_images = [f"{eval_image_path}/{i}" for i in line['images']]

        results = list(batch_image_to_smiles(smile_images).values())

        # Use "." for concate
        final_prediction = '.'.join(results)
        line['prediction'] = final_prediction
    
    with open(f"{prediction_path}/test_OCSR.json", 'w', encoding='utf-8') as f:
        f.write(json.dumps(eval_data, indent=2))
