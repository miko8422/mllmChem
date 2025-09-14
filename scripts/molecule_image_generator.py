#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Standalone molecule image generator from SMILES strings.

This module provides a clean interface for generating molecule images from SMILES input.
Extracted and refined from the original gen_images.py with bug fixes and improvements.
"""

import io
import numpy as np
from typing import Tuple, Optional
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
import matplotlib.pyplot as plt


def crop_whitespace(img: Image.Image, padding_px: int = 10) -> Image.Image:
    """
    Remove excess whitespace from an image, keeping only a small padding.
    
    Args:
        img: PIL Image object to crop
        padding_px: Number of pixels to keep as padding around the content
        
    Returns:
        Cropped PIL Image object
    """
    img_array = np.array(img)
    non_white = np.any(img_array != [255, 255, 255], axis=2)
    
    # Find bounding box of non-white pixels
    coords = np.argwhere(non_white)
    if len(coords) == 0:
        return img
    
    # Get bounding box
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    height, width = img_array.shape[:2]
    y_min = max(0, y_min - padding_px)
    y_max = min(height, y_max + padding_px)
    x_min = max(0, x_min - padding_px)
    x_max = min(width, x_max + padding_px)
    
    # Crop the image
    cropped = img.crop((x_min, y_min, x_max, y_max))
    return cropped


def draw_molecule_from_smiles(
    smiles: str,
    mol_size: Tuple[int, int] = (400, 300),
    bond_line_width: float = 2.0,
    padding: float = 0.1,
    crop: bool = True,
    crop_padding: int = 10
) -> Image.Image:
    """
    Generate a molecule image from a SMILES string.
    
    Args:
        smiles: SMILES string representing the molecule
        mol_size: Tuple of (width, height) for the image size in pixels
        bond_line_width: Width of bonds in the molecular structure drawing
        padding: Padding around the molecule as a fraction of image size (0.0-1.0)
        crop: Whether to crop excess whitespace from the final image
        crop_padding: Padding in pixels to leave when cropping whitespace
        
    Returns:
        PIL Image object containing the molecule drawing
        
    Raises:
        ValueError: If the SMILES string is invalid
        RuntimeError: If molecule generation or drawing fails
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {smiles}")
    except Exception as e:
        raise ValueError(f"Error parsing SMILES string '{smiles}': {str(e)}")
    
    # Generate 2D coordinates for proper layout
    try:
        rdDepictor.Compute2DCoords(mol)
    except Exception as e:
        raise RuntimeError(f"Error computing 2D coordinates: {str(e)}")
    
    try:
        drawer = rdMolDraw2D.MolDraw2DCairo(*mol_size)
        opts = drawer.drawOptions()
        
        # Configure drawing options
        opts.bondLineWidth = bond_line_width
        opts.addStereoAnnotation = True
        opts.padding = padding
        
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()

        png_data = drawer.GetDrawingText()
        img = Image.open(io.BytesIO(png_data))
        if crop:
            img = crop_whitespace(img, padding_px=crop_padding)
        
        return img
        
    except Exception as e:
        raise RuntimeError(f"Error drawing molecule: {str(e)}")


def save_molecule_image(
    smiles: str,
    output_path: str,
    mol_size: Tuple[int, int] = (400, 300),
    bond_line_width: float = 2.0,
    padding: float = 0.1,
    crop: bool = True,
    crop_padding: int = 10,
    image_format: str = 'PNG'
) -> None:
    """
    Generate and save a molecule image from a SMILES string.
    
    Args:
        smiles: SMILES string representing the molecule
        output_path: Path where the image should be saved
        mol_size: Tuple of (width, height) for the image size in pixels
        bond_line_width: Width of bonds in the molecular structure drawing
        padding: Padding around the molecule as a fraction of image size (0.0-1.0)
        crop: Whether to crop excess whitespace from the final image
        crop_padding: Padding in pixels to leave when cropping whitespace
        image_format: Image format (e.g., 'PNG', 'JPEG', 'SVG')
        
    Raises:
        ValueError: If the SMILES string is invalid
        RuntimeError: If molecule generation, drawing, or saving fails
    """
    img = draw_molecule_from_smiles(
        smiles=smiles,
        mol_size=mol_size,
        bond_line_width=bond_line_width,
        padding=padding,
        crop=crop,
        crop_padding=crop_padding
    )

    try:
        img.save(output_path, format=image_format)
    except Exception as e:
        raise RuntimeError(f"Error saving image to '{output_path}': {str(e)}")

if __name__ == "__main__":
    test_molecules = [
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
        ("Penicillin G", "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"),
        ("Glucose", "OCC1OC(O)C(O)C(O)C1O"),
    ]
    
    for i, (name, smiles) in enumerate(test_molecules, 1):
        try:
            # Generate image with default settings
            img = draw_molecule_from_smiles(smiles)
            print(f"Successfully generated image for {name}")
            print(f"Image size: {img.size}")

            plt.figure(figsize=(8, 6))
            plt.imshow(img)
            # plt.title(f"{name}\nSMILES: {smiles}", fontsize=12, pad=20)
            plt.axis('off')
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"Error generating image for {name}: {str(e)}")

    print("\nTesting with custom parameters...")
    try:
        img = draw_molecule_from_smiles(
            "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
            mol_size=(600, 400),
            bond_line_width=3.0,
            padding=0.05,
            crop=True,
            crop_padding=20
        )
        print(f"Successfully generated custom image for Ibuprofen")
        print(f"Image size: {img.size}")
        
        plt.figure(figsize=(10, 7))
        plt.imshow(img)
        # plt.title("Ibuprofen (Custom Parameters)\nSMILES: CC(C)CC1=CC=C(C=C1)C(C)C(=O)O\nSize: 600x400, Bond width: 3.0, Padding: 0.05", 
        #          fontsize=12, pad=20)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Error: {str(e)}")