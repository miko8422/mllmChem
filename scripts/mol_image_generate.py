#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Example usage of the molecule image generator module.

This script demonstrates various ways to use the molecule image generator
to create images from SMILES strings.
"""

import os
from molecule_image_generator import draw_molecule_from_smiles, save_molecule_image

def example_basic_usage():
    """Basic example: Generate and display a molecule image."""
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    img = draw_molecule_from_smiles(smiles)
    
    print(f"Image size: {img.size}")
    print(f"Image mode: {img.mode}")
    
    img.save("examples/aspirin_basic.png")
    
    return img


def example_custom_parameters():
    """Example with custom drawing parameters."""
    smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    
    img = draw_molecule_from_smiles(
        smiles=smiles,
        mol_size=(800, 600),
        bond_line_width=4.0,
        padding=0.15,       
        crop=True,          
        crop_padding=30     
    )
    
    print(f"Image size: {img.size}")
    
    # Save the image
    save_molecule_image(
        smiles=smiles,
        output_path="examples/caffeine_custom.png",
        mol_size=(800, 600),
        bond_line_width=4.0,
        padding=0.15,
        crop_padding=30
    )
    
    return img


def example_batch_processing():
    """Example of processing multiple molecules."""

    molecules = [
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
        ("Ibuprofen", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"),
        ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
        ("Penicillin G", "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"),
        ("Morphine", "CN1CCC23C4C(=O)CCC2(C1CC5=C3C(=C(C=C5)O)O4)O"),
    ]
    
    for name, smiles in molecules:
        try:
            # Generate with consistent parameters
            save_molecule_image(
                smiles=smiles,
                output_path=f"examples/{name.lower()}.png",
                mol_size=(400, 300),
                bond_line_width=2.5
            )
            print(f"Generated image for {name}")
        except Exception as e:
            print(f"Error with {name}: {str(e)}")
    
    print()


def example_different_sizes():
    """Example showing same molecule at different sizes."""
    smiles = "OCC1OC(O)C(O)C(O)C1O"
    sizes = [
        ("small", (200, 150)),
        ("medium", (400, 300)),
        ("large", (800, 600)),
        ("xlarge", (1200, 900))
    ]
    
    for size_name, dimensions in sizes:
        save_molecule_image(
            smiles=smiles,
            output_path=f"examples/glucose_{size_name}.png",
            mol_size=dimensions,
            bond_line_width=2.0
        )
        print(f"Generated at {dimensions[0]}x{dimensions[1]} pixels")
    
    print()


def example_complex_molecules():
    """Example with complex molecular structures."""
    complex_molecules = [
        ("Vitamin B12", "CC1=CC2=C(C=C1C)N(C=N2)C3C(C(C(O3)CO)OP(=O)([O-])OC(C)CNC(=O)CCC4(C(C5C6(C(C(C(=C(C7=NC(=CC8=NC(=C(C4=N5)C)C(C8(C)C)CCC(=O)N)C(C7(C)CC(=O)N)CCC(=O)N)C)[N-]6)CCC(=O)N)(C)CC(=O)N)C)CC(=O)N)C)O.[C-]#N.[Co+3]"),
        ("Taxol", "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)C(=O)OC"),
        ("Erythromycin", "CCC1C(C(C(C(=O)C(CC(C(C(C(C(C(=O)O1)C)OC2CC(C(C(O2)C)O)(C)OC)C)OC3C(C(CC(O3)C)N(C)C)O)(C)O)C)C)O)(C)O")
    ]
    
    for name, smiles in complex_molecules:
        try:
            img = draw_molecule_from_smiles(
                smiles=smiles,
                mol_size=(600, 450),
                bond_line_width=1.5,
                padding=0.1
            )
            img.save(f"examples/{name.lower().replace(' ', '_')}.png")
            print(f"Generated image for {name} (size: {img.size})")
        except Exception as e:
            print(f"Error with {name}: {str(e)}")
    
    print()


def example_no_cropping():
    """Example showing the difference between cropped and uncropped images."""
    smiles = "c1ccccc1"  # Benzene
    
    # With cropping
    img_cropped = draw_molecule_from_smiles(
        smiles=smiles,
        mol_size=(400, 400),
        crop=True
    )
    img_cropped.save("examples/benzene_cropped.png")
    print(f"Cropped image size: {img_cropped.size}")
    
    # Without cropping
    img_uncropped = draw_molecule_from_smiles(
        smiles=smiles,
        mol_size=(400, 400),
        crop=False
    )
    img_uncropped.save("examples/benzene_uncropped.png")
    print(f"Uncropped image size: {img_uncropped.size}")
    
    print()


def example_stereochemistry():
    """Example showing molecules with stereochemistry."""
    stereo_molecules = [
        ("L-Alanine", "C[C@@H](C(=O)O)N"),
        ("D-Alanine", "C[C@H](C(=O)O)N"),
        ("cis-2-Butene", "C/C=C\\C"),
        ("trans-2-Butene", "C/C=C/C"),
        ("Cholesterol", "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C")
    ]
    
    for name, smiles in stereo_molecules:
        try:
            save_molecule_image(
                smiles=smiles,
                output_path=f"examples/{name.lower().replace(' ', '_').replace('-', '_')}.png",
                mol_size=(400, 300),
                bond_line_width=2.0
            )
            print(f"Generated image for {name}")
        except Exception as e:
            print(f"Error with {name}: {str(e)}")
    
    print()


if __name__ == "__main__":
    os.makedirs("examples", exist_ok=True)

    # Run all
    example_basic_usage()
    example_custom_parameters()
    example_batch_processing()
    example_different_sizes()
    example_complex_molecules()
    example_no_cropping()
    example_stereochemistry()