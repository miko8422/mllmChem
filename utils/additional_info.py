import random
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, Lipinski, Fragments
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import Counter, defaultdict

def extract_all_molecular_features(smiles):
    """
    Extract all possible molecular features from a SMILES string using RDKit.
    
    Parameters:
    - smiles (str): SMILES formula of the molecule
    
    Returns:
    - dict: Dictionary containing all extracted molecular features
    """
    
    # Parse SMILES
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"error": "Invalid SMILES formula"}
    
    features = {}
    
    # === BASIC MOLECULAR PROPERTIES ===
    features['basic'] = {
        'num_atoms': mol.GetNumAtoms(),
        'num_bonds': mol.GetNumBonds(),
        'num_heavy_atoms': mol.GetNumHeavyAtoms(),
    }
    
    # === ATOM COMPOSITION ===
    atom_counts = Counter(atom.GetSymbol() for atom in mol.GetAtoms())
    features['atom_composition'] = dict(atom_counts)
    
    # === BOND INFORMATION ===
    bond_types = Counter()
    bond_info = []
    for bond in mol.GetBonds():
        bond_type = bond.GetBondTypeAsDouble()
        bond_types[bond_type] += 1
        bond_info.append({
            'type': str(bond.GetBondType()),
            'type_as_double': bond_type,
            'is_aromatic': bond.GetIsAromatic(),
            'is_conjugated': bond.GetIsConjugated(),
            'is_in_ring': bond.IsInRing(),
            'begin_atom_idx': bond.GetBeginAtomIdx(),
            'end_atom_idx': bond.GetEndAtomIdx(),
            'stereo': str(bond.GetStereo())
        })
    
    features['bonds'] = {
        'bond_type_counts': {
            'single': bond_types.get(1.0, 0),
            'double': bond_types.get(2.0, 0),
            'triple': bond_types.get(3.0, 0),
            'aromatic': bond_types.get(1.5, 0),
        },
        'detailed_bonds': bond_info
    }
    
    # === RING INFORMATION ===
    ring_info = mol.GetRingInfo()
    features['rings'] = {
        'num_rings': ring_info.NumRings(),
        'num_ring_atoms': len([atom for atom in mol.GetAtoms() if atom.IsInRing()]),
        'num_ring_bonds': len([bond for bond in mol.GetBonds() if bond.IsInRing()]),
        'ring_sizes': [len(ring) for ring in ring_info.AtomRings()],
        'num_aromatic_rings': rdMolDescriptors.CalcNumAromaticRings(mol),
        'num_saturated_rings': rdMolDescriptors.CalcNumSaturatedRings(mol),
        'num_aliphatic_rings': rdMolDescriptors.CalcNumAliphaticRings(mol),
        'num_aromatic_carbocycles': rdMolDescriptors.CalcNumAromaticCarbocycles(mol),
        'num_aromatic_heterocycles': rdMolDescriptors.CalcNumAromaticHeterocycles(mol),
        'num_saturated_carbocycles': rdMolDescriptors.CalcNumSaturatedCarbocycles(mol),
        'num_saturated_heterocycles': rdMolDescriptors.CalcNumSaturatedHeterocycles(mol),
        'num_spiro_atoms': rdMolDescriptors.CalcNumSpiroAtoms(mol),
        'num_bridgehead_atoms': rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
    }
    
    # === ATOM PROPERTIES ===
    atom_features = []
    for i, atom in enumerate(mol.GetAtoms()):
        atom_dict = {
            'index': i,
            'symbol': atom.GetSymbol(),
            'atomic_num': atom.GetAtomicNum(),
            'formal_charge': atom.GetFormalCharge(),
            'hybridization': str(atom.GetHybridization()),
            'num_explicit_hs': atom.GetNumExplicitHs(),
            'num_implicit_hs': atom.GetNumImplicitHs(),
            'total_num_hs': atom.GetTotalNumHs(),
            'degree': atom.GetDegree(),
            'total_degree': atom.GetTotalDegree(),
            'valence': atom.GetTotalValence(),
            'is_aromatic': atom.GetIsAromatic(),
            'is_in_ring': atom.IsInRing(),
            'mass': atom.GetMass(),
            'isotope': atom.GetIsotope(),
            'radical_electrons': atom.GetNumRadicalElectrons(),
            'chiral_tag': str(atom.GetChiralTag()),
        }
        
        # Add ring sizes for atoms in rings
        if atom.IsInRing():
            atom_dict['ring_sizes'] = [len(ring) for ring in ring_info.AtomRings() if i in ring]
        
        atom_features.append(atom_dict)
    
    features['atoms'] = atom_features
    
    # === FUNCTIONAL GROUPS & HETEROATOMS ===
    features['functional_groups'] = {
        'num_heteroatoms': rdMolDescriptors.CalcNumHeteroatoms(mol),
        'num_hbd': rdMolDescriptors.CalcNumHBD(mol),  # H-bond donors
        'num_hba': rdMolDescriptors.CalcNumHBA(mol),  # H-bond acceptors
        'num_rotatable_bonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
        'num_amide_bonds': rdMolDescriptors.CalcNumAmideBonds(mol),
        'num_het_cycles': rdMolDescriptors.CalcNumHeterocycles(mol),
    }
    
    # === MOLECULAR DESCRIPTORS ===
    features['descriptors'] = {
        'molecular_weight': Descriptors.ExactMolWt(mol),
        'heavy_atom_molecular_weight': Descriptors.HeavyAtomMolWt(mol),
        'average_molecular_weight': Descriptors.MolWt(mol),
        'logp': Descriptors.MolLogP(mol),
        'mr': Descriptors.MolMR(mol),  # Molar refractivity
        'tpsa': Descriptors.TPSA(mol),  # Topological polar surface area
        'labute_asa': Descriptors.LabuteASA(mol),  # Approximate surface area
        'num_valence_electrons': Descriptors.NumValenceElectrons(mol),
        'num_radical_electrons': Descriptors.NumRadicalElectrons(mol),
        'fraction_csp3': rdMolDescriptors.CalcFractionCSP3(mol),
        'bertz_complexity': Descriptors.BertzCT(mol),
        'net_charge': sum(atom.GetFormalCharge() for atom in mol.GetAtoms()),
        'num_saturated_rings': Descriptors.NumSaturatedRings(mol),
        'num_aliphatic_rings': Descriptors.NumAliphaticRings(mol),
        'num_aromatic_rings': Descriptors.NumAromaticRings(mol),
        'lipinski_hbd': Lipinski.NumHDonors(mol),
        'lipinski_hba': Lipinski.NumHAcceptors(mol),
        'lipinski_rotatable_bonds': Lipinski.NumRotatableBonds(mol),
        'lipinski_num_het_atoms': Lipinski.NumHeteroatoms(mol),
        'lipinski_heavy_atom_count': Lipinski.HeavyAtomCount(mol),
        'lipinski_ring_count': Lipinski.RingCount(mol),
    }
    
    # === FRAGMENT COUNTS ===
    fragment_counts = {}
    fragment_functions = [
        ('fr_Al_COO', Fragments.fr_Al_COO),
        ('fr_Al_OH', Fragments.fr_Al_OH),
        ('fr_Al_OH_noTert', Fragments.fr_Al_OH_noTert),
        ('fr_ArN', Fragments.fr_ArN),
        ('fr_Ar_COO', Fragments.fr_Ar_COO),
        ('fr_Ar_N', Fragments.fr_Ar_N),
        ('fr_Ar_NH', Fragments.fr_Ar_NH),
        ('fr_Ar_OH', Fragments.fr_Ar_OH),
        ('fr_COO', Fragments.fr_COO),
        ('fr_COO2', Fragments.fr_COO2),
        ('fr_C_O', Fragments.fr_C_O),
        ('fr_C_O_noCOO', Fragments.fr_C_O_noCOO),
        ('fr_C_S', Fragments.fr_C_S),
        ('fr_HOCCN', Fragments.fr_HOCCN),
        ('fr_Imine', Fragments.fr_Imine),
        ('fr_NH0', Fragments.fr_NH0),
        ('fr_NH1', Fragments.fr_NH1),
        ('fr_NH2', Fragments.fr_NH2),
        ('fr_N_O', Fragments.fr_N_O),
        ('fr_Ndealkylation1', Fragments.fr_Ndealkylation1),
        ('fr_Ndealkylation2', Fragments.fr_Ndealkylation2),
        ('fr_Nhpyrrole', Fragments.fr_Nhpyrrole),
        ('fr_SH', Fragments.fr_SH),
        ('fr_aldehyde', Fragments.fr_aldehyde),
        ('fr_alkyl_carbamate', Fragments.fr_alkyl_carbamate),
        ('fr_alkyl_halide', Fragments.fr_alkyl_halide),
        ('fr_allylic_oxid', Fragments.fr_allylic_oxid),
        ('fr_amide', Fragments.fr_amide),
        ('fr_amidine', Fragments.fr_amidine),
        ('fr_aniline', Fragments.fr_aniline),
        ('fr_aryl_methyl', Fragments.fr_aryl_methyl),
        ('fr_azide', Fragments.fr_azide),
        ('fr_azo', Fragments.fr_azo),
        ('fr_barbitur', Fragments.fr_barbitur),
        ('fr_benzene', Fragments.fr_benzene),
        ('fr_benzodiazepine', Fragments.fr_benzodiazepine),
        ('fr_bicyclic', Fragments.fr_bicyclic),
        ('fr_diazo', Fragments.fr_diazo),
        ('fr_dihydropyridine', Fragments.fr_dihydropyridine),
        ('fr_epoxide', Fragments.fr_epoxide),
        ('fr_ester', Fragments.fr_ester),
        ('fr_ether', Fragments.fr_ether),
        ('fr_furan', Fragments.fr_furan),
        ('fr_guanido', Fragments.fr_guanido),
        ('fr_halogen', Fragments.fr_halogen),
        ('fr_hdrzine', Fragments.fr_hdrzine),
        ('fr_hdrzone', Fragments.fr_hdrzone),
        ('fr_imidazole', Fragments.fr_imidazole),
        ('fr_imide', Fragments.fr_imide),
        ('fr_isocyan', Fragments.fr_isocyan),
        ('fr_isothiocyan', Fragments.fr_isothiocyan),
        ('fr_ketone', Fragments.fr_ketone),
        ('fr_ketone_Topliss', Fragments.fr_ketone_Topliss),
        ('fr_lactam', Fragments.fr_lactam),
        ('fr_lactone', Fragments.fr_lactone),
        ('fr_methoxy', Fragments.fr_methoxy),
        ('fr_morpholine', Fragments.fr_morpholine),
        ('fr_nitrile', Fragments.fr_nitrile),
        ('fr_nitro', Fragments.fr_nitro),
        ('fr_nitro_arom', Fragments.fr_nitro_arom),
        ('fr_nitro_arom_nonortho', Fragments.fr_nitro_arom_nonortho),
        ('fr_nitroso', Fragments.fr_nitroso),
        ('fr_oxazole', Fragments.fr_oxazole),
        ('fr_oxime', Fragments.fr_oxime),
        ('fr_para_hydroxylation', Fragments.fr_para_hydroxylation),
        ('fr_phenol', Fragments.fr_phenol),
        ('fr_phenol_noOrthoHbond', Fragments.fr_phenol_noOrthoHbond),
        ('fr_phos_acid', Fragments.fr_phos_acid),
        ('fr_phos_ester', Fragments.fr_phos_ester),
        ('fr_piperdine', Fragments.fr_piperdine),
        ('fr_piperzine', Fragments.fr_piperzine),
        ('fr_priamide', Fragments.fr_priamide),
        ('fr_prisulfonamd', Fragments.fr_prisulfonamd),
        ('fr_pyridine', Fragments.fr_pyridine),
        ('fr_quatN', Fragments.fr_quatN),
        ('fr_sulfide', Fragments.fr_sulfide),
        ('fr_sulfonamd', Fragments.fr_sulfonamd),
        ('fr_sulfone', Fragments.fr_sulfone),
        ('fr_term_acetylene', Fragments.fr_term_acetylene),
        ('fr_tetrazole', Fragments.fr_tetrazole),
        ('fr_thiazole', Fragments.fr_thiazole),
        ('fr_thiocyan', Fragments.fr_thiocyan),
        ('fr_thiophene', Fragments.fr_thiophene),
        ('fr_unbrch_alkane', Fragments.fr_unbrch_alkane),
        ('fr_urea', Fragments.fr_urea),
    ]
    
    for name, func in fragment_functions:
        try:
            count = func(mol)
            if count > 0:  # Only include fragments that are present
                fragment_counts[name] = count
        except:
            pass
    
    features['fragments'] = fragment_counts
    
    # === STEREOCHEMISTRY ===
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    features['stereochemistry'] = {
        'num_unspecified_atom_stereo': rdMolDescriptors.CalcNumUnspecifiedAtomStereoCenters(mol),
        'num_stereo_centers': len(chiral_centers),
        'has_chiral_centers': len(chiral_centers) > 0,  # Convert to boolean for easier handling
    }
    
    # === MOLECULAR GRAPH PROPERTIES ===
    features['graph_properties'] = {
        'balaban_j': Descriptors.BalabanJ(mol),
        'bertz_ct': Descriptors.BertzCT(mol),
        'chi0': Descriptors.Chi0(mol),
        'chi0n': Descriptors.Chi0n(mol),
        'chi0v': Descriptors.Chi0v(mol),
        'chi1': Descriptors.Chi1(mol),
        'chi1n': Descriptors.Chi1n(mol),
        'chi1v': Descriptors.Chi1v(mol),
        'chi2n': Descriptors.Chi2n(mol),
        'chi2v': Descriptors.Chi2v(mol),
        'chi3n': Descriptors.Chi3n(mol),
        'chi3v': Descriptors.Chi3v(mol),
        'chi4n': Descriptors.Chi4n(mol),
        'chi4v': Descriptors.Chi4v(mol),
        'hall_kier_alpha': Descriptors.HallKierAlpha(mol),
        'ipc': Descriptors.Ipc(mol),
        'kappa1': Descriptors.Kappa1(mol),
        'kappa2': Descriptors.Kappa2(mol),
        'kappa3': Descriptors.Kappa3(mol),
    }
    
    # === MURCKO SCAFFOLD ===
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    features['scaffold'] = {
        'has_scaffold': scaffold is not None,
    }
    
    # === MOLECULAR FINGERPRINTS (as bit counts) ===
    morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    morgan_fp = morgan_generator.GetFingerprint(mol)
    features['fingerprints'] = {
        'morgan_fp_bit_count': morgan_fp.GetNumOnBits(),
    }
    # morgan_fp = GetMorganFingerprintAsBitVect(mol, 2)
    # features['fingerprints'] = {
    #     'morgan_fp_bit_count': morgan_fp.GetNumOnBits(),
    # }
    
    return features


def get_feature_prompts():
    """
    Get a dictionary of human-readable prompts for each molecular feature.
    
    Returns:
    - dict: Nested dictionary with prompts for each feature
    """
    prompts = {
        'basic': {
            'num_atoms': "total number of atoms",
            'num_bonds': "total number of bonds",
            'num_heavy_atoms': "number of heavy atoms",
        },
        
        'atom_composition': {
            # This will be dynamically generated
            # e.g., 'C': "number of carbon atoms"
        },
        
        'bonds': {
            'bond_type_counts': {
                'single': "number of single bonds",
                'double': "number of double bonds",
                'triple': "number of triple bonds",
                'aromatic': "number of aromatic bonds",
            },
        },
        
        'rings': {
            'num_rings': "number of rings",
            'num_ring_atoms': "number of atoms in rings",
            'num_ring_bonds': "number of bonds in rings",
            'ring_sizes': "ring sizes",
            'num_aromatic_rings': "number of aromatic rings",
            'num_saturated_rings': "number of saturated rings",
            'num_aliphatic_rings': "number of aliphatic rings",
            'num_aromatic_carbocycles': "number of aromatic carbocycles",
            'num_aromatic_heterocycles': "number of aromatic heterocycles",
            'num_saturated_carbocycles': "number of saturated carbocycles",
            'num_saturated_heterocycles': "number of saturated heterocycles",
            'num_spiro_atoms': "number of spiro atoms",
            'num_bridgehead_atoms': "number of bridgehead atoms",
        },
        
        'functional_groups': {
            'num_heteroatoms': "number of heteroatoms",
            'num_hbd': "number of hydrogen bond donors",
            'num_hba': "number of hydrogen bond acceptors",
            'num_rotatable_bonds': "number of rotatable bonds",
            'num_amide_bonds': "number of amide bonds",
            'num_het_cycles': "number of heterocycles",
        },
        
        'descriptors': {
            'molecular_weight': "molecular weight (Da)",
            'heavy_atom_molecular_weight': "heavy atom molecular weight (Da)",
            'average_molecular_weight': "average molecular weight (Da)",
            'logp': "LogP (octanol-water partition coefficient)",
            'mr': "molar refractivity",
            'tpsa': "topological polar surface area (Ų)",
            'labute_asa': "Labute approximate surface area (Ų)",
            'num_valence_electrons': "number of valence electrons",
            'num_radical_electrons': "number of radical electrons",
            'fraction_csp3': "fraction of sp3 carbons",
            'bertz_complexity': "Bertz complexity index",
            'net_charge': "net molecular charge",
            'num_saturated_rings': "number of saturated rings",
            'num_aliphatic_rings': "number of aliphatic rings",
            'num_aromatic_rings': "number of aromatic rings",
            'lipinski_hbd': "Lipinski hydrogen bond donors",
            'lipinski_hba': "Lipinski hydrogen bond acceptors",
            'lipinski_rotatable_bonds': "Lipinski rotatable bonds",
            'lipinski_num_het_atoms': "Lipinski heteroatom count",
            'lipinski_heavy_atom_count': "Lipinski heavy atom count",
            'lipinski_ring_count': "Lipinski ring count",
        },
        
        'fragments': {
            'fr_Al_COO': "aliphatic carboxylic acid groups",
            'fr_Al_OH': "aliphatic hydroxyl groups",
            'fr_Al_OH_noTert': "aliphatic hydroxyl groups (excluding tertiary)",
            'fr_ArN': "aromatic N atoms",
            'fr_Ar_COO': "aromatic carboxylic acid groups",
            'fr_Ar_N': "aromatic nitrogen atoms",
            'fr_Ar_NH': "aromatic NH groups",
            'fr_Ar_OH': "aromatic hydroxyl groups",
            'fr_COO': "carboxylic acid groups",
            'fr_COO2': "carboxylic acid ester groups",
            'fr_C_O': "carbonyl O groups",
            'fr_C_O_noCOO': "carbonyl O groups (excluding COOH)",
            'fr_C_S': "thiocarbonyl groups",
            'fr_HOCCN': "C(OH)CCN groups",
            'fr_Imine': "imine groups",
            'fr_NH0': "tertiary amines",
            'fr_NH1': "secondary amines",
            'fr_NH2': "primary amines",
            'fr_N_O': "nitroso groups",
            'fr_Ndealkylation1': "sites for N-dealkylation 1",
            'fr_Ndealkylation2': "sites for N-dealkylation 2",
            'fr_Nhpyrrole': "H-pyrrole groups",
            'fr_SH': "thiol groups",
            'fr_aldehyde': "aldehyde groups",
            'fr_alkyl_carbamate': "alkyl carbamate groups",
            'fr_alkyl_halide': "alkyl halide groups",
            'fr_allylic_oxid': "allylic oxidation sites",
            'fr_amide': "amide groups",
            'fr_amidine': "amidine groups",
            'fr_aniline': "aniline groups",
            'fr_aryl_methyl': "aryl methyl groups",
            'fr_azide': "azide groups",
            'fr_azo': "azo groups",
            'fr_barbitur': "barbiturate groups",
            'fr_benzene': "benzene rings",
            'fr_benzodiazepine': "benzodiazepine groups",
            'fr_bicyclic': "bicyclic structures",
            'fr_diazo': "diazo groups",
            'fr_dihydropyridine': "dihydropyridine groups",
            'fr_epoxide': "epoxide groups",
            'fr_ester': "ester groups",
            'fr_ether': "ether groups",
            'fr_furan': "furan rings",
            'fr_guanido': "guanidine groups",
            'fr_halogen': "halogen atoms",
            'fr_hdrzine': "hydrazine groups",
            'fr_hdrzone': "hydrazone groups",
            'fr_imidazole': "imidazole rings",
            'fr_imide': "imide groups",
            'fr_isocyan': "isocyanate groups",
            'fr_isothiocyan': "isothiocyanate groups",
            'fr_ketone': "ketone groups",
            'fr_ketone_Topliss': "ketone groups (Topliss definition)",
            'fr_lactam': "lactam groups",
            'fr_lactone': "lactone groups",
            'fr_methoxy': "methoxy groups",
            'fr_morpholine': "morpholine rings",
            'fr_nitrile': "nitrile groups",
            'fr_nitro': "nitro groups",
            'fr_nitro_arom': "aromatic nitro groups",
            'fr_nitro_arom_nonortho': "non-ortho aromatic nitro groups",
            'fr_nitroso': "nitroso groups",
            'fr_oxazole': "oxazole rings",
            'fr_oxime': "oxime groups",
            'fr_para_hydroxylation': "para-hydroxylation sites",
            'fr_phenol': "phenol groups",
            'fr_phenol_noOrthoHbond': "phenol groups (no ortho H-bond)",
            'fr_phos_acid': "phosphoric acid groups",
            'fr_phos_ester': "phosphoric ester groups",
            'fr_piperdine': "piperidine rings",
            'fr_piperzine': "piperazine rings",
            'fr_priamide': "primary amide groups",
            'fr_prisulfonamd': "primary sulfonamide groups",
            'fr_pyridine': "pyridine rings",
            'fr_quatN': "quaternary nitrogen atoms",
            'fr_sulfide': "sulfide groups",
            'fr_sulfonamd': "sulfonamide groups",
            'fr_sulfone': "sulfone groups",
            'fr_term_acetylene': "terminal acetylene groups",
            'fr_tetrazole': "tetrazole rings",
            'fr_thiazole': "thiazole rings",
            'fr_thiocyan': "thiocyanate groups",
            'fr_thiophene': "thiophene rings",
            'fr_unbrch_alkane': "unbranched alkane groups",
            'fr_urea': "urea groups",
        },
        
        'stereochemistry': {
            'num_unspecified_atom_stereo': "number of unspecified stereocenters",
            'num_stereo_centers': "number of stereocenters",
            'has_chiral_centers': "has chiral centers",
        },
        
        'graph_properties': {
            'balaban_j': "Balaban J index",
            'bertz_ct': "Bertz complexity index",
            'chi0': "Chi0 connectivity index",
            'chi0n': "Chi0n connectivity index",
            'chi0v': "Chi0v connectivity index",
            'chi1': "Chi1 connectivity index",
            'chi1n': "Chi1n connectivity index",
            'chi1v': "Chi1v connectivity index",
            'chi2n': "Chi2n connectivity index",
            'chi2v': "Chi2v connectivity index",
            'chi3n': "Chi3n connectivity index",
            'chi3v': "Chi3v connectivity index",
            'chi4n': "Chi4n connectivity index",
            'chi4v': "Chi4v connectivity index",
            'hall_kier_alpha': "Hall-Kier alpha index",
            'kappa1': "Kappa1 shape index",
            'kappa2': "Kappa2 shape index",
            'kappa3': "Kappa3 shape index",
        },
        
        'scaffold': {
            'has_scaffold': "has a defined molecular scaffold",
        },
        
        'fingerprints': {
            'morgan_fp_bit_count': "Morgan fingerprint bit count",
        },
    }
    
    # Element symbol to name mapping
    element_names = {
        'H': 'hydrogen', 'C': 'carbon', 'N': 'nitrogen', 'O': 'oxygen',
        'F': 'fluorine', 'P': 'phosphorus', 'S': 'sulfur', 'Cl': 'chlorine',
        'Br': 'bromine', 'I': 'iodine', 'B': 'boron', 'Si': 'silicon',
        'Se': 'selenium', 'Te': 'tellurium', 'As': 'arsenic', 'Al': 'aluminum',
        'Mg': 'magnesium', 'Ca': 'calcium', 'Fe': 'iron', 'Zn': 'zinc',
        'Cu': 'copper', 'Mn': 'manganese', 'Co': 'cobalt', 'Ni': 'nickel',
        'Ag': 'silver', 'Au': 'gold', 'Hg': 'mercury', 'Tl': 'thallium',
        'Pb': 'lead', 'Bi': 'bismuth', 'Na': 'sodium', 'K': 'potassium',
        'Li': 'lithium', 'Rb': 'rubidium', 'Cs': 'cesium', 'Sr': 'strontium',
        'Ba': 'barium', 'Cr': 'chromium', 'Mo': 'molybdenum', 'W': 'tungsten',
        'V': 'vanadium', 'Nb': 'niobium', 'Ta': 'tantalum', 'Ti': 'titanium',
        'Zr': 'zirconium', 'Hf': 'hafnium', 'Sc': 'scandium', 'Y': 'yttrium',
        'La': 'lanthanum', 'Ce': 'cerium', 'Pr': 'praseodymium', 'Nd': 'neodymium',
        'Pm': 'promethium', 'Sm': 'samarium', 'Eu': 'europium', 'Gd': 'gadolinium',
        'Tb': 'terbium', 'Dy': 'dysprosium', 'Ho': 'holmium', 'Er': 'erbium',
        'Tm': 'thulium', 'Yb': 'ytterbium', 'Lu': 'lutetium', 'Ac': 'actinium',
        'Th': 'thorium', 'Pa': 'protactinium', 'U': 'uranium', 'Np': 'neptunium',
        'Pu': 'plutonium', 'Am': 'americium', 'Cm': 'curium', 'Bk': 'berkelium',
        'Cf': 'californium', 'Es': 'einsteinium', 'Fm': 'fermium', 'Md': 'mendelevium',
        'No': 'nobelium', 'Lr': 'lawrencium', 'He': 'helium', 'Ne': 'neon',
        'Ar': 'argon', 'Kr': 'krypton', 'Xe': 'xenon', 'Rn': 'radon',
        'Ga': 'gallium', 'Ge': 'germanium', 'Sn': 'tin', 'Sb': 'antimony',
        'Po': 'polonium', 'At': 'astatine'
    }
    
    return prompts, element_names


def combine_features_with_prompts(features):
    """
    Combine extracted features with their prompts and values.
    
    Parameters:
    - features (dict): Dictionary of molecular features from extract_all_molecular_features
    
    Returns:
    - dict: Dictionary with feature paths as keys and (prompt, value) tuples as values
    """
    prompts, element_names = get_feature_prompts()
    combined = {}
    
    # Features that directly reveal molecular structure and should be excluded from prompts
    excluded_features = {
        'molecular_formula', 'smiles', 'canonical_smiles', 
        'murcko_scaffold', 'murcko_framework'
    }
    
    def flatten_dict(d, parent_key='', prompts_dict=None):
        """Recursively flatten nested dictionary and combine with prompts."""
        if not isinstance(d, dict):
            return
            
        for k, v in d.items():
            new_key = f"{parent_key}.{k}" if parent_key else k
            
            # Skip features that would reveal the molecular structure
            if k in excluded_features:
                continue
                
            if isinstance(v, dict) and k != 'atom_composition':
                if prompts_dict and k in prompts_dict:
                    flatten_dict(v, new_key, prompts_dict[k])
                else:
                    flatten_dict(v, new_key, None)
            elif isinstance(v, list):
                if k == 'detailed_bonds' or k == 'atoms':
                    continue
                elif k == 'ring_sizes':
                    if prompts_dict and k in prompts_dict:
                        prompt = prompts_dict[k]
                    else:
                        prompt = f"ring sizes"
                    combined[new_key] = (prompt, f"{len(v)} rings of sizes {v}" if v else "no rings")
                else:
                    if prompts_dict and k in prompts_dict:
                        prompt = prompts_dict[k]
                    else:
                        prompt = f"number of {k}"
                    combined[new_key] = (prompt, len(v))
            else:
                # Get the prompt for primitive values
                if parent_key == 'atom_composition':
                    element_name = element_names.get(k, k.lower())
                    prompt = f"number of {element_name} atoms"
                    combined[new_key] = (prompt, v)
                elif prompts_dict and k in prompts_dict:
                    prompt = prompts_dict[k]
                    combined[new_key] = (prompt, v)
                else:
                    # Default prompt
                    combined[new_key] = (k.replace('_', ' '), v)
    
    for category, values in features.items():
        if category in prompts:
            flatten_dict(values, category, prompts[category])
        else:
            flatten_dict(values, category, None)
    
    return combined


def get_all_available_prompts():
    """
    Get a complete list of all available feature prompts.
    
    Returns:
    - list: List of tuples (feature_path, prompt_text)
    """
    prompts, element_names = get_feature_prompts()
    all_prompts = []
    
    def collect_prompts(d, parent_key=''):
        for k, v in d.items():
            new_key = f"{parent_key}.{k}" if parent_key else k
            
            if isinstance(v, dict):
                collect_prompts(v, new_key)
            else:
                all_prompts.append((new_key, v))
    
    collect_prompts(prompts)
    
    # Add common element prompts
    for symbol, name in element_names.items():
        if symbol in ['C', 'H', 'O', 'N', 'S', 'P', 'F', 'Cl', 'Br', 'I']:
            all_prompts.append((f'atom_composition.{symbol}', f'number of {name} atoms'))
    
    return sorted(all_prompts)


def build_prompt_from_features(features, feature_ratio=0.7, seed=None):
    """
    Build a prompt from extracted molecular features.
    
    Parameters:
    - features (dict): Dictionary of molecular features from extract_all_molecular_features
    - feature_ratio (float): Ratio of features to include (0.0 to 1.0)
    - seed (int): Random seed for reproducibility
    
    Returns:
    - str: Generated prompt
    """
    if seed is not None:
        random.seed(seed)
    
    combined = combine_features_with_prompts(features)
    
    simple_features = []
    for key, (prompt, value) in combined.items():
        if not isinstance(value, (list, dict)) and value is not None:
            if not any(skip in key for skip in ['detailed_bonds', 'atoms', 'chiral_centers']):
                simple_features.append((key, prompt, value))
    
    num_features = max(1, int(len(simple_features) * feature_ratio))
    selected = random.sample(simple_features, num_features)
    
    selected.sort(key=lambda x: x[0])
    
    # Build the prompt
    prompt_parts = []
    for key, prompt, value in selected:
        if isinstance(value, float):
            prompt_parts.append(f"{prompt} of {value:.2f}")
        elif isinstance(value, int):
            prompt_parts.append(f"{prompt} of {value}")
        else:
            prompt_parts.append(f"{prompt} is {value}")
    
    # Natural sentence
    if len(prompt_parts) == 1:
        return f"A molecule with {prompt_parts[0]}."
    else:
        return f"A molecule with {', '.join(prompt_parts[:-1])}, and {prompt_parts[-1]}."


def generate_molecular_prompt(smiles, feature_ratio=0.7, seed=None):
    """
    Generate a molecular prompt from a SMILES string.
    
    Parameters:
    - smiles (str): SMILES formula of the molecule
    - feature_ratio (float): Ratio of features to include (0.0 to 1.0)
    - seed (int): Random seed for reproducibility (None for random behavior)
    
    Returns:
    - str: Generated prompt describing molecular features, or error message
    """
    features = extract_all_molecular_features(smiles)
    
    # Check if SMILES was valid
    if "error" in features:
        return f"Error: {features['error']}"
    
    # Generate prompt from features
    prompt = build_prompt_from_features(features, feature_ratio=feature_ratio, seed=seed)
    
    return prompt


def process_multiple_smiles(smiles_list, feature_ratio=0.7, seed=None):
    """
    Process multiple SMILES and generate prompts for each.
    
    Parameters:
    - smiles_list (list): List of SMILES strings
    - feature_ratio (float): Ratio of features to include (0.0 to 1.0)
    - seed (int): Random seed for reproducibility (None for random behavior)
    
    Returns:
    - list: List of tuples (smiles, prompt)
    """
    results = []
    
    for smiles in smiles_list:
        prompt = generate_molecular_prompt(smiles, feature_ratio=feature_ratio, seed=seed)
        results.append((smiles, prompt))
    
    return results


if __name__ == "__main__":
    examples = [
        # "CCO",
        # "CC(=O)O", 
        # "c1ccccc1",
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        # "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    ]
    
    print("Generating molecular prompts:\n")
    
    test_smiles = "FC(C=1C=C2C(=CC=1)NCC21CCOCC1)(F)F"
    print(f"Single SMILES test with random behavior:")
    print(f"SMILES: {test_smiles}")
    
    for i in range(3):
        prompt = generate_molecular_prompt(test_smiles, feature_ratio=0.1)  # No seed = random
        print(f"Random prompt {i+1}: {prompt}")
    
    