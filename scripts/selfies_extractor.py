import re
from typing import List, Optional

def extract_selfies(input_string: str) -> List[str]:
    """
    Extract SELFIES (Self-Referencing Embedded Strings) from input text.
    
    SELFIES format consists of sequences of bracketed chemical notation like [C][N][O],
    potentially separated by:
    - "." for multiple molecules
    - ">>" for chemical reactions (reactants >> products)
    
    Args:
        input_string (str): The input text containing SELFIES strings
        
    Returns:
        List[str]: List of extracted SELFIES strings
        
    Examples:
        >>> extract_selfies("Product: [C][C][Branch1][C][C][O]")
        ['[C][C][Branch1][C][C][O]']
        
        >>> extract_selfies("[C][C][O] >> [C][C][=O]")
        ['[C][C][O] >> [C][C][=O]']
        
        >>> extract_selfies("[C][C][O] . [N][H][C]")
        ['[C][C][O] . [N][H][C]']
    """
    # Regex pattern explanation:
    # (?:\[[^\]]+\])+ - One or more consecutive bracketed segments (non-capturing group)
    # (?:\s*(?:\.|>>)\s*(?:\[[^\]]+\])+)* - Optional separators (. or >>) with more brackets
    pattern = r'(?:\[[^\]]+\])+(?:\s*(?:\.|>>)\s*(?:\[[^\]]+\])+)*'
    
    # Find all SELFIES matches
    matches = re.finditer(pattern, input_string)
    selfies_strings = [match.group(0) for match in matches]
    
    return selfies_strings

def extract_first_selfies(input_string: str) -> Optional[str]:
    """
    Extract the first SELFIES string found in the input text.
    
    Args:
        input_string (str): The input text containing SELFIES strings
        
    Returns:
        Optional[str]: The first SELFIES string found, or None if no match
    """
    selfies_list = extract_selfies(input_string)
    return selfies_list[0] if selfies_list else None

def clean_selfies(selfies_string: str) -> str:
    """
    Clean a SELFIES string by removing extra whitespace while preserving separators.
    
    Args:
        selfies_string (str): Raw SELFIES string
        
    Returns:
        str: Cleaned SELFIES string
    """
    cleaned = re.sub(r'\s*\.\s*', ' . ', selfies_string)
    cleaned = re.sub(r'\s*>>\s*', ' >> ', cleaned)
    return cleaned.strip()

if __name__ == "__main__":
    test_cases = [
        "\nThe product that could potentially be produced is: [C][C][Branch1][C][C][Branch1][C][C][O][C][=Branch1][C][=O][O][C][=Branch1][C][=O][O][C][Branch1][C][C][Branch1][C][C][C][N][C][=C][C][=C][N][=C][Branch1][N][C][=C][C][=C][C][Branch1][C][Cl][=C][Ring1][#Branch1][C][=C][Branch1][C][N][C][Ring1][=C][=C][Ring2][Ring1][C]",
        "[C][C][O] >> [C][C][=O]",
        "[C][C][O] . [N][H][Branch1][C][C][C]",
        "[C][C][O] . [C][C][N] >> [C][C][N][C][C][O]",
        "Reactant A is [C][C][O] and reactant B is [C][N]. The product is [C][C][N][O].",
    ]
    
    print("SELFIES Extraction Results:")
    print("=" * 50)
    
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest {i}:")
        print(f"Input: {test[:100]}{'...' if len(test) > 100 else ''}")
        results = extract_selfies(test)
        print(f"Found {len(results)} SELFIES:")
        for j, selfies in enumerate(results, 1):
            cleaned = clean_selfies(selfies)
            print(f"  {j}: {cleaned}") 