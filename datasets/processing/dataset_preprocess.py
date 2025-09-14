#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/3/27 16:16
# @Author  : Neroism
# @File    : dataset_preprocess.py
# @Software: PyCharm
# @Site:
# @Description: Please run this first before you do anything, this module extract smile formula from xml file first
#   and generate a 'all_data.json' file to path 'dataset/source'

import os
import json
import time
from xml.sax import parse, ContentHandler
from tqdm import tqdm


class PubChemSmilesHandler(ContentHandler):
    """SAX Content Handler for extracting SMILES from PubChem XML"""

    def __init__(self):
        ContentHandler.__init__(self)
        self.smiles_set = set()
        self.path = []  # Track XML element path
        self.is_smiles_infodata = False  # Flag for InfoData containing SMILES
        self.current_text = ""
        self.processed_count = 0
        self.last_report_time = time.time()

    def startElement(self, name, attrs):
        self.path.append(name)
        self.current_text = ""

    def characters(self, content):
        self.current_text += content

    def endElement(self, name):
        # Check if we're finishing the PC-Urn_label with value "SMILES"
        if (len(self.path) >= 4 and
                self.path[-4] == "PC-InfoData" and
                self.path[-3] == "PC-InfoData_urn" and
                self.path[-2] == "PC-Urn" and
                self.path[-1] == "PC-Urn_label" and
                self.current_text.strip() == "SMILES"):
            # We've identified a SMILES InfoData block
            self.is_smiles_infodata = True

        # Extract the SMILES value from PC-InfoData_value_sval
        elif (self.is_smiles_infodata and
              len(self.path) >= 3 and
              self.path[-3] == "PC-InfoData" and
              self.path[-2] == "PC-InfoData_value" and
              self.path[-1] == "PC-InfoData_value_sval" and
              self.current_text.strip()):
            # Add the SMILES string to our set
            self.smiles_set.add(self.current_text.strip())

        # Finished processing this InfoData block
        if name == "PC-InfoData":
            self.is_smiles_infodata = False
            self.processed_count += 1
            # Report progress every 5 seconds
            current_time = time.time()
            if current_time - self.last_report_time > 5:
                print(f"Processed {self.processed_count} InfoData blocks, found {len(self.smiles_set)} unique SMILES")
                self.last_report_time = current_time

        # Remove the current element from the path
        self.path.pop()


def extract_xml(file_path):
    """
        Process xml file downloaded from PubChem: https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Daily/2025-03-14/XML/
    :
    :return:
    """
    dataset_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(os.path.dirname(dataset_dir), '../dataset/source/all_datasets.json')

    # Load already generated dataset
    with open(dataset_dir, 'r', encoding='utf-8') as f:
        dataset = json.load(f)  # List: [{'id': x, 'smile': smile}, ...]

    print(f"Old dataset size: {len(dataset)}")
    print(f"Old dataset loaded--")

    last_id = 0 if len(dataset) == 0 else dataset[-1]['id']
    handler = PubChemSmilesHandler()

    print(f"Start extracting SMILES from {file_path}---")
    parse(file_path, handler)
    smiles_values = list(handler.smiles_set)

    # Add data
    for i, smile in enumerate(tqdm(smiles_values)):
        dataset.append({'id': i, 'smiles': smile})

    with open(dataset_dir, 'w', encoding='utf-8') as f:
        json.dump(dataset, f)

    with open(dataset_dir, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
        print(f"Old dataset size: {len(dataset)}")
        print(type(dataset))
        print(dataset[0])

if __name__ == '__main__':
    dataset_json = './dataset/source/Compound_000000001_000500000.xml'
    extract_xml(dataset_json)
