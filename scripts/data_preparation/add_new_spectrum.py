"""
Добавление новых спектров в датасет
Поддержка CSV и ASC форматов, веществ без CAS номера
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Добавление корневой директории в путь
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

try:
    import cirpy
except ImportError:
    cirpy = None

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from scripts.data_preparation.process_spectra import process_spectrum_file
from scripts.utils.smarts_patterns import (
    identify_functional_groups_17,
    identify_bond_types_72
)


def smiles_to_inchi(smiles):
    """
    Конвертация SMILES в InChI
    
    Args:
        smiles: SMILES строка
        
    Returns:
        str: InChI строка или None
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        inchi = Chem.MolToInchi(mol)
        return inchi
    except:
        return None


def get_molecular_info(smiles=None, inchi=None, cas=None):
    """
    Получение молекулярной информации из SMILES, InChI или CAS
    
    Args:
        smiles: SMILES строка (опционально)
        inchi: InChI строка (опционально)
        cas: CAS номер (опционально)
        
    Returns:
        dict: словарь с молекулярной информацией
    """
    result = {
        'SMILES': None,
        'InChi': None,
        'CAS': cas,
        'Name': None,
        'Formula': None
    }
    
    # Если есть CAS, получаем SMILES и InChI
    if cas and cirpy is not None:
        try:
            smiles_from_cas = cirpy.resolve(cas, 'smiles')
            inchi_from_cas = cirpy.resolve(cas, 'inchi')
            if smiles_from_cas:
                result['SMILES'] = smiles_from_cas
            if inchi_from_cas:
                result['InChi'] = inchi_from_cas
        except:
            pass
    
    # Если есть SMILES, получаем InChI
    if smiles and not result['InChi']:
        result['SMILES'] = smiles
        result['InChi'] = smiles_to_inchi(smiles)
    
    # Если есть InChI, получаем SMILES
    if inchi and not result['SMILES']:
        result['InChi'] = inchi
        try:
            mol = Chem.MolFromInchi(inchi)
            if mol:
                result['SMILES'] = Chem.MolToSmiles(mol)
        except:
            pass
    
    # Получение формулы из InChI или SMILES
    if not result['Formula']:
        if result['InChi']:
            try:
                mol = Chem.MolFromInchi(result['InChi'])
                if mol:
                    result['Formula'] = rdMolDescriptors.CalcMolFormula(mol)
            except:
                pass
        
        # Если не удалось получить из InChI, пробуем SMILES
        if not result['Formula'] and result['SMILES']:
            try:
                mol = Chem.MolFromSmiles(result['SMILES'])
                if mol:
                    result['Formula'] = rdMolDescriptors.CalcMolFormula(mol)
            except:
                pass
    
    return result


def add_spectrum_to_dataset(
    spectrum_file,
    output_dataset_path,
    smiles=None,
    inchi=None,
    cas=None,
    name=None,
    borders=[500, 4100],
    deltax=2
):
    """
    Добавление нового спектра в датасет
    
    Args:
        spectrum_file: путь к файлу спектра (CSV или ASC)
        output_dataset_path: путь к файлу датасета для сохранения
        smiles: SMILES строка (если нет CAS)
        inchi: InChI строка (если нет CAS)
        cas: CAS номер (опционально)
        name: название соединения (опционально)
        borders: границы обработки спектра
        deltax: шаг интерполяции
        
    Returns:
        bool: True если успешно добавлено
    """
    # Обработка спектра
    print(f"Processing spectrum from {spectrum_file}...")
    spectrum_data = process_spectrum_file(
        spectrum_file,
        borders=borders,
        deltax=deltax,
        save_raw=True
    )
    
    if spectrum_data is None:
        print("Error: Failed to process spectrum")
        return False
    
    # Получение молекулярной информации
    print("Getting molecular information...")
    mol_info = get_molecular_info(smiles=smiles, inchi=inchi, cas=cas)
    
    if mol_info['InChi'] is None:
        print("Warning: Could not determine InChI. Labeling will be skipped.")
        mol_info['InChi'] = ''
    
    if name:
        mol_info['Name'] = name
    
    # Разметка классов
    print("Labeling classes...")
    if mol_info['InChi']:
        labels_17 = identify_functional_groups_17(mol_info['InChi'])
        labels_72 = identify_bond_types_72(mol_info['InChi'])
    else:
        labels_17 = [0] * 17
        labels_72 = [0] * 72
    
    # Создание записи для датасета
    from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17, BONDS_TYPES_SMARTS_72
    
    new_row = {
        'CAS': mol_info['CAS'] if mol_info['CAS'] else f"NEW_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}",
        'Name': mol_info['Name'] if mol_info['Name'] else 'Unknown',
        'Formula': mol_info['Formula'] if mol_info['Formula'] else '',
        'SMILES': mol_info['SMILES'] if mol_info['SMILES'] else '',
        'InChi': mol_info['InChi'] if mol_info['InChi'] else '',
        'x': spectrum_data['x_raw'],
        'y': spectrum_data['y_raw'],
        'x1': spectrum_data['x_processed'],
        'y1': spectrum_data['y_processed'],
        'y_peak': spectrum_data['peak_mask'],
        'x_peak': spectrum_data['peak_indices']
    }
    
    # Добавление меток 17 классов
    for i, class_name in enumerate(FUNC_GROUP_SMARTS_17.keys()):
        new_row[class_name] = labels_17[i] if labels_17 else 0
    
    # Добавление меток 72 классов
    for i, class_name in enumerate(BONDS_TYPES_SMARTS_72.keys()):
        new_row[class_name] = labels_72[i] if labels_72 else 0
    
    # Загрузка существующего датасета или создание нового
    if os.path.exists(output_dataset_path):
        try:
            # Попытка загрузить как pickle
            dataset_df = pd.read_pickle(output_dataset_path)
        except:
            try:
                # Попытка загрузить как CSV
                dataset_df = pd.read_csv(output_dataset_path)
            except:
                print("Error: Could not load existing dataset. Creating new one.")
                dataset_df = pd.DataFrame()
    else:
        dataset_df = pd.DataFrame()
    
    # Добавление новой строки
    new_row_df = pd.DataFrame([new_row])
    if len(dataset_df) > 0:
        dataset_df = pd.concat([dataset_df, new_row_df], ignore_index=True)
    else:
        dataset_df = new_row_df
    
    # Сохранение
    print(f"Saving dataset to {output_dataset_path}...")
    if output_dataset_path.endswith('.pkl'):
        dataset_df.to_pickle(output_dataset_path)
    else:
        dataset_df.to_csv(output_dataset_path, index=False)
    
    print("Spectrum added successfully!")
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Add new spectrum to dataset')
    parser.add_argument('spectrum_file', type=str, help='Path to spectrum file (CSV or ASC)')
    parser.add_argument('--output', type=str, required=True, help='Path to output dataset file')
    parser.add_argument('--smiles', type=str, help='SMILES string (if no CAS)')
    parser.add_argument('--inchi', type=str, help='InChI string (if no CAS)')
    parser.add_argument('--cas', type=str, help='CAS number')
    parser.add_argument('--name', type=str, help='Compound name')
    parser.add_argument('--borders', type=int, nargs=2, default=[500, 4100], 
                       help='Spectrum borders [low, high]')
    parser.add_argument('--deltax', type=int, default=2, help='Interpolation step')
    
    args = parser.parse_args()
    
    add_spectrum_to_dataset(
        args.spectrum_file,
        args.output,
        smiles=args.smiles,
        inchi=args.inchi,
        cas=args.cas,
        name=args.name,
        borders=args.borders,
        deltax=args.deltax
    )

