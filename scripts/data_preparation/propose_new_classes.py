"""
Предложение новых классов на основе уникальных триад атомов
"""

import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm
import json


def extract_atom_triads(mol):
    """
    Извлечение всех уникальных триад атомов (включая водороды) из молекулы
    
    Args:
        mol: RDKit молекула
        
    Returns:
        list: список триад в формате (atom1_symbol, atom2_symbol, atom3_symbol)
    """
    triads = set()
    
    if mol is None:
        return []
    
    # Получение всех атомов с их символами
    atoms = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(mol.GetNumAtoms())]
    
    # Получение всех связей
    bonds = []
    for bond in mol.GetBonds():
        bonds.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    
    # Поиск триад через связи
    for i in range(len(atoms)):
        atom_i = atoms[i]
        neighbors_i = [bonds[j][1] if bonds[j][0] == i else bonds[j][0] 
                      for j in range(len(bonds)) if i in bonds[j]]
        
        for neighbor_idx in neighbors_i:
            atom_j = atoms[neighbor_idx]
            neighbors_j = [bonds[k][1] if bonds[k][0] == neighbor_idx else bonds[k][0]
                          for k in range(len(bonds)) if neighbor_idx in bonds[k]]
            
            for neighbor2_idx in neighbors_j:
                if neighbor2_idx != i:
                    atom_k = atoms[neighbor2_idx]
                    # Создание триады (сортировка для уникальности)
                    triad = tuple(sorted([atom_i, atom_j, atom_k]))
                    triads.add(triad)
    
    # Добавление триад с водородами (через явные связи)
    for atom in mol.GetAtoms():
        atom_symbol = atom.GetSymbol()
        num_h = atom.GetTotalNumHs()
        if num_h > 0:
            # Триады с водородом
            neighbors = [atoms[n.GetIdx()] for n in atom.GetNeighbors()]
            for neighbor in neighbors:
                triad = tuple(sorted([atom_symbol, 'H', neighbor]))
                triads.add(triad)
    
    return list(triads)


def extract_triads_from_dataset(dataset_path, sample_size=None):
    """
    Извлечение всех триад из датасета
    
    Args:
        dataset_path: путь к датасету
        sample_size: размер выборки (None для всего датасета)
        
    Returns:
        Counter: счетчик триад с частотами
    """
    print("Loading dataset...")
    if dataset_path.endswith('.pkl'):
        df = pd.read_pickle(dataset_path)
    else:
        df = pd.read_csv(dataset_path)
    
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
    
    all_triads = []
    
    print("Extracting triads from molecules...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        inchi = row.get('InChi')
        if pd.isna(inchi):
            continue
        
        try:
            mol = Chem.MolFromInchi(str(inchi), treatWarningAsError=True)
            if mol is not None:
                triads = extract_atom_triads(mol)
                all_triads.extend(triads)
        except:
            continue
    
    triad_counter = Counter(all_triads)
    return triad_counter


def create_smarts_for_triad(triad):
    """
    Создание SMARTS паттерна для триады атомов
    
    Args:
        triad: кортеж из трех символов атомов
        
    Returns:
        str: SMARTS паттерн или None
    """
    atom1, atom2, atom3 = triad
    
    # Простой паттерн для триады
    # Можно улучшить, учитывая типы связей
    try:
        # Базовый паттерн: атом1-атом2-атом3
        smarts = f'[{atom1}]-[{atom2}]-[{atom3}]'
        
        # Проверка валидности
        mol = Chem.MolFromSmarts(smarts)
        if mol is not None:
            return smarts
    except:
        pass
    
    return None


def propose_new_classes(
    dataset_path,
    min_frequency=100,
    output_dir='data/analysis',
    sample_size=None
):
    """
    Предложение новых классов на основе триад атомов
    
    Args:
        dataset_path: путь к датасету
        min_frequency: минимальная частота встречаемости триады
        output_dir: директория для сохранения результатов
        sample_size: размер выборки для анализа
        
    Returns:
        dict: результаты анализа
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Извлечение триад
    triad_counter = extract_triads_from_dataset(dataset_path, sample_size=sample_size)
    
    print(f"Found {len(triad_counter)} unique triads")
    
    # Фильтрация по частоте
    frequent_triads = {
        triad: count for triad, count in triad_counter.items()
        if count >= min_frequency
    }
    
    print(f"Found {len(frequent_triads)} triads with frequency >= {min_frequency}")
    
    # Создание SMARTS паттернов
    triad_smarts = {}
    valid_triads = []
    
    print("Creating SMARTS patterns...")
    for triad, count in tqdm(sorted(frequent_triads.items(), key=lambda x: x[1], reverse=True)):
        smarts = create_smarts_for_triad(triad)
        if smarts:
            triad_smarts[triad] = {
                'smarts': smarts,
                'frequency': count,
                'description': f"{triad[0]}-{triad[1]}-{triad[2]}"
            }
            valid_triads.append(triad)
    
    # Группировка по типам триад
    triad_groups = defaultdict(list)
    for triad in valid_triads:
        # Группировка по наличию водорода
        if 'H' in triad:
            if len([a for a in triad if a == 'H']) == 1:
                triad_groups['with_hydrogen'].append(triad)
            elif len([a for a in triad if a == 'H']) == 2:
                triad_groups['two_hydrogens'].append(triad)
        else:
            triad_groups['no_hydrogen'].append(triad)
        
        # Группировка по наличию галогенов
        halogens = ['F', 'Cl', 'Br', 'I']
        if any(h in triad for h in halogens):
            triad_groups['with_halogen'].append(triad)
        
        # Группировка по наличию металлов
        metals = ['Li', 'Na', 'K', 'Mg', 'Ca', 'Fe', 'Cu', 'Zn', 'Al', 'Ti', 'V', 'Cr', 'Mn', 'Co', 'Ni']
        if any(m in triad for m in metals):
            triad_groups['with_metal'].append(triad)
    
    # Сохранение результатов
    results = {
        'total_triads': len(triad_counter),
        'frequent_triads': len(frequent_triads),
        'valid_triads': len(valid_triads),
        'triad_smarts': triad_smarts,
        'triad_groups': {k: len(v) for k, v in triad_groups.items()}
    }
    
    # Сохранение в JSON
    with open(os.path.join(output_dir, 'proposed_triads.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Сохранение SMARTS паттернов в формате для использования
    smarts_dict = {f"{triad[0]}-{triad[1]}-{triad[2]}": data['smarts'] 
                   for triad, data in triad_smarts.items()}
    
    with open(os.path.join(output_dir, 'triad_smarts_patterns.py'), 'w', encoding='utf-8') as f:
        f.write("# SMARTS patterns for proposed triad-based classes\n")
        f.write("# Generated from dataset analysis\n\n")
        f.write("TRIAD_SMARTS_PATTERNS = {\n")
        for name, smarts in sorted(smarts_dict.items()):
            f.write(f"    '{name}': '{smarts}',\n")
        f.write("}\n")
    
    # Сохранение статистики
    with open(os.path.join(output_dir, 'triad_statistics.txt'), 'w', encoding='utf-8') as f:
        f.write("Proposed New Classes Based on Atom Triads\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total unique triads found: {len(triad_counter)}\n")
        f.write(f"Triads with frequency >= {min_frequency}: {len(frequent_triads)}\n")
        f.write(f"Valid triads with SMARTS patterns: {len(valid_triads)}\n\n")
        
        f.write("Triad Groups:\n")
        for group_name, triads in triad_groups.items():
            f.write(f"  {group_name}: {len(triads)} triads\n")
        
        f.write("\nTop 20 Most Frequent Triads:\n")
        for i, (triad, data) in enumerate(list(triad_smarts.items())[:20], 1):
            f.write(f"{i}. {data['description']}: frequency={data['frequency']}, SMARTS={data['smarts']}\n")
    
    print(f"Results saved to {output_dir}")
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Propose new classes based on atom triads')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to dataset file')
    parser.add_argument('--min_frequency', type=int, default=100,
                       help='Minimum frequency for triad to be considered')
    parser.add_argument('--output', type=str, default='data/analysis',
                       help='Output directory')
    parser.add_argument('--sample_size', type=int, default=None,
                       help='Sample size for analysis (None for full dataset)')
    
    args = parser.parse_args()
    
    propose_new_classes(
        dataset_path=args.dataset,
        min_frequency=args.min_frequency,
        output_dir=args.output,
        sample_size=args.sample_size
    )

