"""
Создание полного списка меток для nist_ir_spectra_list_full_additional.csv
Вычисление меток 17 и 72 классов для всех соединений
"""

import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path

# Добавление корневой директории проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.smarts_patterns import (
    identify_functional_groups_17,
    identify_bond_types_72,
    FUNC_GROUP_SMARTS_17,
    BONDS_TYPES_SMARTS_72
)


def create_full_labels(
    input_csv_path='data/nist_ir_spectra_list_full_additional.csv',
    output_csv_path='data/nist_ir_spectra_list_full_additional_labeled.csv'
):
    """
    Создание полного списка меток для всех соединений в CSV
    
    Args:
        input_csv_path: путь к входному CSV файлу
        output_csv_path: путь для сохранения результата
    """
    # Преобразование относительных путей в абсолютные
    if not os.path.isabs(input_csv_path):
        input_csv_path = os.path.join(project_root, input_csv_path)
    if not os.path.isabs(output_csv_path):
        output_csv_path = os.path.join(project_root, output_csv_path)
    
    print(f"Loading CSV from {input_csv_path}...")
    df = pd.read_csv(input_csv_path)
    
    # Переименование первой колонки в CAS, если она называется 'Unnamed: 0'
    if 'Unnamed: 0' in df.columns:
        df = df.rename(columns={'Unnamed: 0': 'CAS'})
    elif df.columns[0] not in ['CAS', 'SMILES', 'InChi']:
        # Если первая колонка не имеет названия, переименовываем её
        df.columns.values[0] = 'CAS'
    
    print(f"Loaded {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    
    # Проверка наличия необходимых колонок
    if 'InChi' not in df.columns:
        raise ValueError("CSV file must contain 'InChi' column!")
    if 'CAS' not in df.columns:
        raise ValueError("CSV file must contain 'CAS' column!")
    
    # Подсчет валидных InChi
    valid_inchi_count = df['InChi'].notna().sum()
    print(f"Valid InChi: {valid_inchi_count} out of {len(df)}")
    
    # Создание DataFrame для меток 17 классов
    print("\nLabeling 17 functional groups...")
    class_17_names = list(FUNC_GROUP_SMARTS_17.keys())
    labels_17_df = pd.DataFrame(index=df.index, columns=class_17_names, dtype=int)
    
    # Создание DataFrame для меток 72 классов
    print("Labeling 72 bond types...")
    class_72_names = list(BONDS_TYPES_SMARTS_72.keys())
    labels_72_df = pd.DataFrame(index=df.index, columns=class_72_names, dtype=int)
    
    # Обработка каждой строки
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing molecules"):
        inchi = row.get('InChi')
        
        if pd.notna(inchi) and inchi:
            # Метки 17 классов
            labels_17 = identify_functional_groups_17(inchi)
            if labels_17 is not None:
                labels_17_df.iloc[idx] = labels_17
            else:
                labels_17_df.iloc[idx] = [0] * 17
            
            # Метки 72 классов
            labels_72 = identify_bond_types_72(inchi)
            if labels_72 is not None:
                labels_72_df.iloc[idx] = labels_72
            else:
                labels_72_df.iloc[idx] = [0] * 72
        else:
            # Если InChi отсутствует, заполняем нулями
            labels_17_df.iloc[idx] = [0] * 17
            labels_72_df.iloc[idx] = [0] * 72
    
    # Объединение всех данных
    print("\nCombining data...")
    result_df = pd.concat([df, labels_17_df, labels_72_df], axis=1)
    
    # Статистика
    print("\nStatistics:")
    print(f"Total samples: {len(result_df)}")
    print(f"Samples with valid InChi: {valid_inchi_count}")
    
    # Статистика по 17 классам
    print("\n17 classes statistics:")
    for class_name in class_17_names:
        count = labels_17_df[class_name].sum()
        percentage = (count / len(result_df)) * 100
        print(f"  {class_name}: {count} ({percentage:.2f}%)")
    
    # Статистика по 72 классам (топ-10)
    print("\n72 classes statistics (top 10 by frequency):")
    class_72_counts = labels_72_df.sum().sort_values(ascending=False)
    for class_name, count in class_72_counts.head(10).items():
        percentage = (count / len(result_df)) * 100
        # Замена Unicode символов для совместимости с Windows консолью
        safe_name = class_name.replace('─', '-').replace('═', '=').replace('─', '-')
        print(f"  {safe_name}: {count} ({percentage:.2f}%)")
    
    # Сохранение
    print(f"\nSaving to {output_csv_path}...")
    output_dir = os.path.dirname(output_csv_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    result_df.to_csv(output_csv_path, index=False)
    print(f"Saved {len(result_df)} samples with {len(result_df.columns)} columns")
    
    return result_df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create full labels for NIST IR spectra list')
    parser.add_argument('--input', type=str, 
                       default='data/nist_ir_spectra_list_full_additional.csv',
                       help='Input CSV file path')
    parser.add_argument('--output', type=str,
                       default='data/nist_ir_spectra_list_full_additional_labeled.csv',
                       help='Output CSV file path')
    
    args = parser.parse_args()
    
    create_full_labels(
        input_csv_path=args.input,
        output_csv_path=args.output
    )

