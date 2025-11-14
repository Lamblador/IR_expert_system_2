"""
Основной скрипт для подготовки датасета
Объединяет обработку спектров, разметку классов и сохранение
"""

import os
import sys
import glob
import pandas as pd
import numpy as np
from tqdm import tqdm
import pickle
from pathlib import Path

# Добавление корневой директории проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.data_preparation.process_spectra import (
    process_spectrum_file,
    read_jcamp_file
)
from scripts.data_preparation.label_classes import label_all_classes


def read_dataset_from_pickle(dataset_name='dataset4', base_path='data/datasets'):
    """
    Чтение датасета из pickle файлов
    
    Args:
        dataset_name: название папки с датасетом
        base_path: базовый путь к датасетам
        
    Returns:
        DataFrame: объединенный датасет
    """
    # Преобразование относительного пути в абсолютный
    if not os.path.isabs(base_path):
        base_path = os.path.join(project_root, base_path)
    
    dataset_path = os.path.join(base_path, dataset_name)
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")
    
    df_list = []
    files = glob.glob(os.path.join(dataset_path, '*.pkl'))
    
    print(f"Reading {len(files)} pickle files...")
    for file in tqdm(files):
        try:
            df = pd.read_pickle(file)
            df_list.append(df)
        except Exception as e:
            print(f"Error reading {file}: {e}")
    
    if not df_list:
        raise ValueError(f"No valid pickle files found in {dataset_path}")
    
    result = pd.concat(df_list, ignore_index=True)
    print(f"Dataset loaded: {len(result)} samples")
    return result


def prepare_full_dataset(
    dataset_name='dataset4',
    labels_csv_path='data/nist_ir_spectra_list_with_72_bonds.csv',
    output_path=None,
    borders=[500, 4100],
    deltax=2
):
    """
    Полная подготовка датасета: загрузка, обработка, разметка
    
    Args:
        dataset_name: название папки с датасетом
        labels_csv_path: путь к CSV с метками
        output_path: путь для сохранения подготовленного датасета (если None, сохраняется в Downloads)
        borders: границы обработки спектров
        deltax: шаг интерполяции
        
    Returns:
        DataFrame: подготовленный датасет
    """
    # Определение пути для сохранения
    if output_path is None:
        # Сохранение в папку загрузки пользователя
        # Для Windows используем стандартный путь к папке загрузки
        if os.name == 'nt':  # Windows
            # Пробуем найти папку загрузки через переменные окружения
            downloads_path = os.path.join(os.path.expanduser('~'), 'Downloads')
            # Альтернативный путь для русской локализации
            if not os.path.exists(downloads_path):
                downloads_path = os.path.join(os.path.expanduser('~'), 'Загрузки')
        else:  # Linux/Mac
            downloads_path = os.path.join(os.path.expanduser('~'), 'Downloads')
        
        output_path = os.path.join(downloads_path, 'prepared_ir_dataset.pkl')
        print(f"Output path not specified, using default: {output_path}")
    
    # Преобразование относительных путей в абсолютные относительно корня проекта
    if not os.path.isabs(labels_csv_path):
        labels_csv_path = os.path.join(project_root, labels_csv_path)
    
    # Загрузка датасета
    print("Loading dataset...")
    dataset_df = read_dataset_from_pickle(dataset_name)
    
    # Загрузка меток
    print("Loading labels...")
    if not os.path.exists(labels_csv_path):
        raise FileNotFoundError(f"Labels file not found: {labels_csv_path}")
    labels_df = pd.read_csv(labels_csv_path)
    labels_df = labels_df.set_index("CAS")
    
    # Объединение
    print("Joining datasets...")
    dataset_labeled = labels_df.join(dataset_df, how='inner')
    
    # Удаление записей с отсутствующими данными
    print("Cleaning dataset...")
    dataset_labeled = dataset_labeled.dropna(subset=['x1', 'y1', 'y_peak'])
    
    print(f"Final dataset size: {len(dataset_labeled)} samples")
    
    # Создание директории для сохранения, если нужно
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created directory: {output_dir}")
    
    # Сохранение
    print(f"Saving to {output_path}...")
    if output_path.endswith('.pkl'):
        dataset_labeled.to_pickle(output_path)
    else:
        dataset_labeled.to_csv(output_path, index=True)
    
    print(f"Dataset successfully saved to: {output_path}")
    return dataset_labeled


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare IR spectra dataset')
    parser.add_argument('--dataset', type=str, default='dataset4', 
                       help='Dataset folder name')
    parser.add_argument('--labels', type=str, 
                       default='data/nist_ir_spectra_list_with_72_bonds.csv',
                       help='Path to labels CSV')
    parser.add_argument('--output', type=str, 
                       default=None,
                       help='Output path (default: ~/Downloads/prepared_ir_dataset.pkl)')
    parser.add_argument('--borders', type=int, nargs=2, default=[500, 4100],
                       help='Spectrum borders [low, high]')
    parser.add_argument('--deltax', type=int, default=2,
                       help='Interpolation step')
    
    args = parser.parse_args()
    
    prepare_full_dataset(
        dataset_name=args.dataset,
        labels_csv_path=args.labels,
        output_path=args.output,
        borders=args.borders,
        deltax=args.deltax
    )

