"""
Подготовка датасета для Hugging Face
Конвертация в формат, удобный для распространения
"""

import os
import sys
import glob
import pandas as pd
import numpy as np

from tqdm import tqdm
import json
from pathlib import Path

# Добавление корневой директории проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Импорт Hugging Face datasets (опциональный)
try:
    from datasets import Dataset, DatasetDict
except ImportError:
    print("ERROR: Hugging Face 'datasets' library is not installed.")
    print("Please install it using: pip install datasets")
    sys.exit(1)

def fill_missing_smiles_inchi(df):
    """
    Заполнение отсутствующих SMILES и InChI
    
    Args:
        df: DataFrame с данными
        
    Returns:
        DataFrame: DataFrame с заполненными данными
    """
    try:
        import cirpy
    except ImportError:
        cirpy = None
    from rdkit import Chem
    
    df_filled = df.copy()
    
    print("Filling missing SMILES and InChI...")
    for idx, row in tqdm(df_filled.iterrows(), total=len(df_filled)):
        # Если есть CAS, но нет SMILES/InChI
        if pd.notna(row.get('CAS')) and cirpy is not None and (pd.isna(row.get('SMILES')) or pd.isna(row.get('InChi'))):
            try:
                cas = str(row['CAS'])
                if pd.isna(row.get('SMILES')):
                    smiles = cirpy.resolve(cas, 'smiles')
                    if smiles:
                        df_filled.at[idx, 'SMILES'] = smiles
                
                if pd.isna(row.get('InChi')):
                    inchi = cirpy.resolve(cas, 'inchi')
                    if inchi:
                        df_filled.at[idx, 'InChi'] = inchi
            except:
                continue
        
        # Если есть SMILES, но нет InChI
        if pd.notna(row.get('SMILES')) and pd.isna(row.get('InChi')):
            try:
                mol = Chem.MolFromSmiles(row['SMILES'])
                if mol:
                    inchi = Chem.MolToInchi(mol)
                    if inchi:
                        df_filled.at[idx, 'InChi'] = inchi
            except:
                continue
        
        # Если есть InChI, но нет SMILES
        if pd.notna(row.get('InChi')) and pd.isna(row.get('SMILES')):
            try:
                mol = Chem.MolFromInchi(row['InChi'])  # Исправлено: было 'InChI'
                if mol:
                    smiles = Chem.MolToSmiles(mol)
                    if smiles:
                        df_filled.at[idx, 'SMILES'] = smiles
            except:
                continue
    
    return df_filled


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


def convert_to_hf_format(
    dataset_path=None,
    dataset_name=None,
    labels_csv_path='data/nist_ir_spectra_list_with_72_bonds.csv',
    output_path=None,
    borders=[500, 4100],
    deltax=2,
    fill_missing=True,
    class_types='all',  # '17', '72', '72_uncorrelated', 'all'
    correlation_threshold=0.8
):
    """
    Конвертация датасета в формат Hugging Face
    
    Args:
        dataset_path: путь к готовому датасету (pickle или CSV). Если None, датасет будет построен из исходных данных
        dataset_name: название папки с исходными данными (используется если dataset_path=None)
        labels_csv_path: путь к CSV с метками (используется при построении датасета)
        output_path: путь для сохранения HF датасета (если None, сохраняется в Downloads)
        borders: границы спектра
        deltax: шаг интерполяции
        fill_missing: заполнять ли отсутствующие SMILES/InChI
        
    Returns:
        DatasetDict: датасет в формате Hugging Face
    """
    # Определение пути для сохранения
    if output_path is None:
        # Сохранение в папку загрузки пользователя
        if os.name == 'nt':  # Windows
            downloads_path = os.path.join(os.path.expanduser('~'), 'Downloads')
            if not os.path.exists(downloads_path):
                downloads_path = os.path.join(os.path.expanduser('~'), 'Загрузки')
        else:  # Linux/Mac
            downloads_path = os.path.join(os.path.expanduser('~'), 'Downloads')
        
        output_path = os.path.join(downloads_path, 'hf_ir_dataset')
        print(f"Output path not specified, using default: {output_path}")
    
    # Построение или загрузка датасета
    if dataset_path is None:
        # Построение датасета из исходных данных
        if dataset_name is None:
            dataset_name = 'dataset4'
        
        print("="*60)
        print("Building dataset from source files...")
        print("="*60)
        
        # Загрузка исходного датасета
        print("Loading dataset from pickle files...")
        dataset_df = read_dataset_from_pickle(dataset_name)
        
        if len(dataset_df) == 0:
            raise ValueError(f"Dataset '{dataset_name}' is empty after loading from pickle files!")
        
        print(f"Loaded dataset_df: {len(dataset_df)} samples, columns: {list(dataset_df.columns[:10])}")
        
        # Преобразование относительных путей в абсолютные
        if not os.path.isabs(labels_csv_path):
            labels_csv_path = os.path.join(project_root, labels_csv_path)
        
        # Загрузка меток
        print("Loading labels...")
        if not os.path.exists(labels_csv_path):
            raise FileNotFoundError(f"Labels file not found: {labels_csv_path}")
        labels_df = pd.read_csv(labels_csv_path)
        # Безопасный вывод колонок (замена Unicode символов)
        safe_columns = [col.replace('─', '-').replace('═', '=') if isinstance(col, str) else str(col) for col in labels_df.columns[:10]]
        print(f"Loaded labels_df: {len(labels_df)} samples, columns (first 10): {safe_columns}")
        
        # Проверка наличия колонки CAS в обоих датасетах
        if 'CAS' not in labels_df.columns:
            raise ValueError("Labels CSV must contain 'CAS' column!")
        
        # Проверка наличия CAS в dataset_df
        if 'CAS' not in dataset_df.columns:
            # Проверяем, может быть CAS в индексе
            if dataset_df.index.name == 'CAS' or 'CAS' in str(dataset_df.index.name):
                print("CAS found in dataset_df index, resetting...")
                dataset_df = dataset_df.reset_index()
                if 'CAS' not in dataset_df.columns:
                    # Пробуем переименовать индекс
                    dataset_df.index.name = None
                    dataset_df = dataset_df.reset_index()
            else:
                # Ищем CAS в других возможных колонках
                possible_cas_cols = [col for col in dataset_df.columns if 'cas' in col.lower() or 'CAS' in col]
                if possible_cas_cols:
                    print(f"Found possible CAS column: {possible_cas_cols[0]}, renaming to CAS...")
                    dataset_df = dataset_df.rename(columns={possible_cas_cols[0]: 'CAS'})
                else:
                    raise ValueError("Dataset does not contain 'CAS' column or index! Available columns: " + 
                                   ", ".join(dataset_df.columns[:20]))
        
        # Установка CAS как индекс для dataset_df перед объединением
        print(f"Setting CAS as index for dataset_df...")
        print(f"CAS values in dataset_df: {dataset_df['CAS'].notna().sum()} non-null, {dataset_df['CAS'].isna().sum()} null")
        print(f"Sample CAS values: {dataset_df['CAS'].head().tolist()}")
        
        dataset_df_indexed = dataset_df.set_index('CAS')
        
        # Установка CAS как индекс для labels_df
        labels_df_indexed = labels_df.set_index("CAS")
        
        print(f"Labels CAS values: {len(labels_df_indexed)} samples")
        print(f"Sample labels CAS values: {labels_df_indexed.index[:5].tolist()}")
        
        # Объединение
        print("Joining datasets...")
        print(f"Before join: dataset_df has {len(dataset_df_indexed)} samples, labels_df has {len(labels_df_indexed)} samples")
        
        # Используем merge вместо join для лучшего контроля
        df = labels_df_indexed.merge(
            dataset_df_indexed,
            left_index=True,
            right_index=True,
            how='inner',
            suffixes=('_label', '_data')
        )
        
        print(f"After join: {len(df)} samples")
        
        if len(df) == 0:
            # Диагностика
            dataset_cas = set(dataset_df['CAS'].dropna().astype(str))
            labels_cas = set(labels_df['CAS'].dropna().astype(str))
            common = dataset_cas.intersection(labels_cas)
            
            print(f"\nDiagnostics:")
            print(f"  Dataset CAS count: {len(dataset_cas)}")
            print(f"  Labels CAS count: {len(labels_cas)}")
            print(f"  Common CAS count: {len(common)}")
            print(f"  Sample dataset CAS: {list(dataset_cas)[:5]}")
            print(f"  Sample labels CAS: {list(labels_cas)[:5]}")
            print(f"  Sample common CAS: {list(common)[:5] if common else 'None'}")
            
            raise ValueError(f"Dataset is empty after joining with labels! "
                           f"Found {len(common)} matching CAS numbers out of {len(dataset_cas)} dataset and {len(labels_cas)} labels. "
                           f"Check if CAS numbers match.")
        
        # Удаление записей с отсутствующими данными
        print("Cleaning dataset...")
        initial_size = len(df)
        df = df.dropna(subset=['x1', 'y1', 'y_peak'])
        
        if len(df) == 0:
            raise ValueError(f"Dataset is empty after cleaning! All {initial_size} samples had missing spectral data.")
        
        print(f"Dataset built: {len(df)} samples (removed {initial_size - len(df)} samples with missing data)")
        print("="*60)
    else:
        # Загрузка готового датасета
        print("Loading existing dataset...")
        
        # Преобразование относительных путей в абсолютные
        if not os.path.isabs(dataset_path):
            dataset_path = os.path.join(project_root, dataset_path)
        
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
        
        if dataset_path.endswith('.pkl'):
            df = pd.read_pickle(dataset_path)
        else:
            df = pd.read_csv(dataset_path)
    
    # Сброс индекса, если он установлен (может быть проблемой при итерации)
    if df.index.name is not None or isinstance(df.index, pd.MultiIndex):
        df = df.reset_index(drop=True)
    
    print(f"Loaded dataset: {len(df)} samples, {len(df.columns)} columns")
    if len(df) > 0:
        print(f"First few column names: {list(df.columns[:5])}")
    
    if len(df) == 0:
        raise ValueError("Dataset is empty after loading!")
    
    # Заполнение отсутствующих данных
    if fill_missing:
        df = fill_missing_smiles_inchi(df)
        print(f"After filling missing data: {len(df)} samples")
    
    if len(df) == 0:
        raise ValueError("Dataset is empty after filling missing data!")
    
    # Проверка минимального размера для разделения
    min_samples_for_split = 3  # Минимум 3 образца для train/val/test
    if len(df) < min_samples_for_split:
        print(f"Warning: Dataset has only {len(df)} samples, which is less than minimum {min_samples_for_split}.")
        print("Using all data for training, validation and test will be empty.")
        train_df = df.copy()
        val_df = pd.DataFrame(columns=df.columns)
        test_df = pd.DataFrame(columns=df.columns)
    else:
        # Разделение на train/val/test
        from sklearn.model_selection import train_test_split
        
        # Для очень маленьких датасетов используем более консервативное разделение
        if len(df) < 10:
            test_size = 0.2  # 20% для теста вместо 30%
        else:
            test_size = 0.3
        
        train_df, temp_df = train_test_split(
            df,
            test_size=test_size,
            random_state=42,
            shuffle=True
        )
        
        if len(temp_df) > 1:
            val_df, test_df = train_test_split(
                temp_df,
                test_size=0.5,
                random_state=42,
                shuffle=True
            )
        else:
            # Если temp_df содержит только 1 образец, отдаем его в test
            val_df = pd.DataFrame(columns=df.columns)
            test_df = temp_df
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Определение списков классов в зависимости от class_types
    from scripts.utils.smarts_patterns import (
        FUNC_GROUP_SMARTS_17, 
        BONDS_TYPES_SMARTS_72,
        load_uncorrelated_classes
    )
    
    class_17_names = list(FUNC_GROUP_SMARTS_17.keys())
    class_72_names = list(BONDS_TYPES_SMARTS_72.keys())
    class_72_uncorrelated_names = None
    
    # Загрузка некоррелированных классов, если нужно
    if class_types in ['72_uncorrelated', 'all']:
        uncorrelated_dict = load_uncorrelated_classes(threshold=correlation_threshold)
        if uncorrelated_dict is not None:
            class_72_uncorrelated_names = list(uncorrelated_dict.keys())
            print(f"Loaded {len(class_72_uncorrelated_names)} uncorrelated classes (threshold={correlation_threshold})")
        else:
            print(f"Warning: Could not load uncorrelated classes. Using all 72 classes.")
            class_72_uncorrelated_names = class_72_names
    
    # Подготовка данных для HF формата
    def prepare_hf_data(df_subset):
        """Подготовка данных для одного подмножества"""
        # Проверка на пустой датасет
        if len(df_subset) == 0:
            # Возвращаем пустые структуры данных
            empty_data = {
                'cas': [],
                'name': [],
                'formula': [],
                'smiles': [],
                'inchi': [],
                'spectrum_raw_x': [],
                'spectrum_raw_y': [],
                'spectrum_processed_x': [],
                'spectrum_processed_y': []
            }
            
            if class_types in ['17', 'all']:
                empty_data['labels_17'] = []
            if class_types in ['72', 'all']:
                empty_data['labels_72'] = []
            if class_types in ['72_uncorrelated', 'all']:
                empty_data['labels_72_uncorrelated'] = []
            
            return empty_data
        
        data = {
            'cas': [],
            'name': [],
            'formula': [],
            'smiles': [],
            'inchi': [],
            'spectrum_raw_x': [],
            'spectrum_raw_y': [],
            'spectrum_processed_x': [],
            'spectrum_processed_y': []
        }
        
        # Добавление полей для меток в зависимости от class_types
        if class_types in ['17', 'all']:
            data['labels_17'] = []
        if class_types in ['72', 'all']:
            data['labels_72'] = []
        if class_types in ['72_uncorrelated', 'all']:
            data['labels_72_uncorrelated'] = []
        
        # Сброс индекса для корректной итерации
        df_subset = df_subset.reset_index(drop=True)
        
        for idx, row in tqdm(df_subset.iterrows(), total=len(df_subset), desc="Preparing data"):
            # Базовая информация
            data['cas'].append(str(row.get('CAS', '')) if pd.notna(row.get('CAS')) else '')
            data['name'].append(str(row.get('Name', '')) if pd.notna(row.get('Name')) else '')
            data['formula'].append(str(row.get('Formula', '')) if pd.notna(row.get('Formula')) else '')
            data['smiles'].append(str(row.get('SMILES', '')) if pd.notna(row.get('SMILES')) else '')
            data['inchi'].append(str(row.get('InChi', '')) if pd.notna(row.get('InChi')) else '')
            
            # Исходные спектры
            if 'x' in row:
                x_val = row['x']
                if isinstance(x_val, (list, np.ndarray)):
                    # Для массивов проверяем длину
                    if len(x_val) > 0:
                        data['spectrum_raw_x'].append(x_val.tolist() if isinstance(x_val, np.ndarray) else x_val)
                    else:
                        data['spectrum_raw_x'].append([])
                elif x_val is not None and not (isinstance(x_val, float) and pd.isna(x_val)):
                    data['spectrum_raw_x'].append([])
                else:
                    data['spectrum_raw_x'].append([])
            else:
                data['spectrum_raw_x'].append([])
            
            if 'y' in row:
                y_val = row['y']
                if isinstance(y_val, (list, np.ndarray)):
                    # Для массивов проверяем длину
                    if len(y_val) > 0:
                        data['spectrum_raw_y'].append(y_val.tolist() if isinstance(y_val, np.ndarray) else y_val)
                    else:
                        data['spectrum_raw_y'].append([])
                elif y_val is not None and not (isinstance(y_val, float) and pd.isna(y_val)):
                    data['spectrum_raw_y'].append([])
                else:
                    data['spectrum_raw_y'].append([])
            else:
                data['spectrum_raw_y'].append([])
            
            # Обработанные спектры
            if 'x1' in row:
                x1_val = row['x1']
                if isinstance(x1_val, (list, np.ndarray)):
                    # Для массивов проверяем длину
                    if len(x1_val) > 0:
                        data['spectrum_processed_x'].append(x1_val.tolist() if isinstance(x1_val, np.ndarray) else x1_val)
                    else:
                        data['spectrum_processed_x'].append([])
                elif x1_val is not None and not (isinstance(x1_val, float) and pd.isna(x1_val)):
                    data['spectrum_processed_x'].append([])
                else:
                    data['spectrum_processed_x'].append([])
            else:
                data['spectrum_processed_x'].append([])
            
            if 'y1' in row:
                y1_val = row['y1']
                if isinstance(y1_val, (list, np.ndarray)):
                    # Для массивов проверяем длину
                    if len(y1_val) > 0:
                        data['spectrum_processed_y'].append(y1_val.tolist() if isinstance(y1_val, np.ndarray) else y1_val)
                    else:
                        data['spectrum_processed_y'].append([])
                elif y1_val is not None and not (isinstance(y1_val, float) and pd.isna(y1_val)):
                    data['spectrum_processed_y'].append([])
                else:
                    data['spectrum_processed_y'].append([])
            else:
                data['spectrum_processed_y'].append([])
            
            # Метки 17 классов
            if class_types in ['17', 'all']:
                labels_17 = []
                for class_name in class_17_names:
                    if class_name in row:
                        labels_17.append(int(row[class_name]) if pd.notna(row[class_name]) else 0)
                    else:
                        labels_17.append(0)
                data['labels_17'].append(labels_17)
            
            # Метки 72 классов (полный список)
            if class_types in ['72', 'all']:
                labels_72 = []
                for class_name in class_72_names:
                    if class_name in row:
                        labels_72.append(int(row[class_name]) if pd.notna(row[class_name]) else 0)
                    else:
                        labels_72.append(0)
                data['labels_72'].append(labels_72)
            
            # Метки 72 классов (некоррелированные)
            if class_types in ['72_uncorrelated', 'all']:
                labels_72_uncorrelated = []
                if class_72_uncorrelated_names is not None:
                    for class_name in class_72_uncorrelated_names:
                        if class_name in row:
                            labels_72_uncorrelated.append(int(row[class_name]) if pd.notna(row[class_name]) else 0)
                        else:
                            labels_72_uncorrelated.append(0)
                else:
                    # Если некоррелированные классы не загружены, используем все 72
                    for class_name in class_72_names:
                        if class_name in row:
                            labels_72_uncorrelated.append(int(row[class_name]) if pd.notna(row[class_name]) else 0)
                        else:
                            labels_72_uncorrelated.append(0)
                data['labels_72_uncorrelated'].append(labels_72_uncorrelated)
        
        return data
    
    print("Preparing train data...")
    train_data = prepare_hf_data(train_df)
    print("Preparing val data...")
    val_data = prepare_hf_data(val_df)
    print("Preparing test data...")
    test_data = prepare_hf_data(test_df)
    
    # Создание Dataset объектов
    train_dataset = Dataset.from_dict(train_data)
    val_dataset = Dataset.from_dict(val_data)
    test_dataset = Dataset.from_dict(test_data)
    
    # Создание DatasetDict
    dataset_dict = DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })
    
    # Сохранение
    print(f"Saving to {output_path}...")
    os.makedirs(output_path, exist_ok=True)
    dataset_dict.save_to_disk(output_path)
    print(f"Dataset successfully saved to: {output_path}")
    
    # Сохранение метаданных
    metadata = {
        'num_train': len(train_df),
        'num_val': len(val_df),
        'num_test': len(test_df),
        'num_classes_17': len(FUNC_GROUP_SMARTS_17),
        'num_classes_72': len(BONDS_TYPES_SMARTS_72),
        'spectrum_borders': borders,
        'spectrum_deltax': deltax,
        'class_types': class_types,
        'correlation_threshold': correlation_threshold if class_types in ['72_uncorrelated', 'all'] else None,
        'class_names_17': list(FUNC_GROUP_SMARTS_17.keys()),
        'class_names_72': list(BONDS_TYPES_SMARTS_72.keys())
    }
    
    if class_types in ['72_uncorrelated', 'all'] and class_72_uncorrelated_names is not None:
        metadata['num_classes_72_uncorrelated'] = len(class_72_uncorrelated_names)
        metadata['class_names_72_uncorrelated'] = class_72_uncorrelated_names
    
    with open(os.path.join(output_path, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print("Dataset saved successfully!")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    return dataset_dict


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare Hugging Face dataset')
    parser.add_argument('--dataset', type=str, default=None,
                       help='Path to existing dataset file (pickle or CSV). If not provided, dataset will be built from source files.')
    parser.add_argument('--dataset-name', type=str, default='dataset4',
                       help='Dataset folder name (used when --dataset is not provided)')
    parser.add_argument('--labels', type=str, 
                       default='data/nist_ir_spectra_list_with_72_bonds.csv',
                       help='Path to labels CSV (used when building dataset from source)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory (default: ~/Downloads/hf_ir_dataset)')
    parser.add_argument('--borders', type=int, nargs=2, default=[500, 4100],
                       help='Spectrum borders [low, high]')
    parser.add_argument('--deltax', type=int, default=2,
                       help='Interpolation step')
    parser.add_argument('--no-fill', action='store_true',
                       help='Do not fill missing SMILES/InChI')
    parser.add_argument('--class-types', type=str, default='all',
                       choices=['17', '72', '72_uncorrelated', 'all'],
                       help='Types of classes to include: 17, 72, 72_uncorrelated, or all')
    parser.add_argument('--correlation-threshold', type=float, default=0.8,
                       help='Correlation threshold for uncorrelated classes (default: 0.8)')
    
    args = parser.parse_args()
    
    convert_to_hf_format(
        dataset_path=args.dataset,
        dataset_name=args.dataset_name,
        labels_csv_path=args.labels,
        output_path=args.output,
        borders=args.borders,
        deltax=args.deltax,
        fill_missing=not args.no_fill,
        class_types=args.class_types,
        correlation_threshold=args.correlation_threshold
    )

