"""
Простой импорт датасета из Hugging Face Hub
Поддержка загрузки в Google Colab
"""

try:
    from datasets import load_dataset, DatasetDict
except ImportError:
    print("ERROR: Hugging Face 'datasets' library is not installed.")
    print("Please install it using: pip install datasets")
    raise


def load_ir_dataset(
    repo_id=None,
    local_path=None,
    cache_dir=None,
    split=None
):
    """
    Загрузка IR спектрального датасета
    
    Args:
        repo_id: идентификатор репозитория на Hugging Face Hub 
                 (например, 'username/dataset-name')
        local_path: путь к локальному датасету (если None, загружается с Hub)
        cache_dir: директория для кэширования (по умолчанию ~/.cache/huggingface)
        split: раздел датасета для загрузки ('train', 'validation', 'test' или None для всех)
        
    Returns:
        DatasetDict или Dataset: загруженный датасет
    """
    if local_path:
        # Загрузка из локальной директории
        print(f"Loading dataset from local path: {local_path}")
        try:
            from datasets import load_from_disk
            if split is None:
                dataset = load_from_disk(local_path)
            else:
                dataset_dict = load_from_disk(local_path)
                dataset = dataset_dict[split]
            return dataset
        except Exception as e:
            print(f"Error loading from disk: {e}")
            print("Trying alternative method...")
            dataset = load_dataset('datasets', data_dir=local_path, split=split)
            return dataset
    
    if repo_id is None:
        raise ValueError("Either 'repo_id' or 'local_path' must be provided")
    
    # Загрузка с Hugging Face Hub
    print(f"Loading dataset from Hugging Face Hub: {repo_id}")
    
    if split:
        dataset = load_dataset(repo_id, split=split, cache_dir=cache_dir)
    else:
        dataset = load_dataset(repo_id, cache_dir=cache_dir)
    
    return dataset


def get_dataset_info(dataset):
    """
    Получение информации о датасете
    
    Args:
        dataset: Dataset или DatasetDict
        
    Returns:
        dict: информация о датасете
    """
    if isinstance(dataset, DatasetDict):
        info = {
            'type': 'DatasetDict',
            'splits': list(dataset.keys()),
            'num_splits': len(dataset)
        }
        for split_name, split_dataset in dataset.items():
            info[f'{split_name}_size'] = len(split_dataset)
            if len(split_dataset) > 0:
                info[f'{split_name}_features'] = list(split_dataset[0].keys())
    else:
        info = {
            'type': 'Dataset',
            'size': len(dataset)
        }
        if len(dataset) > 0:
            info['features'] = list(dataset[0].keys())
    
    return info


# Пример использования для Google Colab
def example_colab_usage():
    """
    Пример использования в Google Colab
    
    ```python
    # Установка библиотек
    !pip install datasets
    
    # Импорт
    from load_dataset import load_ir_dataset, get_dataset_info
    
    # Загрузка датасета
    dataset = load_ir_dataset(repo_id='username/ir-spectra-dataset')
    
    # Информация о датасете
    info = get_dataset_info(dataset)
    print(info)
    
    # Доступ к данным
    train_data = dataset['train']
    print(f"Train samples: {len(train_data)}")
    print(f"First sample: {train_data[0]}")
    ```
    """
    pass


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Load IR spectra dataset from Hugging Face')
    parser.add_argument('--repo-id', type=str, default=None,
                       help='Hugging Face repository ID')
    parser.add_argument('--local-path', type=str, default=None,
                       help='Local path to dataset')
    parser.add_argument('--split', type=str, default=None,
                       choices=['train', 'validation', 'test'],
                       help='Specific split to load')
    parser.add_argument('--cache-dir', type=str, default=None,
                       help='Cache directory for downloaded files')
    parser.add_argument('--info', action='store_true',
                       help='Print dataset information')
    
    args = parser.parse_args()
    
    dataset = load_ir_dataset(
        repo_id=args.repo_id,
        local_path=args.local_path,
        cache_dir=args.cache_dir,
        split=args.split
    )
    
    if args.info:
        info = get_dataset_info(dataset)
        print("\nDataset Information:")
        for key, value in info.items():
            print(f"  {key}: {value}")
    else:
        print(f"\nDataset loaded successfully!")
        print(f"Type: {type(dataset)}")
        if isinstance(dataset, DatasetDict):
            print(f"Splits: {list(dataset.keys())}")
            for split_name, split_dataset in dataset.items():
                print(f"  {split_name}: {len(split_dataset)} samples")
        else:
            print(f"Size: {len(dataset)} samples")

