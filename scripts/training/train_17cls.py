"""
Обучение модели на 17 классах функциональных групп
"""

import os
import torch
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split

from scripts.utils.dataset import IRSpectraDataset17
from scripts.utils.models import IrResnet1d, IrResnetWithAttention
from scripts.training.train_utils import (
    ModelTrainer,
    calculate_class_weights,
    create_weighted_sampler
)


def train_17cls_model(
    dataset_path,
    model_type='resnet1d',
    hidden_size=34,
    batch_size=32,
    epochs=100,
    lr=0.001,
    device='cpu',
    output_dir='models',
    version='v1.0.0'
):
    """
    Обучение модели на 17 классах
    
    Args:
        dataset_path: путь к датасету
        model_type: тип модели ('resnet1d' или 'attention')
        hidden_size: размер скрытых слоев
        batch_size: размер батча
        epochs: количество эпох
        lr: learning rate
        device: устройство (cpu/cuda)
        output_dir: директория для сохранения модели
        version: версия модели
    """
    # Загрузка датасета
    print("Loading dataset...")
    if dataset_path.endswith('.pkl'):
        dataset_df = pd.read_pickle(dataset_path)
    else:
        dataset_df = pd.read_csv(dataset_path)
    
    # Подготовка данных
    print("Preparing data...")
    dataset_df_labeled = dataset_df[[
        'Name', 'InChi', 'alkane', 'methyl', 'alkene', 'alkyne',
        'alcohols', 'amines', 'nitriles', 'aromatics', 'alkyl halides',
        'esters', 'ketones', 'aldehydes', 'carboxylic acids', 'ether',
        'acyl halides', 'amides', 'nitro', 'x1', 'y1', 'y_peak'
    ]].copy()
    
    # Разделение на train/val/test
    train_df, temp_df = train_test_split(
        dataset_df_labeled,
        test_size=0.3,
        random_state=42,
        stratify=None  # Можно добавить стратификацию по классам
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=42
    )
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Создание Dataset объектов
    train_dataset = IRSpectraDataset17(train_df)
    val_dataset = IRSpectraDataset17(val_df)
    test_dataset = IRSpectraDataset17(test_df)
    
    # Расчет весов классов
    class_columns = ['alkane', 'methyl', 'alkene', 'alkyne', 'alcohols',
                     'amines', 'nitriles', 'aromatics', 'alkyl halides',
                     'esters', 'ketones', 'aldehydes', 'carboxylic acids',
                     'ether', 'acyl halides', 'amides', 'nitro']
    class_weights = calculate_class_weights(train_df, class_columns)
    
    # Создание DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Создание модели
    print(f"Creating {model_type} model...")
    if model_type == 'resnet1d':
        model = IrResnet1d(hidden_size=hidden_size, class_nums=17, input_channels=3)
    elif model_type == 'attention':
        model = IrResnetWithAttention(hidden_size=hidden_size, class_nums=17, input_channels=3)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Создание тренера
    trainer = ModelTrainer(
        model,
        device=device,
        lr=lr,
        class_weights=class_weights
    )
    
    # Обучение
    print("Starting training...")
    trainer.train(train_loader, val_loader, epochs=epochs)
    
    # Тестирование
    print("Testing on test set...")
    from scripts.training.train_utils import validate
    test_score, test_loss = validate(
        model,
        test_loader,
        device=device,
        criterion=trainer.criterion
    )
    print(f"Test Score: {test_score:.4f}, Test Loss: {test_loss:.4f}")
    
    # Сохранение модели
    os.makedirs(output_dir, exist_ok=True)
    model_dir = os.path.join(output_dir, version)
    os.makedirs(model_dir, exist_ok=True)
    
    trainer.save_model(model_dir, version)
    torch.save(model.state_dict(), os.path.join(model_dir, f'{version}.pt'))
    
    # Сохранение статистики
    stats = {
        'train_loss': trainer.loss_hist,
        'val_loss': trainer.loss_hist_val,
        'val_score': trainer.score_hist,
        'test_score': test_score,
        'test_loss': test_loss
    }
    
    with open(os.path.join(model_dir, f'{version}_statistics.txt'), 'w') as f:
        f.write(f"Model: {model_type}\n")
        f.write(f"Hidden size: {hidden_size}\n")
        f.write(f"Epochs: {epochs}\n")
        f.write(f"Learning rate: {lr}\n")
        f.write(f"Batch size: {batch_size}\n")
        f.write(f"\nFinal Test Score: {test_score:.4f}\n")
        f.write(f"Final Test Loss: {test_loss:.4f}\n")
    
    print(f"Model saved to {model_dir}")
    return model, trainer, stats


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train 17-class IR spectra model')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to dataset file')
    parser.add_argument('--model', type=str, default='resnet1d',
                       choices=['resnet1d', 'attention'],
                       help='Model type')
    parser.add_argument('--hidden_size', type=int, default=34,
                       help='Hidden size')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device (cpu/cuda)')
    parser.add_argument('--output', type=str, default='models',
                       help='Output directory')
    parser.add_argument('--version', type=str, default='v1.0.0',
                       help='Model version')
    
    args = parser.parse_args()
    
    train_17cls_model(
        dataset_path=args.dataset,
        model_type=args.model,
        hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        output_dir=args.output,
        version=args.version
    )

