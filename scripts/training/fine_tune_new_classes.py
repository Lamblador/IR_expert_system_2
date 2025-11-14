"""
Дообучение моделей для новых классов
Поддержка incremental learning без переобучения с нуля
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split

from scripts.utils.dataset import IRSpectraDataset17, IRSpectraDataset72
from scripts.utils.models import IrResnet1d, IrResnetWithAttention
from scripts.training.train_utils import ModelTrainer, calculate_class_weights


def add_new_output_neurons(model, num_new_classes):
    """
    Добавление новых выходных нейронов к существующей модели
    
    Args:
        model: существующая модель
        num_new_classes: количество новых классов для добавления
        
    Returns:
        model: модель с добавленными нейронами
    """
    # Получение последнего полносвязного слоя
    if hasattr(model, 'fc1'):
        old_fc = model.fc1
        old_num_classes = old_fc.out_features
        new_num_classes = old_num_classes + num_new_classes
        
        # Создание нового слоя
        new_fc = nn.Linear(old_fc.in_features, new_num_classes)
        
        # Копирование весов старых классов
        with torch.no_grad():
            new_fc.weight[:old_num_classes, :] = old_fc.weight.clone()
            if old_fc.bias is not None:
                new_fc.bias[:old_num_classes] = old_fc.bias.clone()
            
            # Инициализация новых весов (Xavier)
            nn.init.xavier_uniform_(new_fc.weight[old_num_classes:, :])
            if new_fc.bias is not None:
                nn.init.zeros_(new_fc.bias[old_num_classes:])
        
        model.fc1 = new_fc
    else:
        raise ValueError("Model does not have fc1 layer")
    
    return model


def freeze_old_layers(model, freeze=True):
    """
    Замораживание/размораживание старых слоев
    
    Args:
        model: модель
        freeze: заморозить (True) или разморозить (False)
    """
    # Замораживаем все слои кроме последнего полносвязного
    for name, param in model.named_parameters():
        if 'fc1' not in name:
            param.requires_grad = not freeze
        else:
            # Для последнего слоя замораживаем только старые веса
            if freeze and 'weight' in name:
                # Замораживаем только первые N старых классов
                # Это требует знания количества старых классов
                pass  # Реализация зависит от конкретной модели


def fine_tune_for_new_classes(
    model_path,
    dataset_path,
    num_old_classes,
    num_new_classes,
    new_class_columns,
    model_type='resnet1d',
    freeze_old=True,
    epochs=50,
    lr=0.0001,
    batch_size=32,
    device='cpu',
    output_dir='models',
    version='fine_tuned'
):
    """
    Дообучение модели для новых классов
    
    Args:
        model_path: путь к предобученной модели
        dataset_path: путь к датасету с новыми классами
        num_old_classes: количество старых классов
        num_new_classes: количество новых классов
        new_class_columns: список названий новых классов
        model_type: тип модели
        freeze_old: заморозить ли старые слои
        epochs: количество эпох дообучения
        lr: learning rate (меньше чем при полном обучении)
        batch_size: размер батча
        device: устройство
        output_dir: директория для сохранения
        version: версия модели
    """
    # Загрузка датасета
    print("Loading dataset...")
    if dataset_path.endswith('.pkl'):
        df = pd.read_pickle(dataset_path)
    else:
        df = pd.read_csv(dataset_path)
    
    # Подготовка данных с новыми классами
    print("Preparing data with new classes...")
    required_columns = ['Name', 'InChi', 'x1', 'y1', 'y_peak'] + new_class_columns
    available_columns = [col for col in required_columns if col in df.columns]
    dataset_df = df[available_columns].copy()
    
    # Разделение на train/val
    train_df, val_df = train_test_split(
        dataset_df,
        test_size=0.2,
        random_state=42
    )
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    
    # Загрузка модели
    print(f"Loading model from {model_path}...")
    if model_type == 'resnet1d':
        model = IrResnet1d(hidden_size=34, class_nums=num_old_classes, input_channels=3)
    elif model_type == 'attention':
        model = IrResnetWithAttention(hidden_size=34, class_nums=num_old_classes, input_channels=3)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Загрузка весов
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # Добавление новых выходных нейронов
    print(f"Adding {num_new_classes} new output neurons...")
    model = add_new_output_neurons(model, num_new_classes)
    
    # Замораживание старых слоев (опционально)
    if freeze_old:
        print("Freezing old layers...")
        freeze_old_layers(model, freeze=True)
    
    # Создание Dataset (нужно адаптировать под новые классы)
    # Для упрощения используем существующий класс, но с расширенными метками
    class ExtendedDataset:
        def __init__(self, df, old_class_cols, new_class_cols):
            self.df = df
            self.old_class_cols = old_class_cols
            self.new_class_cols = new_class_cols
            
        def __len__(self):
            return len(self.df)
        
        def __getitem__(self, idx):
            spectra_x = torch.Tensor(self.df.iloc[idx]['x1']).reshape((1, 1800))
            spectra_y = torch.Tensor(self.df.iloc[idx]['y1']).reshape((1, 1800))
            spectra_y_peak = torch.Tensor(self.df.iloc[idx]['y_peak']).reshape((1, 1800))
            spectra = torch.cat((spectra_x, spectra_y, spectra_y_peak))
            
            # Старые метки (заполняем нулями если нет данных)
            old_labels = torch.zeros(num_old_classes)
            for i, col in enumerate(old_class_cols):
                if col in self.df.columns:
                    old_labels[i] = float(self.df.iloc[idx][col]) if pd.notna(self.df.iloc[idx][col]) else 0.0
            
            # Новые метки
            new_labels = torch.zeros(num_new_classes)
            for i, col in enumerate(new_class_cols):
                if col in self.df.columns:
                    new_labels[i] = float(self.df.iloc[idx][col]) if pd.notna(self.df.iloc[idx][col]) else 0.0
            
            # Объединение меток
            labels = torch.cat([old_labels, new_labels])
            
            return spectra, labels
    
    # Создание Dataset объектов
    old_class_cols = []  # Можно загрузить из метаданных модели
    train_dataset = ExtendedDataset(train_df, old_class_cols, new_class_columns)
    val_dataset = ExtendedDataset(val_df, old_class_cols, new_class_columns)
    
    # DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Расчет весов только для новых классов
    new_class_weights = calculate_class_weights(train_df, new_class_columns)
    # Старые веса можно загрузить из оригинальной модели или использовать единицы
    old_class_weights = torch.ones(num_old_classes)
    all_class_weights = torch.cat([old_class_weights, new_class_weights])
    
    # Создание тренера с меньшим learning rate
    trainer = ModelTrainer(
        model,
        device=device,
        lr=lr,  # Меньший LR для дообучения
        class_weights=all_class_weights
    )
    
    # Дообучение
    print("Starting fine-tuning...")
    trainer.train(train_loader, val_loader, epochs=epochs)
    
    # Сохранение
    os.makedirs(output_dir, exist_ok=True)
    model_dir = os.path.join(output_dir, version)
    os.makedirs(model_dir, exist_ok=True)
    
    trainer.save_model(model_dir, version)
    torch.save(model.state_dict(), os.path.join(model_dir, f'{version}.pt'))
    
    print(f"Fine-tuned model saved to {model_dir}")
    return model, trainer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Fine-tune model for new classes')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to pretrained model')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to dataset with new classes')
    parser.add_argument('--old_classes', type=int, required=True,
                       help='Number of old classes')
    parser.add_argument('--new_classes', type=int, required=True,
                       help='Number of new classes')
    parser.add_argument('--new_class_columns', type=str, nargs='+', required=True,
                       help='List of new class column names')
    parser.add_argument('--freeze_old', action='store_true',
                       help='Freeze old layers')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.0001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device (cpu/cuda)')
    
    args = parser.parse_args()
    
    fine_tune_for_new_classes(
        model_path=args.model,
        dataset_path=args.dataset,
        num_old_classes=args.old_classes,
        num_new_classes=args.new_classes,
        new_class_columns=args.new_class_columns,
        freeze_old=args.freeze_old,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device
    )

