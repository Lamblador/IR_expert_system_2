"""
Обучение 2D модели с Фурье-преобразованием
"""

import os
import torch
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from scripts.utils.models import IrResnet2d, prepare_2d_input
from scripts.training.train_utils import ModelTrainer, calculate_class_weights


class Fourier2DDataset(Dataset):
    """Dataset для 2D моделей с Фурье-преобразованием"""
    
    def __init__(self, dataset_df_labeled, class_columns, n_freq_bins=64):
        self.dataset_df = dataset_df_labeled
        self.class_columns = class_columns
        self.n_freq_bins = n_freq_bins
        self.spectra_labels = self.dataset_df[self.class_columns]
        self.spectra_x = self.dataset_df.iloc[:, -4] if 'x1' in self.dataset_df.columns else self.dataset_df.iloc[:, -3]
        self.spectra_y = self.dataset_df.iloc[:, -3] if 'y1' in self.dataset_df.columns else self.dataset_df.iloc[:, -2]
        self.spectra_y_peak = self.dataset_df.iloc[:, -2] if 'y_peak' in self.dataset_df.columns else self.dataset_df.iloc[:, -1]
    
    def __len__(self):
        return len(self.dataset_df)
    
    def __getitem__(self, idx):
        # Получение 3-канального спектра
        spectra_x = torch.Tensor(self.spectra_x.iloc[idx]).reshape((1, 1800))
        spectra_y = torch.Tensor(self.spectra_y.iloc[idx]).reshape((1, 1800))
        spectra_y_peak = torch.Tensor(self.spectra_y_peak.iloc[idx]).reshape((1, 1800))
        spectrum_3ch = torch.cat((spectra_x, spectra_y, spectra_y_peak))
        
        # Преобразование в 2D
        spectrum_2d = prepare_2d_input(spectrum_3ch, n_freq_bins=self.n_freq_bins)
        
        label = torch.Tensor(self.spectra_labels.iloc[idx].values)
        
        return spectrum_2d, label


def train_2d_fourier_model(
    dataset_path,
    class_type='17',
    hidden_size=32,
    n_freq_bins=64,
    batch_size=16,  # Меньше для 2D моделей
    epochs=100,
    lr=0.001,
    device='cpu',
    output_dir='models',
    version='v2d_1.0.0'
):
    """
    Обучение 2D модели с Фурье-преобразованием
    
    Args:
        dataset_path: путь к датасету
        class_type: тип классов ('17' или '72')
        hidden_size: размер скрытых слоев
        n_freq_bins: количество частотных бинов
        batch_size: размер батча
        epochs: количество эпох
        lr: learning rate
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
    
    # Получение колонок с классами
    if class_type == '17':
        from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17
        class_columns = list(FUNC_GROUP_SMARTS_17.keys())
    else:
        from scripts.utils.smarts_patterns import BONDS_TYPES_SMARTS_72
        class_columns = list(BONDS_TYPES_SMARTS_72.keys())
    
    available_columns = [col for col in class_columns if col in df.columns]
    num_classes = len(available_columns)
    
    # Разделение данных
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Создание Dataset
    train_dataset = Fourier2DDataset(train_df, available_columns, n_freq_bins=n_freq_bins)
    val_dataset = Fourier2DDataset(val_df, available_columns, n_freq_bins=n_freq_bins)
    test_dataset = Fourier2DDataset(test_df, available_columns, n_freq_bins=n_freq_bins)
    
    # Расчет весов
    class_weights = calculate_class_weights(train_df, available_columns)
    
    # DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Создание модели
    print("Creating 2D ResNet model...")
    model = IrResnet2d(hidden_size=hidden_size, class_nums=num_classes)
    
    # Тренер
    trainer = ModelTrainer(model, device=device, lr=lr, class_weights=class_weights)
    
    # Обучение
    print("Starting training...")
    trainer.train(train_loader, val_loader, epochs=epochs)
    
    # Тестирование
    from scripts.training.train_utils import validate
    test_score, test_loss = validate(model, test_loader, device=device, criterion=trainer.criterion)
    print(f"Test Score: {test_score:.4f}, Test Loss: {test_loss:.4f}")
    
    # Сохранение
    os.makedirs(output_dir, exist_ok=True)
    model_dir = os.path.join(output_dir, version)
    os.makedirs(model_dir, exist_ok=True)
    
    trainer.save_model(model_dir, version)
    torch.save(model.state_dict(), os.path.join(model_dir, f'{version}.pt'))
    
    print(f"Model saved to {model_dir}")
    return model, trainer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train 2D Fourier model')
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--classes', type=str, default='17', choices=['17', '72'])
    parser.add_argument('--hidden_size', type=int, default=32)
    parser.add_argument('--n_freq_bins', type=int, default=64)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--output', type=str, default='models')
    parser.add_argument('--version', type=str, default='v2d_1.0.0')
    
    args = parser.parse_args()
    
    train_2d_fourier_model(
        dataset_path=args.dataset,
        class_type=args.classes,
        hidden_size=args.hidden_size,
        n_freq_bins=args.n_freq_bins,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        output_dir=args.output,
        version=args.version
    )

