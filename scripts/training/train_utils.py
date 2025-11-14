"""
Утилиты для обучения моделей
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import label_ranking_average_precision_score
from torch.utils.data import DataLoader, WeightedRandomSampler


def calculate_class_weights(labels_df, class_columns):
    """
    Расчет весов классов для балансировки датасета
    
    Args:
        labels_df: DataFrame с метками
        class_columns: список названий колонок с классами
        
    Returns:
        torch.Tensor: веса классов
    """
    class_counts = labels_df[class_columns].sum(axis=0)
    total = class_counts.sum()
    num_classes = len(class_columns)
    
    # Веса обратно пропорциональны частоте класса
    weights = total / (num_classes * class_counts)
    weights = weights.fillna(0)
    
    return torch.tensor(weights.values, dtype=torch.float32)


def create_weighted_sampler(dataset, labels):
    """
    Создание взвешенного сэмплера для балансировки батчей
    
    Args:
        dataset: Dataset объект
        labels: метки классов
        
    Returns:
        WeightedRandomSampler
    """
    # Расчет весов для каждого образца
    sample_weights = []
    for i in range(len(dataset)):
        label = labels[i]
        # Вес образца = среднее весов его классов
        if isinstance(label, torch.Tensor):
            label = label.numpy()
        weight = np.mean(label) if np.sum(label) > 0 else 0.1
        sample_weights.append(weight)
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler


def validate(model, test_loader, device="cpu", criterion=nn.BCEWithLogitsLoss()):
    """
    Валидация модели
    
    Args:
        model: модель PyTorch
        test_loader: DataLoader для тестовых данных
        device: устройство (cpu/cuda)
        criterion: функция потерь
        
    Returns:
        tuple: (score, loss)
    """
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    
    with torch.no_grad():
        for spectra, labels in test_loader:
            spectra = spectra.to(device)
            labels = labels.to(device)
            
            pred = model(spectra)
            loss = criterion(pred, labels)
            total_loss += loss.item()
            
            all_preds.append(torch.sigmoid(pred).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    score = label_ranking_average_precision_score(all_labels, all_preds)
    avg_loss = total_loss / len(test_loader)
    
    return score, avg_loss


class ModelTrainer:
    """
    Класс для обучения моделей
    """
    
    def __init__(self, model, device="cpu", lr=0.001, class_weights=None):
        """
        Args:
            model: модель PyTorch
            device: устройство для обучения
            lr: learning rate
            class_weights: веса классов для loss функции
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=75,
            gamma=0.2,
            verbose=True
        )
        
        if class_weights is not None:
            class_weights = class_weights.to(device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
        
        self.loss_hist = []
        self.loss_hist_val = []
        self.score_hist = []
    
    def train_epoch(self, train_loader):
        """Обучение на одной эпохе"""
        self.model.train()
        epoch_losses = []
        
        for spectra, labels in train_loader:
            spectra = spectra.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(spectra)
            loss = self.criterion(output, labels)
            loss.backward()
            self.optimizer.step()
            
            epoch_losses.append(loss.item())
        
        avg_loss = np.mean(epoch_losses)
        self.loss_hist.append(avg_loss)
        return avg_loss
    
    def train(self, train_loader, val_loader, epochs=100):
        """
        Полный цикл обучения
        
        Args:
            train_loader: DataLoader для обучающих данных
            val_loader: DataLoader для валидационных данных
            epochs: количество эпох
        """
        best_score = 0
        
        for epoch in range(epochs):
            # Обучение
            train_loss = self.train_epoch(train_loader)
            
            # Валидация
            val_score, val_loss = validate(
                self.model,
                val_loader,
                device=self.device,
                criterion=self.criterion
            )
            
            self.loss_hist_val.append(val_loss)
            self.score_hist.append(val_score)
            
            # Обновление learning rate
            self.scheduler.step()
            
            # Вывод статистики
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val Loss: {val_loss:.4f}")
                print(f"  Val Score: {val_score:.4f}")
                print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Сохранение лучшей модели
            if val_score > best_score:
                best_score = val_score
                print(f"  New best score: {best_score:.4f}")
    
    def save_model(self, path, version):
        """Сохранение модели и оптимизатора"""
        torch.save(self.model.state_dict(), f'{path}/{version}_model_param')
        torch.save(self.optimizer.state_dict(), f'{path}/{version}_optim_param')

