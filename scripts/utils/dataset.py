"""
Классы Dataset для PyTorch
"""

import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np


class IRSpectraDataset17(Dataset):
    """
    Dataset для классификации на 17 классов функциональных групп
    
    Args:
        dataset_df_labeled: DataFrame с данными спектров и метками
    """
    
    def __init__(self, dataset_df_labeled):
        self.dataset_df = dataset_df_labeled
        # Метки для 17 классов (столбцы с 6 по 23)
        self.spectra_labels = self.dataset_df.iloc[:, 6:23]
        # Спектральные данные
        self.spectra_x = self.dataset_df.iloc[:, -3]  # x1 - обработанные волновые числа
        self.spectra_y = self.dataset_df.iloc[:, -2]   # y1 - обработанные значения поглощения
        self.spectra_y_peak = self.dataset_df.iloc[:, -1]  # y_peak - маска пиков
        
    def __len__(self):
        return len(self.dataset_df)
    
    def __getitem__(self, idx):
        # Получаем данные и преобразуем в numpy array, если нужно
        x_data = self.spectra_x.iloc[idx]
        y_data = self.spectra_y.iloc[idx]
        y_peak_data = self.spectra_y_peak.iloc[idx]
        
        # Преобразуем в массив, если это не массив
        if not isinstance(x_data, np.ndarray):
            x_data = np.array(x_data) if hasattr(x_data, '__iter__') and not isinstance(x_data, str) else np.array([x_data])
        if not isinstance(y_data, np.ndarray):
            y_data = np.array(y_data) if hasattr(y_data, '__iter__') and not isinstance(y_data, str) else np.array([y_data])
        if not isinstance(y_peak_data, np.ndarray):
            y_peak_data = np.array(y_peak_data) if hasattr(y_peak_data, '__iter__') and not isinstance(y_peak_data, str) else np.array([y_peak_data])
        
        spectra_x = torch.Tensor(x_data).reshape((1, 1800))
        spectra_y = torch.Tensor(y_data).reshape((1, 1800))
        spectra_y_peak = torch.Tensor(y_peak_data).reshape((1, 1800))
        
        # Объединение в один тензор (3, 1800)
        spectra = torch.cat((spectra_x, spectra_y, spectra_y_peak))
        
        label = torch.Tensor(self.spectra_labels.iloc[idx])
        
        return spectra, label


class IRSpectraDataset72(Dataset):
    """
    Dataset для классификации на 72 класса колебаний
    
    Args:
        dataset_df_labeled: DataFrame с данными спектров и метками
    """
    
    def __init__(self, dataset_df_labeled):
        self.dataset_df = dataset_df_labeled
        # Метки для 72 классов (начиная со столбца 2, исключая последние 6 столбцов)
        self.spectra_labels = self.dataset_df.iloc[:, 2:-6]
        # Спектральные данные
        self.spectra_x = self.dataset_df.iloc[:, -4]  # x1
        self.spectra_y = self.dataset_df.iloc[:, -3]   # y1
        self.spectra_y_peak = self.dataset_df.iloc[:, -2]  # y_peak
        
    def __len__(self):
        return len(self.dataset_df)
    
    def __getitem__(self, idx):
        # Получаем данные и преобразуем в numpy array, если нужно
        x_data = self.spectra_x.iloc[idx]
        y_data = self.spectra_y.iloc[idx]
        y_peak_data = self.spectra_y_peak.iloc[idx]
        
        # Преобразуем в массив, если это не массив
        if not isinstance(x_data, np.ndarray):
            x_data = np.array(x_data) if hasattr(x_data, '__iter__') and not isinstance(x_data, str) else np.array([x_data])
        if not isinstance(y_data, np.ndarray):
            y_data = np.array(y_data) if hasattr(y_data, '__iter__') and not isinstance(y_data, str) else np.array([y_data])
        if not isinstance(y_peak_data, np.ndarray):
            y_peak_data = np.array(y_peak_data) if hasattr(y_peak_data, '__iter__') and not isinstance(y_peak_data, str) else np.array([y_peak_data])
        
        spectra_x = torch.Tensor(x_data).reshape((1, 1800))
        spectra_y = torch.Tensor(y_data).reshape((1, 1800))
        spectra_y_peak = torch.Tensor(y_peak_data).reshape((1, 1800))
        
        # Объединение в один тензор (3, 1800)
        spectra = torch.cat((spectra_x, spectra_y, spectra_y_peak))
        
        label = torch.Tensor(self.spectra_labels.iloc[idx])
        
        return spectra, label

