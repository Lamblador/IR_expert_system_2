"""
Архитектуры моделей для классификации ИК спектров
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.fft import fft, fftfreq


class BasicBlock1d(nn.Module):
    """Базовый блок ResNet для 1D сверток"""
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock1d, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class BasicBlock2d(nn.Module):
    """Базовый блок ResNet для 2D сверток"""
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=(1, 1), downsample=None):
        super(BasicBlock2d, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=stride, padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class IrResnet1d(nn.Module):
    """
    1D ResNet модель для классификации ИК спектров
    
    Args:
        hidden_size: размер скрытых слоев
        class_nums: количество классов (17 или 72)
        input_channels: количество входных каналов (обычно 3: x, y, y_peak)
    """
    
    def __init__(self, hidden_size=34, class_nums=17, input_channels=3):
        super(IrResnet1d, self).__init__()
        self.hidden_size = hidden_size
        self.in_channels = input_channels
        
        # Первый сверточный слой
        self.conv1 = nn.Conv1d(input_channels, hidden_size, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        
        # ResNet слои
        self.in_channels = hidden_size
        self.layer1 = self._make_layer(BasicBlock1d, hidden_size, 3)
        self.layer2 = self._make_layer(BasicBlock1d, hidden_size * 2, 3, stride=2)
        self.layer3 = self._make_layer(BasicBlock1d, hidden_size * 4, 3, stride=2)
        self.layer4 = self._make_layer(BasicBlock1d, hidden_size * 8, 3, stride=2)
        
        # Полносвязные слои
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_size * 8, 200)
        self.relu_fc = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(200, class_nums)
    
    def _make_layer(self, block, out_channels, num_blocks, stride=1):
        """Создание слоя ResNet"""
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels * block.expansion)
            )
        
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # x shape: [batch, channels, length]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc(x)
        x = self.relu_fc(x)
        x = self.dropout2(x)
        x = self.fc1(x)
        
        return x


class IrResnet2d(nn.Module):
    """
    2D ResNet модель для классификации ИК спектров после Фурье-преобразования
    
    Args:
        hidden_size: размер скрытых слоев
        class_nums: количество классов (17 или 72)
    """
    
    def __init__(self, hidden_size=32, class_nums=17):
        super(IrResnet2d, self).__init__()
        self.hidden_size = hidden_size
        self.in_channels = 1
        
        # Первый сверточный слой
        self.conv1 = nn.Conv2d(self.in_channels, hidden_size, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1))
        self.bn1 = nn.BatchNorm2d(hidden_size)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2), padding=(0, 0))
        
        # ResNet слои
        self.in_channels = hidden_size
        self.layer1 = self._make_layer(BasicBlock2d, hidden_size, 2)
        self.layer2 = self._make_layer(BasicBlock2d, hidden_size * 2, 2, stride=(1, 2))
        self.layer3 = self._make_layer(BasicBlock2d, hidden_size * 4, 2, stride=(1, 2))
        self.layer4 = self._make_layer(BasicBlock2d, hidden_size * 8, 2, stride=(1, 2))
        
        # Полносвязные слои
        # После layer4: hidden_size * 8 каналов
        # После avgpool (8, 8): hidden_size * 8 * 8 * 8 = hidden_size * 512
        self.avgpool = nn.AdaptiveAvgPool2d((8, 8))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(hidden_size * 8 * 8 * 8, 100)
        self.relu1 = nn.ReLU()
        self.fc1 = nn.Linear(100, class_nums)
    
    def _make_layer(self, block, out_channels, num_blocks, stride=(1, 1)):
        """Создание слоя ResNet"""
        downsample = None
        if stride != (1, 1) or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=(1, 1), stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion)
            )
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # x shape: [batch, 1, height, width] (после Фурье-преобразования)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = self.relu1(x)
        scores = self.fc1(x)
        
        return scores


class AttentionModule(nn.Module):
    """Модуль внимания для выделения важных областей спектра"""
    
    def __init__(self, in_channels):
        super(AttentionModule, self).__init__()
        self.conv = nn.Conv1d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: [batch, channels, length]
        attention = self.conv(x)
        attention = self.sigmoid(attention)
        return x * attention, attention


class IrResnetWithAttention(nn.Module):
    """
    ResNet модель с механизмом внимания
    
    Args:
        hidden_size: размер скрытых слоев
        class_nums: количество классов
        input_channels: количество входных каналов
    """
    
    def __init__(self, hidden_size=34, class_nums=17, input_channels=3):
        super(IrResnetWithAttention, self).__init__()
        self.hidden_size = hidden_size
        self.in_channels = input_channels
        
        # Первый сверточный слой
        self.conv1 = nn.Conv1d(input_channels, hidden_size, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        
        # ResNet слои с attention
        self.in_channels = hidden_size
        self.layer1 = self._make_layer(BasicBlock1d, hidden_size, 3)
        self.attention1 = AttentionModule(hidden_size)
        
        self.layer2 = self._make_layer(BasicBlock1d, hidden_size * 2, 3, stride=2)
        self.attention2 = AttentionModule(hidden_size * 2)
        
        self.layer3 = self._make_layer(BasicBlock1d, hidden_size * 4, 3, stride=2)
        self.attention3 = AttentionModule(hidden_size * 4)
        
        self.layer4 = self._make_layer(BasicBlock1d, hidden_size * 8, 3, stride=2)
        
        # Полносвязные слои
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_size * 8, 200)
        self.relu_fc = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(200, class_nums)
    
    def _make_layer(self, block, out_channels, num_blocks, stride=1):
        """Создание слоя ResNet"""
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels * block.expansion)
            )
        
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # x shape: [batch, channels, length]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.layer1(x)
        x, attn1 = self.attention1(x)
        
        x = self.layer2(x)
        x, attn2 = self.attention2(x)
        
        x = self.layer3(x)
        x, attn3 = self.attention3(x)
        
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc(x)
        x = self.relu_fc(x)
        x = self.dropout2(x)
        x = self.fc1(x)
        
        return x, [attn1, attn2, attn3]


def fourier_transform_1d_to_2d(spectrum_1d, n_freq_bins=64, window_size=None):
    """
    Преобразование 1D спектра в 2D представление через Фурье-преобразование
    
    Использует Short-Time Fourier Transform (STFT) подход
    
    Args:
        spectrum_1d: 1D массив спектра [length]
        n_freq_bins: количество частотных бинов
        window_size: размер окна для STFT (если None, вычисляется автоматически)
        
    Returns:
        2D массив [n_freq_bins, length]
    """
    length = len(spectrum_1d)
    
    if window_size is None:
        window_size = max(length // n_freq_bins, 32)
    
    # Создание 2D представления через скользящее окно
    spectrum_2d = np.zeros((n_freq_bins, length))
    
    # Применение STFT-подобного подхода
    overlap = window_size // 2
    
    for i in range(n_freq_bins):
        start_idx = max(0, i * (window_size - overlap))
        end_idx = min(length, start_idx + window_size)
        
        if end_idx > start_idx:
            window = spectrum_1d[start_idx:end_idx]
            
            # Применение Фурье-преобразования
            if len(window) > 0:
                # Дополнение нулями до степени двойки для эффективности FFT
                n_fft = 2 ** int(np.ceil(np.log2(len(window))))
                window_padded = np.pad(window, (0, n_fft - len(window)), mode='constant')
                
                window_fft = fft(window_padded)
                window_magnitude = np.abs(window_fft[:len(window)])
                
                # Нормализация
                if np.max(window_magnitude) > 0:
                    window_magnitude = window_magnitude / np.max(window_magnitude)
                
                # Заполнение соответствующей области в 2D массиве
                fill_length = min(len(window_magnitude), end_idx - start_idx)
                spectrum_2d[i, start_idx:start_idx + fill_length] = window_magnitude[:fill_length]
    
    return spectrum_2d


def prepare_2d_input(spectrum_3ch, n_freq_bins=64):
    """
    Подготовка 2D входа из 3-канального спектра для 2D модели
    
    Args:
        spectrum_3ch: 3-канальный спектр [3, length]
        n_freq_bins: количество частотных бинов
        
    Returns:
        2D тензор [1, n_freq_bins, length] для входа в 2D модель
    """
    # Объединяем каналы (можно использовать среднее или взвешенную сумму)
    spectrum_combined = torch.mean(spectrum_3ch, dim=0).numpy()
    
    # Фурье-преобразование в 2D
    spectrum_2d = fourier_transform_1d_to_2d(spectrum_combined, n_freq_bins=n_freq_bins)
    
    # Добавление размерности канала
    spectrum_2d = torch.from_numpy(spectrum_2d).float().unsqueeze(0)  # [1, n_freq_bins, length]
    
    return spectrum_2d

