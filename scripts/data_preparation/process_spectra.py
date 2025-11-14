"""
Обработка спектров из различных форматов (JCAMP, CSV, ASC)
"""

import os
import glob
import numpy as np
import pandas as pd
from jcamp import jcamp_readfile
from tqdm import tqdm
from peakutils.peak import indexes as index_utils

from scripts.utils.spectrum_processing import (
    process_spectrum,
    convert_transmission_to_absorbance,
    convert_micrometers_to_wavenumber,
    normalize_spectrum
)


def read_jcamp_file(filepath):
    """
    Чтение JCAMP файла
    
    Args:
        filepath: путь к JCAMP файлу
        
    Returns:
        dict: словарь с данными спектра или None при ошибке
    """
    try:
        sample = jcamp_readfile(filepath)
        
        # Преобразование типов
        sample['x'] = sample['x'].astype(np.float32)
        sample['y'] = sample['y'].astype(np.float32)
        sample['firstx'] = np.float32(sample['x'][0])
        sample['deltax'] = ((np.float32(sample['firstx']) - np.float32(sample['lastx'])) / 
                           np.float32(sample['npoints']))
        sample['npoints'] = int(sample['npoints'])
        
        # Конвертация единиц измерения
        if sample.get('yunits') == "TRANSMISSION" or sample.get('yunits') == "TRANSMITTANCE":
            sample['y'] = convert_transmission_to_absorbance(sample['y'])
            sample['yunits'] = "ABSORBANCE"
            
        if sample.get('xunits') == "MICROMETERS":
            sample['x'] = convert_micrometers_to_wavenumber(sample['x'])
            sample['xunits'] = '1/CM'
            sample['firstx'] = np.float32(sample['x'][0])
            sample['lastx'] = np.float32(sample['x'][int(sample['npoints']) - 1])
            sample['deltax'] = ((np.float32(sample['firstx']) - np.float32(sample['lastx'])) / 
                               np.float32(sample['npoints']))
            sample['maxx'] = np.float32(max(sample['x']))
            sample['minx'] = np.float32(min(sample['x']))
        
        # Проверка порядка данных (должны быть от меньшего к большему)
        if sample['x'][0] > sample['x'][3]:
            sample['x'] = np.flip(sample['x'])
            sample['y'] = np.flip(sample['y'])
            sample['firstx'] = np.float32(sample['x'][0])
            sample['lastx'] = np.float32(sample['x'][int(sample['npoints']) - 1])
        
        # Проверка на NaN
        if np.isnan(sample['y']).any():
            print(f"Warning: NaN observed in Y for file {filepath}")
            
        return sample
    except Exception as e:
        print(f"Error reading file {filepath}: {e}")
        return None


def read_csv_spectrum(filepath):
    """
    Чтение спектра из CSV файла с подзаголовком
    
    Args:
        filepath: путь к CSV файлу
        
    Returns:
        dict: словарь с данными спектра или None при ошибке
    """
    try:
        # Чтение CSV с пропуском заголовка
        df = pd.read_csv(filepath, skiprows=1, header=None, names=['x', 'y'])
        df = df.dropna()
        
        x = df['x'].values.astype(np.float32)
        y = df['y'].values.astype(np.float32)
        
        # Проверка порядка
        if x[0] > x[-1]:
            x = np.flip(x)
            y = np.flip(y)
        
        return {
            'x': x,
            'y': y,
            'xunits': '1/CM',
            'yunits': 'ABSORBANCE',
            'npoints': len(x),
            'firstx': x[0],
            'lastx': x[-1]
        }
    except Exception as e:
        print(f"Error reading CSV file {filepath}: {e}")
        return None


def read_asc_spectrum(filepath):
    """
    Чтение спектра из ASC файла с подзаголовком
    
    Args:
        filepath: путь к ASC файлу
        
    Returns:
        dict: словарь с данными спектра или None при ошибке
    """
    try:
        # Чтение ASC файла (обычно это текстовый формат)
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Пропуск заголовка и чтение данных
        data_lines = []
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#'):
                try:
                    parts = line.split()
                    if len(parts) >= 2:
                        data_lines.append([float(parts[0]), float(parts[1])])
                except:
                    continue
        
        if not data_lines:
            return None
            
        df = pd.DataFrame(data_lines, columns=['x', 'y'])
        x = df['x'].values.astype(np.float32)
        y = df['y'].values.astype(np.float32)
        
        # Проверка порядка
        if x[0] > x[-1]:
            x = np.flip(x)
            y = np.flip(y)
        
        return {
            'x': x,
            'y': y,
            'xunits': '1/CM',
            'yunits': 'ABSORBANCE',
            'npoints': len(x),
            'firstx': x[0],
            'lastx': x[-1]
        }
    except Exception as e:
        print(f"Error reading ASC file {filepath}: {e}")
        return None


def find_peaks(y, thres=0.05, min_dist=10):
    """
    Поиск пиков в спектре
    
    Args:
        y: массив значений поглощения
        thres: порог для обнаружения пиков (доля от максимума)
        min_dist: минимальное расстояние между пиками
        
    Returns:
        array: индексы пиков
    """
    try:
        index = index_utils(np.array(y), thres=thres * max(y), min_dist=min_dist, thres_abs=True)
        return index
    except:
        return np.array([])


def create_peak_mask(y, peak_indices, num_neighbors=10):
    """
    Создание маски пиков с окрестностями
    
    Args:
        y: массив значений поглощения
        peak_indices: индексы пиков
        num_neighbors: количество соседей вокруг пика
        
    Returns:
        array: маска пиков
    """
    y_masked = np.zeros(len(y))
    
    for peak_idx in peak_indices:
        for k in range(num_neighbors):
            if peak_idx - k >= 0:
                y_masked[peak_idx - k] = 1 - (1 / num_neighbors) * k
            if peak_idx + k < len(y):
                y_masked[peak_idx + k] = 1 - (1 / num_neighbors) * k
    
    return y_masked


def process_spectrum_file(filepath, borders=[500, 4100], deltax=2, save_raw=True):
    """
    Полная обработка спектра из файла
    
    Args:
        filepath: путь к файлу спектра
        borders: границы интерполяции [нижняя, верхняя]
        deltax: шаг интерполяции
        save_raw: сохранять ли исходный спектр
        
    Returns:
        dict: словарь с обработанными данными или None
    """
    # Определение формата файла
    ext = os.path.splitext(filepath)[1].lower()
    
    # Чтение файла
    if ext == '.jdx' or ext == '':
        spectrum = read_jcamp_file(filepath)
    elif ext == '.csv':
        spectrum = read_csv_spectrum(filepath)
    elif ext == '.asc':
        spectrum = read_asc_spectrum(filepath)
    else:
        print(f"Unsupported file format: {ext}")
        return None
    
    if spectrum is None:
        return None
    
    # Сохранение исходных данных
    x_raw = spectrum['x'].copy()
    y_raw = spectrum['y'].copy()
    
    # Обработка спектра
    try:
        x_processed, y_processed = process_spectrum(
            spectrum['x'], 
            spectrum['y'], 
            borders=borders, 
            deltax=deltax
        )
    except Exception as e:
        print(f"Error processing spectrum {filepath}: {e}")
        return None
    
    # Поиск пиков
    peak_indices = find_peaks(y_processed)
    peak_mask = create_peak_mask(y_processed, peak_indices)
    
    result = {
        'x_raw': x_raw,
        'y_raw': y_raw,
        'x_processed': x_processed,
        'y_processed': y_processed,
        'peak_indices': peak_indices,
        'peak_mask': peak_mask,
        'metadata': {k: v for k, v in spectrum.items() if k not in ['x', 'y']}
    }
    
    return result

