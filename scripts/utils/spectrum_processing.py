"""
Утилиты для обработки ИК спектров
Функции для интерполяции, паддинга и нормализации спектров
"""

import numpy as np
from scipy import interpolate


def padding_ir_below(x, y, low_border):
    """
    Добавление паддинга к спектру снизу (до нижней границы)
    
    Args:
        x: массив волновых чисел
        y: массив значений поглощения
        low_border: нижняя граница для паддинга
        
    Returns:
        x, y: дополненные массивы в виде списков
    """
    x, y = list(x), list(y)
    deltax = x[1] - x[0]
    next_x = x[0] - deltax
    while next_x > low_border:
        x.insert(0, next_x)
        y.insert(0, y[0])
        next_x = x[0] - deltax
    # Последняя итерация чтобы выйти за границу интерполирования
    x.insert(0, next_x)
    y.insert(0, y[0])
    next_x = x[0] - deltax
    return x, y


def padding_ir_above(x, y, high_border):
    """
    Добавление паддинга к спектру сверху (до верхней границы)
    
    Args:
        x: массив волновых чисел
        y: массив значений поглощения
        high_border: верхняя граница для паддинга
        
    Returns:
        x, y: дополненные массивы в виде списков
    """
    x, y = list(x), list(y)
    deltax = x[1] - x[0]
    next_x = x[-1] + deltax
    while next_x < high_border:
        x.append(next_x)
        y.append(y[-1])
        next_x = x[-1] + deltax
    # Последняя итерация чтобы выйти за границу интерполирования
    x.append(next_x)
    y.append(y[-1])
    next_x = x[-1] + deltax
    return x, y


def interpolate_in_borders_with_delta(x, y, borders=[500, 4100], deltax=2):
    """
    Интерполяция спектра в заданных границах с заданным шагом
    
    Args:
        x: массив волновых чисел
        y: массив значений поглощения
        borders: список [нижняя_граница, верхняя_граница]
        deltax: шаг интерполяции
        
    Returns:
        x_new, y_new: новые массивы с заданным шагом
    """
    x, y = list(x), list(y)
    # Используем bounds_error=False и fill_value='extrapolate' для обработки границ
    f = interpolate.interp1d(x, y, bounds_error=False, fill_value='extrapolate')
    # Используем np.arange для точного контроля шага
    x_new = np.arange(borders[0], borders[1] + deltax, deltax)
    # Ограничиваем верхнюю границу
    x_new = x_new[x_new <= borders[1]]
    y_new = f(x_new)
    
    return x_new, y_new


def process_spectrum(x, y, borders=[500, 4100], deltax=2):
    """
    Полная обработка спектра: паддинг и интерполяция
    
    Args:
        x: массив волновых чисел
        y: массив значений поглощения
        borders: список [нижняя_граница, верхняя_граница]
        deltax: шаг интерполяции
        
    Returns:
        x_processed, y_processed: обработанные массивы
    """
    # Паддинг снизу
    x_padded, y_padded = padding_ir_below(x, y, borders[0])
    
    # Паддинг сверху
    x_padded, y_padded = padding_ir_above(x_padded, y_padded, borders[1])
    
    # Интерполяция
    x_processed, y_processed = interpolate_in_borders_with_delta(
        x_padded, y_padded, borders=borders, deltax=deltax
    )
    
    return x_processed, y_processed


def normalize_spectrum(y):
    """
    Нормализация спектра к диапазону [0, 1]
    
    Args:
        y: массив значений поглощения
        
    Returns:
        y_normalized: нормализованный массив
    """
    y_min = np.min(y)
    y_max = np.max(y)
    if y_max - y_min > 0:
        y_normalized = (y - y_min) / (y_max - y_min)
    else:
        y_normalized = y
    return y_normalized


def convert_transmission_to_absorbance(y_transmission):
    """
    Конвертация из пропускания в поглощение
    
    Args:
        y_transmission: массив значений пропускания
        
    Returns:
        y_absorbance: массив значений поглощения
    """
    return 1 - y_transmission


def convert_micrometers_to_wavenumber(x_micrometers):
    """
    Конвертация из микрометров в волновые числа (cm^-1)
    
    Args:
        x_micrometers: массив волновых чисел в микрометрах
        
    Returns:
        x_wavenumber: массив волновых чисел в cm^-1
    """
    return 10000 / x_micrometers

