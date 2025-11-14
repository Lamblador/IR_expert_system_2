"""
Анализ корреляций между 72 классами колебаний
Создание некоррелированного списка классов
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Опциональные импорты для визуализации
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False
    print("Warning: matplotlib/seaborn not available. Visualization will be skipped.")

# Добавление корневой директории проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.smarts_patterns import BONDS_TYPES_SMARTS_72


def analyze_correlations(
    labeled_csv_path='data/nist_ir_spectra_list_full_additional_labeled.csv',
    correlation_threshold=0.8,
    output_dir='data/correlation_analysis'
):
    """
    Анализ корреляций между 72 классами и создание некоррелированного списка
    
    Args:
        labeled_csv_path: путь к CSV с метками
        correlation_threshold: порог корреляции для исключения классов
        output_dir: директория для сохранения результатов
    """
    # Преобразование путей
    if not os.path.isabs(labeled_csv_path):
        labeled_csv_path = os.path.join(project_root, labeled_csv_path)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(project_root, output_dir)
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading labeled dataset from {labeled_csv_path}...")
    df = pd.read_csv(labeled_csv_path)
    
    # Получение колонок с метками 72 классов
    class_72_names = list(BONDS_TYPES_SMARTS_72.keys())
    labels_72_df = df[class_72_names].copy()
    
    print(f"Analyzing correlations for {len(class_72_names)} classes...")
    print(f"Dataset size: {len(labels_72_df)} samples")
    
    # Вычисление корреляционной матрицы
    print("Computing correlation matrix...")
    correlation_matrix = labels_72_df.corr(method='pearson')
    
    # Сохранение матрицы корреляций
    correlation_matrix_path = os.path.join(output_dir, 'correlation_matrix_72.csv')
    correlation_matrix.to_csv(correlation_matrix_path)
    print(f"Correlation matrix saved to {correlation_matrix_path}")
    
    # Визуализация корреляций (если доступна)
    if HAS_VISUALIZATION:
        print("Creating correlation heatmap...")
        try:
            plt.figure(figsize=(20, 16))
            sns.heatmap(correlation_matrix, 
                        cmap='coolwarm', 
                        center=0,
                        vmin=-1, 
                        vmax=1,
                        square=True,
                        fmt='.2f',
                        cbar_kws={"shrink": 0.8})
            plt.title('Correlation Matrix for 72 Bond Types', fontsize=16, pad=20)
            plt.tight_layout()
            heatmap_path = os.path.join(output_dir, 'correlation_heatmap_72.png')
            plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Heatmap saved to {heatmap_path}")
        except Exception as e:
            print(f"Warning: Could not create heatmap: {e}")
    else:
        print("Skipping heatmap visualization (matplotlib/seaborn not available)")
    
    # Поиск сильно коррелированных пар
    print(f"\nFinding highly correlated pairs (threshold: {correlation_threshold})...")
    high_corr_pairs = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            corr_value = correlation_matrix.iloc[i, j]
            if abs(corr_value) >= correlation_threshold:
                high_corr_pairs.append((
                    correlation_matrix.columns[i],
                    correlation_matrix.columns[j],
                    corr_value
                ))
    
    high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    
    print(f"Found {len(high_corr_pairs)} highly correlated pairs")
    
    # Сохранение списка сильно коррелированных пар
    high_corr_df = pd.DataFrame(high_corr_pairs, columns=['Class1', 'Class2', 'Correlation'])
    high_corr_path = os.path.join(output_dir, f'high_correlation_pairs_threshold_{correlation_threshold}.csv')
    high_corr_df.to_csv(high_corr_path, index=False)
    print(f"High correlation pairs saved to {high_corr_path}")
    
    # Создание некоррелированного списка классов
    print("\nCreating uncorrelated class list...")
    uncorrelated_classes = select_uncorrelated_classes(
        correlation_matrix, 
        threshold=correlation_threshold
    )
    
    print(f"Selected {len(uncorrelated_classes)} uncorrelated classes out of {len(class_72_names)}")
    
    # Сохранение некоррелированного списка
    uncorrelated_df = pd.DataFrame({
        'class_name': uncorrelated_classes,
        'original_index': [class_72_names.index(c) for c in uncorrelated_classes]
    })
    uncorrelated_path = os.path.join(output_dir, f'uncorrelated_classes_threshold_{correlation_threshold}.csv')
    uncorrelated_df.to_csv(uncorrelated_path, index=False)
    print(f"Uncorrelated classes saved to {uncorrelated_path}")
    
    # Создание словаря некоррелированных классов для использования в коде
    uncorrelated_dict = {name: BONDS_TYPES_SMARTS_72[name] for name in uncorrelated_classes}
    
    # Сохранение в формате Python словаря
    dict_path = os.path.join(output_dir, f'uncorrelated_classes_dict_threshold_{correlation_threshold}.py')
    with open(dict_path, 'w', encoding='utf-8') as f:
        f.write("# Некоррелированные классы колебаний (порог корреляции: {})\n".format(correlation_threshold))
        f.write("# Автоматически сгенерировано из анализа корреляций\n\n")
        f.write("BONDS_TYPES_SMARTS_72_UNCORRELATED = {\n")
        for name, pattern in uncorrelated_dict.items():
            # Правильная обработка списков
            if isinstance(pattern, list):
                # Экранирование кавычек в строках списка
                pattern_str = "[" + ", ".join([f"'{p}'" for p in pattern]) + "]"
                f.write(f"    '{name}': {pattern_str},\n")
            else:
                # Экранирование кавычек в строке
                pattern_escaped = pattern.replace("'", "\\'")
                f.write(f"    '{name}': '{pattern_escaped}',\n")
        f.write("}\n")
    print(f"Python dictionary saved to {dict_path}")
    
    # Статистика
    print("\n" + "="*60)
    print("CORRELATION ANALYSIS SUMMARY")
    print("="*60)
    print(f"Total classes: {len(class_72_names)}")
    print(f"Uncorrelated classes: {len(uncorrelated_classes)}")
    print(f"Removed classes: {len(class_72_names) - len(uncorrelated_classes)}")
    print(f"Correlation threshold: {correlation_threshold}")
    print(f"High correlation pairs found: {len(high_corr_pairs)}")
    print("="*60)
    
    return uncorrelated_classes, correlation_matrix, high_corr_pairs


def select_uncorrelated_classes(correlation_matrix, threshold=0.8):
    """
    Выбор некоррелированных классов используя жадный алгоритм
    
    Args:
        correlation_matrix: матрица корреляций
        threshold: порог корреляции
        
    Returns:
        list: список некоррелированных классов
    """
    classes = list(correlation_matrix.columns)
    selected = []
    excluded = set()
    
    # Сортируем классы по частоте (если доступна статистика)
    # Иначе используем порядок по умолчанию
    
    for class_name in classes:
        if class_name in excluded:
            continue
        
        # Проверяем корреляцию с уже выбранными классами
        can_add = True
        for selected_class in selected:
            corr = abs(correlation_matrix.loc[class_name, selected_class])
            if corr >= threshold:
                can_add = False
                break
        
        if can_add:
            selected.append(class_name)
            # Исключаем все сильно коррелированные классы
            for other_class in classes:
                if other_class not in excluded and other_class != class_name:
                    corr = abs(correlation_matrix.loc[class_name, other_class])
                    if corr >= threshold:
                        excluded.add(other_class)
    
    return selected


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze correlations between 72 bond type classes')
    parser.add_argument('--input', type=str,
                       default='data/nist_ir_spectra_list_full_additional_labeled.csv',
                       help='Path to labeled CSV file')
    parser.add_argument('--threshold', type=float, default=0.8,
                       help='Correlation threshold for excluding classes')
    parser.add_argument('--output', type=str, default='data/correlation_analysis',
                       help='Output directory for analysis results')
    
    args = parser.parse_args()
    
    analyze_correlations(
        labeled_csv_path=args.input,
        correlation_threshold=args.threshold,
        output_dir=args.output
    )
