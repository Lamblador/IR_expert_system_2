"""
Разметка молекул на классы функциональных групп и колебаний
"""

import pandas as pd
import numpy as np
from tqdm import tqdm

from scripts.utils.smarts_patterns import (
    identify_functional_groups_17,
    identify_bond_types_72
)


def label_17_classes(df, inchi_column='InChi'):
    """
    Разметка датасета на 17 классов функциональных групп
    
    Args:
        df: DataFrame с колонкой InChi
        inchi_column: название колонки с InChi
        
    Returns:
        DataFrame: исходный DataFrame с добавленными колонками меток
    """
    from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17
    
    column_names = list(FUNC_GROUP_SMARTS_17.keys())
    target_df = pd.DataFrame(index=df.index, columns=column_names)
    
    for ind, (_, row) in tqdm(enumerate(df.iterrows()), total=len(df), desc="Labeling 17 classes"):
        inchi = row[inchi_column]
        if pd.notna(inchi):
            labels = identify_functional_groups_17(inchi)
            if labels is not None:
                target_df.iloc[ind, :] = labels
            else:
                target_df.iloc[ind, :] = [0] * 17
        else:
            target_df.iloc[ind, :] = [0] * 17
    
    # Объединение с исходным DataFrame
    result_df = df.join(target_df)
    
    return result_df


def label_72_classes(df, inchi_column='InChi'):
    """
    Разметка датасета на 72 класса колебаний
    
    Args:
        df: DataFrame с колонкой InChi
        inchi_column: название колонки с InChi
        
    Returns:
        DataFrame: исходный DataFrame с добавленными колонками меток
    """
    from scripts.utils.smarts_patterns import BONDS_TYPES_SMARTS_72
    
    column_names = list(BONDS_TYPES_SMARTS_72.keys())
    target_df = pd.DataFrame(index=df.index, columns=column_names)
    
    for ind, (_, row) in tqdm(enumerate(df.iterrows()), total=len(df), desc="Labeling 72 classes"):
        inchi = row[inchi_column]
        if pd.notna(inchi):
            labels = identify_bond_types_72(inchi)
            if labels is not None:
                target_df.iloc[ind, :] = labels
            else:
                target_df.iloc[ind, :] = [0] * 72
        else:
            target_df.iloc[ind, :] = [0] * 72
    
    # Объединение с исходным DataFrame
    result_df = df.join(target_df)
    
    return result_df


def label_all_classes(df, inchi_column='InChi'):
    """
    Разметка датасета на все классы (17 + 72)
    
    Args:
        df: DataFrame с колонкой InChi
        inchi_column: название колонки с InChi
        
    Returns:
        DataFrame: исходный DataFrame с добавленными колонками меток
    """
    df_labeled_17 = label_17_classes(df, inchi_column=inchi_column)
    df_labeled_all = label_72_classes(df_labeled_17, inchi_column=inchi_column)
    
    return df_labeled_all

