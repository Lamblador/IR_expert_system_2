"""
Скрипт для миграции файлов в новый репозиторий
Автоматически сгенерирован
"""

import os
import shutil
import json
import glob
from pathlib import Path

# Пути
source_root = Path(__file__).parent.parent.parent  # Корень проекта (на уровень выше scripts)
target_root = Path(r"D:\Programms Files\YaDisk\MSU AI\GitRep\IR_expert_system_2")
migration_list = source_root / "migration_files.json"  # Файл в корне проекта

# Загрузка списка миграции
with open(migration_list, 'r', encoding='utf-8') as f:
    migration_info = json.load(f)

print("Starting migration...")
print(f"Source: {source_root}")
print(f"Target: {target_root}")

# Создание структуры директорий
dirs_to_create = [
    'scripts/data_preparation',
    'scripts/utils',
    'scripts/training',
    'scripts/migration',
    'models',
    'models/v2.1.0',
    'models/v0.5.1.50',
    'models/v1.5.1.50',
    'data',
    'data/correlation_analysis',
    'docs',
    'tests'
]

for dir_path in dirs_to_create:
    (target_root / dir_path).mkdir(parents=True, exist_ok=True)

# Копирование файлов
files_copied = 0
files_skipped = 0

for category, patterns in migration_info['migration_files'].items():
    print(f"\nProcessing {category}...")
    for pattern in patterns:
        # Обработка паттернов с wildcards
        if '*' in pattern:
            # Использование glob для поиска файлов по паттерну
            source_pattern = source_root / pattern
            matched_files = glob.glob(str(source_pattern), recursive=True)
            
            if matched_files:
                for source_file in matched_files:
                    source_path = Path(source_file)
                    # Вычисление относительного пути от корня проекта
                    rel_path = source_path.relative_to(source_root)
                    target_path = target_root / rel_path
                    
                    # Создание директории назначения
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    if source_path.is_file():
                        shutil.copy2(source_path, target_path)
                        files_copied += 1
                        print(f"  Copied: {rel_path}")
                    elif source_path.is_dir():
                        if target_path.exists():
                            shutil.rmtree(target_path)
                        shutil.copytree(source_path, target_path)
                        files_copied += 1
                        print(f"  Copied directory: {rel_path}")
            else:
                files_skipped += 1
                print(f"  Skipped (no matches): {pattern}")
        else:
            # Обработка конкретных файлов/директорий
            source_path = source_root / pattern
            if source_path.exists():
                target_path = target_root / pattern
                target_path.parent.mkdir(parents=True, exist_ok=True)
                
                if source_path.is_file():
                    shutil.copy2(source_path, target_path)
                    files_copied += 1
                    print(f"  Copied: {pattern}")
                elif source_path.is_dir():
                    if target_path.exists():
                        shutil.rmtree(target_path)
                    shutil.copytree(source_path, target_path)
                    files_copied += 1
                    print(f"  Copied directory: {pattern}")
            else:
                files_skipped += 1
                print(f"  Skipped (not found): {pattern}")

print(f"\nMigration complete!")
print(f"Files copied: {files_copied}")
print(f"Files skipped: {files_skipped}")
