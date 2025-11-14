"""
Подготовка файлов для миграции в новый репозиторий
Определение лучших моделей и создание списка файлов для копирования
"""

import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime

# Добавление корневой директории проекта в путь
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def analyze_model_statistics(models_dir='models'):
    """
    Анализ статистик моделей для определения лучших версий
    
    Args:
        models_dir: директория с моделями
        
    Returns:
        dict: информация о лучших моделях
    """
    if not os.path.isabs(models_dir):
        models_dir = os.path.join(project_root, models_dir)
    
    best_models = {
        '17_classes': None,
        '72_classes': None,
        'all': []
    }
    
    # По плану: v1.5.1.72 для 72 классов и v0.5.1.50 для 17 классов
    # Также проверяем последние версии v2.1.1 и v2.1.0
    
    model_candidates = {
        '17_classes': [
            'v0.5.1.50/v0.5.1.50.pt',
            'v2.1.1/v2.1.1.34.pt',
            'v2.1.0/v2.1.0.34.pt'
        ],
        '72_classes': [
            'v1.5.1.72/v1.5.1.72.pt',
            'v1.5.1.50/v1.5.1.50.pt'
        ]
    }
    
    found_models = {
        '17_classes': [],
        '72_classes': []
    }
    
    # Поиск моделей
    for model_type, candidates in model_candidates.items():
        for candidate in candidates:
            model_path = os.path.join(models_dir, candidate)
            if os.path.exists(model_path):
                # Поиск связанных файлов
                model_dir = os.path.dirname(model_path)
                model_name = os.path.basename(model_path)
                base_name = model_name.replace('.pt', '')
                
                related_files = []
                if os.path.exists(model_path):
                    related_files.append(candidate)
                
                # Поиск файлов параметров
                param_file = os.path.join(model_dir, f'{base_name}_model_param')
                if os.path.exists(param_file):
                    related_files.append(candidate.replace('.pt', '_model_param'))
                
                optim_file = os.path.join(model_dir, f'{base_name}_optim_param')
                if os.path.exists(optim_file):
                    related_files.append(candidate.replace('.pt', '_optim_param'))
                
                # Поиск статистики
                stats_file = os.path.join(model_dir, f'{base_name}_statistics.txt')
                if os.path.exists(stats_file):
                    related_files.append(candidate.replace('.pt', '_statistics.txt'))
                
                found_models[model_type].append({
                    'path': candidate,
                    'full_path': model_path,
                    'related_files': related_files,
                    'size': os.path.getsize(model_path) if os.path.exists(model_path) else 0
                })
    
    # Выбор лучших моделей
    if found_models['17_classes']:
        # Предпочтение более новым версиям
        best_models['17_classes'] = max(
            found_models['17_classes'],
            key=lambda x: ('v2' in x['path'], x['size'])
        )
    
    if found_models['72_classes']:
        # Предпочтение версиям для 72 классов
        best_models['72_classes'] = max(
            found_models['72_classes'],
            key=lambda x: ('72' in x['path'], x['size'])
        )
    
    return best_models, found_models


def create_migration_list(
    output_file='migration_files.json',
    target_dir='D:/Programming/Python/IR_expert_system_2'
):
    """
    Создание списка файлов для миграции
    
    Args:
        output_file: путь к выходному JSON файлу со списком
        target_dir: целевая директория для нового репозитория
    """
    # Определение лучших моделей
    print("Analyzing models...")
    best_models, all_models = analyze_model_statistics()
    
    # Структура файлов для миграции
    migration_files = {
        'scripts': [
            'scripts/data_preparation/*.py',
            'scripts/utils/*.py',
            'scripts/training/*.py',
            'scripts/migration/*.py'
        ],
        'models': [],
        'data': [
            'data/nist_ir_spectra_list_full_additional_labeled.csv',
            'data/correlation_analysis/*'
        ],
        'docs': [
            'docs/*.md'
        ],
        'tests': [
            'tests/*.py'
        ],
        'root': [
            'requirements.txt',
            '.gitignore'
        ]
    }
    
    # Добавление лучших моделей
    if best_models['17_classes']:
        migration_files['models'].extend([
            f"models/{f}" for f in best_models['17_classes']['related_files']
        ])
        print(f"Selected 17-class model: {best_models['17_classes']['path']}")
    
    if best_models['72_classes']:
        migration_files['models'].extend([
            f"models/{f}" for f in best_models['72_classes']['related_files']
        ])
        print(f"Selected 72-class model: {best_models['72_classes']['path']}")
    
    # Сохранение списка
    migration_info = {
        'timestamp': datetime.now().isoformat(),
        'target_directory': target_dir,
        'best_models': {
            '17_classes': best_models['17_classes']['path'] if best_models['17_classes'] else None,
            '72_classes': best_models['72_classes']['path'] if best_models['72_classes'] else None
        },
        'migration_files': migration_files,
        'all_models_found': {
            '17_classes': [m['path'] for m in all_models['17_classes']],
            '72_classes': [m['path'] for m in all_models['72_classes']]
        }
    }
    
    output_path = os.path.join(project_root, output_file)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(migration_info, f, indent=2, ensure_ascii=False)
    
    print(f"\nMigration list saved to: {output_path}")
    print(f"Target directory: {target_dir}")
    
    return migration_info


def create_migration_script(
    migration_list_file='migration_files.json',
    target_dir='D:/Programming/Python/IR_expert_system_2'
):
    """
    Создание скрипта для автоматической миграции
    
    Args:
        migration_list_file: путь к файлу со списком миграции
        target_dir: целевая директория
    """
    script_content = f'''"""
Скрипт для миграции файлов в новый репозиторий
Автоматически сгенерирован
"""

import os
import shutil
import json
from pathlib import Path

# Пути
source_root = Path(__file__).parent.parent
target_root = Path(r"{target_dir}")
migration_list = source_root / "{migration_list_file}"

# Загрузка списка миграции
with open(migration_list, 'r', encoding='utf-8') as f:
    migration_info = json.load(f)

print("Starting migration...")
print(f"Source: {{source_root}}")
print(f"Target: {{target_root}}")

# Создание структуры директорий
dirs_to_create = [
    'scripts/data_preparation',
    'scripts/utils',
    'scripts/training',
    'scripts/migration',
    'models',
    'data',
    'docs',
    'tests'
]

for dir_path in dirs_to_create:
    (target_root / dir_path).mkdir(parents=True, exist_ok=True)

# Копирование файлов
files_copied = 0
files_skipped = 0

for category, patterns in migration_info['migration_files'].items():
    print(f"\\nProcessing {{category}}...")
    for pattern in patterns:
        # Простая обработка паттернов (без glob для упрощения)
        if '*' in pattern:
            # Обработка wildcards
            base_pattern = pattern.replace('*', '')
            source_path = source_root / pattern.replace('*', '')
            if source_path.exists():
                if source_path.is_dir():
                    # Копирование директории
                    target_path = target_root / pattern.replace('*', '')
                    if target_path.exists():
                        shutil.rmtree(target_path)
                    shutil.copytree(source_path, target_path)
                    files_copied += 1
                else:
                    # Копирование файла
                    target_path = target_root / pattern
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_path, target_path)
                    files_copied += 1
        else:
            source_path = source_root / pattern
            if source_path.exists():
                target_path = target_root / pattern
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, target_path)
                files_copied += 1
            else:
                files_skipped += 1
                print(f"  Skipped (not found): {{pattern}}")

print(f"\\nMigration complete!")
print(f"Files copied: {{files_copied}}")
print(f"Files skipped: {{files_skipped}}")
'''
    
    script_path = os.path.join(project_root, 'scripts/migration/migrate.py')
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print(f"Migration script created: {script_path}")
    return script_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare files for migration to new repository')
    parser.add_argument('--target-dir', type=str,
                       default='D:/Programming/Python/IR_expert_system_2',
                       help='Target directory for new repository')
    parser.add_argument('--output', type=str, default='migration_files.json',
                       help='Output JSON file with migration list')
    parser.add_argument('--create-script', action='store_true',
                       help='Create migration script')
    
    args = parser.parse_args()
    
    migration_info = create_migration_list(
        output_file=args.output,
        target_dir=args.target_dir
    )
    
    if args.create_script:
        create_migration_script(
            migration_list_file=args.output,
            target_dir=args.target_dir
        )

