# IR Expert System 2

Облегченная версия системы экспертизы ИК-спектров для локальных задач и быстрой загрузки в Google Colab.

## Описание

Этот репозиторий содержит оптимизированную версию IR Expert System с минимальным набором необходимых файлов для работы с моделями классификации ИК-спектров. Полный датасет доступен на [Hugging Face Hub](https://huggingface.co/datasets).

## Структура проекта

```
IR_expert_system_2/
├── scripts/
│   ├── data_preparation/    # Скрипты подготовки данных
│   ├── utils/                # Утилиты (SMARTS паттерны, модели, датасеты)
│   ├── training/             # Скрипты обучения моделей
│   └── migration/             # Скрипты миграции
├── models/                   # Обученные модели
├── data/                     # Минимальные данные и конфигурации
├── docs/                     # Документация
├── tests/                    # Тесты
├── requirements.txt          # Зависимости
└── README.md                 # Этот файл
```

## Установка

### Локальная установка

```bash
# Клонирование репозитория
git clone https://github.com/Lamblador/IR_expert_system_2.git
cd IR_expert_system_2

# Создание виртуального окружения
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows

# Установка зависимостей
pip install -r requirements.txt
```

### Использование в Google Colab

```python
# Установка библиотек
!pip install datasets torch rdkit-pypi pandas numpy scikit-learn

# Клонирование репозитория
!git clone https://github.com/Lamblador/IR_expert_system_2.git
%cd IR_expert_system_2

# Импорт необходимых модулей
from scripts.utils.models import IrResnet1d, IrResnet2d
from scripts.data_preparation.load_dataset import load_ir_dataset
```

## Загрузка датасета

### Из Hugging Face Hub

```python
from scripts.data_preparation.load_dataset import load_ir_dataset

# Загрузка полного датасета
dataset = load_ir_dataset(repo_id='username/ir-spectra-dataset')

# Доступ к данным
train_data = dataset['train']
val_data = dataset['validation']
test_data = dataset['test']

print(f"Train samples: {len(train_data)}")
print(f"Features: {train_data[0].keys()}")
```

### Локальная загрузка

```python
# Если датасет уже скачан локально
dataset = load_ir_dataset(local_path='path/to/dataset')
```

## Использование моделей

### Загрузка предобученной модели

```python
import torch
from scripts.utils.models import IrResnet1d

# Загрузка модели для 17 классов
model = IrResnet1d(input_size=1800, hidden_size=50, num_classes=17)
model.load_state_dict(torch.load('models/v0.5.1.50/v0.5.1.50.pt'))
model.eval()

# Загрузка модели для 72 классов
model_72 = IrResnet1d(input_size=1800, hidden_size=50, num_classes=72)
model_72.load_state_dict(torch.load('models/v1.5.1.72/v1.5.1.72.pt'))
model_72.eval()
```

### Предсказание на новых данных

```python
import numpy as np
import torch

# Подготовка спектра (1800 точек, диапазон 500-4100 cm⁻¹)
spectrum = np.random.rand(1800)  # Ваш спектр здесь
spectrum_tensor = torch.FloatTensor(spectrum).unsqueeze(0)

# Предсказание
with torch.no_grad():
    predictions = model(spectrum_tensor)
    probabilities = torch.sigmoid(predictions)
    
# Получение классов
class_names_17 = [...]  # Список из 17 классов
threshold = 0.5
predicted_classes = [class_names_17[i] for i, prob in enumerate(probabilities[0]) if prob > threshold]
```

## Обучение моделей

```python
from scripts.training.train_17cls import train_17cls_model

# Обучение модели на 17 классах
model, trainer, stats = train_17cls_model(
    dataset_path='path/to/dataset.pkl',
    model_type='resnet1d',
    hidden_size=50,
    batch_size=32,
    epochs=100,
    lr=0.001,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    output_dir='models',
    version='v1.0.0'
)
```

## Классы классификации

### 17 функциональных групп
- alkane, methyl, alkene, alkyne
- alcohols, amines, nitriles
- aromatics, alkyl halides
- esters, ketones, aldehydes
- carboxylic acids, ether
- acyl halides, amides, nitro

### 72 типа колебаний
Полный список доступен в `scripts/utils/smarts_patterns.py`

### Некоррелированные классы
Подмножество из 72 классов без высокой корреляции (порог 0.8). 
Создается автоматически при анализе корреляций.

## Подготовка данных

### Создание полных меток

```bash
python scripts/data_preparation/create_full_labels.py \
    --input data/nist_ir_spectra_list_full_additional.csv \
    --output data/nist_ir_spectra_list_full_additional_labeled.csv
```

### Анализ корреляций

```bash
python scripts/data_preparation/analyze_correlations.py \
    --input data/nist_ir_spectra_list_full_additional_labeled.csv \
    --threshold 0.8 \
    --output data/correlation_analysis
```

### Подготовка HF датасета

```bash
python scripts/data_preparation/prepare_hf_dataset.py \
    --dataset-name dataset4 \
    --labels data/nist_ir_spectra_list_full_additional_labeled.csv \
    --class-types all \
    --correlation-threshold 0.8 \
    --output path/to/output
```

## Загрузка на Hugging Face

```bash
python scripts/data_preparation/upload_to_hf.py \
    --dataset path/to/dataset \
    --repo-id username/ir-spectra-dataset \
    --private  # опционально, для приватного репозитория
```

## Тестирование

```bash
# Запуск всех тестов
python tests/run_tests.py

# Запуск конкретного теста
python -m pytest tests/test_all_functions.py::TestModels
```

## Требования

Основные зависимости:
- Python >= 3.8
- PyTorch >= 1.9.0
- RDKit
- pandas, numpy
- scikit-learn
- datasets (Hugging Face)
- huggingface_hub (для загрузки на HF)

Полный список в `requirements.txt`

## Автор

Koshelev Daniil (Lomonosov MSU)

## Лицензия

MIT License

## Ссылки

- [Полный датасет на Hugging Face](https://huggingface.co/datasets) Lamblador/IRSpectra (Может быть некоторое время недоступным)
- [Исходный репозиторий](https://github.com/Lamblador/IR_expert_system) (более 3 ГБ)
- 

## Поддержка

Для вопросов и предложений создавайте Issues в репозитории.

