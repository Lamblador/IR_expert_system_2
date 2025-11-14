# Руководство по использованию IR Expert System

## Содержание

1. [Подготовка данных](#подготовка-данных)
2. [Обучение моделей](#обучение-моделей)
3. [Добавление новых спектров](#добавление-новых-спектров)
4. [Визуализация](#визуализация)
5. [Дообучение моделей](#дообучение-моделей)
6. [Подготовка датасета для Hugging Face](#подготовка-датасета-для-hugging-face)

## Подготовка данных

### Обработка спектров

Скрипт `scripts/data_preparation/process_spectra.py` содержит функции для обработки спектров из различных форматов.

**Пример использования:**

```python
from scripts.data_preparation.process_spectra import process_spectrum_file

# Обработка JCAMP файла
result = process_spectrum_file(
    'spectrum.jdx',
    borders=[500, 4100],
    deltax=2,
    save_raw=True
)

# result содержит:
# - x_raw, y_raw: исходные данные
# - x_processed, y_processed: обработанные данные
# - peak_indices: индексы пиков
# - peak_mask: маска пиков
```

### Подготовка полного датасета

```bash
python scripts/data_preparation/prepare_dataset.py \
    --dataset dataset4 \
    --labels data/nist_ir_spectra_list_with_72_bonds.csv \
    --output data/datasets/prepared_dataset.pkl \
    --borders 500 4100 \
    --deltax 2
```

## Обучение моделей

### Обучение на 17 классах

```bash
python scripts/training/train_17cls.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --model resnet1d \
    --hidden_size 34 \
    --batch_size 32 \
    --epochs 100 \
    --lr 0.001 \
    --device cuda \
    --output models \
    --version v1.0.0
```

**Параметры:**
- `--dataset`: путь к датасету
- `--model`: тип модели (`resnet1d` или `attention`)
- `--hidden_size`: размер скрытых слоев (по умолчанию 34)
- `--batch_size`: размер батча (по умолчанию 32)
- `--epochs`: количество эпох (по умолчанию 100)
- `--lr`: learning rate (по умолчанию 0.001)
- `--device`: устройство (`cpu` или `cuda`)
- `--output`: директория для сохранения модели
- `--version`: версия модели

### Обучение на 72 классах

```bash
python scripts/training/train_72cls.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --model resnet1d \
    --hidden_size 34 \
    --batch_size 32 \
    --epochs 100 \
    --lr 0.001 \
    --device cuda \
    --output models \
    --version v1.0.0
```

Параметры аналогичны обучению на 17 классах.

## Добавление новых спектров

### Добавление спектра с CAS номером

```bash
python scripts/data_preparation/add_new_spectrum.py \
    spectrum.csv \
    --output data/datasets/prepared_dataset.pkl \
    --cas "64-17-5" \
    --name "Ethanol"
```

### Добавление спектра без CAS (только SMILES)

```bash
python scripts/data_preparation/add_new_spectrum.py \
    spectrum.csv \
    --output data/datasets/prepared_dataset.pkl \
    --smiles "CCO" \
    --name "Ethanol"
```

### Добавление спектра с InChI

```bash
python scripts/data_preparation/add_new_spectrum.py \
    spectrum.asc \
    --output data/datasets/prepared_dataset.pkl \
    --inchi "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3" \
    --name "Ethanol"
```

**Поддерживаемые форматы:**
- CSV: файл с подзаголовком и двумя колонками (x, y)
- ASC: текстовый файл с подзаголовком и данными спектра

**Параметры:**
- `spectrum_file`: путь к файлу спектра
- `--output`: путь к файлу датасета
- `--smiles`: SMILES строка (если нет CAS)
- `--inchi`: InChI строка (если нет CAS)
- `--cas`: CAS номер (опционально)
- `--name`: название соединения (опционально)
- `--borders`: границы обработки спектра [low, high] (по умолчанию 500 4100)
- `--deltax`: шаг интерполяции (по умолчанию 2)

## Визуализация

### GradCAM визуализация

```python
from scripts.visualization.gradcam import visualize_gradcam_for_classes
from scripts.utils.models import IrResnet1d
import torch

# Загрузка модели
model = IrResnet1d(hidden_size=34, class_nums=17, input_channels=3)
model.load_state_dict(torch.load('models/v1.0.0/v1.0.0.pt'))
model.eval()

# Загрузка спектра
spectrum = torch.randn(3, 1800)  # [channels, length]
x_values = np.arange(500, 4100, 2)

# Названия классов
class_names = ['alkane', 'methyl', 'alkene', ...]  # 17 классов

# Визуализация
visualizations = visualize_gradcam_for_classes(
    model,
    spectrum,
    x_values,
    class_names,
    target_layer=model.layer4[0],  # Слой для анализа
    device='cpu'
)

# Сохранение графиков
for class_name, viz_data in visualizations.items():
    viz_data['figure'].savefig(f'gradcam_{class_name}.png')
```

## Дообучение моделей

### Дообучение для новых классов

```bash
python scripts/training/fine_tune_new_classes.py \
    --model models/v1.0.0/v1.0.0.pt \
    --dataset data/datasets/prepared_dataset.pkl \
    --old_classes 17 \
    --new_classes 5 \
    --new_class_columns "new_class1" "new_class2" "new_class3" "new_class4" "new_class5" \
    --freeze_old \
    --epochs 50 \
    --lr 0.0001 \
    --device cuda
```

**Параметры:**
- `--model`: путь к предобученной модели
- `--dataset`: путь к датасету с новыми классами
- `--old_classes`: количество старых классов
- `--new_classes`: количество новых классов
- `--new_class_columns`: список названий новых классов
- `--freeze_old`: заморозить старые слои (рекомендуется)
- `--epochs`: количество эпох дообучения (меньше чем при полном обучении)
- `--lr`: learning rate (меньше чем при полном обучении, например 0.0001)

## Подготовка датасета для Hugging Face

### Конвертация в формат Hugging Face

```bash
python scripts/data_preparation/prepare_hf_dataset.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --output data/hf_dataset \
    --borders 500 4100 \
    --deltax 2
```

**Параметры:**
- `--dataset`: путь к датасету
- `--output`: директория для сохранения HF датасета
- `--borders`: границы спектра [low, high]
- `--deltax`: шаг интерполяции
- `--no-fill`: не заполнять отсутствующие SMILES/InChI

### Использование датасета из Hugging Face

После загрузки на Hugging Face, датасет можно использовать так:

```python
from datasets import load_dataset

dataset = load_dataset("username/ir_spectra_dataset")
train_data = dataset['train']
val_data = dataset['validation']
test_data = dataset['test']
```

## Анализ корреляций классов

```bash
python scripts/data_preparation/analyze_correlations.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --classes 72 \
    --output data/analysis
```

Результаты сохраняются в:
- `correlation_matrix_72.png` - визуализация матрицы корреляции
- `correlation_matrix_72.csv` - матрица корреляции
- `high_correlation_pairs_72.csv` - список сильно скоррелированных пар
- `class_clusters_72.txt` - кластеры похожих классов

## Предложение новых классов

```bash
python scripts/data_preparation/propose_new_classes.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --min_frequency 100 \
    --output data/analysis \
    --sample_size 5000
```

**Параметры:**
- `--dataset`: путь к датасету
- `--min_frequency`: минимальная частота встречаемости триады
- `--output`: директория для сохранения результатов
- `--sample_size`: размер выборки для анализа (None для всего датасета)

Результаты сохраняются в:
- `proposed_triads.json` - JSON с предложенными триадами
- `triad_smarts_patterns.py` - SMARTS паттерны для использования
- `triad_statistics.txt` - статистика по триадам

