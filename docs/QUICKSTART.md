# Быстрый старт

## Установка

1. Клонируйте репозиторий
2. Установите зависимости:
```bash
pip install -r requirements.txt
```

## Базовый workflow

### 1. Подготовка датасета

```bash
python scripts/data_preparation/prepare_dataset.py \
    --dataset dataset4 \
    --labels data/nist_ir_spectra_list_with_72_bonds.csv \
    --output data/datasets/prepared_dataset.pkl
```

### 2. Обучение модели

**17 классов:**
```bash
python scripts/training/train_17cls.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --model resnet1d \
    --epochs 100 \
    --device cuda
```

**72 класса:**
```bash
python scripts/training/train_72cls.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --model resnet1d \
    --epochs 100 \
    --device cuda
```

### 3. Добавление нового спектра

```bash
python scripts/data_preparation/add_new_spectrum.py \
    spectrum.csv \
    --output data/datasets/prepared_dataset.pkl \
    --smiles "CCO" \
    --name "Ethanol"
```

### 4. Подготовка для Hugging Face

```bash
python scripts/data_preparation/prepare_hf_dataset.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --output data/hf_dataset
```

## Анализ данных

### Анализ корреляций

```bash
python scripts/data_preparation/analyze_correlations.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --classes 72 \
    --output data/analysis
```

### Предложение новых классов

```bash
python scripts/data_preparation/propose_new_classes.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --min_frequency 100 \
    --output data/analysis
```

## Дообучение модели

```bash
python scripts/training/fine_tune_new_classes.py \
    --model models/v1.0.0/v1.0.0.pt \
    --dataset data/datasets/prepared_dataset.pkl \
    --old_classes 17 \
    --new_classes 5 \
    --new_class_columns "class1" "class2" "class3" "class4" "class5" \
    --freeze_old \
    --epochs 50
```

## Дополнительные возможности

### 2D модель с Фурье-преобразованием

```bash
python scripts/training/train_2d_fourier.py \
    --dataset data/datasets/prepared_dataset.pkl \
    --classes 17 \
    --n_freq_bins 64 \
    --epochs 100
```

## Полезные ссылки

- [Полное руководство](USAGE.md)
- [Описание данных](DATASET.md)
- [Архитектуры моделей](MODELS.md)

