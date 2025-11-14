# Описание архитектур моделей

## Обзор

Система поддерживает несколько архитектур нейронных сетей для классификации ИК-спектров:

1. **IrResnet1d**: 1D ResNet для работы с исходными спектрами
2. **IrResnet2d**: 2D ResNet для работы со спектрами после Фурье-преобразования
3. **IrResnetWithAttention**: ResNet с механизмом внимания

## IrResnet1d

### Архитектура

```
Input: [batch, 3, 1800]  # 3 канала: x, y, y_peak
  ↓
Conv1d(3 → hidden_size, kernel=3)
  ↓
BatchNorm + ReLU
  ↓
Layer1: 3× BasicBlock1d(hidden_size)
  ↓
Layer2: 3× BasicBlock1d(hidden_size×2, stride=2)
  ↓
Layer3: 3× BasicBlock1d(hidden_size×4, stride=2)
  ↓
Layer4: 3× BasicBlock1d(hidden_size×8, stride=2)
  ↓
AdaptiveAvgPool1d(1)
  ↓
Flatten
  ↓
Dropout(0.5)
  ↓
Linear(hidden_size×8 → 200)
  ↓
ReLU
  ↓
Dropout(0.2)
  ↓
Linear(200 → num_classes)
  ↓
Output: [batch, num_classes]
```

### Параметры

- `hidden_size`: размер скрытых слоев (по умолчанию 34)
- `class_nums`: количество классов (17 или 72)
- `input_channels`: количество входных каналов (обычно 3)

### Использование

```python
from scripts.utils.models import IrResnet1d

model = IrResnet1d(hidden_size=34, class_nums=17, input_channels=3)
```

## IrResnet2d

### Архитектура

Работает со спектрами после Фурье-преобразования в 2D представление.

```
Input: [batch, 1, n_freq_bins, length]  # После Фурье-преобразования
  ↓
Conv2d(1 → hidden_size, kernel=(3,3), stride=(1,2))
  ↓
BatchNorm2d + ReLU
  ↓
MaxPool2d
  ↓
Layer1: 2× BasicBlock2d(hidden_size)
  ↓
Layer2: 2× BasicBlock2d(hidden_size×2, stride=(1,2))
  ↓
Layer3: 2× BasicBlock2d(hidden_size×4, stride=(1,2))
  ↓
Layer4: 2× BasicBlock2d(hidden_size×8, stride=(1,2))
  ↓
AdaptiveAvgPool2d((8, 8))
  ↓
Flatten
  ↓
Linear(hidden_size×32 → 100)
  ↓
ReLU
  ↓
Linear(100 → num_classes)
  ↓
Output: [batch, num_classes]
```

### Фурье-преобразование

Спектр преобразуется из 1D в 2D представление:
- Разбиение на окна
- Применение FFT к каждому окну
- Создание 2D массива [n_freq_bins, length]

### Использование

```python
from scripts.utils.models import IrResnet2d, prepare_2d_input

model = IrResnet2d(hidden_size=32, class_nums=17)

# Подготовка 2D входа
spectrum_2d = prepare_2d_input(spectrum_3ch, n_freq_bins=64)
output = model(spectrum_2d.unsqueeze(0))
```

## IrResnetWithAttention

### Архитектура

Аналогична IrResnet1d, но с добавлением модулей внимания после каждого ResNet слоя.

```
Input: [batch, 3, 1800]
  ↓
Conv1d + BatchNorm + ReLU
  ↓
Layer1: 3× BasicBlock1d
  ↓
AttentionModule  # Выделение важных областей
  ↓
Layer2: 3× BasicBlock1d
  ↓
AttentionModule
  ↓
Layer3: 3× BasicBlock1d
  ↓
AttentionModule
  ↓
Layer4: 3× BasicBlock1d
  ↓
... (остальное как в IrResnet1d)
```

### Attention Module

```python
class AttentionModule(nn.Module):
    def __init__(self, in_channels):
        self.conv = nn.Conv1d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        attention = self.sigmoid(self.conv(x))
        return x * attention, attention
```

### Использование

```python
from scripts.utils.models import IrResnetWithAttention

model = IrResnetWithAttention(hidden_size=34, class_nums=17, input_channels=3)

# Forward pass возвращает предсказания и карты внимания
output, attention_maps = model(spectrum)
```

## Обучение

### Функция потерь

Используется `BCEWithLogitsLoss` с весами классов для балансировки дисбаланса:

```python
class_weights = calculate_class_weights(train_df, class_columns)
criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
```

### Оптимизатор

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)
```

### Планировщик

```python
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=75,
    gamma=0.2
)
```

### Метрики

- **Label Ranking Average Precision Score (LRAPS)**: основная метрика для multi-label классификации
- **Loss**: BCEWithLogitsLoss

## Дообучение

### Добавление новых классов

Модель может быть дообучена для новых классов без переобучения с нуля:

1. Добавление новых выходных нейронов
2. Копирование весов старых классов
3. Инициализация новых весов
4. Замораживание старых слоев (опционально)
5. Дообучение с меньшим learning rate

### Пример

```python
from scripts.training.fine_tune_new_classes import fine_tune_for_new_classes

model, trainer = fine_tune_for_new_classes(
    model_path='models/v1.0.0/v1.0.0.pt',
    dataset_path='data/datasets/prepared_dataset.pkl',
    num_old_classes=17,
    num_new_classes=5,
    new_class_columns=['new_class1', 'new_class2', ...],
    freeze_old=True,
    epochs=50,
    lr=0.0001
)
```

## Рекомендации по выбору модели

### IrResnet1d
- **Рекомендуется для**: большинства задач
- **Преимущества**: быстрая, хорошо работает на исходных данных
- **Недостатки**: может не улавливать сложные частотные паттерны

### IrResnet2d
- **Рекомендуется для**: задач, требующих анализа частотных характеристик
- **Преимущества**: лучше улавливает частотные паттерны через Фурье-преобразование
- **Недостатки**: требует дополнительной обработки данных

### IrResnetWithAttention
- **Рекомендуется для**: интерпретируемости и анализа важных областей
- **Преимущества**: позволяет визуализировать важные области спектра
- **Недостатки**: немного медленнее из-за дополнительных вычислений

## Гиперпараметры

### Рекомендуемые значения

- `hidden_size`: 34 (для 1D) или 32 (для 2D)
- `batch_size`: 32
- `learning_rate`: 0.001 (полное обучение) или 0.0001 (дообучение)
- `epochs`: 100 (полное обучение) или 50 (дообучение)
- `weight_decay`: 1e-4

### Настройка под задачу

Для датасетов с сильным дисбалансом:
- Увеличить веса редких классов
- Использовать взвешенный сэмплинг
- Применить focal loss

Для больших датасетов:
- Увеличить batch_size
- Использовать mixed precision training
- Применить gradient accumulation

