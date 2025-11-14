"""
Комплексное тестирование всех функций проекта IR Expert System
"""

import unittest
import numpy as np
import pandas as pd
import torch
import os
import tempfile
import shutil
from pathlib import Path

# Импорт всех модулей для тестирования
from scripts.utils.spectrum_processing import (
    padding_ir_below,
    padding_ir_above,
    interpolate_in_borders_with_delta,
    process_spectrum,
    normalize_spectrum,
    convert_transmission_to_absorbance,
    convert_micrometers_to_wavenumber
)

from scripts.data_preparation.process_spectra import (
    read_csv_spectrum,
    read_asc_spectrum,
    find_peaks,
    create_peak_mask
)

from scripts.utils.smarts_patterns import (
    identify_functional_groups_17,
    identify_bond_types_72
)

from scripts.data_preparation.label_classes import (
    label_17_classes,
    label_72_classes,
    label_all_classes
)

from scripts.utils.dataset import (
    IRSpectraDataset17,
    IRSpectraDataset72
)

from scripts.utils.models import (
    IrResnet1d,
    IrResnet2d,
    IrResnetWithAttention,
    BasicBlock1d,
    BasicBlock2d,
    AttentionModule,
    fourier_transform_1d_to_2d,
    prepare_2d_input
)

from scripts.training.train_utils import (
    calculate_class_weights,
    create_weighted_sampler,
    validate,
    ModelTrainer
)

from scripts.data_preparation.add_new_spectrum import (
    smiles_to_inchi,
    get_molecular_info
)


class TestSpectrumProcessing(unittest.TestCase):
    """Тесты для модуля spectrum_processing"""
    
    def setUp(self):
        """Подготовка тестовых данных"""
        self.x = np.array([1000, 1100, 1200, 1300, 1400])
        self.y = np.array([0.1, 0.3, 0.5, 0.4, 0.2])
    
    def test_padding_ir_below(self):
        """Тест паддинга снизу"""
        x_padded, y_padded = padding_ir_below(self.x, self.y, 500)
        self.assertLessEqual(x_padded[0], 500)
        self.assertEqual(y_padded[0], self.y[0])
        self.assertEqual(len(x_padded), len(y_padded))
    
    def test_padding_ir_above(self):
        """Тест паддинга сверху"""
        x_padded, y_padded = padding_ir_above(self.x, self.y, 5000)
        self.assertGreaterEqual(x_padded[-1], 5000)
        self.assertEqual(y_padded[-1], self.y[-1])
        self.assertEqual(len(x_padded), len(y_padded))
    
    def test_interpolate_in_borders_with_delta(self):
        """Тест интерполяции"""
        x_new, y_new = interpolate_in_borders_with_delta(
            self.x, self.y, borders=[1000, 1500], deltax=50
        )
        self.assertGreaterEqual(x_new[0], 1000)
        self.assertLessEqual(x_new[-1], 1500)
        self.assertEqual(len(x_new), len(y_new))
        # Проверка шага
        if len(x_new) > 1:
            self.assertAlmostEqual(x_new[1] - x_new[0], 50, places=1)
    
    def test_process_spectrum(self):
        """Тест полной обработки спектра"""
        x_proc, y_proc = process_spectrum(
            self.x, self.y, borders=[1000, 1500], deltax=50
        )
        self.assertIsInstance(x_proc, np.ndarray)
        self.assertIsInstance(y_proc, np.ndarray)
        self.assertEqual(len(x_proc), len(y_proc))
    
    def test_normalize_spectrum(self):
        """Тест нормализации спектра"""
        y_norm = normalize_spectrum(self.y)
        self.assertGreaterEqual(y_norm.min(), 0)
        self.assertLessEqual(y_norm.max(), 1)
        
        # Тест с постоянным массивом
        y_const = np.array([0.5, 0.5, 0.5])
        y_norm_const = normalize_spectrum(y_const)
        np.testing.assert_array_almost_equal(y_const, y_norm_const)
    
    def test_convert_transmission_to_absorbance(self):
        """Тест конвертации пропускания в поглощение"""
        y_trans = np.array([0.8, 0.6, 0.4])
        y_abs = convert_transmission_to_absorbance(y_trans)
        expected = 1 - y_trans
        np.testing.assert_array_almost_equal(y_abs, expected)
    
    def test_convert_micrometers_to_wavenumber(self):
        """Тест конвертации микрометров в волновые числа"""
        x_micrometers = np.array([2.0, 5.0, 10.0])
        x_wavenumber = convert_micrometers_to_wavenumber(x_micrometers)
        expected = 10000 / x_micrometers
        np.testing.assert_array_almost_equal(x_wavenumber, expected)


class TestProcessSpectra(unittest.TestCase):
    """Тесты для модуля process_spectra"""
    
    def setUp(self):
        """Подготовка тестовых файлов"""
        self.temp_dir = tempfile.mkdtemp()
        
        # Создание тестового CSV файла
        self.csv_file = os.path.join(self.temp_dir, 'test_spectrum.csv')
        with open(self.csv_file, 'w') as f:
            f.write("Wavenumber,Absorbance\n")
            for i in range(1000, 2000, 10):
                f.write(f"{i},{0.5 + 0.3 * np.sin(i/100)}\n")
        
        # Создание тестового ASC файла
        self.asc_file = os.path.join(self.temp_dir, 'test_spectrum.asc')
        with open(self.asc_file, 'w') as f:
            f.write("# Header line\n")
            for i in range(1000, 2000, 10):
                f.write(f"{i} {0.5 + 0.3 * np.sin(i/100)}\n")
    
    def tearDown(self):
        """Очистка временных файлов"""
        shutil.rmtree(self.temp_dir)
    
    def test_read_csv_spectrum(self):
        """Тест чтения CSV спектра"""
        spectrum = read_csv_spectrum(self.csv_file)
        self.assertIsNotNone(spectrum)
        self.assertIn('x', spectrum)
        self.assertIn('y', spectrum)
        self.assertGreater(len(spectrum['x']), 0)
        self.assertEqual(len(spectrum['x']), len(spectrum['y']))
    
    def test_read_asc_spectrum(self):
        """Тест чтения ASC спектра"""
        spectrum = read_asc_spectrum(self.asc_file)
        self.assertIsNotNone(spectrum)
        self.assertIn('x', spectrum)
        self.assertIn('y', spectrum)
        self.assertGreater(len(spectrum['x']), 0)
    
    def test_find_peaks(self):
        """Тест поиска пиков"""
        y = np.array([0.1, 0.2, 0.5, 0.3, 0.4, 0.8, 0.2, 0.1])
        peaks = find_peaks(y, thres=0.05, min_dist=2)
        self.assertIsInstance(peaks, np.ndarray)
        self.assertGreater(len(peaks), 0)
    
    def test_create_peak_mask(self):
        """Тест создания маски пиков"""
        y = np.zeros(100)
        peak_indices = np.array([20, 50, 80])
        mask = create_peak_mask(y, peak_indices, num_neighbors=5)
        self.assertEqual(len(mask), len(y))
        self.assertGreater(mask[20], 0)
        self.assertGreater(mask[50], 0)
        self.assertGreater(mask[80], 0)


class TestSMARTSPatterns(unittest.TestCase):
    """Тесты для модуля smarts_patterns"""
    
    def setUp(self):
        """Подготовка тестовых InChI"""
        # Этанол
        self.ethanol_inchi = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"
        # Ацетон
        self.acetone_inchi = "InChI=1S/C3H6O/c1-3(2)4/h1-2H3"
        # Бензол
        self.benzene_inchi = "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H"
    
    def test_identify_functional_groups_17_ethanol(self):
        """Тест идентификации функциональных групп для этанола"""
        labels = identify_functional_groups_17(self.ethanol_inchi)
        self.assertIsNotNone(labels)
        self.assertEqual(len(labels), 17)
        self.assertIsInstance(labels, list)
        # Этанол должен содержать алкогольную группу
        from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17
        alcohol_idx = list(FUNC_GROUP_SMARTS_17.keys()).index('alcohols')
        self.assertEqual(labels[alcohol_idx], 1)
    
    def test_identify_functional_groups_17_acetone(self):
        """Тест идентификации функциональных групп для ацетона"""
        labels = identify_functional_groups_17(self.acetone_inchi)
        self.assertIsNotNone(labels)
        self.assertEqual(len(labels), 17)
        # Ацетон должен содержать кетонную группу
        from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17
        ketone_idx = list(FUNC_GROUP_SMARTS_17.keys()).index('ketones')
        self.assertEqual(labels[ketone_idx], 1)
    
    def test_identify_functional_groups_17_benzene(self):
        """Тест идентификации функциональных групп для бензола"""
        labels = identify_functional_groups_17(self.benzene_inchi)
        self.assertIsNotNone(labels)
        self.assertEqual(len(labels), 17)
        # Бензол должен содержать ароматическую группу
        from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17
        aromatic_idx = list(FUNC_GROUP_SMARTS_17.keys()).index('aromatics')
        self.assertEqual(labels[aromatic_idx], 1)
    
    def test_identify_bond_types_72(self):
        """Тест идентификации типов колебаний"""
        labels = identify_bond_types_72(self.ethanol_inchi)
        self.assertIsNotNone(labels)
        self.assertEqual(len(labels), 72)
        self.assertIsInstance(labels, list)
        self.assertTrue(all(isinstance(x, (int, np.integer)) for x in labels))
    
    def test_identify_invalid_inchi(self):
        """Тест обработки невалидного InChI"""
        invalid_inchi = "InvalidInChI"
        labels_17 = identify_functional_groups_17(invalid_inchi)
        labels_72 = identify_bond_types_72(invalid_inchi)
        self.assertIsNone(labels_17)
        self.assertIsNone(labels_72)


class TestLabelClasses(unittest.TestCase):
    """Тесты для модуля label_classes"""
    
    def setUp(self):
        """Подготовка тестового DataFrame"""
        self.df = pd.DataFrame({
            'Name': ['Ethanol', 'Acetone', 'Benzene'],
            'InChi': [
                "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
                "InChI=1S/C3H6O/c1-3(2)4/h1-2H3",
                "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H"
            ]
        })
    
    def test_label_17_classes(self):
        """Тест разметки 17 классов"""
        df_labeled = label_17_classes(self.df.copy())
        self.assertEqual(len(df_labeled), len(self.df))
        # Проверка наличия колонок классов
        from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17
        for class_name in FUNC_GROUP_SMARTS_17.keys():
            self.assertIn(class_name, df_labeled.columns)
    
    def test_label_72_classes(self):
        """Тест разметки 72 классов"""
        df_labeled = label_72_classes(self.df.copy())
        self.assertEqual(len(df_labeled), len(self.df))
        # Проверка наличия колонок классов
        from scripts.utils.smarts_patterns import BONDS_TYPES_SMARTS_72
        for class_name in BONDS_TYPES_SMARTS_72.keys():
            self.assertIn(class_name, df_labeled.columns)
    
    def test_label_all_classes(self):
        """Тест разметки всех классов"""
        df_labeled = label_all_classes(self.df.copy())
        self.assertEqual(len(df_labeled), len(self.df))
        # Проверка наличия колонок обоих типов классов
        from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17, BONDS_TYPES_SMARTS_72
        self.assertGreater(len(df_labeled.columns), len(self.df.columns))


class TestDataset(unittest.TestCase):
    """Тесты для модуля dataset"""
    
    def setUp(self):
        """Подготовка тестового датасета"""
        n_samples = 10
        n_features = 1800
        
        # Создание DataFrame с правильной структурой
        # Датасет использует iloc[:, 6:23] для 17 классов, поэтому нужны колонки по индексам
        data = {}
        
        # Первые 6 колонок (индексы 0-5) - служебные
        data['col0'] = [f'Compound_{i}' for i in range(n_samples)]  # Name или CAS
        data['col1'] = ["InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"] * n_samples  # InChi
        data['col2'] = [''] * n_samples
        data['col3'] = [''] * n_samples
        data['col4'] = [''] * n_samples
        data['col5'] = [''] * n_samples
        
        # Колонки для 17 классов (индексы 6-22)
        from scripts.utils.smarts_patterns import FUNC_GROUP_SMARTS_17
        for class_name in FUNC_GROUP_SMARTS_17.keys():
            data[class_name] = [np.random.randint(0, 2) for _ in range(n_samples)]
        
        # Спектральные данные (последние 3 колонки)
        data['x1'] = [np.linspace(500, 4100, n_features) for _ in range(n_samples)]
        data['y1'] = [np.random.rand(n_features) for _ in range(n_samples)]
        data['y_peak'] = [np.random.rand(n_features) for _ in range(n_samples)]
        
        self.df_17 = pd.DataFrame(data)
        
        # Для 72 классов нужна другая структура
        # Датасет использует iloc[:, 2:-6] для меток (72 класса) и iloc[:, -4], [-3], [-2] для спектров
        # Структура: первые 2 колонки, затем 72 класса, затем 6 колонок (из них последние 3 - спектры)
        # Всего: 2 + 72 + 6 = 80 колонок
        # Спектры должны быть в позициях -4, -3, -2 (т.е. индексы 76, 77, 78)
        data_72 = {}
        data_72['col0'] = [f'Compound_{i}' for i in range(n_samples)]  # Индекс 0
        data_72['col1'] = ["InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"] * n_samples  # Индекс 1
        
        # Колонки для 72 классов (индексы 2 до 73)
        from scripts.utils.smarts_patterns import BONDS_TYPES_SMARTS_72
        for class_name in BONDS_TYPES_SMARTS_72.keys():
            data_72[class_name] = [int(np.random.randint(0, 2)) for _ in range(n_samples)]
        
        # Дополнительные колонки перед спектрами
        # Датасет использует iloc[:, -4], [-3], [-2] для спектров
        # Это означает, что последние 6 колонок должны быть: что-то, что-то, что-то, x1, y1, y_peak
        # Структура: 2 (col0, col1) + 72 (classes) + 3 (extra) + 3 (spectra) = 80 колонок
        # Последние 6: col_extra1, col_extra2, col_extra3, x1, y1, y_peak
        # -4 это col_extra3, -3 это x1, -2 это y1, -1 это y_peak
        # Но датасет использует -4 для x1, значит нужно: что-то, что-то, x1, y1, y_peak, что-то
        # Или датасет неправильно использует индексы. Проверим: датасет использует -4, -3, -2
        # Если всего 80 колонок, то -4 это индекс 76, -3 это 77, -2 это 78
        # Значит структура должна быть: ... 76 (x1), 77 (y1), 78 (y_peak), 79 (что-то)
        # Но тогда последние 6: 74, 75, 76, 77, 78, 79
        # -6 это 74, так что iloc[:, 2:-6] это колонки 2-73 (72 колонки) ✓
        # Значит нужно: колонки 74-75 (2 extra), затем 76-78 (3 spectra), затем 79 (1 extra)
        data_72['col_extra1'] = [0.0] * n_samples  # Индекс 74
        data_72['col_extra2'] = [0.0] * n_samples  # Индекс 75
        data_72['x1'] = [np.linspace(500, 4100, n_features) for _ in range(n_samples)]  # Индекс 76 (должен быть -4)
        data_72['y1'] = [np.random.rand(n_features) for _ in range(n_samples)]  # Индекс 77 (должен быть -3)
        data_72['y_peak'] = [np.random.rand(n_features) for _ in range(n_samples)]  # Индекс 78 (должен быть -2)
        data_72['col_extra3'] = [0.0] * n_samples  # Индекс 79 (последняя колонка)
        
        self.df_72 = pd.DataFrame(data_72)
    
    def test_irs_pectra_dataset_17(self):
        """Тест Dataset для 17 классов"""
        dataset = IRSpectraDataset17(self.df_17)
        self.assertEqual(len(dataset), len(self.df_17))
        
        # Тест получения элемента
        spectra, label = dataset[0]
        self.assertIsInstance(spectra, torch.Tensor)
        self.assertIsInstance(label, torch.Tensor)
        self.assertEqual(spectra.shape[0], 3)  # 3 канала
        self.assertEqual(label.shape[0], 17)
    
    def test_irs_pectra_dataset_72(self):
        """Тест Dataset для 72 классов"""
        dataset = IRSpectraDataset72(self.df_72)
        self.assertEqual(len(dataset), len(self.df_72))
        
        # Тест получения элемента
        spectra, label = dataset[0]
        self.assertIsInstance(spectra, torch.Tensor)
        self.assertIsInstance(label, torch.Tensor)
        self.assertEqual(spectra.shape[0], 3)  # 3 канала
        self.assertEqual(label.shape[0], 72)


class TestModels(unittest.TestCase):
    """Тесты для модуля models"""
    
    def setUp(self):
        """Подготовка тестовых данных"""
        self.batch_size = 4
        self.input_channels = 3
        self.sequence_length = 1800
        self.test_input_1d = torch.randn(self.batch_size, self.input_channels, self.sequence_length)
        self.test_input_2d = torch.randn(self.batch_size, 1, 64, self.sequence_length)
    
    def test_basic_block_1d(self):
        """Тест BasicBlock1d"""
        # Используем одинаковое количество каналов для входа и выхода
        block = BasicBlock1d(3, 3)
        output = block(self.test_input_1d)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 3)
        self.assertEqual(output.shape[2], self.sequence_length)
    
    def test_basic_block_2d(self):
        """Тест BasicBlock2d"""
        block = BasicBlock2d(1, 4)
        output = block(self.test_input_2d)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 4)
    
    def test_ir_resnet_1d_17_classes(self):
        """Тест IrResnet1d для 17 классов"""
        model = IrResnet1d(hidden_size=16, class_nums=17, input_channels=3)
        output = model(self.test_input_1d)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 17)
    
    def test_ir_resnet_1d_72_classes(self):
        """Тест IrResnet1d для 72 классов"""
        model = IrResnet1d(hidden_size=16, class_nums=72, input_channels=3)
        output = model(self.test_input_1d)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 72)
    
    def test_ir_resnet_2d(self):
        """Тест IrResnet2d"""
        model = IrResnet2d(hidden_size=16, class_nums=17)
        output = model(self.test_input_2d)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 17)
    
    def test_attention_module(self):
        """Тест AttentionModule"""
        attention = AttentionModule(16)
        input_tensor = torch.randn(self.batch_size, 16, self.sequence_length)
        output, attn = attention(input_tensor)
        self.assertEqual(output.shape, input_tensor.shape)
        self.assertEqual(attn.shape[1], 1)
    
    def test_ir_resnet_with_attention(self):
        """Тест IrResnetWithAttention"""
        model = IrResnetWithAttention(hidden_size=16, class_nums=17, input_channels=3)
        output, attentions = model(self.test_input_1d)
        self.assertEqual(output.shape[0], self.batch_size)
        self.assertEqual(output.shape[1], 17)
        self.assertEqual(len(attentions), 3)  # 3 слоя attention
    
    def test_fourier_transform_1d_to_2d(self):
        """Тест преобразования Фурье"""
        spectrum_1d = np.random.rand(1800)
        spectrum_2d = fourier_transform_1d_to_2d(spectrum_1d, n_freq_bins=64)
        self.assertEqual(spectrum_2d.shape[0], 64)
        self.assertEqual(spectrum_2d.shape[1], len(spectrum_1d))
    
    def test_prepare_2d_input(self):
        """Тест подготовки 2D входа"""
        spectrum_3ch = torch.randn(3, 1800)
        spectrum_2d = prepare_2d_input(spectrum_3ch, n_freq_bins=64)
        self.assertEqual(spectrum_2d.shape[0], 1)
        self.assertEqual(spectrum_2d.shape[1], 64)


class TestTrainUtils(unittest.TestCase):
    """Тесты для модуля train_utils"""
    
    def setUp(self):
        """Подготовка тестовых данных"""
        self.labels_df = pd.DataFrame({
            'class1': [1, 0, 1, 0, 1],
            'class2': [0, 1, 1, 0, 0],
            'class3': [1, 1, 0, 1, 0]
        })
        self.class_columns = ['class1', 'class2', 'class3']
    
    def test_calculate_class_weights(self):
        """Тест расчета весов классов"""
        weights = calculate_class_weights(self.labels_df, self.class_columns)
        self.assertIsInstance(weights, torch.Tensor)
        self.assertEqual(len(weights), len(self.class_columns))
        self.assertTrue(torch.all(weights > 0))
    
    def test_create_weighted_sampler(self):
        """Тест создания взвешенного сэмплера"""
        # Создание простого датасета
        class SimpleDataset:
            def __init__(self, n):
                self.n = n
            def __len__(self):
                return self.n
        
        dataset = SimpleDataset(5)
        labels = torch.tensor([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 0]])
        sampler = create_weighted_sampler(dataset, labels)
        self.assertIsNotNone(sampler)
    
    def test_validate(self):
        """Тест функции валидации"""
        # Создание простой модели
        model = IrResnet1d(hidden_size=8, class_nums=3, input_channels=3)
        
        # Создание тестового DataLoader
        # DataLoader автоматически создаст батчи, поэтому не нужно добавлять batch dimension
        test_data = []
        for _ in range(5):
            spectra = torch.randn(3, 1800)  # [channels, length]
            labels = torch.tensor([1.0, 0.0, 1.0])  # [num_classes]
            test_data.append((spectra, labels))
        
        from torch.utils.data import DataLoader
        test_loader = DataLoader(test_data, batch_size=2)
        
        score, loss = validate(model, test_loader, device='cpu')
        self.assertIsNotNone(score)
        self.assertIsNotNone(loss)
        self.assertIsInstance(score, (float, np.floating))
        self.assertIsInstance(loss, (float, np.floating))
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 1)


class TestAddNewSpectrum(unittest.TestCase):
    """Тесты для модуля add_new_spectrum"""
    
    def test_smiles_to_inchi(self):
        """Тест конвертации SMILES в InChI"""
        smiles = "CCO"  # Этанол
        inchi = smiles_to_inchi(smiles)
        self.assertIsNotNone(inchi)
        self.assertIsInstance(inchi, str)
        self.assertTrue(inchi.startswith("InChI="))
    
    def test_smiles_to_inchi_invalid(self):
        """Тест конвертации невалидного SMILES"""
        invalid_smiles = "INVALID_SMILES"
        inchi = smiles_to_inchi(invalid_smiles)
        self.assertIsNone(inchi)
    
    def test_get_molecular_info_from_smiles(self):
        """Тест получения молекулярной информации из SMILES"""
        smiles = "CCO"  # Этанол
        info = get_molecular_info(smiles=smiles)
        self.assertIsNotNone(info['SMILES'])
        self.assertIsNotNone(info['InChi'])
        # Formula может быть None, если не удалось получить молекулу, но для валидного SMILES должна быть
        if info['InChi'] is not None:
            self.assertIsNotNone(info['Formula'], "Formula должна быть определена для валидного SMILES")
    
    def test_get_molecular_info_from_inchi(self):
        """Тест получения молекулярной информации из InChI"""
        inchi = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"  # Этанол
        info = get_molecular_info(inchi=inchi)
        self.assertIsNotNone(info['InChi'])
        self.assertIsNotNone(info['SMILES'])


def run_all_tests():
    """Запуск всех тестов"""
    # Создание test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Добавление всех тестовых классов
    test_classes = [
        TestSpectrumProcessing,
        TestProcessSpectra,
        TestSMARTSPatterns,
        TestLabelClasses,
        TestDataset,
        TestModels,
        TestTrainUtils,
        TestAddNewSpectrum
    ]
    
    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Запуск тестов
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Вывод статистики
    print("\n" + "="*50)
    print("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
    print("="*50)
    print(f"Всего тестов: {result.testsRun}")
    print(f"Успешно: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Провалено: {len(result.failures)}")
    print(f"Ошибок: {len(result.errors)}")
    
    if result.failures:
        print("\nПРОВАЛЕННЫЕ ТЕСТЫ:")
        for test, traceback in result.failures:
            print(f"  - {test}")
    
    if result.errors:
        print("\nОШИБКИ:")
        for test, traceback in result.errors:
            print(f"  - {test}")
    
    return result


if __name__ == '__main__':
    # Запуск всех тестов
    result = run_all_tests()
    
    # Выход с кодом ошибки, если есть проблемы
    exit(0 if result.wasSuccessful() else 1)
