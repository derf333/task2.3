import unittest
import numpy as np
import random
from energy_classes import ParticleSource, GaussianSpectrum

class TestParticleSource(unittest.TestCase):
    """Тесты для класса ParticleSource"""
    
    def test_initialization_valid(self):
        """Тест корректной инициализации"""
        energies = [1.0, 2.0, 3.0]
        probabilities = [0.2, 0.3, 0.5]
        
        source = ParticleSource(energies, probabilities)
        
        np.testing.assert_array_equal(source.energies, energies)
        np.testing.assert_array_almost_equal(source.probabilities, probabilities)
        np.testing.assert_array_almost_equal(source.cumulative_probabilities, [0.2, 0.5, 1.0])
    
    def test_initialization_invalid_probabilities_sum(self):
        """Тест инициализации с некорректной суммой вероятностей"""
        energies = [1.0, 2.0, 3.0]
        probabilities = [0.2, 0.3, 0.4]  # сумма = 0.9
        
        with self.assertRaises(ValueError) as context:
            ParticleSource(energies, probabilities)
        
        self.assertTrue("Сумма вероятностей должна быть равна 1" in str(context.exception))
    
    def test_initialization_mismatched_lengths(self):
        """Тест инициализации с несовпадающими длинами массивов"""
        energies = [1.0, 2.0, 3.0]
        probabilities = [0.2, 0.3]  # меньше элементов
        
        with self.assertRaises(ValueError) as context:
            ParticleSource(energies, probabilities)
        
        self.assertTrue("Количество энергий должно соответствовать" in str(context.exception))
    
    def test_generate_particles(self):
        """Тест генерации частиц"""
        energies = [1.0, 2.0]
        probabilities = [0.3, 0.7]
        source = ParticleSource(energies, probabilities)
        
        # Фиксируем seed для воспроизводимости
        random.seed(42)
        
        generated, counts = source.generate_particles(1000)
        
        # Проверяем, что сгенерировано правильное количество частиц
        self.assertEqual(len(generated), 1000)
        self.assertEqual(np.sum(counts), 1000)
        
        # Проверяем, что все энергии из допустимого набора
        for energy in generated:
            self.assertIn(energy, energies)
    
    def test_expected_counts(self):
        """Тест вычисления ожидаемых количеств"""
        energies = [1.0, 2.0, 3.0]
        probabilities = [0.2, 0.3, 0.5]
        source = ParticleSource(energies, probabilities)
        
        expected = source.get_expected_counts(1000)
        np.testing.assert_array_almost_equal(expected, [200, 300, 500])


class TestGaussianSpectrum(unittest.TestCase):
    """Тесты для класса GaussianSpectrum"""
    
    def test_initialization(self):
        """Тест инициализации гауссова спектра"""
        spectrum = GaussianSpectrum(n_lines=10, mean=50, std=10, energy_range=(0, 100))
        
        self.assertEqual(spectrum.n_lines, 10)
        self.assertEqual(len(spectrum.energies), 10)
        self.assertEqual(len(spectrum.probabilities), 10)
        
        # Проверка нормализации вероятностей
        self.assertAlmostEqual(np.sum(spectrum.probabilities), 1.0, places=10)
        
        # Проверка диапазона энергий
        self.assertAlmostEqual(spectrum.energies[0], 0)
        self.assertAlmostEqual(spectrum.energies[-1], 100)
    
    def test_gaussian_shape(self):
        """Тест формы гауссова распределения"""
        spectrum = GaussianSpectrum(n_lines=100, mean=50, std=10, energy_range=(0, 100))
        
        # Находим индекс максимальной вероятности
        max_prob_index = np.argmax(spectrum.probabilities)
        
        # Максимум должен быть около среднего значения
        self.assertAlmostEqual(spectrum.energies[max_prob_index], 50, delta=10)
        
        # Вероятности должны уменьшаться при удалении от среднего
        mid = len(spectrum.probabilities) // 2
        # Для гауссова распределения вероятности на краях должны быть меньше, чем в центре
        self.assertGreater(spectrum.probabilities[mid], spectrum.probabilities[0])
        self.assertGreater(spectrum.probabilities[mid], spectrum.probabilities[-1])
    
    def test_generate_particles_gaussian(self):
        """Тест генерации частиц с гауссовым распределением"""
        spectrum = GaussianSpectrum(n_lines=20, mean=50, std=15, energy_range=(0, 100))
        
        # Фиксируем seed для воспроизводимости
        random.seed(42)
        
        energies, counts = spectrum.generate_particles(10000)
        
        # Проверяем общее количество
        self.assertEqual(np.sum(counts), 10000)
        
        # Вычисляем среднее и стандартное отклонение полученного распределения
        mean_calculated = np.average(energies, weights=counts)
        std_calculated = np.sqrt(np.average((energies - mean_calculated)**2, weights=counts))
        
        # Проверяем, что параметры близки к заданным (с более широкими допусками)
        self.assertAlmostEqual(mean_calculated, 50, delta=5)
        self.assertAlmostEqual(std_calculated, 15, delta=5)
    
    def test_expected_counts_gaussian(self):
        """Тест ожидаемых количеств для гауссова спектра"""
        spectrum = GaussianSpectrum(n_lines=5, mean=50, std=10, energy_range=(0, 100))
        
        expected = spectrum.get_expected_counts(1000)
        
        # Проверяем сумму ожидаемых значений
        self.assertAlmostEqual(np.sum(expected), 1000, places=10)
        
        # Проверяем, что ожидаемые значения пропорциональны вероятностям
        np.testing.assert_array_almost_equal(expected, spectrum.probabilities * 1000)


class TestIntegration(unittest.TestCase):
    """Интеграционные тесты"""
    
    def test_full_simulation_flow_statistical(self):
        """Тест полного цикла моделирования с статистической проверкой"""
        # Создаем источник
        energies = [10, 20, 30, 40]
        probabilities = [0.1, 0.2, 0.3, 0.4]
        source = ParticleSource(energies, probabilities)
        
        # Генерируем достаточно большое количество частиц для статистической значимости
        n_particles = 10000
        random.seed(123)  # фиксируем seed для воспроизводимости
        
        generated, counts = source.generate_particles(n_particles)
        
        # Проверяем основные соотношения
        self.assertEqual(len(generated), n_particles)
        self.assertEqual(np.sum(counts), n_particles)
        
        # Проверяем, что сумма вероятностей равна 1
        self.assertAlmostEqual(np.sum(source.probabilities), 1.0)
        
        # Проверяем, что количество сгенерированных частиц для каждой энергии
        # не превышает общее количество частиц
        for count in counts:
            self.assertLessEqual(count, n_particles)
            self.assertGreaterEqual(count, 0)
    
    def test_probability_distribution(self):
        """Тест соответствия распределения вероятностей"""
        energies = [10, 20, 30]
        probabilities = [0.2, 0.3, 0.5]
        source = ParticleSource(energies, probabilities)
        
        n_particles = 100000  # большое число для точной проверки
        random.seed(42)
        
        _, counts = source.generate_particles(n_particles)
        
        # Преобразуем абсолютные частоты в относительные
        relative_frequencies = counts / n_particles
        
        # Проверяем, что относительные частоты близки к заданным вероятностям
        # Используем более широкий допуск для статистических флуктуаций
        for i, (freq, prob) in enumerate(zip(relative_frequencies, probabilities)):
            self.assertAlmostEqual(freq, prob, delta=0.01, 
                                 msg=f"Для энергии {energies[i]} частота {freq:.4f} отличается от вероятности {prob}")
    
    def test_cumulative_probabilities(self):
        """Тест корректности кумулятивных вероятностей"""
        energies = [1, 2, 3, 4]
        probabilities = [0.1, 0.2, 0.3, 0.4]
        source = ParticleSource(energies, probabilities)
        
        # Проверяем, что кумулятивные вероятности монотонно возрастают от 0 до 1
        cum_probs = source.cumulative_probabilities
        self.assertAlmostEqual(cum_probs[0], probabilities[0])
        self.assertAlmostEqual(cum_probs[-1], 1.0)
        
        for i in range(1, len(cum_probs)):
            self.assertGreater(cum_probs[i], cum_probs[i-1])
            self.assertAlmostEqual(cum_probs[i], cum_probs[i-1] + probabilities[i])
    
    def test_gaussian_statistics(self):
        """Тест статистических свойств гауссова распределения"""
        spectrum = GaussianSpectrum(n_lines=50, mean=50, std=10, energy_range=(0, 100))
        
        n_particles = 50000
        random.seed(123)
        
        energies, counts = spectrum.generate_particles(n_particles)
        
        # Вычисляем взвешенные статистики
        weights = counts / n_particles
        calculated_mean = np.sum(energies * weights)
        calculated_variance = np.sum(weights * (energies - calculated_mean)**2)
        calculated_std = np.sqrt(calculated_variance)
        
        # Проверяем с широкими допусками
        self.assertAlmostEqual(calculated_mean, 50, delta=2)
        self.assertAlmostEqual(calculated_std, 10, delta=2)
        
        # Проверяем, что распределение симметрично (примерно)
        # Сравниваем количество частиц слева и справа от среднего
        left_count = np.sum(counts[energies < 50])
        right_count = np.sum(counts[energies > 50])
        
        ratio = left_count / right_count if right_count > 0 else 1
        self.assertAlmostEqual(ratio, 1.0, delta=0.1)


if __name__ == '__main__':
    unittest.main(verbosity=2)