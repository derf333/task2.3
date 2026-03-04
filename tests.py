import unittest
import random
from energy_classes import EnergySpectrum, ParticleSimulator


class TestEnergySpectrum(unittest.TestCase):
    """Тесты для класса EnergySpectrum"""
    
    def test_valid_initialization(self):
        """Тест корректной инициализации"""
        energies = [1.0, 2.0, 3.0]
        probabilities = [0.2, 0.5, 0.3]
        
        spectrum = EnergySpectrum(energies, probabilities)
        
        self.assertEqual(len(spectrum), 3)
        self.assertEqual(spectrum.get_energies(), energies)
        self.assertEqual(spectrum.get_probabilities(), probabilities)
        self.assertEqual(spectrum.get_group_numbers(), [1, 2, 3])
        
        # Проверка накопленных вероятностей
        cum_probs = spectrum.get_cumulative_probabilities()
        expected_cum = [0.2, 0.7, 1.0]
        for i, (cp, exp) in enumerate(zip(cum_probs, expected_cum)):
            self.assertAlmostEqual(cp, exp, places=10)
    
    def test_invalid_probability_sum(self):
        """Тест на ошибку при сумме вероятностей != 1"""
        energies = [1.0, 2.0, 3.0]
        probabilities = [0.2, 0.5, 0.4]  # Сумма = 1.1
        
        with self.assertRaises(ValueError):
            EnergySpectrum(energies, probabilities)
    
    def test_mismatched_lengths(self):
        """Тест на ошибку при разной длине списков"""
        energies = [1.0, 2.0]
        probabilities = [0.5, 0.3, 0.2]
        
        with self.assertRaises(ValueError):
            EnergySpectrum(energies, probabilities)
    
    def test_negative_probability(self):
        """Тест на ошибку при отрицательной вероятности"""
        energies = [1.0, 2.0]
        probabilities = [-0.1, 1.1]
        
        with self.assertRaises(ValueError):
            EnergySpectrum(energies, probabilities)
    
    def test_get_energy_by_random(self):
        """Тест определения энергии по случайному числу"""
        energies = [10.0, 20.0, 30.0]
        probabilities = [0.3, 0.4, 0.3]
        spectrum = EnergySpectrum(energies, probabilities)
        
        # Проверка граничных значений
        energy, group = spectrum.get_energy_by_random(0.0)
        self.assertEqual(energy, 10.0)
        self.assertEqual(group, 1)
        
        energy, group = spectrum.get_energy_by_random(0.299)
        self.assertEqual(energy, 10.0)
        self.assertEqual(group, 1)
        
        energy, group = spectrum.get_energy_by_random(0.3)
        self.assertEqual(energy, 20.0)
        self.assertEqual(group, 2)
        
        energy, group = spectrum.get_energy_by_random(0.7)
        self.assertEqual(energy, 30.0)
        self.assertEqual(group, 3)
        
        energy, group = spectrum.get_energy_by_random(1.0)
        self.assertEqual(energy, 30.0)
        self.assertEqual(group, 3)
    
    def test_invalid_random_value(self):
        """Тест на ошибку при некорректном случайном числе"""
        energies = [1.0, 2.0]
        probabilities = [0.5, 0.5]
        spectrum = EnergySpectrum(energies, probabilities)
        
        with self.assertRaises(ValueError):
            spectrum.get_energy_by_random(-0.1)
        
        with self.assertRaises(ValueError):
            spectrum.get_energy_by_random(1.1)


class TestParticleSimulator(unittest.TestCase):
    """Тесты для класса ParticleSimulator"""
    
    def setUp(self):
        """Подготовка к тестам"""
        self.energies = [1.0, 2.0, 3.0]
        self.probabilities = [0.2, 0.5, 0.3]
        self.spectrum = EnergySpectrum(self.energies, self.probabilities)
        self.simulator = ParticleSimulator(self.spectrum)
    
    def test_initialization(self):
        """Тест инициализации симулятора"""
        self.assertEqual(self.simulator.spectrum, self.spectrum)
        self.assertEqual(self.simulator.counts, {1: 0, 2: 0, 3: 0})
    
    def test_reset(self):
        """Тест сброса счетчиков"""
        self.simulator.simulate_particle()
        self.assertTrue(sum(self.simulator.counts.values()) > 0)
        
        self.simulator.reset()
        self.assertEqual(self.simulator.counts, {1: 0, 2: 0, 3: 0})
        self.assertEqual(self.simulator.energies_count, {})
    
    def test_simulate_particle(self):
        """Тест моделирования одной частицы"""
        # Фиксируем random для предсказуемости
        random.seed(42)
        
        energy, group = self.simulator.simulate_particle()
        
        # Проверяем, что частица добавилась в счетчик
        self.assertEqual(self.simulator.counts[group], 1)
        self.assertEqual(self.simulator.energies_count[energy], 1)
        
        # Проверяем, что энергия соответствует группе
        self.assertEqual(energy, self.energies[group - 1])
    
    def test_simulate_n_particles_total_count(self):
        """Тест общего количества смоделированных частиц"""
        random.seed(123)
        n = 1000
        
        counts = self.simulator.simulate_n_particles(n)
        
        # Проверка общего количества
        self.assertEqual(sum(counts.values()), n)
        
        # Проверка, что каждая группа получила какое-то количество
        for group in [1, 2, 3]:
            self.assertTrue(counts[group] > 0)
    
    def test_relative_frequencies(self):
        """Тест относительных частот"""
        random.seed(456)
        n = 10000
        
        self.simulator.simulate_n_particles(n)
        frequencies = self.simulator.get_relative_frequencies()
        
        # Сумма частот должна быть 1
        self.assertAlmostEqual(sum(frequencies.values()), 1.0, places=10)
        
        # Частоты должны быть близки к вероятностям (статистическая погрешность)
        for group, prob in zip([1, 2, 3], self.probabilities):
            freq = frequencies[group]
            # Проверяем, что частота в пределах 3% от вероятности
            self.assertAlmostEqual(freq, prob, delta=0.03)
    
    def test_consistency_with_theoretical(self):
        """Тест согласованности с теорией (закон больших чисел)"""
        random.seed(789)
        
        # Малое количество частиц - большое отклонение
        n_small = 10
        self.simulator.simulate_n_particles(n_small)
        small_freq = self.simulator.get_relative_frequencies()
        
        # Большое количество частиц - малое отклонение
        n_large = 100000
        self.simulator.simulate_n_particles(n_large)
        large_freq = self.simulator.get_relative_frequencies()
        
        # Отклонение должно уменьшаться с ростом N
        for group in [1, 2, 3]:
            small_dev = abs(small_freq[group] - self.probabilities[group-1])
            large_dev = abs(large_freq[group] - self.probabilities[group-1])
            
            # Для больших N отклонение должно быть меньше
            self.assertLess(large_dev, small_dev)


class TestEdgeCases(unittest.TestCase):
    """Тесты граничных случаев"""
    
    def test_one_energy_line(self):
        """Тест с одной энергетической линией"""
        energies = [100.0]
        probabilities = [1.0]
        
        spectrum = EnergySpectrum(energies, probabilities)
        simulator = ParticleSimulator(spectrum)
        
        counts = simulator.simulate_n_particles(1000)
        
        # Все частицы должны быть в группе 1
        self.assertEqual(counts[1], 1000)
        
        # Проверка определения энергии
        energy, group = spectrum.get_energy_by_random(0.5)
        self.assertEqual(energy, 100.0)
        self.assertEqual(group, 1)
    
    def test_two_energy_lines(self):
        """Тест с двумя энергетическими линиями"""
        energies = [1.5, 2.5]
        probabilities = [0.3, 0.7]
        
        spectrum = EnergySpectrum(energies, probabilities)
        simulator = ParticleSimulator(spectrum)
        
        random.seed(999)
        counts = simulator.simulate_n_particles(10000)
        
        # Проверка накопленных вероятностей
        cum_probs = spectrum.get_cumulative_probabilities()
        self.assertAlmostEqual(cum_probs[0], 0.3)
        self.assertAlmostEqual(cum_probs[1], 1.0)
        
        # Проверка частот
        self.assertAlmostEqual(counts[1] / 10000, 0.3, delta=0.02)
        self.assertAlmostEqual(counts[2] / 10000, 0.7, delta=0.02)
    
    def test_zero_probability(self):
        """Тест с нулевой вероятностью"""
        energies = [1.0, 2.0, 3.0]
        probabilities = [0.0, 0.5, 0.5]
        
        spectrum = EnergySpectrum(energies, probabilities)
        simulator = ParticleSimulator(spectrum)
        
        random.seed(111)
        counts = simulator.simulate_n_particles(10000)
        
        # Группа с нулевой вероятностью не должна получить частиц
        self.assertEqual(counts[1], 0)
        self.assertTrue(counts[2] > 0)
        self.assertTrue(counts[3] > 0)
    
    def test_very_small_probability(self):
        """Тест с очень маленькой вероятностью"""
        energies = [1.0, 2.0]
        probabilities = [0.001, 0.999]
        
        spectrum = EnergySpectrum(energies, probabilities)
        simulator = ParticleSimulator(spectrum)
        
        # Малое количество частиц - может не попасть в редкую группу
        counts_small = simulator.simulate_n_particles(100)
        
        # Большое количество - должно попасть
        counts_large = simulator.simulate_n_particles(10000)
        
        # В больших числах редкая группа должна получить ~10 частиц (0.001 * 10000 = 10)
        self.assertTrue(counts_large[1] > 0)


if __name__ == "__main__":
    unittest.main()