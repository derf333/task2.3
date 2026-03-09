import numpy as np
import random

class ParticleSource:
    """Класс для моделирования источника частиц с дискретными энергетическими линиями"""
    
    def __init__(self, energies, probabilities):
        """Инициализация источника частиц"""
        if len(energies) != len(probabilities):
            raise ValueError("Количество энергий должно соответствовать количеству вероятностей")
        
        if abs(sum(probabilities) - 1.0) > 1e-10:
            raise ValueError(f"Сумма вероятностей должна быть равна 1, получено: {sum(probabilities)}")
        
        self.energies = np.array(energies)
        self.probabilities = np.array(probabilities)
        self.cumulative_probabilities = np.cumsum(probabilities)
    
    def generate_particles(self, n_particles):
        """Генерация заданного количества частиц"""
        generated_energies = []
        counts = np.zeros(len(self.energies))
        
        for _ in range(n_particles):
            r = random.random()  # случайное число от 0 до 1
            
            # Определяем, в какой интервал попало число
            for i, cum_prob in enumerate(self.cumulative_probabilities):
                if r < cum_prob:
                    generated_energies.append(self.energies[i])
                    counts[i] += 1
                    break
        
        return generated_energies, counts
    
    def get_expected_counts(self, n_particles):
        """Возвращает ожидаемое количество частиц для каждой энергии"""
        return self.probabilities * n_particles


class GaussianSpectrum:
    """Класс для моделирования спектра с гауссовым распределением"""
    
    def __init__(self, n_lines, mean=50, std=15, energy_range=(0, 100)):
        """Инициализация гауссова спектра"""
        self.n_lines = n_lines
        self.mean = mean
        self.std = std
        self.energy_range = energy_range
        
        # Генерируем энергии, равномерно распределенные в диапазоне
        self.energies = np.linspace(energy_range[0], energy_range[1], n_lines)
        
        # Вычисляем вероятности по гауссову распределению
        self.probabilities = self._gaussian_pdf(self.energies, mean, std)
        # Нормализуем, чтобы сумма вероятностей была равна 1
        self.probabilities /= np.sum(self.probabilities)
        
        self.cumulative_probabilities = np.cumsum(self.probabilities)
    
    def _gaussian_pdf(self, x, mean, std):
        """Функция плотности вероятности гауссова распределения"""
        return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
    
    def generate_particles(self, n_particles):
        """Генерация частиц с гауссовым распределением"""
        counts = np.zeros(self.n_lines)
        
        for _ in range(n_particles):
            r = random.random()
            for i, cum_prob in enumerate(self.cumulative_probabilities):
                if r < cum_prob:
                    counts[i] += 1
                    break
        
        return self.energies, counts
    
    def get_expected_counts(self, n_particles):
        """Возвращает ожидаемое количество частиц для каждой энергии"""
        return self.probabilities * n_particles