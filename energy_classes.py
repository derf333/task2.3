import random
from typing import List, Tuple, Dict
import numpy as np


class EnergyLine:
    """Класс, представляющий одну энергетическую линию"""
    
    def __init__(self, energy: float, probability: float, group_number: int):
        """
        Инициализация энергетической линии
        
        Args:
            energy: энергия частиц в данной группе
            probability: вероятность испускания частицы с данной энергией
            group_number: порядковый номер группы
        """
        self.energy = energy
        self.probability = probability
        self.group_number = group_number
        self.cumulative_probability = 0.0
    
    def __repr__(self):
        return f"EnergyLine(group={self.group_number}, E={self.energy}, P={self.probability})"


class EnergySpectrum:
    """Класс для работы с энергетическим спектром"""
    
    def __init__(self, energies: List[float], probabilities: List[float]):
        """
        Инициализация энергетического спектра
        
        Args:
            energies: список энергий для каждой группы
            probabilities: список вероятностей для каждой группы
            
        Raises:
            ValueError: если списки разной длины или вероятности не суммируются в 1
        """
        if len(energies) != len(probabilities):
            raise ValueError("Количество энергий должно соответствовать количеству вероятностей")
        
        if abs(sum(probabilities) - 1.0) > 1e-10:
            raise ValueError(f"Сумма вероятностей должна быть равна 1, получено: {sum(probabilities)}")
        
        self.lines = []
        cumulative = 0.0
        
        for i, (energy, prob) in enumerate(zip(energies, probabilities), 1):
            if prob < 0:
                raise ValueError(f"Вероятность не может быть отрицательной: {prob}")
            
            line = EnergyLine(energy, prob, i)
            cumulative += prob
            line.cumulative_probability = cumulative
            self.lines.append(line)
        
        self.num_groups = len(self.lines)
    
    def get_energy_by_random(self, random_value: float) -> Tuple[float, int]:
        """
        Определяет энергию по случайному числу
        
        Args:
            random_value: случайное число от 0 до 1
            
        Returns:
            Tuple[float, int]: энергия и номер группы
            
        Raises:
            ValueError: если random_value вне диапазона [0, 1]
        """
        if not 0 <= random_value <= 1:
            raise ValueError(f"Случайное число должно быть в диапазоне [0, 1], получено: {random_value}")
        
        for line in self.lines:
            if random_value < line.cumulative_probability:
                return line.energy, line.group_number
        
        # Если random_value точно равен 1, возвращаем последнюю группу
        return self.lines[-1].energy, self.lines[-1].group_number
    
    def get_cumulative_probabilities(self) -> List[float]:
        """Возвращает накопленные вероятности"""
        return [line.cumulative_probability for line in self.lines]
    
    def get_probabilities(self) -> List[float]:
        """Возвращает исходные вероятности"""
        return [line.probability for line in self.lines]
    
    def get_energies(self) -> List[float]:
        """Возвращает список энергий"""
        return [line.energy for line in self.lines]
    
    def get_group_numbers(self) -> List[int]:
        """Возвращает номера групп"""
        return [line.group_number for line in self.lines]
    
    def __len__(self):
        return len(self.lines)


class ParticleSimulator:
    """Класс для моделирования испускания частиц"""
    
    def __init__(self, spectrum: EnergySpectrum):
        """
        Инициализация симулятора
        
        Args:
            spectrum: энергетический спектр источника
        """
        self.spectrum = spectrum
        self.reset()
    
    def reset(self):
        """Сброс счетчиков"""
        self.counts = {group: 0 for group in self.spectrum.get_group_numbers()}
        self.energies_count = {}
    
    def simulate_particle(self) -> Tuple[float, int]:
        """
        Моделирует испускание одной частицы
        
        Returns:
            Tuple[float, int]: энергия и номер группы частицы
        """
        random_value = random.random()
        energy, group = self.spectrum.get_energy_by_random(random_value)
        
        self.counts[group] += 1
        if energy not in self.energies_count:
            self.energies_count[energy] = 0
        self.energies_count[energy] += 1
        
        return energy, group
    
    def simulate_n_particles(self, n: int) -> Dict[int, int]:
        """
        Моделирует испускание N частиц
        
        Args:
            n: количество частиц
            
        Returns:
            Dict[int, int]: словарь с количеством частиц для каждой группы
        """
        self.reset()
        
        for _ in range(n):
            self.simulate_particle()
        
        return self.counts
    
    def get_relative_frequencies(self) -> Dict[int, float]:
        """
        Возвращает относительные частоты для каждой группы
        
        Returns:
            Dict[int, float]: словарь с относительными частотами
        """
        total = sum(self.counts.values())
        if total == 0:
            return {group: 0.0 for group in self.counts}
        
        return {group: count / total for group, count in self.counts.items()}