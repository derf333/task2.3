import matplotlib.pyplot as plt
from energy_classes import EnergySpectrum, ParticleSimulator


def main():
    """Основная функция программы"""
    print("=" * 60)
    print("МОДЕЛИРОВАНИЕ ИСТОЧНИКА ИЗЛУЧЕНИЯ МЕТОДОМ МОНТЕ-КАРЛО")
    print("=" * 60)
    
    # Ввод количества частиц
    while True:
        try:
            n_particles = int(input("\nВведите количество частиц для моделирования N: "))
            if n_particles <= 0:
                print("Количество частиц должно быть положительным числом.")
                continue
            break
        except ValueError:
            print("Пожалуйста, введите целое число.")
    
    # Ввод количества энергетических линий
    while True:
        try:
            num_lines = int(input("\nВведите количество энергетических линий: "))
            if num_lines <= 0:
                print("Количество линий должно быть положительным числом.")
                continue
            break
        except ValueError:
            print("Пожалуйста, введите целое число.")
    
    energies = []
    probabilities = []
    
    print(f"\nВведите данные для {num_lines} энергетических линий:")
    print("-" * 40)
    
    total_prob = 0
    for i in range(1, num_lines + 1):
        print(f"\nЛиния {i}:")
        
        # Ввод энергии
        while True:
            try:
                energy = float(input(f"  Энергия E{i}: "))
                energies.append(energy)
                break
            except ValueError:
                print("  Пожалуйста, введите число.")
        
        # Ввод вероятности
        while True:
            try:
                prob = float(input(f"  Вероятность P{i} (0-1): "))
                if prob < 0 or prob > 1:
                    print("  Вероятность должна быть в диапазоне [0, 1].")
                    continue
                probabilities.append(prob)
                total_prob += prob
                break
            except ValueError:
                print("  Пожалуйста, введите число.")
    
    # Проверка суммы вероятностей
    if abs(total_prob - 1.0) > 1e-10:
        print(f"\nВнимание: сумма вероятностей = {total_prob:.6f} (не равна 1)")
        print("Программа автоматически нормализует вероятности.")
        # Нормализация
        probabilities = [p / total_prob for p in probabilities]
        print(f"Нормализованные вероятности: {[f'{p:.4f}' for p in probabilities]}")
    
    # Создание спектра и симулятора
    spectrum = EnergySpectrum(energies, probabilities)
    simulator = ParticleSimulator(spectrum)
    
    # Моделирование
    print(f"\nМоделирование {n_particles} частиц...")
    counts = simulator.simulate_n_particles(n_particles)
    print("Моделирование завершено!")
    
    # Построение гистограммы
    plot_histogram(spectrum, counts, n_particles)


def plot_histogram(spectrum, counts, n_particles):
    """
    Строит гистограмму количества частиц по группам
    """
    groups = spectrum.get_group_numbers()
    
    # Количество частиц в каждой группе
    values = [counts[group] for group in groups]
    
    # Создание гистограммы
    plt.figure(figsize=(10, 6))
    bars = plt.bar(groups, values, color='skyblue', edgecolor='navy', alpha=0.7, width=0.7)
    
    plt.xlabel('Номер группы энергии', fontsize=12)
    plt.ylabel('Количество частиц', fontsize=12)
    plt.title(f'Распределение частиц по энергиям\n(N = {n_particles})', fontsize=14)
    plt.xticks(groups)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Добавление значений на столбцы
    for bar, val in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + max(values)*0.01,
                f'{val}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    # Сохранение гистограммы
    save_option = input("\nСохранить гистограмму? (д/н): ")
    if save_option.lower() in ['д', 'да', 'y', 'yes']:
        filename = f"histogram_N{n_particles}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Гистограмма сохранена как '{filename}'")


if __name__ == "__main__":
    main()