import matplotlib.pyplot as plt
import numpy as np
from energy_classes import ParticleSource, GaussianSpectrum

def run_interactive_experiment():
    """Интерактивный режим с вводом данных пользователем"""
    # Ввод количества частиц
    while True:
        try:
            n_particles = int(input("\nВведите количество частиц для генерации: "))
            if n_particles > 0:
                break
            else:
                print("Количество частиц должно быть положительным числом!")
        except ValueError:
            print("Пожалуйста, введите целое число!")
    
    # Выбор режима ввода энергетических линий
    print("\nВыберите режим ввода:")
    print("1 - Использовать предопределенные значения (3 линии)")
    print("2 - Ввести свои значения")
    
    choice = input("Ваш выбор (1/2): ").strip()
    
    if choice == "2":
        # Ручной ввод
        while True:
            try:
                n_lines = int(input("\nВведите количество энергетических линий: "))
                if n_lines > 0:
                    break
                else:
                    print("Количество линий должно быть положительным!")
            except ValueError:
                print("Пожалуйста, введите целое число!")
        
        energies = []
        probabilities = []
        
        print("\nВведите энергии и вероятности для каждой линии:")
        print("(Вероятности должны быть положительными и в сумме давать 1)")
        
        for i in range(n_lines):
            print(f"\nЛиния {i+1}:")
            e = float(input(f"  Энергия E{i+1}: "))
            p = float(input(f"  Вероятность P{i+1}: "))
            
            energies.append(e)
            probabilities.append(p)
        
        # Проверка суммы вероятностей
        if abs(sum(probabilities) - 1.0) > 1e-6:
            print(f"\nПредупреждение: Сумма вероятностей = {sum(probabilities)}")
            print("Выполняется нормализация...")
            probabilities = [p / sum(probabilities) for p in probabilities]
    else:
        # Предопределенные значения
        print("\nИспользуются предопределенные значения:")
        energies = [1.0, 2.5, 5.0]  # энергии
        probabilities = [0.2, 0.5, 0.3]  # вероятности
        
        for i, (e, p) in enumerate(zip(energies, probabilities)):
            print(f"  Линия {i+1}: E = {e}, P = {p}")
    
    # Создание источника и генерация частиц
    source = ParticleSource(energies, probabilities)
    generated_energies, counts = source.generate_particles(n_particles)
    expected_counts = source.get_expected_counts(n_particles)
    
    # Вывод результатов
    print(f"Всего сгенерировано частиц: {n_particles}")
    print("\nРаспределение по энергиям:")
    print("-" * 50)
    print(f"{'Линия':<10} {'Энергия':<10} {'Ожидаемое':<12} {'Полученное':<12} {'Разница':<10}")
    print("-" * 50)
    
    for i, (e, exp, got) in enumerate(zip(energies, expected_counts, counts)):
        diff = got - exp
        print(f"{i+1:<10} {e:<10.2f} {exp:<12.1f} {got:<12.0f} {diff:<+10.1f}")
    
    # Построение графика
    plot_results(energies, expected_counts, counts, n_particles)


def plot_results(energies, expected, actual, n_particles):
    """Построение столбчатой диаграммы результатов"""
    x = np.arange(len(energies))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Столбцы для ожидаемых и полученных значений
    bars1 = ax.bar(x - width/2, expected, width, label='Ожидаемое', color='skyblue', alpha=0.7)
    bars2 = ax.bar(x + width/2, actual, width, label='Полученное', color='orange', alpha=0.7)
    
    # Настройка графика
    ax.set_xlabel('Энергетическая линия')
    ax.set_ylabel('Количество частиц')
    ax.set_title(f'Распределение частиц по энергиям (N = {n_particles})')
    ax.set_xticks(x)
    ax.set_xticklabels([f'E{i+1}\n({e:.1f})' for i, e in enumerate(energies)])
    ax.legend()
    
    # Добавление значений над столбцами
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.0f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.show()


def run_gaussian_experiments():
    """Запуск экспериментов с гауссовым распределением"""
    n_particles = 100000
    
    # Эксперимент с 5 линиями
    print("\n1. Спектр с 5 энергетическими линиями:")
    spectrum5 = GaussianSpectrum(n_lines=5, mean=50, std=15, energy_range=(0, 100))
    energies5, counts5 = spectrum5.generate_particles(n_particles)
    plot_step_histogram(energies5, counts5, n_particles, "Спектр с 5 линиями")
    
    # Эксперимент с 10 линиями
    print("\n2. Спектр с 10 энергетическими линиями:")
    spectrum10 = GaussianSpectrum(n_lines=10, mean=50, std=15, energy_range=(0, 100))
    energies10, counts10 = spectrum10.generate_particles(n_particles)
    plot_step_histogram(energies10, counts10, n_particles, "Спектр с 10 линиями")
    
    # Эксперимент с 100 линиями
    print("\n3. Спектр с 100 энергетическими линиями:")
    spectrum100 = GaussianSpectrum(n_lines=100, mean=50, std=15, energy_range=(0, 100))
    energies100, counts100 = spectrum100.generate_particles(n_particles)
    plot_step_histogram(energies100, counts100, n_particles, "Спектр с 100 линиями", continuous=True)


def plot_step_histogram(energies, counts, n_particles, title, continuous=False):
    """Построение ступенчатой гистограммы"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if continuous:
        # Для непрерывного графика (100 линий)
        ax.step(energies, counts, where='mid', linewidth=1.5, color='blue')
        ax.fill_between(energies, counts, step='mid', alpha=0.3, color='skyblue')
        ax.set_xlabel('Энергия')
        ax.set_ylabel('Количество частиц')
    else:
        # Для ступенчатой диаграммы (5 и 10 линий)
        width = energies[1] - energies[0] if len(energies) > 1 else 1
        ax.bar(energies, counts, width=width, align='center', 
               edgecolor='black', color='skyblue', alpha=0.7)
        ax.set_xlabel('Энергетическая линия')
        ax.set_ylabel('Количество частиц')
        ax.set_xticks(energies)
        ax.set_xticklabels([f'{e:.1f}' for e in energies], rotation=45)
    
    ax.set_title(f'{title}\n(Всего частиц: {n_particles})')
    ax.grid(True, alpha=0.3)
    
    # Добавление статистики
    total = np.sum(counts)
    mean_energy = np.average(energies, weights=counts)
    std_energy = np.sqrt(np.average((energies - mean_energy)**2, weights=counts))
    
    stats_text = f'Средняя энергия: {mean_energy:.2f}\nСтд. отклонение: {std_energy:.2f}'
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, 
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()


def main():
    """Основная функция программы"""
    while True:
        print("1 - Интерактивный эксперимент (ручной ввод данных)")
        print("2 - Эксперименты с гауссовым распределением")
        print("3 - Выход")
        
        choice = input("\nВаш выбор: ").strip()
        
        if choice == "1":
            run_interactive_experiment()
        elif choice == "2":
            run_gaussian_experiments()
        elif choice == "3":
            print("\nПрограмма завершена.")
            break
        else:
            print("\nНеверный выбор. Пожалуйста, выберите 1, 2 или 3.")


if __name__ == "__main__":
    main()