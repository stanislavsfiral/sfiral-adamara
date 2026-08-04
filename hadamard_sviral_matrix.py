import numpy as np
from trinary_chiral_routing import GideonsSviralCore

class HadamardSviralProcessor:
    def __init__(self):
        self.core = GideonsSviralCore()
        
    def get_trinary_hadamard_matrix(self):
        """
        Генерирует матрицу Адамара / дискретного преобразования Фурье 
        для троичной системы (кутритов) размера 3x3, обеспечивающую 
        ортогональность состояний (-1, 0, 1).
        """
        # Базовая матрица для создания суперпозиции троичных состояний
        # (аналог матрицы Адамара/Фуръе для размерности 3)
        omega = np.exp(2j * np.pi / 3)
        h3 = (1 / np.sqrt(3)) * np.array([
            [1, 1, 1],
            [1, omega, omega**2],
            [1, omega**2, omega]
        ], dtype=complex)
        return h3

    def apply_hadamard_layer(self, state_vector):
        """
        Накладывает матричный оператор Адамара на вектор/матрицу состояний
        для создания фазовой суперпозиции.
        """
        h_matrix = self.get_trinary_hadamard_matrix()
        # Применяем матричное умножение
        transformed = np.dot(h_matrix, np.array(state_vector, dtype=complex))
        return transformed

    def process_full_cycle(self, trinary_matrix):
        """
        Полный цикл гибридного сопроцессора GIDEON:
        1. Наложение оператора Адамара (создание суперпозиции).
        2. Ламинарное прохождение через S-переход Сфирали.
        3. Обратное преобразование и проверка ортогональности.
        """
        mat = np.array(trinary_matrix, dtype=float)
        results = []
        
        h_matrix = self.get_trinary_hadamard_matrix()
        
        for row in mat:
            # Шаг 1: Перевод в суперпозицию через оператор Адамара
            superposition = np.dot(h_matrix, row)
            
            # Шаг 2: Ламинарная деформация в S-переходе Сфирали
            # (пропускаем вещественную часть через наш S-роутер)
            real_part = np.real(superposition)
            laminar_passed = self.core.smooth_chiral_transition(real_part)
            
            # Шаг 3: Обратный оператор Адамара (инверсия для проверки ортогональности)
            inverse_h = np.conj(h_matrix.T)
            restored = np.dot(inverse_h, laminar_passed)
            
            results.append(restored)
            
        return np.array(results)

# --- Тест совместной работы матриц Адамара и S-перехода Сфирали ---
if __name__ == "__main__":
    processor = HadamardSviralProcessor()
    
    # Исходный поток троичных состояний
    data_stream = [
        [-1,  0,  1],
        [ 1, -1,  0],
        [ 0,  1, -1]
    ]
    
    print("=== ИТЕГРАЦИЯ МАТРИЦ АДАМАРА В ЯДРО GIDEON ===")
    print("Исходный поток кутритов:")
    for row in data_stream:
        print(row)
        
    # Прогоняем полный цикл
    processed_cycle = processor.process_full_cycle(data_stream)
    
    print("\nРезультат после Адамар-суперпозиции и ламинарного S-перехода:")
    for row in processed_cycle:
        # Выводим с округлением для читаемости комплексных значений
        formatted_row = [f"{val.real:.2f}{val.imag:+.2f}j" for val in row]
        print(formatted_row)