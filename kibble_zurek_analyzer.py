import numpy as np
from trinary_chiral_routing import GideonsSviralCore

class KibbleZurekAnalyzer:
    def __init__(self, quench_rate=1.0):
        self.quench_rate = quench_rate
        self.core = GideonsSviralCore()

    def calculate_defect_density(self, original_matrix, transformed_matrix):
        orig = np.array(original_matrix, dtype=float)
        trans = np.array(transformed_matrix, dtype=float)
        
        diff = np.abs(orig - trans)
        # Плотность дефектов зависит от темпа квенча (tau ~ v^(-beta))
        defect_metric = np.mean(diff) * (1.0 / np.sqrt(self.quench_rate))
        
        return defect_metric

    def run_simulation_step(self, data_matrix):
        processed_matrix = self.core.evaluate_matrix_transition(data_matrix)
        defects = self.calculate_defect_density(data_matrix, processed_matrix)
        
        return {
            "processed_matrix": processed_matrix,
            "defect_density": defects
        }

# --- Тест с серией разных скоростей квенча ---
if __name__ == "__main__":
    test_stream = [
        [-1,  0,  1],
        [ 1, -1,  0],
        [ 0,  1, -1]
    ]
    
    # Набор разных скоростей квенча для проверки динамики
    quench_rates = [0.1, 0.5, 1.0, 2.0, 5.0]
    
    print("=== ТЕСТ ДИНАМИКИ КИБЛУ — ЗУРЕКА (ЯДРО GIDEON) ===")
    print(f"{'Quench Rate':<15} | {'Плотность дефектов (Defect Density)':<35}")
    print("-" * 55)
    
    for rate in quench_rates:
        analyzer = KibbleZurekAnalyzer(quench_rate=rate)
        result = analyzer.run_simulation_step(test_stream)
        print(f"{rate:<15} | {result['defect_density']:<35.4f}")