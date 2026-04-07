#!/usr/bin/env python3
"""
Инференс и оценка полиномиальной модели маппинга координат между камерами.
"""

import json
import numpy as np
from pathlib import Path
import logging
from typing import Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PolynomialCameraMapperPredictor:
    """Predictor для полиномиального маппинга координат."""
    
    def __init__(self, data_root: str, models_dir: str = "models"):
        self.data_root = Path(data_root)
        self.models_dir = Path(models_dir)
        
        # Загрузить split
        split_file = self.data_root / "split.json"
        with open(split_file, 'r') as f:
            self.split = json.load(f)
        
        self.train_sessions = self.split.get("train", [])
        self.val_sessions = self.split.get("val", [])
        
        logger.info(f"Загружено {len(self.train_sessions)} тренировочных сессий")
        logger.info(f"Загружено {len(self.val_sessions)} валидационных сессий")
        
        # Загрузить коэффициенты полиномиальных моделей
        self.models = {}
        for mapper_name in ['top', 'bottom']:
            coeffs_x_file = self.models_dir / f"coeffs_{mapper_name}_x.npy"
            coeffs_y_file = self.models_dir / f"coeffs_{mapper_name}_y.npy"
            
            if not coeffs_x_file.exists() or not coeffs_y_file.exists():
                logger.error(f"Коэффициенты для {mapper_name} не найдены!")
                raise FileNotFoundError(f"Models not found for {mapper_name}")
            
            self.models[mapper_name] = {
                'coeffs_x': np.load(str(coeffs_x_file)),
                'coeffs_y': np.load(str(coeffs_y_file))
            }
        
        logger.info(f"✓ Загружены полиномиальные модели для top и bottom")
    
    def load_coordinates_from_session(self, session_path: str, coord_file: str) -> list:
        """Загрузить координаты из файла разметки сессии."""
        full_path = self.data_root / session_path / coord_file
        
        if not full_path.exists():
            return []
        
        try:
            with open(full_path, 'r') as f:
                data = json.load(f)
        except json.JSONDecodeError:
            return []
        
        pairs = []
        for item in data:
            image1_coords = item.get("image1_coordinates", [])
            image2_coords = item.get("image2_coordinates", [])
            
            if not image1_coords or not image2_coords:
                continue
            
            coords1_dict = {pt['number']: (pt['x'], pt['y']) for pt in image1_coords}
            coords2_dict = {pt['number']: (pt['x'], pt['y']) for pt in image2_coords}
            
            src_points = []
            dst_points = []
            
            for pt_num in coords2_dict.keys():
                if pt_num in coords1_dict:
                    src_points.append(coords2_dict[pt_num])
                    dst_points.append(coords1_dict[pt_num])
            
            if len(src_points) >= 4:
                pairs.append({
                    'src': np.array(src_points, dtype=np.float32),
                    'dst': np.array(dst_points, dtype=np.float32),
                    'num_points': len(src_points)
                })
        
        return pairs
    
    def _apply_polynomial(self, src_pts: np.ndarray, coeffs_x: np.ndarray, 
                         coeffs_y: np.ndarray) -> np.ndarray:
        """Применить полиномиальную регрессию 3-й степени к точкам."""
        n = len(src_pts)
        x_coords = src_pts[:, 0]
        y_coords = src_pts[:, 1]
        
        # Построить матрицу признаков (полином 3-й степени)
        # 10 признаков: [1, x, y, x², y², xy, x³, y³, x²y, xy²]
        features = np.column_stack([
            np.ones(n),
            x_coords, y_coords,
            x_coords**2, y_coords**2,
            x_coords * y_coords,
            x_coords**3, y_coords**3,
            x_coords**2 * y_coords,
            x_coords * y_coords**2
        ])
        
        pred_x = np.dot(features, coeffs_x)
        pred_y = np.dot(features, coeffs_y)
        
        return np.column_stack([pred_x, pred_y])
    
    def evaluate(self, mapper_name: str) -> dict:
        """Оценить модель на валидационном наборе."""
        if mapper_name not in self.models:
            logger.error(f"Модель {mapper_name} не найдена")
            return {'med': float('inf'), 'num_points': 0}
        
        logger.info(f"\nОценка модели {mapper_name}->door2")
        logger.info("=" * 70)
        
        model = self.models[mapper_name]
        coeffs_x = model['coeffs_x']
        coeffs_y = model['coeffs_y']
        
        coord_file = f'coords_{mapper_name}.json'
        all_errors = []
        total_points = 0
        
        for val_session in self.val_sessions:
            pairs = self.load_coordinates_from_session(val_session, coord_file)
            
            if not pairs:
                continue
            
            for pair in pairs:
                src_pts = pair['src']
                dst_pts = pair['dst']
                
                # Применить полиномиальную регрессию
                pred_pts = self._apply_polynomial(src_pts, coeffs_x, coeffs_y)
                
                # Вычислить ошибки
                errors = np.sqrt(np.sum((pred_pts - dst_pts)**2, axis=1))
                all_errors.extend(errors.tolist())
                total_points += len(errors)
        
        if len(all_errors) > 0:
            all_errors = np.array(all_errors)
            med = np.mean(all_errors)
            std = np.std(all_errors)
            
            logger.info(f"  Всего точек: {total_points}")
            logger.info(f"  MED: {med:.2f} пикс")
            logger.info(f"  Std: {std:.2f} пикс")
            logger.info(f"  Медиана: {np.median(all_errors):.2f} пикс")
            logger.info(f"  Min: {np.min(all_errors):.2f} пикс")
            logger.info(f"  Max: {np.max(all_errors):.2f} пикс")
            
            return {
                'med': med,
                'std': std,
                'median': np.median(all_errors),
                'min': np.min(all_errors),
                'max': np.max(all_errors),
                'num_points': total_points
            }
        else:
            logger.warning(f"  Нет точек для оценки")
            return {
                'med': float('inf'),
                'std': 0,
                'median': 0,
                'min': 0,
                'max': 0,
                'num_points': 0
            }
    
    def evaluate_all(self) -> dict:
        """Оценить обе модели."""
        results = {}
        
        results['top'] = self.evaluate('top')
        results['bottom'] = self.evaluate('bottom')
        
        logger.info(f"\n{'=' * 70}")
        logger.info("ИТОГОВАЯ СТАТИСТИКА")
        logger.info(f"{'=' * 70}")
        logger.info(f"top->door2: MED={results['top']['med']:.2f} пикс")
        logger.info(f"bottom->door2: MED={results['bottom']['med']:.2f} пикс")
        
        if results['top']['num_points'] > 0 and results['bottom']['num_points'] > 0:
            average_med = (results['top']['med'] + results['bottom']['med']) / 2
            logger.info(f"Среднее MED: {average_med:.2f} пикс")
        
        logger.info(f"{'=' * 70}\n")
        
        return results


def main():
    """Основная функция для инференса и оценки."""
    script_dir = Path(__file__).parent
    workspace_root = script_dir.parent
    data_root = workspace_root / "test-task"
    models_dir = workspace_root / "models"
    
    if not models_dir.exists():
        logger.error("Директория с моделями не найдена! Сначала запустите train.py")
        return
    
    predictor = PolynomialCameraMapperPredictor(str(data_root), str(models_dir))
    results = predictor.evaluate_all()
    
    output_file = workspace_root / "metrics.txt"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("РЕЗУЛЬТАТЫ ОЦЕНКИ ПОЛИНОМИАЛЬНОЙ МОДЕЛИ\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"top->door2: MED={results['top']['med']:.2f} пикс\n")
        f.write(f"bottom->door2: MED={results['bottom']['med']:.2f} пикс\n")
        
        if results['top']['num_points'] > 0 and results['bottom']['num_points'] > 0:
            avg_med = (results['top']['med'] + results['bottom']['med']) / 2
            f.write(f"Среднее MED: {avg_med:.2f} пикс\n")
    
    logger.info(f"Результаты сохранены в {output_file}")


if __name__ == "__main__":
    main()
