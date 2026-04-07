#!/usr/bin/env python3
"""
Обучение адаптивной модели маппинга координат между камерами.
Обучает отдельную гомографию для каждой сессии + fallback на полиномиальную регрессию.
"""

import json
import pickle
import numpy as np
from pathlib import Path
import logging
from typing import Dict, Tuple

import cv2

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AdaptiveCameraMapperTrainer:
    """Trainer для полиномиального маппинга координат."""
    
    def __init__(self, data_root: str, split_file: str = "split.json"):
        self.data_root = Path(data_root)
        self.split_file = self.data_root / split_file
        
        with open(self.split_file, 'r') as f:
            self.split = json.load(f)
        
        self.train_sessions = self.split.get("train", [])
        self.val_sessions = self.split.get("val", [])
        
        logger.info(f"Загружено {len(self.train_sessions)} тренировочных сессий")
        logger.info(f"Загружено {len(self.val_sessions)} валидационных сессий")
        
        # Словарь моделей: mapper_name -> model_info
        self.models = {}
    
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
    
    def fit_polynomial_regression_3d(self, src_pts: np.ndarray, dst_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Обучить полиномиальную регрессию 3-й степени."""
        n = len(src_pts)
        
        if n < 4:
            return None, None
        
        x_coords = src_pts[:, 0]
        y_coords = src_pts[:, 1]
        dst_x = dst_pts[:, 0]
        dst_y = dst_pts[:, 1]
        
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
        
        try:
            coeffs_x = np.linalg.lstsq(features, dst_x, rcond=None)[0]
            coeffs_y = np.linalg.lstsq(features, dst_y, rcond=None)[0]
            return coeffs_x, coeffs_y
        except:
            return None, None
    
    def _apply_polynomial_regression_batch(self, src_pts: np.ndarray, 
                                           coeffs_x: np.ndarray, 
                                           coeffs_y: np.ndarray) -> np.ndarray:
        """Применить полиномиальную регрессию 3-й степени к точкам (векторизированно)."""
        n = len(src_pts)
        x_coords = src_pts[:, 0]
        y_coords = src_pts[:, 1]
        
        # Построить матрицу признаков для всех точек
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
    
    def train_session_model(self, session_path: str, coord_file: str, 
                           mapper_name: str) -> dict:
        """Обучить модель для одной сессии (оставлено для совместимости)."""
        pairs = self.load_coordinates_from_session(session_path, coord_file)
        
        if not pairs:
            logger.warning(f"  Нет данных для {session_path}")
            return None
        
        # Агрегировать точки внутри сессии
        all_src_pts = []
        all_dst_pts = []
        
        for pair in pairs:
            all_src_pts.extend(pair['src'].tolist())
            all_dst_pts.extend(pair['dst'].tolist())
        
        all_src_pts = np.array(all_src_pts, dtype=np.float32)
        all_dst_pts = np.array(all_dst_pts, dtype=np.float32)
        
        num_points = len(all_src_pts)
        
        if num_points < 4:
            logger.warning(f"  Недостаточно точек ({num_points}) для гомографии")
            return None
        
        # Вычислить гомографию
        try:
            H, mask = cv2.findHomography(
                all_src_pts,
                all_dst_pts,
                method=cv2.RANSAC,
                ransacReprojThreshold=5.0
            )
            
            if H is None:
                logger.warning(f"  Не удалось вычислить гомографию")
                return None
            
            inlier_count = np.sum(mask)
            inlier_ratio = inlier_count / num_points
            
            logger.info(f"  Гомография: {inlier_count}/{num_points} inliers ({inlier_ratio*100:.1f}%)")
            
        except Exception as e:
            logger.warning(f"  Ошибка при вычислении гомографии: {e}")
            return None
        
        # Обучить полиномиальную регрессию как fallback
        coeffs_x, coeffs_y = self.fit_polynomial_regression_3d(all_src_pts, all_dst_pts)
        
        if coeffs_x is not None:
            logger.info(f"  Полиномиальная регрессия обучена")
        
        model_info = {
            'mapper_name': mapper_name,
            'session_path': session_path,
            'H': H,
            'coeffs_x': coeffs_x,
            'coeffs_y': coeffs_y,
            'src_points': all_src_pts,
            'dst_points': all_dst_pts,
            'mask': mask,
            'num_points': num_points,
            'num_inliers': inlier_count,
            'inlier_ratio': inlier_ratio,
            'is_valid': inlier_ratio >= 0.05  # Порог: хотя бы 5% inliers (было 20%)
        }
        
        return model_info
    
    def train(self):
        """Обучить глобальные полиномиальные модели для всех данных."""
        logger.info("\n" + "=" * 70)
        logger.info("НАЧАЛО ОБУЧЕНИЯ ПОЛИНОМИАЛЬНЫХ МОДЕЛЕЙ (3-я степень)")
        logger.info("=" * 70)
        
        self.models = {}
        
        for mapper_name in ['top', 'bottom']:
            logger.info(f"\n{'=' * 70}")
            logger.info(f"Обучение модели {mapper_name} -> door2")
            logger.info(f"{'=' * 70}")
            
            coord_file = f'coords_{mapper_name}.json'
            
            # Агрегировать все точки из всех train сессий
            all_src_pts = []
            all_dst_pts = []
            
            for session_path in self.train_sessions:
                pairs = self.load_coordinates_from_session(session_path, coord_file)
                
                if not pairs:
                    continue
                
                for pair in pairs:
                    all_src_pts.extend(pair['src'].tolist())
                    all_dst_pts.extend(pair['dst'].tolist())
            
            if len(all_src_pts) < 4:
                logger.warning(f"Недостаточно точек для {mapper_name} ({len(all_src_pts)})")
                continue
            
            all_src_pts = np.array(all_src_pts, dtype=np.float32)
            all_dst_pts = np.array(all_dst_pts, dtype=np.float32)
            
            logger.info(f"  Всего точек для обучения: {len(all_src_pts)}")
            
            # Обучить полиномиальную регрессию 3-й степени
            coeffs_x, coeffs_y = self.fit_polynomial_regression_3d(all_src_pts, all_dst_pts)
            
            if coeffs_x is None:
                logger.error(f"Не удалось обучить модель для {mapper_name}")
                continue
            
            self.models[mapper_name] = {
                'coeffs_x': coeffs_x,
                'coeffs_y': coeffs_y,
                'src_points': all_src_pts,
                'dst_points': all_dst_pts,
                'num_points': len(all_src_pts)
            }
            
            logger.info(f"  ✓ Модель обучена на {len(all_src_pts)} точках")
            
            # Вычислить ошибку на тренировочных данных для диагностики
            pred_dst = self._apply_polynomial_regression_batch(all_src_pts, coeffs_x, coeffs_y)
            train_errors = np.sqrt(np.sum((pred_dst - all_dst_pts)**2, axis=1))
            train_med = np.mean(train_errors)
            
            logger.info(f"  Ошибка на тренировочных данных (MED): {train_med:.2f} пикс")
        
        logger.info(f"\n{'=' * 70}")
        logger.info(f"ОБУЧЕНИЕ ЗАВЕРШЕНО")
        logger.info(f"Обучено моделей: {len(self.models)}")
        logger.info(f"{'=' * 70}\n")
    
    def save_models(self, output_dir: str = "models"):
        """Сохранить коэффициенты полиномиальных моделей."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        for mapper_name in ['top', 'bottom']:
            if mapper_name not in self.models:
                logger.warning(f"Модель {mapper_name} не найдена, пропуск сохранения")
                continue
            
            model = self.models[mapper_name]
            
            # Сохранить коэффициенты как numpy arrays
            coeffs_x_file = output_path / f"coeffs_{mapper_name}_x.npy"
            coeffs_y_file = output_path / f"coeffs_{mapper_name}_y.npy"
            
            np.save(str(coeffs_x_file), model['coeffs_x'])
            np.save(str(coeffs_y_file), model['coeffs_y'])
            
            logger.info(f"✓ Коэффициенты {mapper_name} сохранены")
        
        logger.info(f"Модели сохранены в {output_path}")
    
    def evaluate(self):
        """Оценить модели на валидационном наборе."""
        logger.info("\n" + "=" * 70)
        logger.info("ОЦЕНКА НА ВАЛИДАЦИОННОМ НАБОРЕ")
        logger.info("=" * 70)
        
        results = {}
        
        for mapper_name in ['top', 'bottom']:
            if mapper_name not in self.models:
                logger.warning(f"Модель {mapper_name} не найдена, пропуск оценки")
                results[mapper_name] = {'med': float('inf'), 'num_points': 0}
                continue
            
            logger.info(f"\nОценка {mapper_name} -> door2")
            logger.info("-" * 70)
            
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
                
                # Для каждой пары применить полиномиальную регрессию
                for pair in pairs:
                    src_pts = pair['src']
                    dst_pts = pair['dst']
                    
                    # Применить полиномиальную регрессию
                    pred_pts = self._apply_polynomial_regression_batch(src_pts, coeffs_x, coeffs_y)
                    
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
                
                results[mapper_name] = {
                    'med': med,
                    'std': std,
                    'median': np.median(all_errors),
                    'min': np.min(all_errors),
                    'max': np.max(all_errors),
                    'num_points': total_points
                }
            else:
                logger.warning(f"  Нет точек для оценки")
                results[mapper_name] = {
                    'med': float('inf'),
                    'std': 0,
                    'median': 0,
                    'min': 0,
                    'max': 0,
                    'num_points': 0
                }
        
        # Итоговая статистика
        logger.info(f"\n{'=' * 70}")
        logger.info("ИТОГОВАЯ СТАТИСТИКА")
        logger.info(f"{'=' * 70}")
        if 'top' in results:
            logger.info(f"top->door2: MED={results['top']['med']:.2f} пикс")
        if 'bottom' in results:
            logger.info(f"bottom->door2: MED={results['bottom']['med']:.2f} пикс")
        
        if 'top' in results and 'bottom' in results:
            avg_med = (results['top']['med'] + results['bottom']['med']) / 2
            logger.info(f"Среднее MED: {avg_med:.2f} пикс")
        
        logger.info(f"{'=' * 70}\n")
        
        return results
    
    def _find_closest_train_session(self, val_session: str) -> str:
        """Найти ближайшую train сессию для val сессии по временному коду."""
        # Извлечь временной код из пути (последняя часть названия после последнего "_")
        try:
            val_timestamp = val_session.split('_')[-1]  # Например, "17-08-00"
        except:
            val_timestamp = None
        
        closest_session = None
        min_distance = float('inf')
        
        for train_session in self.train_sessions:
            try:
                train_timestamp = train_session.split('_')[-1]
                
                # Сравнить временные коды: distance между временами
                # Простая эвристика: численное сравнение строк временных кодов
                if val_timestamp is not None and train_timestamp is not None:
                    # Например "17-08-00" vs "17-05-35" -> convert to seconds
                    val_seconds = self._time_str_to_seconds(val_timestamp)
                    train_seconds = self._time_str_to_seconds(train_timestamp)
                    distance = abs(val_seconds - train_seconds)
                else:
                    continue
                
                if distance < min_distance:
                    min_distance = distance
                    closest_session = train_session
            except:
                continue
        
        if closest_session is None:
            closest_session = self.train_sessions[0]
        
        return closest_session
    
    def _time_str_to_seconds(self, time_str: str) -> int:
        """Преобразовать строку времени HH-MM-SS в секунды."""
        try:
            parts = time_str.split('-')
            if len(parts) >= 3:
                hours = int(parts[0])
                minutes = int(parts[1])
                seconds = int(parts[2])
                return hours * 3600 + minutes * 60 + seconds
        except:
            pass
        return 0
    
    def _apply_homography(self, x: float, y: float, H: np.ndarray) -> Tuple[float, float]:
        """Применить гомографию к точке."""
        try:
            point = np.array([[[x, y]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(point, H.astype(np.float32))
            return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])
        except:
            return x, y
    
    def _apply_regression(self, x: float, y: float, 
                         coeffs_x: np.ndarray, coeffs_y: np.ndarray) -> Tuple[float, float]:
        """Применить полиномиальную регрессию к точке."""
        features = np.array([1, x, y, x**2, y**2, x*y])
        pred_x = np.dot(features, coeffs_x)
        pred_y = np.dot(features, coeffs_y)
        return float(pred_x), float(pred_y)


def main():
    """Основная функция для обучения."""
    script_dir = Path(__file__).parent
    workspace_root = script_dir.parent
    data_root = workspace_root / "test-task"
    models_dir = workspace_root / "models"
    
    logger.info(f"Рабочая директория: {workspace_root}")
    logger.info(f"Данные: {data_root}")
    logger.info(f"Модели будут сохранены в: {models_dir}")
    
    if not data_root.exists():
        logger.error(f"Директория с данными не найдена: {data_root}")
        return
    
    # Обучить модели
    trainer = AdaptiveCameraMapperTrainer(str(data_root))
    trainer.train()
    trainer.save_models(str(models_dir))
    
    # Оценить на валидации
    results = trainer.evaluate()
    
    # Сохранить результаты
    metrics_file = workspace_root / "metrics.txt"
    with open(metrics_file, 'w', encoding='utf-8') as f:
        f.write("РЕЗУЛЬТАТЫ ОЦЕНКИ АДАПТИВНОЙ МОДЕЛИ\n")
        f.write("=" * 60 + "\n\n")
        if 'top' in results:
            f.write(f"top->door2: MED={results['top']['med']:.2f} пикс\n")
        if 'bottom' in results:
            f.write(f"bottom->door2: MED={results['bottom']['med']:.2f} пикс\n")
        
        if 'top' in results and 'bottom' in results:
            avg_med = (results['top']['med'] + results['bottom']['med']) / 2
            f.write(f"Среднее MED: {avg_med:.2f} пикс\n")
    
    logger.info(f"Результаты сохранены в {metrics_file}")
    logger.info("Обучение и оценка успешно завершены!")


if __name__ == "__main__":
    main()
