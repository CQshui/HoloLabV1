"""
PCHIP-Based Fast Single-Plane Auto Focusing Module

单截面快速自聚焦模块：
- 假设所有颗粒位于同一聚焦面（不考虑三维分布）
- 使用 PCHIP 插值构建代理模型，通过贝叶斯优化策略快速搜索最优聚焦深度
- 相比传统多截面重建+聚焦方法，大幅减少重建次数

基本原理：
1. 在搜索区间内采样若干 z 值，对每个 z 做一次重建
2. 用重建图像的清晰度（方差）作为评价指标
3. 用 PCHIP 插值构建"z → 清晰度"的代理模型
4. 在代理模型上搜索最优 z
"""
import torch
from PIL import Image

from module.hologram import Hologram
from module.config import HoloConfig
from common.constants import unit_cm, unit_mm, unit_um, unit_nm

import os
import cv2
import time
import numpy as np
from numpy.fft import fftshift, fft2, ifft2, ifftshift
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from typing import Callable, Optional, Tuple, List, Dict, Any

from utils.utils_for_focusing.rcf.data_loader import prepare_image_PIL
from utils.utils_for_focusing.rcf.models.model_loader import (
    get_selected_focus_model,
    load_selected_focus_model,
    resolve_focus_model_path,
)
from utils.focus_score import ParticleFocusScorer, normalize_score_method


# ====================================================================
# PCHIP 贝叶斯优化寻峰器
# ====================================================================
class PeakFinder:
    """
    PCHIP 代理模型优化寻峰器

    通过少量采样点构建 PCHIP 插值代理模型，在代理模型上搜索最优解。
    支持 exploration（探索）和 exploitation（利用）两阶段自适应采样。

    Parameters
    ----------
    func : Callable
        待优化的目标函数，接受 x 和 scale 参数，返回标量值
    lb : float
        搜索区间下界
    ub : float
        搜索区间上界
    max_evals : int
        最大评估次数
    target : str
        优化目标：'min' 或 'max'
    precision_factor : float
        精度因子，越大越精度越高
    initial_points_factor : float
        初始采样点数因子
    scale : optional
        传递给 func 的额外参数
    seed : int
        随机种子，初始化时固定 np.random 状态，保证 CPU/GPU 采样序列一致、结果可复现
    """

    def __init__(self, func: Callable, lb: float = -0.00060, ub: float = 0.00060,
                 max_evals: int = 50, target: str = 'min',
                 precision_factor: float = 1.0, initial_points_factor: float = 1.0,
                 scale=None, seed: int = 42):
        # 固定随机种子，保证 CPU/GPU 两次运行的 z 采样序列一致，结果可复现、可对比
        np.random.seed(seed)
        self.func = func
        self.lb = lb
        self.ub = ub
        self.max_evals = max_evals
        self.target = target
        self.x_history: List[float] = []
        self.y_history: List[float] = []
        self.eval_count = 0
        self.phase = 'exploration'
        self.precision_factor = precision_factor
        self.initial_points_factor = initial_points_factor
        self.scale = scale
        self.seed = seed
        self.success = False  # 寻峰成功标志

    def evaluate(self, x: float) -> float:
        """评估目标函数"""
        if self.eval_count >= self.max_evals:
            return float('inf') if self.target == 'min' else float('-inf')

        # 检查重复
        for i, prev_x in enumerate(self.x_history):
            if abs(prev_x - x) < 1e-12:
                return self.y_history[i]

        # clip 到边界
        x = np.clip(x, self.lb, self.ub)
        y = self.func(x, scale=self.scale)

        self.x_history.append(x)
        self.y_history.append(y)
        self.eval_count += 1
        return y

    def get_current_best(self) -> Tuple[Optional[float], Optional[float]]:
        """获取当前最佳点"""
        if not self.x_history:
            return None, None
        if self.target == 'min':
            best_idx = np.argmin(self.y_history)
        else:
            best_idx = np.argmax(self.y_history)
        return self.x_history[best_idx], self.y_history[best_idx]

    def build_surrogate_model(self) -> Optional[PchipInterpolator]:
        """构建 PCHIP 代理模型"""
        if len(self.x_history) < 4:
            return None

        x_array = np.array(self.x_history)
        y_array = np.array(self.y_history)

        sorted_indices = np.argsort(x_array)
        x_sorted = x_array[sorted_indices]
        y_sorted = y_array[sorted_indices]

        try:
            return PchipInterpolator(x_sorted, y_sorted, extrapolate=False)
        except Exception:
            return None

    def find_surrogate_optimum(self, surrogate_model: PchipInterpolator) -> Optional[float]:
        """在代理模型上寻找最优点"""
        if surrogate_model is None:
            return None
        try:
            if self.target == 'min':
                objective = lambda x: surrogate_model(x)
            else:
                objective = lambda x: -surrogate_model(x)

            result = minimize_scalar(
                objective,
                bounds=(self.lb, self.ub),
                method='bounded',
                options={'xatol': 1e-11}
            )
            if result.success:
                return result.x
            else:
                return None
        except Exception:
            return None

    def acquisition_function(self, x_candidates: np.ndarray) -> np.ndarray:
        """采集函数 - 平衡探索与利用"""
        current_best_x, current_best_y = self.get_current_best()
        if current_best_x is None:
            return np.zeros(len(x_candidates))

        scores = []
        range_width = self.ub - self.lb
        for x in x_candidates:
            distance_to_best = abs(x - current_best_x) / range_width
            score = 1 - distance_to_best
            scores.append(score)
        return np.array(scores)

    def adaptive_sampling_strategy(self) -> float:
        """自适应采样策略"""
        current_best_x, _ = self.get_current_best()
        candidates = []

        if self.phase == 'exploration':
            n_points = max(15, int(20 * self.initial_points_factor))
            n_uniform = int(n_points * 0.7)
            n_centered = n_points - n_uniform

            uniform_samples = np.random.uniform(self.lb, self.ub, n_uniform)
            center = (self.lb + self.ub) / 2
            std = (self.ub - self.lb) / 6
            centered_samples = np.random.normal(center, std, n_centered)
            centered_samples = np.clip(centered_samples, self.lb, self.ub)
            candidates = np.concatenate([uniform_samples, centered_samples]).tolist()

        else:
            surrogate = self.build_surrogate_model()
            if surrogate and current_best_x is not None:
                opt = self.find_surrogate_optimum(surrogate)
                if opt is not None:
                    candidates.append(opt)

            radius = 0.15 * (self.ub - self.lb)
            n_points = max(10, int(12 * self.initial_points_factor))
            for _ in range(n_points):
                candidate = current_best_x + radius * np.random.uniform(-1, 1)
                candidates.append(candidate)

            if len(self.y_history) >= 5:
                y_array = np.array(self.y_history)
                if self.target == 'min':
                    top_indices = np.argsort(y_array)[:3]
                else:
                    top_indices = np.argsort(y_array)[-3:]
                for idx in top_indices[1:]:
                    x_secondary = self.x_history[idx]
                    if abs(x_secondary - current_best_x) > 0.1 * (self.ub - self.lb):
                        for _ in range(3):
                            candidate = x_secondary + 0.05 * (self.ub - self.lb) * np.random.uniform(-1, 1)
                            candidates.append(candidate)

        if not candidates:
            n_points = max(10, int(12 * self.initial_points_factor))
            candidates = np.random.uniform(self.lb, self.ub, n_points).tolist()

        candidates = [np.clip(c, self.lb, self.ub) for c in candidates]
        if len(candidates) > 0:
            scores = self.acquisition_function(np.array(candidates))
            best_idx = np.argmax(scores)
            return candidates[best_idx]
        else:
            return (self.lb + self.ub) / 2

    def update_phase(self):
        """更新搜索阶段"""
        n_evals = self.eval_count
        if n_evals < self.max_evals * 0.35:
            self.phase = 'exploration'
        elif n_evals < self.max_evals * 0.75:
            self.phase = 'exploitation'
        else:
            self.phase = 'refinement'

    def calculate_surrogate_fitting_error(self, surrogate_model: PchipInterpolator,
                                           error_metric: str = 'rmse') -> Tuple[float, float]:
        """
        计算代理模型与实际函数的拟合误差
        Returns: (error_value, error_ratio)
        """
        if surrogate_model is None or len(self.y_history) < 4:
            return float('inf'), 1.0

        x_array = np.array(self.x_history)
        y_array = np.array(self.y_history)

        y_pred = surrogate_model(x_array)
        errors = np.abs(y_array - y_pred)

        if error_metric == 'rmse':
            error_value = np.sqrt(np.mean(errors ** 2))
        elif error_metric == 'mae':
            error_value = np.mean(errors)
        elif error_metric == 'max':
            error_value = np.max(errors)
        elif error_metric == 'relative':
            y_range = np.max(y_array) - np.min(y_array)
            error_value = np.max(errors) / (y_range if y_range > 1e-12 else 1e-12)
        else:
            error_value = np.mean(errors)

        y_range = np.max(y_array) - np.min(y_array)
        error_ratio = error_value / (y_range if y_range > 1e-12 else 1e-12)
        return error_value, error_ratio

    def judge_success(self, surrogate_error_threshold: float = 0.15) -> Tuple[bool, str, Dict]:
        """
        综合判定寻峰是否成功
        """
        f_values = np.array(self.y_history)
        surrogate = self.build_surrogate_model()

        metrics = {
            'eval_count': self.eval_count,
            'data_points': len(f_values),
            'surrogate_error': None,
            'error_ratio': None,
            'y_range': np.max(f_values) - np.min(f_values)
        }

        if len(f_values) < 10:
            return False, "数据点不足（<10个）", metrics

        if surrogate is None:
            return False, "代理模型构建失败", metrics

        error_value, error_ratio = self.calculate_surrogate_fitting_error(
            surrogate, error_metric='max'
        )
        metrics['surrogate_error'] = error_value
        metrics['error_ratio'] = error_ratio

        if error_ratio > surrogate_error_threshold:
            return False, f"代理模型拟合误差过大 (误差比: {error_ratio:.4f} > {surrogate_error_threshold})", metrics

        if metrics['y_range'] < 1e-12:
            return False, "函数值范围过小，可能是噪声", metrics

        return True, "寻峰成功", metrics

    def find_optimum(self) -> float:
        """主搜索算法，返回最优点 x"""
        initial_points_num = max(5, int(7 * self.initial_points_factor))

        # 初始分段采样（不消耗 max_evals 额度，确保 full coverage）
        saved_max_evals = self.max_evals
        self.max_evals = float('inf')
        for i in range(initial_points_num):
            segment_start = self.lb + i * (self.ub - self.lb) / initial_points_num
            segment_end = self.lb + (i + 1) * (self.ub - self.lb) / initial_points_num
            point = np.random.uniform(segment_start, segment_end)
            self.evaluate(point)

        # 添加中心点
        self.evaluate((self.lb + self.ub) / 2)

        # 恢复 max_evals，追加已消耗的初始点数量，保证迭代精修有完整预算
        self.max_evals = saved_max_evals + self.eval_count

        stagnation_count = 0
        prev_best_y = float('inf') if self.target == 'min' else float('-inf')

        while self.eval_count < self.max_evals:
            self.update_phase()
            current_best_x, current_best_y = self.get_current_best()

            next_x = self.adaptive_sampling_strategy()
            self.evaluate(next_x)

            if current_best_y is not None:
                improvement = abs(current_best_y - prev_best_y)
                convergence_threshold = 1e-4 / self.precision_factor
                if improvement < convergence_threshold:
                    stagnation_count += 1
                else:
                    stagnation_count = 0
                prev_best_y = current_best_y

                if stagnation_count >= 8:
                    break

        final_x, _ = self.get_current_best()
        self.success, reason, metrics = self.judge_success(surrogate_error_threshold=0.15)

        return final_x


# ====================================================================
# PCHIP 快速自聚焦主类
# ====================================================================
class FastFocusPCHIP:
    """
    基于 PCHIP 的快速自聚焦类

    功能：
    - 在 z 搜索范围内通过少量采样重建，用 PCHIP 插值构建清晰度代理模型
    - 在代理模型上搜索最优聚焦深度 z
    - 仅需一次最终重建即可得到全聚焦图
    - 假设所有颗粒在同一聚焦面

    聚焦分数计算方式：每个 z 做一次角谱法重建 → 重建振幅图送入 RCF 模型
    → RCF 输出边缘响应图 → 计算边缘响应图的亮度集中度（非零像素方差）
    → 该值作为该 z 位置的聚焦分数。

    Parameters
    ----------
    hologram : Hologram
        Hologram 实例，需包含 .spectrum 属性
    config : HoloConfig
        配置实例
    rcf_model : RCF, optional
        外部传入的 RCF 模型实例，避免重复加载
    device : torch.device, optional
        推理设备
    k_size : int
        RCF 输入图像缩放因子（默认 8 与原有方法一致）
    """

    _rcf_model_loaded = False
    _rcf_model = None
    _rcf_model_key = None
    _use_gpu = False  # CPU 版全程 CPU；GPU 子类覆盖为 True

    def __init__(self, hologram: Hologram, config: HoloConfig,
                 rcf_model=None, device=None, k_size: int = 8):

        self._hologram = hologram
        self._config = config

        # 从 config 获取参数
        self.spectrum = hologram.spectrum
        self.pixel_size = config.image_info['pixel_size'] * unit_um
        self.wavelength = config.image_info['wavelength'] * unit_nm

        # 搜索范围与 PCHIP 参数
        self.z_start = config.fast_focus['z_start'] * unit_mm
        self.z_end = config.fast_focus['z_end'] * unit_mm
        self.max_evals = config.fast_focus['max_evals']
        self.initial_points_factor = config.fast_focus['initial_points_factor']
        self.k_size = k_size

        # 重建场送入 RCF 的形式：'amplitude'(传统振幅|O|) 或 'sobolev_h1'(复振幅梯度)
        # sobolev_h1: √((1-γ)|O|² + γ|∇O|²)，由 O=A·e^{iφ} ⇒ |∇O|²=(∇A)²+(A∇φ)²，
        # 自动融合振幅梯度与相位梯度，聚焦面处相位变化剧烈 → 得分更高。
        self.focus_field = config.fast_focus.get('focus_field', 'amplitude')
        self.gamma = config.fast_focus.get('gamma', 0.99)
        self.score_method = normalize_score_method(
            config.fast_focus.get('metric', config.focusing.get('score_method', 'Edge'))
        )
        self.eigen_k_percent = float(config.fast_focus.get(
            'eigen_k_percent', config.focusing.get('eigen_k_percent', 0.01)))
        self.gaussian_sigma = float(config.fast_focus.get(
            'gaussian_sigma', config.focusing.get('gaussian_sigma', 1.0)))

        # 设备：CPU 版全程 CPU，GPU 版强制 cuda，均不读 config.focusing['device']，
        # 避免为切 CPU 版而改 focusing.device 时把 GPU 版也拖到 CPU。
        if getattr(self, '_use_gpu', False):
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        # 边缘模型加载（仅 Edge 评分需要；Eigen/GoG/ToG 直接作用于振幅图）
        _t_model = time.time()
        self.edge_model = get_selected_focus_model(config)
        self.rcf_model_path = resolve_focus_model_path(config)
        self.rcf_model = None
        if self.score_method == 'Edge':
            model_key = (self.edge_model, os.path.abspath(self.rcf_model_path), str(self.device))
            if rcf_model is not None:
                self.rcf_model = rcf_model
            elif not FastFocusPCHIP._rcf_model_loaded or FastFocusPCHIP._rcf_model_key != model_key:
                self.rcf_model = self._load_rcf_model()
                FastFocusPCHIP._rcf_model = self.rcf_model
                FastFocusPCHIP._rcf_model_loaded = True
                FastFocusPCHIP._rcf_model_key = model_key
            else:
                self.rcf_model = FastFocusPCHIP._rcf_model

            self.rcf_model.to(self.device)
            self.rcf_model.eval()
        print(f"[PCHIP-Time] model load/prepare: {time.time() - _t_model:.3f}s")

        self.scorer = ParticleFocusScorer(
            method=self.score_method,
            device=self.device,
            edge_model=self.rcf_model,
            eigen_k_percent=self.eigen_k_percent,
            gaussian_sigma=self.gaussian_sigma,
        )
        self.scorer.timing = True

        # 预计算结果
        self._optimal_z: Optional[float] = None
        self._optimal_image: Optional[np.ndarray] = None
        self._z_history: List[float] = []
        self._metric_history: List[float] = []

        # 频谱相关预计算
        _t_freq = time.time()
        self._precompute_frequency()
        print(f"[PCHIP-Time] frequency precompute: {time.time() - _t_freq:.3f}s")

    def _load_rcf_model(self):
        """加载 RCF 模型"""
        return load_selected_focus_model(self._config, self.device)

    def _precompute_frequency(self):
        """预计算频域网格，并对频谱做低频裁剪以加速重建"""
        scale = self.k_size
        M_full, N_full = self.spectrum.shape

        # 裁剪频谱中心低频区域
        M_crop = M_full // scale
        N_crop = N_full // scale
        M_start = (M_full - M_crop) // 2
        N_start = (N_full - N_crop) // 2
        self.spectrum_cropped = self.spectrum[M_start:M_start + M_crop, N_start:N_start + N_crop]
        self.pixel_size_scaled = self.pixel_size * scale

        # 波前（从裁剪后的频谱逆变换得到）
        self.wavefront = ifft2(ifftshift(self.spectrum_cropped))
        M, N = self.wavefront.shape

        # 空间频率坐标（使用缩放后的像素尺寸）
        self.fft_x = fftshift(np.fft.fftfreq(N, d=self.pixel_size_scaled))
        self.fft_y = fftshift(np.fft.fftfreq(M, d=self.pixel_size_scaled))
        self.fft_mesh_x, self.fft_mesh_y = np.meshgrid(self.fft_x, self.fft_y)
        self.fft_squa = self.fft_mesh_x ** 2 + self.fft_mesh_y ** 2

        # 保存全尺寸信息用于最终输出
        self._M_full = M_full
        self._N_full = N_full

    def _propagate_complex(self, z: float) -> np.ndarray:
        """
        角谱法单截面传播，返回复振幅场 U（numpy complex，缩小后的尺寸）。

        Parameters
        ----------
        z : float
            传播距离（单位：米）

        Returns
        -------
        np.ndarray
            复振幅场 U（complex）
        """
        # 传播函数（角谱传递函数）
        H = np.exp(1j * 2 * np.pi / self.wavelength * z) * \
            np.exp(-1j * np.pi * self.wavelength * z * self.fft_squa)

        # 频域传播（使用裁剪后的频谱）
        A = H * self.spectrum_cropped
        U = ifft2(ifftshift(A))
        return U

    def _angular_spectrum_propagate(self, z: float) -> np.ndarray:
        """
        最终展示用：振幅图 |U|（始终振幅，与 focus_field 无关）。

        Returns
        -------
        np.ndarray
            重建后的振幅图像（缩小后的尺寸）
        """
        return np.abs(self._propagate_complex(z))

    def _propagate_for_score(self, z: float) -> np.ndarray:
        """
        打分用图像：按 focus_field 取 amplitude(|U|) 或 sobolev_h1(复振幅梯度)。
        Sobolev 仅用于辅助自聚焦打分，不影响最终展示图。
        """
        return self._complex_to_focus_image(self._propagate_complex(z))

    def _complex_to_focus_image(self, U: np.ndarray) -> np.ndarray:
        """复振幅场 U → 打分用实数图像（numpy 版）。

        - 'amplitude'  : |U|（传统振幅）
        - 'sobolev_h1' : √((1-γ)·A_norm + γ·M_norm)，其中 A=|U|²、M=|∇U|² 各自归一化到
          [0,1] 后再混合。γ=0 纯振幅，γ=1 纯梯度，0.5 两通道等权重。
        """
        if self.focus_field == 'sobolev_h1':
            gamma = self.gamma
            grad_x = U - np.roll(U, 1, axis=-1)
            grad_y = U - np.roll(U, 1, axis=-2)
            M = np.abs(grad_x) ** 2 + np.abs(grad_y) ** 2   # |∇U|²
            A = np.abs(U) ** 2                               # |U|²
            # 各自归一化，使 γ 在幅值与梯度间真正线性调度
            a_max, m_max = A.max(), M.max()
            if a_max > 0:
                A = A / a_max
            if m_max > 0:
                M = M / m_max
            # 反色：梯度大的地方输出暗（深色边缘），与传统边缘可视化一致
            return np.sqrt((1 - gamma) * A + gamma * (1 - M))
        return np.abs(U)

    def _rcf_predict_single(self, amplitude: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        兼容旧接口：对单张已归一化振幅图做统一评分。

        Returns
        -------
        (concentration, edge_map)
            concentration: 聚焦分数（边缘亮度集中度）
            edge_map: 边缘响应图 (H, W) float [0,1]；直接指标返回 None
        """
        concentration, edge_uint8 = self.scorer.score_with_edge(
            amplitude, normalize_to_uint8=False
        )
        if edge_uint8 is None:
            return concentration, None
        return concentration, edge_uint8.astype(np.float32) / 255.0

    def _evaluate_at_z(self, z: float, scale=None) -> float:
        """
        在给定 z 处重建 + 按当前评分方法计算聚焦分数

        Parameters
        ----------
        z : float
            传播距离（米）
        scale : optional
            保留参数，兼容 PeakFinder 接口

        Returns
        -------
        float
            负聚焦分数（PeakFinder 默认 target='min'，所以返回负值）
        """
        _t0 = time.time()
        # 1. 单截面重建。Edge 评分可使用 focus_field（amplitude/sobolev_h1）；
        #    Eigen/GoG/ToG 按定义直接作用于振幅图 |U|。
        complex_field = self._propagate_complex(z)
        _t_prop = time.time() - _t0
        _t0 = time.time()
        if self.scorer.uses_edge_model:
            image = self._complex_to_focus_image(complex_field)
        else:
            image = np.abs(complex_field)
        _t_field = time.time() - _t0

        # 2. 统一评分入口（与常规 Focusing 共用）
        _t0 = time.time()
        score = self.scorer.score(image)
        _t_score = time.time() - _t0

        # 3. 记录历史
        self._z_history.append(z)
        self._metric_history.append(score)

        print(
            f"[PCHIP-Time] eval #{len(self._z_history)} z={z / unit_mm:+.4f}mm | "
            f"recon={_t_prop * 1000:7.1f}ms | field={_t_field * 1000:6.1f}ms | "
            f"score={_t_score * 1000:6.1f}ms | "
            f"total={(_t_prop + _t_field + _t_score) * 1000:7.1f}ms"
        )

        return -score  # 取负值，因为 PeakFinder 默认最小化

    def run(self) -> Tuple[np.ndarray, float]:
        """
        执行 PCHIP 快速自聚焦

        Returns
        -------
        Tuple[np.ndarray, float]
            (最优聚焦图像, 最优 z 值)
        """
        # 创建寻峰器
        finder = PeakFinder(
            func=self._evaluate_at_z,
            lb=self.z_start,
            ub=self.z_end,
            max_evals=self.max_evals,
            target='min',  # 因为我们返回的是负聚焦分数
            initial_points_factor=self.initial_points_factor,
        )

        # 搜索最优 z
        start_time = time.time()
        optimal_z = finder.find_optimum()
        search_time = time.time() - start_time
        print(
            f"[PCHIP-Time] search loop: {search_time:.3f}s, "
            f"evals={finder.eval_count}, "
            f"avg={search_time / max(1, finder.eval_count) * 1000:.1f}ms/eval"
        )

        # 在最优 z 处做最终重建（小尺寸）
        _t0 = time.time()
        self._optimal_z = optimal_z
        self._optimal_image = self._angular_spectrum_propagate(optimal_z)
        print(f"[PCHIP-Time] final reconstruct: {time.time() - _t0:.3f}s")

        # 归一化到 0-255
        _t0 = time.time()
        abs_v = np.abs(self._optimal_image)
        if abs_v.max() > abs_v.min():
            normalized = (abs_v - abs_v.min()) / (abs_v.max() - abs_v.min())
        else:
            normalized = abs_v
        self._optimal_image = (normalized * 255).astype(np.uint8)

        # 缩放到全尺寸用于后续处理和显示
        full_size = (self._N_full, self._M_full)
        self._optimal_image_full = cv2.resize(self._optimal_image, full_size,
                                               interpolation=cv2.INTER_LINEAR)
        print(f"[PCHIP-Time] normalize + resize: {time.time() - _t0:.3f}s")

        # Sobolev H¹ 特征图（仅在 sobolev_h1 模式下生成）
        self._sobolev_image_full = None
        if self.focus_field == 'sobolev_h1':
            _t0 = time.time()
            score_img = self._propagate_for_score(optimal_z)
            abs_v = np.abs(score_img)
            if abs_v.max() > abs_v.min():
                norm = (abs_v - abs_v.min()) / (abs_v.max() - abs_v.min())
            else:
                norm = abs_v
            sobolev_small = (norm * 255).astype(np.uint8)
            self._sobolev_image_full = cv2.resize(sobolev_small, full_size,
                                                   interpolation=cv2.INTER_LINEAR)
            print(f"[PCHIP-Time] sobolev image: {time.time() - _t0:.3f}s")

        # 边缘响应图（仅 Edge 评分生成，最优 z 处）
        self._rcf_edge_map_full = None
        if self.scorer.uses_edge_model:
            _t0 = time.time()
            score_img = self._propagate_for_score(optimal_z)
            _, edge_uint8 = self.scorer.score_with_edge(score_img)
            if edge_uint8 is not None:
                self._rcf_edge_map_full = cv2.resize(edge_uint8, full_size,
                                                      interpolation=cv2.INTER_LINEAR)
            print(f"[PCHIP-Time] edge map: {time.time() - _t0:.3f}s")

        # 分数-z 优化曲线
        _t0 = time.time()
        self._score_curve_image = self._plot_score_curve()
        print(f"[PCHIP-Time] score curve plot: {time.time() - _t0:.3f}s")

        # 状态信息
        self._hologram.status_msg = (
            f"Fast Focus (PCHIP) Done. "
            f"Optimal z = {optimal_z / unit_mm:.4f} mm, "
            f"Evals = {finder.eval_count}, "
            f"Time = {search_time:.2f}s"
        )

        return self._optimal_image_full, optimal_z

    def modify_hologram_and_config(self):
        """更新 hologram 对象（使用全尺寸图像）"""
        self._hologram.focusing = self._optimal_image_full
        self._hologram.focusing_z = [self._optimal_z]
        self._hologram.focusing_each = {}

    def get_history(self) -> Tuple[List[float], List[float]]:
        """获取搜索历史"""
        return self._z_history, self._metric_history

    def _plot_score_curve(self) -> Optional[np.ndarray]:
        """生成 PCHIP 聚焦分数-z 曲线图（BGR uint8）。"""
        if len(self._z_history) < 2:
            return None
        z_arr = np.array(self._z_history)
        s_arr = np.array(self._metric_history)
        idx = np.argsort(z_arr)
        z_sorted, s_sorted = z_arr[idx], s_arr[idx]

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(z_sorted * 1e6, s_sorted, 'o-', markersize=4, color='#0078D7')
        best_idx = np.argmax(s_sorted)
        ax.plot(z_sorted[best_idx] * 1e6, s_sorted[best_idx], 'r*', markersize=12,
                label=f'Best z={z_sorted[best_idx]*1e6:.1f}um')
        # 用完整搜索范围设 x 轴，而不是只显示已评估点
        ax.set_xlim(self.z_start * 1e6, self.z_end * 1e6)
        ax.set_xlabel('z (um)')
        ax.set_ylabel('Focus Score')
        ax.set_title(f'PCHIP {self.score_method} Focus Score vs z')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        plt.close(fig)
        return img


# ====================================================================
# GPU 加速版本（可选）
# ====================================================================
class FastFocusPCHIP_GPU(FastFocusPCHIP):
    """
    基于 PCHIP 的快速自聚焦类（GPU 加速版）

    使用 PyTorch 加速角谱法重建过程，RCF 推理同样使用 PyTorch。
    不再使用 CuPy，避免与 PyTorch 混用导致堆内存损坏 (0xC0000374)。
    CuPy 版本见下方注释备份。
    """
    _use_gpu = True

    def _precompute_frequency(self):
        """预计算频域网格（GPU），做低频裁剪加速。torch 版本。"""
        _t0 = time.time()
        scale = self.k_size
        M_full, N_full = self.spectrum.shape
        M_crop = M_full // scale
        N_crop = N_full // scale
        M_start = (M_full - M_crop) // 2
        N_start = (N_full - N_crop) // 2

        # 频谱裁剪 + 移到 GPU
        spectrum_cropped = self.spectrum[M_start:M_start + M_crop, N_start:N_start + N_crop]
        self.spectrum_gpu = torch.as_tensor(spectrum_cropped, device=self.device, dtype=torch.complex64)
        self.wavefront_gpu = torch.fft.ifft2(torch.fft.ifftshift(self.spectrum_gpu))

        self.pixel_size_scaled = self.pixel_size * scale

        M, N = self.wavefront_gpu.shape
        fft_x = torch.fft.fftshift(torch.fft.fftfreq(N, d=self.pixel_size_scaled, device=self.device))
        fft_y = torch.fft.fftshift(torch.fft.fftfreq(M, d=self.pixel_size_scaled, device=self.device))
        # cupy.meshgrid 默认 'xy' 索引，torch 需显式指定以保持一致
        fft_mesh_x, fft_mesh_y = torch.meshgrid(fft_x, fft_y, indexing='xy')
        self.fft_squa_gpu = fft_mesh_x ** 2 + fft_mesh_y ** 2

        # 保存全尺寸信息用于最终输出
        self._M_full = M_full
        self._N_full = N_full
        print(f"[PCHIP-Time] GPU frequency precompute: {time.time() - _t0:.3f}s")

    def _propagate_complex(self, z: float) -> np.ndarray:
        """GPU 角谱传播，返回复振幅场 U（torch 计算后转回 CPU numpy complex）。

        振幅图(_angular_spectrum_propagate)与打分图(_propagate_for_score)均复用
        基类 numpy 逻辑，分别取 |U| 与 Sobolev 变换；Sobolev 仅在打分时使用。
        """
        _t0 = time.time()
        wavelength = self.wavelength
        # 传播函数（角谱传递函数）：exp(1j*(2π/λ*z - π*λ*z*f²))
        H = torch.exp(1j * (2 * torch.pi / wavelength * z
                            - torch.pi * wavelength * z * self.fft_squa_gpu))

        A = H * self.spectrum_gpu
        U = torch.fft.ifft2(torch.fft.ifftshift(A))
        torch.cuda.synchronize()
        _t_compute = time.time() - _t0

        _t0 = time.time()
        out = U.detach().cpu().numpy()
        _t_transfer = time.time() - _t0
        print(
            f"[PCHIP-Time] GPU propagate: compute={_t_compute * 1000:7.1f}ms "
            f"| d2h={_t_transfer * 1000:6.1f}ms"
        )
        return out

    # '''---------------- CuPy 备份版本（保留以备需要时切换）----------------
    # 注意：cupy 与 torch 不可混用，会导致堆内存损坏 (0xC0000374)。
    # def _precompute_frequency(self):
    #     """预计算频域网格（GPU），做低频裁剪加速"""
    #     import cupy as cp
    #
    #     self.cp = cp
    #     scale = self.k_size
    #     M_full, N_full = self.spectrum.shape
    #     M_crop = M_full // scale
    #     N_crop = N_full // scale
    #     M_start = (M_full - M_crop) // 2
    #     N_start = (N_full - N_crop) // 2
    #
    #     # 频谱裁剪 + 移到 GPU
    #     spectrum_cropped = self.spectrum[M_start:M_start + M_crop, N_start:N_start + N_crop]
    #     self.spectrum_gpu = cp.asarray(spectrum_cropped)
    #     self.wavefront_gpu = cp.fft.ifft2(cp.fft.ifftshift(self.spectrum_gpu))
    #
    #     self.pixel_size_scaled = self.pixel_size * scale
    #
    #     M, N = self.wavefront_gpu.shape
    #     fft_x = cp.fft.fftshift(cp.fft.fftfreq(N, d=self.pixel_size_scaled))
    #     fft_y = cp.fft.fftshift(cp.fft.fftfreq(M, d=self.pixel_size_scaled))
    #     fft_mesh_x, fft_mesh_y = cp.meshgrid(fft_x, fft_y)
    #     self.fft_squa_gpu = fft_mesh_x ** 2 + fft_mesh_y ** 2
    #
    #     self.wavelength_gpu = cp.asarray(self.wavelength)
    #
    #     # 保存全尺寸信息用于最终输出
    #     self._M_full = M_full
    #     self._N_full = N_full
    #
    # def _angular_spectrum_propagate(self, z: float) -> np.ndarray:
    #     """GPU 加速的单截面重建"""
    #     cp = self.cp
    #
    #     H = cp.exp(1j * 2 * cp.pi / self.wavelength_gpu * z) * \
    #         cp.exp(-1j * cp.pi * self.wavelength_gpu * z * self.fft_squa_gpu)
    #
    #     A = H * self.spectrum_gpu
    #     U = cp.fft.ifft2(cp.fft.ifftshift(A))
    #
    #     return cp.asnumpy(cp.abs(U))
    # -------------------------------------------------------------------'''

    def _rcf_predict_single(self, amplitude: np.ndarray) -> Tuple[float, np.ndarray]:
        """RCF 边缘预测（已在 GPU 上，与 CPU 版相同）"""
        return super()._rcf_predict_single(amplitude)


if __name__ == '__main__':
    print('Utils FastFocusPCHIP Module', end='\n\n')

    # 测试用例
    import matplotlib.pyplot as plt

    # 测试 1：单峰函数
    print("=" * 70)
    print("测试1：单峰函数 - (x - 0.0002)^2")
    print("=" * 70)

    def single_peak(x, scale=None):
        return (x - 0.0002) ** 2

    finder = PeakFinder(
        func=single_peak,
        lb=-0.0006,
        ub=0.0006,
        max_evals=50,
        target='min'
    )
    optimal_x = finder.find_optimum()
    print(f"最优 x = {optimal_x:.8f} (理论值: 0.00020000)")
    print(f"成功: {finder.success}")
    print(f"评估次数: {finder.eval_count}")

    # 测试 2：聚焦评价指标测试
    print("\n" + "=" * 70)
    print("测试2：FocusMetric 函数测试")
    print("=" * 70)

    test_img = np.random.rand(100, 100).astype(np.float32)
    # print(f"方差: {FocusMetric.variance(test_img):.4f}")
    # print(f"梯度幅值: {FocusMetric.gradient_magnitude(test_img):.4f}")
    # print(f"拉普拉斯方差: {FocusMetric.laplacian_variance(test_img):.4f}")

    print("\nFastFocusPCHIP module loaded successfully.")
