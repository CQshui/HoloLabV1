"""
Multi-Particle PCHIP Fast Autofocusing Module

多颗粒快速自聚焦模块：
- 适用于颗粒分布在多个不同 z 深度的情况
- 先用少量全局 z 平面初始化 YOLO+SORT 轨迹
- 为每个颗粒建立独立的 PCHIP 代理模型
- 轮询：所有颗粒请求的新 z 平面合并去重后统一批量重建
- 利用卡尔曼滤波预测位置，局部裁剪计算清晰度，跳过后续 YOLO
"""
import os
import cv2
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from typing import List, Tuple, Optional, Dict, Set
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from torch.utils.data import DataLoader

from module.hologram import Hologram
from module.config import HoloConfig
from common.constants import unit_cm, unit_mm, unit_um, unit_nm

from utils.utils_for_focusing.sort.kalman_trace_iou_center import Kalman_tracker, Sort
from utils.utils_for_focusing.yoloV8.yolo import YOLO
from utils.utils_for_focusing.rcf.models.model_loader import (
    get_selected_focus_model,
    load_selected_focus_model,
    resolve_focus_model_path,
)
from utils.focus_score import (
    ParticleFocusScorer,
    get_edge_bucket_shapes,
    normalize_score_method,
)
from utils.utils_for_focusing.rcf.data_loader import prepare_image_PIL, convert_to_rgb
from utils.utils_for_focusing.rcf.rcf_predict import calculate_brightness_concentration
from utils.utils_for_focusing.final import RCFLoader, rcf_predict_V1
from utils.reconstruction import Reconstruction
from utils.fft_scale import (
    GPU_BATCH_COMPLEX_ELEMENTS,
    normalize_rcf_scale,
    resample_spectrum_center,
    scaled_shape,
)


# ====================================================================
# 轻量级 PCHIP 寻峰器（每个颗粒独立使用）
# ====================================================================
class ParticlePeakFinder:
    """
    单个颗粒的 PCHIP 寻峰器

    记录该颗粒在所有已评估 z 平面上的聚焦分数，
    用 PCHIP 构建代理模型，预测下一个采样点。
    """

    def __init__(self, particle_id: int, z_range: Tuple[float, float],
                 max_evals: int = 80, convergence_threshold: float = 1e-6):
        self.particle_id = particle_id
        self.z_min, self.z_max = z_range
        self.max_evals = max_evals
        self.convergence_threshold = convergence_threshold  # 归一化收敛阈值

        self.z_history: List[float] = []
        self.score_history: List[float] = []
        self.eval_count = 0
        self.best_z: Optional[float] = None
        self.best_score: Optional[float] = None
        self.converged = False

    def add_evaluation(self, z: float, score: float):
        """添加一次评估结果"""
        self.z_history.append(z)
        self.score_history.append(score)
        self.eval_count += 1

        # 更新最优
        if self.best_z is None or score > self.best_score:
            self.best_z = z
            self.best_score = score

    def build_surrogate(self) -> Optional[PchipInterpolator]:
        """构建 PCHIP 代理模型"""
        if len(self.z_history) < 4:
            return None
        x = np.array(self.z_history)
        y = np.array(self.score_history)
        idx = np.argsort(x)
        try:
            return PchipInterpolator(x[idx], y[idx], extrapolate=False)
        except Exception:
            return None

    def suggest_next_z(self) -> Optional[float]:
        """基于当前代理模型，建议下一个最有信息量的 z"""
        surrogate = self.build_surrogate()
        if surrogate is None:
            # 初始阶段：在搜索范围内均匀采样
            if len(self.z_history) == 0:
                return (self.z_min + self.z_max) / 2
            else:
                # 在已采样点之间的最大间隙处采样
                sorted_z = sorted(self.z_history)
                gaps = [(sorted_z[i+1] - sorted_z[i], (sorted_z[i+1] + sorted_z[i]) / 2)
                        for i in range(len(sorted_z)-1)]
                if len(self.z_history) >= 3 and self.z_min < sorted_z[0]:
                    gaps.append((sorted_z[0] - self.z_min, (self.z_min + sorted_z[0]) / 2))
                if self.z_max > sorted_z[-1]:
                    gaps.append((self.z_max - sorted_z[-1], (self.z_max + sorted_z[-1]) / 2))
                if gaps:
                    return max(gaps, key=lambda x: x[0])[1]
                return (self.z_min + self.z_max) / 2

        # exploitation: 在代理模型上找最优
        try:
            result = minimize_scalar(
                lambda x: -surrogate(x),
                bounds=(self.z_min, self.z_max),
                method='bounded'
            )
            if result.success:
                predicted_best = result.x
                # 检查是否收敛
                if self.best_z is not None:
                    delta = abs(predicted_best - self.best_z) / (self.z_max - self.z_min)
                    if delta < self.convergence_threshold:
                        self.converged = True
                        return None
                return predicted_best
        except Exception:
            pass

        # fallback: 在最佳点附近随机扰动
        if self.best_z is not None:
            return self.best_z + 0.02 * (self.z_max - self.z_min) * np.random.uniform(-1, 1)
        return (self.z_min + self.z_max) / 2


# ====================================================================
# 多颗粒 PCHIP 自聚焦主类
# ====================================================================
class MultiFocusPCHIP:
    """
    多颗粒 PCHIP 自聚焦

    流程：
    1. 初始阶段：在少量全局 z 平面做全尺寸重建 → YOLO+SORT 建立轨迹
    2. 为每个颗粒创建 PCHIP 代理模型
    3. 轮询：所有颗粒请求新 z → 合并去重 → 批量重建
    4. 卡尔曼预测当前位置，局部裁剪计算清晰度，跳过后续 YOLO
    5. 重复直到所有颗粒收敛或达到最大轮次
    """

    _yolo_model = None
    _yolo_model_key = None
    _edge_model_cache = None
    _edge_model_cache_key = None

    def __init__(self, hologram, config):
        self._hologram = hologram
        self._config = config

        # 基本参数
        self.pixel_size = config.image_info['pixel_size'] * unit_um
        self.wavelength = config.image_info['wavelength'] * unit_nm
        self.z_start = config.reconstruction['z_start'] * unit_mm
        self.z_end = config.reconstruction['z_end'] * unit_mm
        self.z_step = config.reconstruction['z_step'] * unit_mm
        self.z_num = int((self.z_end - self.z_start) / self.z_step) + 1
        self.z_array = np.linspace(self.z_start, self.z_end, self.z_num)
        self.z_list = self.z_array.tolist()

        # CPU 版本全程 CPU（角谱 numpy + YOLO/RCF 推理均在 CPU）；
        # GPU 版本全程 GPU，强制 cuda，不读 config.focusing['device']，
        # 避免用户为切 CPU 版而把 focusing.device 改成 cpu 时把 GPU 版也拖到 CPU。
        if getattr(self, '_use_gpu', False):
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        self.gpu_id = config.focusing.get('gpu_id', 0)
        self.cpu_num = config.focusing.get('cpu_num', 1)
        self.rcf_scale = normalize_rcf_scale(config.focusing.get('rcf_scale', 8))

        # 结果
        self.focusing = None            # 全尺寸聚焦图像
        self.focusing_z = []            # 每个颗粒的聚焦 z
        self.focusing_xy = []           # 每个颗粒的 (x1, y1, x2, y2)
        self.focusing_each = {}         # 每个颗粒的聚焦子图
        self._amplitude_cache: Dict[float, np.ndarray] = {}
        self._amplitude_cache_hits = 0
        self._amplitude_cache_misses = 0
        self._amplitude_crop_cache: Dict[Tuple[str, float], np.ndarray] = {}
        self._amplitude_crop_cache_zs = set()
        self._amplitude_crop_shape = None

        # 多颗粒 PCHIP 配置
        self.initial_global_planes = config.fast_focus_multi.get('initial_global_planes', 5)
        self.max_pchip_rounds = config.fast_focus_multi.get('max_pchip_rounds', 50)
        self.max_evals_per_particle = config.fast_focus_multi.get('max_evals_per_particle', 12)
        self.crop_margin = config.fast_focus_multi.get('crop_margin', 20)  # 局部裁剪边距
        self.convergence_threshold = float(
            config.fast_focus_multi.get('convergence_threshold', 1e-6))

        # 重建场送入 RCF 的形式：'amplitude'(振幅|O|) 或 'sobolev_h1'(复振幅梯度)
        # sobolev_h1: √((1-γ)|O|² + γ|∇O|²)，|∇O|²=(∇A)²+(A∇φ)² 融合振幅与相位梯度。
        self.focus_field = config.fast_focus_multi.get('focus_field', 'amplitude')
        self.gamma = config.fast_focus_multi.get('gamma', 0.99)
        self.score_method = normalize_score_method(
            config.fast_focus.get('metric', config.focusing.get('score_method', 'Edge'))
        )
        self.eigen_k_percent = float(config.fast_focus.get(
            'eigen_k_percent', config.focusing.get('eigen_k_percent', 0.01)))
        self.gaussian_sigma = float(config.fast_focus.get(
            'gaussian_sigma', config.focusing.get('gaussian_sigma', 1.0)))

        # 逐颗粒保存各 z 的振幅图、RCF 边缘图和分数曲线
        self.save_details = bool(config.fast_focus_multi.get('save_details', False))
        self.save_details_root = None
        self._detail_counts: Dict[str, int] = {}
        # 固定尺寸桶 + 启动预热，避免每张新图/每颗粒新 crop 尺寸触发
        # 一次性的 cuDNN 形状初始化与 CUDA Graph 捕获开销。
        self.shape_bucketing = bool(
            config.fast_focus_multi.get('shape_bucketing', True)
        ) and self.device.type == 'cuda'
        self.edge_bucket_shapes = None
        if self.save_details:
            save_and_load = getattr(config, 'save_and_load', {}) or {}
            file_info = getattr(config, 'file_info', {}) or {}
            default_path = os.path.join(save_and_load.get('data_save_path', ''), 'PCHIP_Details')
            base_path = str(config.fast_focus_multi.get('save_details_path', '') or default_path).strip()
            image_name = file_info.get('image_name', '') or ''
            image_stem = os.path.splitext(os.path.basename(image_name))[0] or 'image'
            self.save_details_root = os.path.abspath(os.path.join(os.path.expanduser(base_path), image_stem))

        # YOLO + 按需加载边缘模型
        self.yoloModel = None
        self.rcfModel = None
        self.scorer = None
        self.edge_scorer = None
        _t0 = time.time()
        self._load_models()
        print(f"[PCHIP-Time] multi: model loading total: {time.time() - _t0:.3f}s")

    def _load_models(self):
        """加载 YOLO；Edge 评分或保存边缘图时加载边缘模型。"""
        # YOLO
        _t0 = time.time()
        yolo_path = self._config.focusing.get('yolo_model_path', '')
        CUDA_Available = (self.device.type == 'cuda')

        if os.path.exists(yolo_path):
            stat = os.stat(yolo_path)
            yolo_key = (
                os.path.abspath(yolo_path),
                str(self.device),
                CUDA_Available,
                stat.st_mtime_ns,
                stat.st_size,
            )
            if (MultiFocusPCHIP._yolo_model is not None
                    and MultiFocusPCHIP._yolo_model_key == yolo_key):
                self.yoloModel = MultiFocusPCHIP._yolo_model
            else:
                self.yoloModel = YOLO(input_shape=[640, 640], phi='s',
                                      model_path=yolo_path,
                                      cuda=CUDA_Available,
                                      letterbox_image=True,
                                      confidence=0.5,
                                      nms_iou=0.3,
                                      device=self.device
                                      )
                MultiFocusPCHIP._yolo_model = self.yoloModel
                MultiFocusPCHIP._yolo_model_key = yolo_key
        print(f"[PCHIP-Time] multi: YOLO load: {time.time() - _t0:.3f}s")

        # 边缘模型（按 Edge Model 配置选择 DLEP 或 RCF）
        _t0 = time.time()
        self.edge_model = get_selected_focus_model(self._config)
        self.rcf_model_path = resolve_focus_model_path(self._config)
        rcf_path = self.rcf_model_path
        need_edge_visual = self.save_details and self.score_method != 'Edge'
        need_edge_model = (self.score_method == 'Edge') or need_edge_visual
        if need_edge_model and os.path.exists(rcf_path):
            stat = os.stat(rcf_path)
            edge_key = (
                self.edge_model,
                os.path.abspath(rcf_path),
                str(self.device),
                stat.st_mtime_ns,
                stat.st_size,
            )
            if (MultiFocusPCHIP._edge_model_cache is not None
                    and MultiFocusPCHIP._edge_model_cache_key == edge_key):
                self.rcfModel = MultiFocusPCHIP._edge_model_cache
                self.rcfModel.to(self.device).eval()
            else:
                self.rcfModel = load_selected_focus_model(self._config, self.device)
                MultiFocusPCHIP._edge_model_cache = self.rcfModel
                MultiFocusPCHIP._edge_model_cache_key = edge_key
        if self.shape_bucketing and need_edge_model:
            if (self.rcfModel is not None
                    and getattr(self.rcfModel, 'CUDA_GRAPH_SAFE', False)):
                bucket_limit = self._config.fast_focus_multi.get(
                    'edge_max_bucket', 0
                )
                self.edge_bucket_shapes = get_edge_bucket_shapes(bucket_limit)
                if int(bucket_limit or 0) > 0:
                    print(
                        f"[PCHIP-Time] multi: edge bucket cap="
                        f"{int(bucket_limit)} -> {list(self.edge_bucket_shapes)}"
                    )
            else:
                print(
                    f"[PCHIP-Time] multi: shape bucketing skipped "
                    f"(edge model={self.edge_model} does not use CUDA Graph)"
                )
        print(f"[PCHIP-Time] multi: edge model load: {time.time() - _t0:.3f}s")

        self.scorer = ParticleFocusScorer(
            method=self.score_method,
            device=self.device,
            edge_model=self.rcfModel if self.score_method == 'Edge' else None,
            eigen_k_percent=self.eigen_k_percent,
            gaussian_sigma=self.gaussian_sigma,
            bucket_shapes=self.edge_bucket_shapes,
        )
        self.scorer.timing = True
        if need_edge_visual and self.rcfModel is not None:
            self.edge_scorer = ParticleFocusScorer(
                method='Edge',
                device=self.device,
                edge_model=self.rcfModel,
                bucket_shapes=self.edge_bucket_shapes,
            )
            self.edge_scorer.timing = True

        if self.device.type == 'cuda' and self.edge_bucket_shapes:
            _t_prewarm = time.time()
            bucket_count = len(self.edge_bucket_shapes)
            warmed = 0
            if self.scorer.uses_edge_model:
                warmed += self.scorer.prewarm_edge_shapes(batch_sizes=(1,))
            if self.edge_scorer is not None:
                warmed += self.edge_scorer.prewarm_edge_shapes(batch_sizes=(1,))
            active_edge_scorer = (
                self.scorer if self.scorer.uses_edge_model else self.edge_scorer
            )
            ready_shapes = (
                active_edge_scorer.get_ready_bucket_shapes()
                if active_edge_scorer is not None
                else self.edge_bucket_shapes
            )
            if getattr(self.rcfModel, 'CUDA_GRAPH_SAFE', False):
                if not ready_shapes:
                    print(
                        "[PCHIP-Time] multi: no CUDA Graph bucket is ready; "
                        "disabling shape bucketing for this run"
                    )
                    self.scorer.bucket_shapes = ()
                    if self.edge_scorer is not None:
                        self.edge_scorer.bucket_shapes = ()
                    self.edge_bucket_shapes = None
                elif len(ready_shapes) < len(self.edge_bucket_shapes):
                    missing = [
                        size for size in self.edge_bucket_shapes
                        if size not in ready_shapes
                    ]
                    print(
                        f"[PCHIP-Time] multi: CUDA Graph unavailable for "
                        f"buckets {missing}; using ready buckets {list(ready_shapes)}"
                    )
                    for scorer in (self.scorer, self.edge_scorer):
                        if scorer is not None:
                            scorer.bucket_shapes = ready_shapes
                    self.edge_bucket_shapes = ready_shapes
            print(
                f"[PCHIP-Time] multi: prewarm edge shapes "
                f"(model={self.edge_model}, "
                f"{bucket_count} buckets, new={warmed}): "
                f"{time.time() - _t_prewarm:.3f}s"
            )

    def _reconstruct_complex_batch(self, z_values: List[float]) -> Dict[float, np.ndarray]:
        """
        批量角谱重建（numpy 实现），返回 {z: 复振幅场 U(complex)}。

        注意：必须与 MultiFocusPCHIP_GPU._reconstruct_complex_batch 数学等价 ——
        频率轴用 fftfreq 构建，传递函数用菲涅尔近似 exp(j*2π/λ*z)*exp(-j*π*λ*z*f²)。
        不能改用 Reconstruction_Angular_Spectrum_CPU，后者用 np.linspace 构建频率轴，
        步长 1/((N-1)d) 与 fftfreq 的 1/(Nd) 不一致，导致传递函数与频谱频率错位、
        重建失真（z 变化时重建图几乎不变），从而使 PCHIP 聚焦失败。
        """
        _t0 = time.time()
        scale = self.rcf_scale
        spectrum_cropped = resample_spectrum_center(
            self._hologram.spectrum, scale
        )

        pixel_size_scaled = self.pixel_size * scale
        wavelength = self.wavelength

        M, N = spectrum_cropped.shape
        # 频率坐标（与 GPU 版一致：fftshift(fftfreq)）
        fft_x = np.fft.fftshift(np.fft.fftfreq(N, d=pixel_size_scaled))
        fft_y = np.fft.fftshift(np.fft.fftfreq(M, d=pixel_size_scaled))
        fft_mesh_x, fft_mesh_y = np.meshgrid(fft_x, fft_y)
        fft_squa = fft_mesh_x ** 2 + fft_mesh_y ** 2

        result = {}
        for z in sorted(set(z_values)):
            # 传递函数（菲涅尔近似，与 GPU 版逐项等价）
            H = np.exp(1j * 2 * np.pi / wavelength * z) * \
                np.exp(-1j * np.pi * wavelength * z * fft_squa)
            A = H * spectrum_cropped
            U = np.fft.ifft2(np.fft.ifftshift(A))
            result[z] = U
        _elapsed = time.time() - _t0
        print(
            f"[PCHIP-Time] multi: batch reconstruct x{len(result)} planes: "
            f"{_elapsed:.3f}s ({_elapsed / max(1, len(result)) * 1000:.1f}ms/plane)"
        )
        return result

    def _reconstruct_amplitude_batch(
        self, z_values: List[float]
    ) -> Dict[float, np.ndarray]:
        """Return amplitude images; the GPU subclass overrides this to avoid complex D2H."""
        return {
            z: np.abs(U)
            for z, U in self._reconstruct_complex_batch(z_values).items()
        }

    def _batch_reconstruct(self, z_values: List[float]) -> Dict[float, np.ndarray]:
        """{z: 振幅图 |U|}（用于 YOLO 检测与最终展示，始终振幅，与 focus_field 无关）。"""
        unique_z = []
        seen = set()
        for z in z_values:
            key = float(z)
            if key not in seen:
                seen.add(key)
                unique_z.append(key)

        result: Dict[float, np.ndarray] = {}
        missing: List[float] = []
        for z in unique_z:
            cached = self._amplitude_cache.get(z)
            if cached is None:
                missing.append(z)
            else:
                result[z] = cached
        self._amplitude_cache_hits += len(unique_z) - len(missing)

        if missing:
            rebuilt = self._reconstruct_amplitude_batch(missing)
            for z, amplitude in rebuilt.items():
                key = float(z)
                self._amplitude_cache[key] = amplitude
                result[key] = amplitude
            self._amplitude_cache_misses += len(missing)
        return result

    def _batch_reconstruct_for_score(self, z_values: List[float]) -> Dict[float, np.ndarray]:
        """{z: 打分用图}（amplitude 或 sobolev_h1，按 focus_field）。
        Sobolev 仅辅助自聚焦打分，不影响最终展示图。
        amplitude 模式等价于 _batch_reconstruct，避免重复 FFT。"""
        if self.focus_field == 'amplitude':
            return self._batch_reconstruct(z_values)
        return {z: self._complex_to_focus_image(U)
                for z, U in self._reconstruct_complex_batch(z_values).items()}

    def _complex_to_focus_image(self, U: np.ndarray) -> np.ndarray:
        """复振幅场 U → 打分用实数图像（numpy 版）。

        - 'amplitude'  : |U|（传统振幅）
        - 'sobolev_h1' : √((1-γ)·A_norm + γ·M_norm)，A=|U|² 和 M=|∇U|² 各自归一化到
          [0,1] 后混合，γ 在两通道间真正线性调度。
        """
        if self.focus_field == 'sobolev_h1':
            gamma = self.gamma
            grad_x = U - np.roll(U, 1, axis=-1)
            grad_y = U - np.roll(U, 1, axis=-2)
            M = np.abs(grad_x) ** 2 + np.abs(grad_y) ** 2
            A = np.abs(U) ** 2
            a_max, m_max = A.max(), M.max()
            if a_max > 0:
                A = A / a_max
            if m_max > 0:
                M = M / m_max
            # 反色：梯度大的地方输出暗（深色边缘），与传统边缘可视化一致
            return np.sqrt((1 - gamma) * A + gamma * (1.0 - M))
        return np.abs(U)

    def _crop_particle(self, image: np.ndarray, bbox: Tuple[int, int, int, int],
                       margin: int = 20) -> np.ndarray:
        """
        在图像中裁剪颗粒区域（带边距）

        Parameters
        ----------
        image : np.ndarray
            全尺寸重建振幅图
        bbox : (x1, y1, x2, y2)
            颗粒边界框（原始坐标）
        margin : int
            裁剪边距

        Returns
        -------
        np.ndarray
            裁剪后的颗粒子图
        """
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        return image[y1:y2, x1:x2]

    @staticmethod
    def _crop_bounds(image_h: int, image_w: int,
                     bbox: Tuple[int, int, int, int],
                     margin: int):
        x1, y1, x2, y2 = (int(v) for v in bbox)
        return (
            max(0, x1 - margin),
            max(0, y1 - margin),
            min(image_w, x2 + margin),
            min(image_h, y2 + margin),
        )

    def _use_gpu_amplitude_crop_cache(self) -> bool:
        return self.device.type == 'cuda' and self.focus_field == 'amplitude'

    def _prefill_amplitude_crops(self, particles, plane_images, z_list):
        """Populate per-particle crops from already reconstructed planes."""
        if not particles or not z_list:
            return
        first = next(iter(plane_images.values()))
        self._amplitude_crop_shape = (int(first.shape[0]), int(first.shape[1]))
        image_h, image_w = self._amplitude_crop_shape
        bounds = {
            pid: self._crop_bounds(
                image_h, image_w, pdata['positions'], self.crop_margin
            )
            for pid, pdata in particles.items()
        }
        for z in z_list:
            z_key = float(z)
            plane = plane_images[z]
            for pid, (x1, y1, x2, y2) in bounds.items():
                self._amplitude_crop_cache[(pid, z_key)] = plane[
                    y1:y2, x1:x2
                ].copy()
            self._amplitude_crop_cache_zs.add(z_key)

    def _ensure_amplitude_crops(self, z_values: List[float], particles):
        """Reconstruct missing z planes on GPU and transfer only particle crops."""
        z_unique = []
        seen = set()
        for z in z_values:
            z_key = float(z)
            if z_key not in seen:
                seen.add(z_key)
                z_unique.append(z_key)
        missing = [
            z for z in z_unique if z not in self._amplitude_crop_cache_zs
        ]
        self._amplitude_cache_hits += len(z_unique) - len(missing)
        if not missing:
            return

        self._ensure_gpu_reconstruction_cache()
        if self._amplitude_crop_shape is None:
            self._amplitude_crop_shape = tuple(self._gpu_spectrum.shape)
        image_h, image_w = self._amplitude_crop_shape
        bounds = {
            pid: self._crop_bounds(
                image_h, image_w, pdata['positions'], self.crop_margin
            )
            for pid, pdata in particles.items()
        }

        plane_elems = max(1, image_h * image_w)
        chunk_planes = max(1, GPU_BATCH_COMPLEX_ELEMENTS // plane_elems)
        _t_compute = 0.0
        _t_transfer = 0.0
        for start in range(0, len(missing), chunk_planes):
            z_chunk = missing[start:start + chunk_planes]
            _t0 = time.time()
            z_sorted, U = self._propagate_complex_batch(z_chunk)
            with torch.no_grad():
                amplitude = torch.abs(U)
            del U
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            _t_compute += time.time() - _t0
            _t0 = time.time()
            for i, z in enumerate(z_sorted):
                plane = amplitude[i]
                for pid, (x1, y1, x2, y2) in bounds.items():
                    self._amplitude_crop_cache[(pid, float(z))] = (
                        plane[y1:y2, x1:x2].detach().cpu().numpy()
                    )
                self._amplitude_crop_cache_zs.add(float(z))
            _t_transfer += time.time() - _t0
            del amplitude
        self._amplitude_cache_misses += len(missing)
        print(
            f"[PCHIP-Time] multi: GPU batch reconstruct x{len(missing)} planes: "
            f"compute={_t_compute:.3f}s | crop_d2h={_t_transfer:.3f}s"
        )

    def _trim_cached_crop(self, cached_crop: np.ndarray,
                          bbox: Tuple[int, int, int, int]) -> np.ndarray:
        if self._amplitude_crop_shape is None:
            return cached_crop
        image_h, image_w = self._amplitude_crop_shape
        x1, y1, x2, y2 = self._crop_bounds(
            image_h, image_w, bbox, margin=0
        )
        cx1, cy1, _cx2, _cy2 = self._crop_bounds(
            image_h, image_w, bbox, margin=self.crop_margin
        )
        return cached_crop[
            y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1
        ]

    def _batch_reconstruct_amplitude_and_score(self, z_values: List[float]):
        """一次复振幅重建同时得到展示用振幅图和 RCF 打分图。"""
        if self.focus_field == 'amplitude':
            amplitude_images = self._batch_reconstruct(z_values)
            return amplitude_images, amplitude_images

        complex_fields = self._reconstruct_complex_batch(z_values)
        amplitude_images = {z: np.abs(U) for z, U in complex_fields.items()}
        score_images = {
            z: self._complex_to_focus_image(U) for z, U in complex_fields.items()
        }
        return amplitude_images, score_images

    @staticmethod
    def _image_to_uint8(image: np.ndarray) -> np.ndarray:
        values = np.abs(image).astype(np.float32)
        vmin = float(values.min())
        vmax = float(values.max())
        if vmax > vmin:
            normalized = (values - vmin) / (vmax - vmin)
        elif vmax > 0:
            normalized = values / vmax
        else:
            normalized = np.zeros_like(values)
        return (normalized * 255).astype(np.uint8)

    @staticmethod
    def _write_png(path: str, image: np.ndarray):
        """兼容中文路径的 PNG 写入。"""
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise IOError(f"Failed to encode PNG: {path}")
        encoded.tofile(path)

    def _save_particle_evaluation(self, particle_id: str, z: float,
                                  amplitude_crop: np.ndarray, edge_image: np.ndarray):
        if not self.save_details or self.save_details_root is None:
            return

        particle_dir = os.path.join(self.save_details_root, particle_id)
        os.makedirs(particle_dir, exist_ok=True)
        seq = self._detail_counts.get(particle_id, 0)
        self._detail_counts[particle_id] = seq + 1

        z_mm = float(z) / unit_mm
        stem = f"{seq:03d}_z_{z_mm:+.6f}mm"
        self._write_png(
            os.path.join(particle_dir, f"{stem}_amplitude.png"),
            self._image_to_uint8(amplitude_crop)
        )
        self._write_png(
            os.path.join(particle_dir, f"{stem}_edge.png"),
            edge_image
        )

    def _save_focus_score_curve(self, particle_id: str, finder: 'ParticlePeakFinder'):
        if (not self.save_details or self.save_details_root is None
                or len(finder.z_history) == 0):
            return

        particle_dir = os.path.join(self.save_details_root, particle_id)
        os.makedirs(particle_dir, exist_ok=True)

        z_um = np.asarray(finder.z_history, dtype=np.float64) / unit_um
        scores = np.asarray(finder.score_history, dtype=np.float64)
        order = np.argsort(z_um)

        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot(z_um[order], scores[order], 'o-', markersize=4, color='#0078D7',
                label='Evaluated points')

        surrogate = finder.build_surrogate()
        if surrogate is not None:
            z_dense = np.linspace(np.min(finder.z_history),
                                  np.max(finder.z_history), 300)
            try:
                y_dense = surrogate(z_dense)
                valid = np.isfinite(y_dense)
                ax.plot(z_dense[valid] / unit_um, y_dense[valid], '-',
                        linewidth=1.5, color='#2CA02C', label='PCHIP surrogate')
            except Exception:
                pass

        best_idx = int(np.argmax(scores))
        ax.plot(z_um[best_idx], scores[best_idx], 'r*', markersize=12,
                label=f'Best z={z_um[best_idx]:.2f} um')
        ax.set_xlabel('z (um)')
        ax.set_ylabel('Focus Score')
        ax.set_title(f'{particle_id} {self.score_method} Focus Score vs z')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(particle_dir, 'focus_score_vs_z.png'), dpi=150)
        plt.close(fig)

    def _rcf_score_on_crop(self, crop: np.ndarray, return_edge: bool = False):
        """
        按当前评分方法对颗粒裁剪振幅图打分。

        Parameters
        ----------
        crop : np.ndarray
            颗粒子图（灰度）

        Returns
        -------
        float
            聚焦分数
        """
        if self.score_method == 'Edge':
            score, edge_image = self.scorer.score_with_edge(crop)
        else:
            score = self.scorer.score(crop)
            edge_image = None
            if return_edge:
                if self.edge_scorer is not None:
                    _, edge_image = self.edge_scorer.score_with_edge(crop)
                else:
                    edge_image = self._fallback_edge_image(crop)
        if return_edge:
            return score, edge_image
        return score

    @staticmethod
    def _fallback_edge_image(crop: np.ndarray) -> np.ndarray:
        """无边缘模型时用于保存的梯度幅值可视化。"""
        gray = np.abs(crop).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        vmax = float(magnitude.max())
        if vmax > 0:
            magnitude = magnitude / vmax
        return np.clip(magnitude * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def _build_yolo_stack(plane_images: Dict[float, np.ndarray]) -> np.ndarray:
        """Convert amplitude planes to the uint8 (H, W, N) YOLO input stack."""
        z_list = sorted(plane_images.keys())
        if not z_list:
            return np.empty((0, 0, 0), dtype=np.uint8)
        first = np.asarray(plane_images[z_list[0]])
        height, width = first.shape[:2]
        stack = np.empty((height, width, len(z_list)), dtype=np.uint8)
        work = np.empty((height, width), dtype=np.float32)
        for idx, z in enumerate(z_list):
            image = np.asarray(plane_images[z])
            if image.shape[:2] != (height, width):
                raise ValueError(
                    f"Plane shape mismatch: expected {(height, width)}, "
                    f"got {image.shape[:2]}"
                )
            np.abs(image, out=work, casting='unsafe')
            vmin = float(work.min())
            vmax = float(work.max())
            if vmax > vmin:
                np.subtract(work, vmin, out=work)
                np.divide(work, vmax - vmin, out=work)
            np.multiply(work, 255.0, out=work)
            np.copyto(stack[:, :, idx], work, casting='unsafe')
        return stack

    def _batch_reconstruct_initial(self, z_values: List[float]):
        """Stage-1 reconstruct, also returning the YOLO uint8 input stack."""
        images = self._batch_reconstruct(z_values)
        return images, self._build_yolo_stack(images)

    def _run_yolo_sort_on_planes(
        self,
        plane_images: Dict[float, np.ndarray],
        prepared_stack=None,
    ) -> Dict[str, Dict]:
        """
        在多个 z 平面上运行 YOLO+SORT，建立颗粒轨迹

        Parameters
        ----------
        plane_images : {z: amplitude_image}
            初始全局 z 平面的重建图像

        Returns
        -------
        dict
            {particle_id: {'positions': (x1, y1, x2, y2)}}
        """
        # 将每个平面的图像转为 uint8 用于 YOLO 检测
        z_list = sorted(plane_images.keys())
        if prepared_stack is not None:
            image_stack = prepared_stack
        else:
            image_stack = self._build_yolo_stack(plane_images)

        # 用卡尔曼追踪
        mot_tracker = Sort(max_age=15, min_hits=3, iou_threshold=0.3, distance_threshold=30)
        tracker = Kalman_tracker(
            image_folder=None,
            output_folder=None,
            yolo_model=self.yoloModel,
            sort=mot_tracker,
            image_stack=image_stack,
            device=self.device
        )

        stacks, stacks_ori, names, positions = tracker.get_stacks(
            get_position=True, positions_only=True
        )

        # 整理结果
        particles = {}
        for i, pos in enumerate(positions):
            particle_id = f"particle_{i}"
            particles[particle_id] = {
                'positions': pos,  # (x1, y1, x2, y2) 在缩放尺寸上的坐标（对应重建图尺寸）
            }

        return particles, z_list

    def run(self):
        """
        执行多颗粒 PCHIP 自聚焦

        Returns
        -------
        Tuple[np.ndarray, List[float], List[Tuple]]
            (全尺寸聚焦图像, 各颗粒聚焦 z 列表, 各颗粒坐标列表)
        """
        start_time = time.time()

        # ======================
        # 阶段 1：初始全局平面重建 + YOLO+SORT 建立轨迹
        # 均匀选取初始平面
        if self.initial_global_planes >= self.z_num:
            init_z = self.z_array
        else:
            indices = np.linspace(0, self.z_num - 1, self.initial_global_planes, dtype=int)
            init_z = self.z_array[indices]

        # 一次重建同时得到振幅图和打分图（amplitude 模式两者相同）
        _t0 = time.time()
        init_yolo_stack = None
        init_gpu_amplitudes = None
        gpu_crop_cache = self._use_gpu_amplitude_crop_cache()
        if gpu_crop_cache:
            init_yolo_stack, init_gpu_amplitudes = (
                self._reconstruct_initial_gpu_amplitudes(init_z.tolist())
            )
            init_images = init_score_images = {
                float(z): None for z in init_z.tolist()
            }
        elif self.score_method == 'Edge' and self.focus_field != 'amplitude':
            init_images, init_score_images = self._batch_reconstruct_amplitude_and_score(
                init_z.tolist()
            )
        else:
            init_images, init_yolo_stack = self._batch_reconstruct_initial(
                init_z.tolist()
            )
            init_score_images = init_images
        print(
            f"[PCHIP-Time] multi: stage1 initial reconstruct "
            f"x{len(init_z)} planes: {time.time() - _t0:.3f}s"
        )

        # YOLO+SORT 建立轨迹
        _t0 = time.time()
        particles, init_z_list = self._run_yolo_sort_on_planes(
            init_images, prepared_stack=init_yolo_stack
        )
        del init_yolo_stack
        print(f"[PCHIP-Time] multi: stage1 YOLO+SORT: {time.time() - _t0:.3f}s")
        print(f"  Detected {len(particles)} particles")
        if len(particles) == 0:
            print("[MultiFocusPCHIP] No particles detected, aborting.")
            h, w = self._hologram.hologram.shape[:2]
            self.focusing = np.zeros((h, w), dtype=np.uint8)
            self.focusing_z = []
            self.focusing_xy = []
            self.focusing_each = {}
            return self.focusing, self.focusing_z, self.focusing_xy

        if gpu_crop_cache:
            self._prefill_amplitude_crops_gpu(
                particles, init_z_list, init_gpu_amplitudes
            )
            del init_gpu_amplitudes

        # 阶段 2：为每个颗粒建立 PCHIP 代理模型
        particle_finders = {}
        for pid, pdata in particles.items():
            finder = ParticlePeakFinder(
                particle_id=pid,
                z_range=(self.z_start, self.z_end),
                max_evals=self.max_evals_per_particle,
                convergence_threshold=self.convergence_threshold,
            )
            particle_finders[pid] = finder

        # 记录每个颗粒的卡尔曼预测器（用于后续位置预测）
        # 从 YOLO+SORT 的初始结果中获取每个颗粒的轨迹
        # positions 是 (x1, y1, x2, y2) 在初始各平面的位置
        particle_kalman_states = {}  # 简化：直接用最近位置作为预测

        # 对初始平面：从重建图像中裁剪颗粒子图 → 评分
        _t0 = time.time()
        score_source_images = init_score_images if self.score_method == 'Edge' else init_images
        if self.score_method == 'Edge' and not self.save_details:
            # 同一颗粒在各初始平面的 crop 尺寸一致，可整批送入边缘模型。
            for pid, pdata in particles.items():
                pos = pdata['positions']
                if gpu_crop_cache:
                    crops = [
                        self._amplitude_crop_cache[(pid, float(z))]
                        for z in init_z_list
                    ]
                else:
                    crops = [
                        self._crop_particle(
                            score_source_images[z], pos, margin=self.crop_margin
                        )
                        for z in init_z_list
                    ]
                scores = self.scorer.score_batch(crops, batch_size=len(crops))
                for z, score in zip(init_z_list, scores):
                    particle_finders[pid].add_evaluation(z, score)
        else:
            for z in init_z_list:
                full_amplitude = None if gpu_crop_cache else init_images[z]
                full_img = None if gpu_crop_cache else score_source_images[z]
                if self.score_method == 'Edge':
                    z_requests = []
                    for pid, pdata in particles.items():
                        pos = pdata['positions']
                        if gpu_crop_cache:
                            crop = self._amplitude_crop_cache[
                                (pid, float(z))
                            ]
                        else:
                            crop = self._crop_particle(
                                full_img, pos, margin=self.crop_margin
                            )
                        z_requests.append((pid, pos, crop))
                    scores, edges = self.scorer.score_batch(
                        [req[2] for req in z_requests],
                        batch_size=len(z_requests),
                        return_edge=True,
                    )
                    for (pid, pos, _crop), score, edge_image in zip(
                        z_requests, scores, edges
                    ):
                        particle_finders[pid].add_evaluation(z, score)
                        if gpu_crop_cache:
                            amplitude_crop = self._amplitude_crop_cache[
                                (pid, float(z))
                            ]
                        else:
                            amplitude_crop = self._crop_particle(
                                full_amplitude, pos, margin=self.crop_margin
                            )
                        self._save_particle_evaluation(pid, z, amplitude_crop, edge_image)
                else:
                    for pid, pdata in particles.items():
                        pos = pdata['positions']
                        if gpu_crop_cache:
                            crop = self._amplitude_crop_cache[
                                (pid, float(z))
                            ]
                        else:
                            crop = self._crop_particle(
                                full_img, pos, margin=self.crop_margin
                            )
                        if self.save_details:
                            score, edge_image = self._rcf_score_on_crop(
                                crop, return_edge=True
                            )
                        else:
                            score = self._rcf_score_on_crop(
                                crop, return_edge=False
                            )
                            edge_image = None
                        particle_finders[pid].add_evaluation(z, score)
                        if self.save_details:
                            if gpu_crop_cache:
                                amplitude_crop = self._amplitude_crop_cache[
                                    (pid, float(z))
                                ]
                            else:
                                amplitude_crop = self._crop_particle(
                                    full_amplitude, pos,
                                    margin=self.crop_margin
                                )
                            self._save_particle_evaluation(
                                pid, z, amplitude_crop, edge_image
                            )
        print(
            f"[PCHIP-Time] multi: stage2 initial scoring "
            f"({len(particles)} particles x {len(init_z_list)} planes): "
            f"{time.time() - _t0:.3f}s"
        )

        # ======================
        # 阶段 3：迭代 PCHIP 搜索
        # ======================

        _round_total_start = time.time()
        for round_idx in range(self.max_pchip_rounds):
            _t_round = time.time()
            # 收集所有颗粒建议的新 z
            requested_z: Set[float] = set()
            particle_request_map: Dict[float, List[str]] = {}  # z → [particle_ids]

            for pid, finder in particle_finders.items():
                if finder.converged or finder.eval_count >= finder.max_evals:
                    continue
                next_z = finder.suggest_next_z()
                if next_z is None:
                    continue
                # 四舍五入到最近的 z_step 整数倍
                next_z_rounded = round(next_z / self.z_step) * self.z_step
                next_z_rounded = np.clip(next_z_rounded, self.z_start, self.z_end)
                requested_z.add(next_z_rounded)
                particle_request_map.setdefault(next_z_rounded, []).append(pid)

            if not requested_z:
                break

            # 批量重建请求的 z 平面：同时保留振幅图与打分图
            _t_recon = time.time()
            if gpu_crop_cache:
                self._ensure_amplitude_crops(list(requested_z), particles)
                new_amplitudes = new_images = {
                    float(z): None for z in sorted(requested_z)
                }
            elif self.score_method == 'Edge':
                new_amplitudes, new_images = self._batch_reconstruct_amplitude_and_score(
                    list(requested_z)
                )
            else:
                new_amplitudes = self._batch_reconstruct(list(requested_z))
                new_images = new_amplitudes
            _t_recon = time.time() - _t_recon

            # 对每个请求的平面：用卡尔曼预测位置 → 局部裁剪 → 评分
            _t_score = time.time()
            score_source_images = new_images if self.score_method == 'Edge' else new_amplitudes
            edge_batch_scores = None
            edge_batch_edges = None
            edge_batch_crops = None
            if self.score_method == 'Edge':
                edge_batch_keys = []
                edge_batch_crop_list = []
                for z, full_img in score_source_images.items():
                    for pid in particle_request_map.get(z, []):
                        if gpu_crop_cache:
                            crop = self._amplitude_crop_cache[(pid, float(z))]
                        else:
                            pos = particles[pid]['positions']
                            crop = self._crop_particle(
                                full_img, pos, margin=self.crop_margin
                            )
                        edge_batch_keys.append((z, pid))
                        edge_batch_crop_list.append(crop)
                if self.save_details:
                    batch_scores, batch_edges = self.scorer.score_batch(
                        edge_batch_crop_list,
                        batch_size=len(edge_batch_crop_list),
                        return_edge=True,
                    )
                else:
                    batch_scores = self.scorer.score_batch(
                        edge_batch_crop_list,
                        batch_size=len(edge_batch_crop_list),
                    )
                    batch_edges = [None] * len(edge_batch_crop_list)
                edge_batch_scores = {
                    key: score
                    for key, score in zip(edge_batch_keys, batch_scores)
                }
                edge_batch_edges = {
                    key: edge
                    for key, edge in zip(edge_batch_keys, batch_edges)
                }
                edge_batch_crops = {
                    key: crop
                    for key, crop in zip(edge_batch_keys, edge_batch_crop_list)
                }
            for z, full_img in score_source_images.items():
                full_amplitude = None if gpu_crop_cache else new_amplitudes[z]
                for pid in particle_request_map.get(z, []):
                    pdata = particles[pid]

                    # 用卡尔曼预测当前位置
                    # 简化：用最近已知位置 + 线性插值
                    pos = pdata['positions']
                    predicted_pos = pos  # TODO: 用真正的卡尔曼预测

                    # 局部裁剪计算清晰度
                    if edge_batch_crops is not None:
                        crop = edge_batch_crops[(z, pid)]
                    elif gpu_crop_cache:
                        crop = self._amplitude_crop_cache[(pid, float(z))]
                    else:
                        crop = self._crop_particle(
                            full_img, predicted_pos, margin=self.crop_margin
                        )
                    if edge_batch_scores is not None:
                        score = edge_batch_scores[(z, pid)]
                        edge_image = edge_batch_edges[(z, pid)]
                    elif self.save_details:
                        score, edge_image = self._rcf_score_on_crop(crop, return_edge=True)
                    else:
                        score = self._rcf_score_on_crop(crop, return_edge=False)
                        edge_image = None

                    particle_finders[pid].add_evaluation(z, score)
                    if self.save_details:
                        if gpu_crop_cache:
                            amplitude_crop = self._amplitude_crop_cache[
                                (pid, float(z))
                            ]
                        else:
                            amplitude_crop = self._crop_particle(
                                full_amplitude, predicted_pos,
                                margin=self.crop_margin
                            )
                        self._save_particle_evaluation(pid, z, amplitude_crop, edge_image)
            _t_score = time.time() - _t_score
            print(
                f"[PCHIP-Time] multi: round {round_idx + 1}: "
                f"planes={len(requested_z)} | recon={_t_recon:.3f}s "
                f"| score={_t_score:.3f}s | total={time.time() - _t_round:.3f}s"
            )

        print(
            f"[PCHIP-Time] multi: stage3 search rounds total: "
            f"{time.time() - _round_total_start:.3f}s"
        )
        print(
            f"[PCHIP-Time] multi: amplitude cache hits={self._amplitude_cache_hits} "
            f"misses={self._amplitude_cache_misses} size={len(self._amplitude_cache)}"
        )

        _t0 = time.time()
        if self.save_details:
            for pid, finder in particle_finders.items():
                self._save_focus_score_curve(pid, finder)
        if self.save_details:
            print(f"[PCHIP-Time] multi: save details: {time.time() - _t0:.3f}s")

        # ======================
        # 阶段 4：输出最终结果

        # 注意：_batch_reconstruct 返回的图像是经过频谱裁剪后的缩放尺寸（1/rcf_scale），
        # YOLO+SORT 检测到的位置 coordinates 也对应这个缩放尺寸（因为 YOLO 运行在缩放图上）。
        # 因此最终输出时采用方案：在缩放尺寸下拼接，最后统一 resize 回全尺寸。

        _t0 = time.time()
        scale = self.rcf_scale
        h_full, w_full = self._hologram.hologram.shape[:2]
        h_small, w_small = scaled_shape(h_full, w_full, scale)

        # 先在缩放尺寸下拼接
        focusing_small = np.zeros((h_small, w_small), dtype=np.uint8)
        self.focusing_z = []
        self.focusing_xy = []
        self.focusing_each = {}

        # 收集所有颗粒的最佳 z 并去重排序
        best_zs = set()
        particle_final_info = []
        for pid, finder in particle_finders.items():
            if finder.best_z is not None:
                best_z = finder.best_z
                best_zs.add(best_z)
                particle_final_info.append((pid, best_z, particles[pid]))

        # 统一重建所有最优 z 平面
        if best_zs:
            if gpu_crop_cache:
                self._ensure_amplitude_crops(list(best_zs), particles)
                final_images = None
            else:
                final_images = self._batch_reconstruct(list(best_zs))

            for pid, best_z, pdata in particle_final_info:
                pos = pdata['positions']  # 缩放尺寸下的坐标 (x1, y1, x2, y2)
                if gpu_crop_cache:
                    cached_crop = self._amplitude_crop_cache.get(
                        (pid, float(best_z))
                    )
                    if cached_crop is None:
                        continue
                    crop = self._trim_cached_crop(cached_crop, pos)
                else:
                    full_img = final_images.get(best_z)
                    if full_img is None:
                        continue
                    crop = self._crop_particle(full_img, pos, margin=0)

                # 将裁剪图放在缩放尺寸对应位置
                x1, y1, x2, y2 = pos

                # 归一化到 uint8
                abs_v = np.abs(crop)
                if abs_v.max() > abs_v.min():
                    normalized = (abs_v - abs_v.min()) / (abs_v.max() - abs_v.min())
                else:
                    normalized = abs_v
                crop_uint8 = (normalized * 255).astype(np.uint8)

                focusing_small[y1:y2, x1:x2] = crop_uint8
                self.focusing_z.append(best_z)
                # 保存全尺寸坐标（供外部使用）
                full_pos = (
                    int(round(x1 * scale)),
                    int(round(y1 * scale)),
                    int(round(x2 * scale)),
                    int(round(y2 * scale)),
                )
                self.focusing_xy.append(full_pos)
                self.focusing_each[f"Particle_{pid}"] = crop_uint8

        # resize 回全尺寸
        self.focusing = cv2.resize(focusing_small, (w_full, h_full), interpolation=cv2.INTER_LINEAR)
        print(f"[PCHIP-Time] multi: stage4 final fusion: {time.time() - _t0:.3f}s")

        # Sobolev H¹ 版本（仅在 sobolev_h1 模式下生成，可选查看）
        self.focusing_sobolev = None
        self.focusing_each_sobolev = {}
        if self.focus_field == 'sobolev_h1' and best_zs:
            score_images = self._batch_reconstruct_for_score(list(best_zs))
            focusing_small_s = np.zeros((h_small, w_small), dtype=np.uint8)
            for pid, best_z, pdata in particle_final_info:
                full_img_s = score_images.get(best_z)
                if full_img_s is None:
                    continue
                x1, y1, x2, y2 = pdata['positions']
                crop_s = self._crop_particle(full_img_s, (x1, y1, x2, y2), margin=0)
                abs_v = np.abs(crop_s)
                if abs_v.max() > abs_v.min():
                    normalized = (abs_v - abs_v.min()) / (abs_v.max() - abs_v.min())
                else:
                    normalized = abs_v
                crop_s_uint8 = (normalized * 255).astype(np.uint8)
                focusing_small_s[y1:y2, x1:x2] = crop_s_uint8
                self.focusing_each_sobolev[f"Particle_{pid}"] = crop_s_uint8
            self.focusing_sobolev = cv2.resize(focusing_small_s, (w_full, h_full),
                                                interpolation=cv2.INTER_LINEAR)

        elapsed = time.time() - start_time
        print(f"[PCHIP-Time] multi: TOTAL {elapsed:.3f}s")
        self._hologram.status_msg = (
            f"Multi PCHIP Focus Done. "
            f"{len(particle_finders)} particles, "
            f"Time: {elapsed:.1f}s"
        )

        return self.focusing, self.focusing_z, self.focusing_xy

    def modify_hologram_and_config(self):
        """更新 hologram 对象"""
        self._hologram.focusing = self.focusing
        self._hologram.focusing_z = self.focusing_z
        self._hologram.focusing_xy = self.focusing_xy
        self._hologram.focusing_each = self.focusing_each


# ====================================================================
# GPU 加速版本
# ====================================================================
class MultiFocusPCHIP_GPU(MultiFocusPCHIP):
    """
    多颗粒 PCHIP 自聚焦（GPU 加速版）
    完全使用 PyTorch 进行批量角谱重建，避免 CuPy 与 PyTorch 的 CUDA 上下文冲突。
    """
    _use_gpu = True

    def _ensure_gpu_reconstruction_cache(self):
        if getattr(self, '_gpu_spectrum', None) is not None:
            return

        scale = self.rcf_scale
        spectrum_cropped = resample_spectrum_center(
            self._hologram.spectrum, scale
        )

        self._gpu_spectrum = torch.as_tensor(
            spectrum_cropped, device=self.device, dtype=torch.complex64
        )
        pixel_size_scaled = self.pixel_size * scale
        M, N = self._gpu_spectrum.shape
        # Keep frequency grids in native fftfreq order and pre-shift the
        # spectrum once.  Each z-plane then needs no full-size ifftshift copy.
        fft_x = torch.fft.fftfreq(N, d=pixel_size_scaled, device=self.device)
        fft_y = torch.fft.fftfreq(M, d=pixel_size_scaled, device=self.device)
        fft_mesh_x, fft_mesh_y = torch.meshgrid(fft_x, fft_y, indexing='xy')
        self._gpu_fft_squa = fft_mesh_x ** 2 + fft_mesh_y ** 2
        self._gpu_k0 = 2 * torch.pi / self.wavelength
        self._gpu_fft_phase_base = (
            -torch.pi * self.wavelength
        ) * self._gpu_fft_squa
        self._gpu_phase_ones = torch.ones_like(self._gpu_fft_squa)
        self._gpu_spectrum_unshifted = torch.fft.ifftshift(
            self._gpu_spectrum, dim=(-2, -1)
        )

    def _propagate_complex_batch(self, z_values: List[float]):
        self._ensure_gpu_reconstruction_cache()
        if getattr(self, '_gpu_fft_phase_base', None) is None:
            M, N = self._gpu_spectrum.shape
            fft_x = torch.fft.fftfreq(
                N, d=self.pixel_size * self.rcf_scale, device=self.device
            )
            fft_y = torch.fft.fftfreq(
                M, d=self.pixel_size * self.rcf_scale, device=self.device
            )
            fft_mesh_x, fft_mesh_y = torch.meshgrid(fft_x, fft_y, indexing='xy')
            self._gpu_fft_squa = fft_mesh_x ** 2 + fft_mesh_y ** 2
            self._gpu_k0 = 2 * torch.pi / self.wavelength
            self._gpu_fft_phase_base = (
                -torch.pi * self.wavelength
            ) * self._gpu_fft_squa
            self._gpu_phase_ones = torch.ones_like(self._gpu_fft_squa)
            self._gpu_spectrum_unshifted = torch.fft.ifftshift(
                self._gpu_spectrum, dim=(-2, -1)
            )
        if getattr(self, '_gpu_spectrum_unshifted', None) is None:
            self._gpu_spectrum_unshifted = torch.fft.ifftshift(
                self._gpu_spectrum, dim=(-2, -1)
            )
        z_unique = sorted(set(z_values))
        if not z_unique:
            return z_unique, None
        z_tensor = torch.tensor(z_unique, device=self.device, dtype=torch.float32)

        with torch.no_grad():
            phase = (
                z_tensor[:, None, None] * self._gpu_fft_phase_base[None, :, :]
                + (self._gpu_k0 * z_tensor)[:, None, None]
            )
            H = torch.polar(
                self._gpu_phase_ones.expand_as(phase), phase
            )
            del phase
            A = H * self._gpu_spectrum_unshifted[None, :, :]
            del H
            U = torch.fft.ifft2(A, dim=(-2, -1))
            del A
        return z_unique, U

    def _reconstruct_amplitude_batch(
        self, z_values: List[float]
    ) -> Dict[float, np.ndarray]:
        _t0 = time.time()
        z_unique, U = self._propagate_complex_batch(z_values)
        if not z_unique:
            return {}

        with torch.no_grad():
            amplitude = torch.abs(U)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        _t_compute = time.time() - _t0
        _t0 = time.time()
        amplitude_cpu = amplitude.detach().cpu().numpy()
        _t_transfer = time.time() - _t0
        del U, amplitude
        print(
            f"[PCHIP-Time] multi: GPU batch reconstruct x{len(z_unique)} planes: "
            f"compute={_t_compute:.3f}s | d2h={_t_transfer:.3f}s"
        )
        return {z: amplitude_cpu[i] for i, z in enumerate(z_unique)}

    def _batch_reconstruct_initial(self, z_values: List[float]):
        """Stage-1 path: normalize YOLO input on GPU, keep uint8 stack on GPU."""
        unique_z = []
        seen = set()
        for z in z_values:
            key = float(z)
            if key not in seen:
                seen.add(key)
                unique_z.append(key)

        if any(z in self._amplitude_cache for z in unique_z):
            return super()._batch_reconstruct_initial(unique_z)

        _t0 = time.time()
        z_unique, U = self._propagate_complex_batch(unique_z)
        if not z_unique:
            return {}, None

        with torch.no_grad():
            amplitude = torch.abs(U)
            mins = amplitude.amin(dim=(1, 2), keepdim=True)
            maxs = amplitude.amax(dim=(1, 2), keepdim=True)
            span = maxs - mins
            safe_span = torch.where(span > 0, span, torch.ones_like(span))
            norm = torch.where(
                span > 0,
                (amplitude - mins) / safe_span,
                amplitude,
            )
            yolo_u8 = (norm * 255.0).to(torch.uint8)
            yolo_stack = yolo_u8.permute(1, 2, 0).contiguous()
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        _t_compute = time.time() - _t0
        _t0 = time.time()
        amplitude_cpu = amplitude.detach().cpu().numpy()
        _t_transfer = time.time() - _t0
        del U, amplitude, mins, maxs, span, safe_span, norm, yolo_u8
        print(
            f"[PCHIP-Time] multi: GPU batch reconstruct x{len(z_unique)} planes: "
            f"compute={_t_compute:.3f}s | d2h={_t_transfer:.3f}s"
        )
        result = {}
        for i, z in enumerate(z_unique):
            amplitude_plane = amplitude_cpu[i]
            self._amplitude_cache[float(z)] = amplitude_plane
            result[float(z)] = amplitude_plane
        self._amplitude_cache_misses += len(z_unique)
        return result, yolo_stack

    def _reconstruct_initial_gpu_amplitudes(self, z_values: List[float]):
        """Stage-1 GPU crop-cache path: keep amplitudes on GPU until YOLO finishes."""
        unique_z = []
        seen = set()
        for z in z_values:
            key = float(z)
            if key not in seen:
                seen.add(key)
                unique_z.append(key)

        self._ensure_gpu_reconstruction_cache()
        image_h, image_w = self._gpu_spectrum.shape
        plane_elems = max(1, int(image_h) * int(image_w))
        chunk_planes = max(1, GPU_BATCH_COMPLEX_ELEMENTS // plane_elems)
        if len(unique_z) > chunk_planes:
            _t0 = time.time()
            amplitudes = torch.empty(
                (len(unique_z), int(image_h), int(image_w)),
                dtype=torch.float32,
                device=self.device,
            )
            yolo_stack = torch.empty(
                (int(image_h), int(image_w), len(unique_z)),
                dtype=torch.uint8,
                device=self.device,
            )
            z_index = {float(z): i for i, z in enumerate(unique_z)}
            with torch.no_grad():
                for start in range(0, len(unique_z), chunk_planes):
                    z_chunk = unique_z[start:start + chunk_planes]
                    z_sorted, U = self._propagate_complex_batch(z_chunk)
                    amplitude_chunk = torch.abs(U)
                    del U
                    mins = amplitude_chunk.amin(dim=(1, 2), keepdim=True)
                    maxs = amplitude_chunk.amax(dim=(1, 2), keepdim=True)
                    span = maxs - mins
                    safe_span = torch.where(
                        span > 0, span, torch.ones_like(span)
                    )
                    norm = torch.where(
                        span > 0,
                        (amplitude_chunk - mins) / safe_span,
                        amplitude_chunk,
                    )
                    yolo_u8 = (norm * 255.0).to(torch.uint8)
                    for j, z in enumerate(z_sorted):
                        idx = z_index[float(z)]
                        amplitudes[idx].copy_(amplitude_chunk[j])
                        yolo_stack[:, :, idx].copy_(yolo_u8[j])
                    del (
                        amplitude_chunk, mins, maxs, span, safe_span,
                        norm, yolo_u8,
                    )
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            _t_compute = time.time() - _t0
            self._amplitude_cache_misses += len(unique_z)
            print(
                f"[PCHIP-Time] multi: GPU batch reconstruct x{len(unique_z)} "
                f"planes: compute={_t_compute:.3f}s | d2h=0.000s (gpu crops)"
            )
            return yolo_stack, (unique_z, amplitudes)

        _t0 = time.time()
        z_unique, U = self._propagate_complex_batch(unique_z)
        if not z_unique:
            return torch.empty((0, 0, 0), dtype=torch.uint8,
                               device=self.device), (z_unique, None)

        with torch.no_grad():
            amplitude = torch.abs(U)
            mins = amplitude.amin(dim=(1, 2), keepdim=True)
            maxs = amplitude.amax(dim=(1, 2), keepdim=True)
            span = maxs - mins
            safe_span = torch.where(span > 0, span, torch.ones_like(span))
            norm = torch.where(
                span > 0,
                (amplitude - mins) / safe_span,
                amplitude,
            )
            yolo_u8 = (norm * 255.0).to(torch.uint8)
            yolo_stack = yolo_u8.permute(1, 2, 0).contiguous()
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        _t_compute = time.time() - _t0
        del U, mins, maxs, span, safe_span, norm, yolo_u8
        self._amplitude_cache_misses += len(z_unique)
        print(
            f"[PCHIP-Time] multi: GPU batch reconstruct x{len(z_unique)} planes: "
            f"compute={_t_compute:.3f}s | d2h=0.000s (gpu crops)"
        )
        return yolo_stack, (z_unique, amplitude)

    def _prefill_amplitude_crops_gpu(self, particles, z_list,
                                     gpu_amplitudes):
        z_unique, amplitude = gpu_amplitudes
        if amplitude is None or not z_list:
            return
        image_h, image_w = int(amplitude.shape[-2]), int(amplitude.shape[-1])
        self._amplitude_crop_shape = (image_h, image_w)
        bounds = {
            pid: self._crop_bounds(
                image_h, image_w, pdata['positions'], self.crop_margin
            )
            for pid, pdata in particles.items()
        }
        z_to_index = {float(z): i for i, z in enumerate(z_unique)}
        for z in z_list:
            z_key = float(z)
            plane = amplitude[z_to_index[z_key]]
            for pid, (x1, y1, x2, y2) in bounds.items():
                self._amplitude_crop_cache[(pid, z_key)] = (
                    plane[y1:y2, x1:x2].detach().cpu().numpy()
                )
            self._amplitude_crop_cache_zs.add(z_key)

    def _reconstruct_complex_batch(self, z_values: List[float]) -> Dict[float, np.ndarray]:
        """
        PyTorch 批量角谱重建，返回 {z: 复振幅场 U(numpy complex)}。
        仅 Sobolev 等确实需要复振幅的路径使用此方法。
        """
        _t0 = time.time()
        z_unique, U = self._propagate_complex_batch(z_values)
        if not z_unique:
            return {}

        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        _t_compute = time.time() - _t0
        _t0 = time.time()
        U_cpu = U.detach().cpu().numpy()
        _t_transfer = time.time() - _t0
        del U
        print(
            f"[PCHIP-Time] multi: GPU batch reconstruct x{len(z_unique)} planes: "
            f"compute={_t_compute:.3f}s | d2h={_t_transfer:.3f}s"
        )
        return {z: U_cpu[i] for i, z in enumerate(z_unique)}
