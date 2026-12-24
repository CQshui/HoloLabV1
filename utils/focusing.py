from module.hologram import Hologram
from module.config import HoloConfig
from utils.mock_data import MockData
from common.constants import unit_cm, unit_mm, unit_um, unit_nm
from common.timing import timer_start, timer_print

import numpy as np
import time
import cv2
import os
import pywt
from scipy.ndimage import uniform_filter

from utils.utils_for_focusing.rcf.models.model_loader import (
    get_selected_focus_model,
    load_selected_focus_model,
    load_focus_model,
    resolve_focus_model_path,
)

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, ConcatDataset
    from pytorch_wavelets import DWTForward, DWTInverse

    from concurrent.futures import ProcessPoolExecutor  # CPU并行化
    from pathlib import Path

except Exception as e:
    print(f"[Module] {e}")

from utils.utils_for_focusing.yoloV8.yolo import YOLO
from utils.utils_for_focusing.sort.kalman_trace_iou_center import Kalman_tracker, Sort
from utils.utils_for_focusing.rcf.models.RCF import RCF
from utils.utils_for_focusing.rcf.models.RCF_ASPP import RCF_ASPP
from utils.utils_for_focusing.final import RCFLoader, rcf_predict, rcf_predict_V1, rcf_predict_V2
from utils.utils_for_focusing.rcf.data_loader import prepare_image_PIL, convert_to_rgb

from utils.fast_focus import FastFocusPCHIP, FastFocusPCHIP_GPU
from utils.fft_scale import normalize_rcf_scale, scaled_dimension, scaled_shape
from utils.fast_focus_multi import MultiFocusPCHIP, MultiFocusPCHIP_GPU
from utils.focus_score import (
    ParticleFocusScorer,
    normalize_score_method,
    select_best_index,
)


class Focusing_LZM():
    def __init__(self, hologram, config):

        self.reconstruction = hologram.reconstruction

        self.method         = config.focusing['method']

        self.focusing               = None
        self.focusing_each          = []
        self.focusing_depth_map     = None

    def run(self):
        # if self.method == 'Angular':
        #     pass
        # elif self.method == 'WaveLet':
        #     pass
        # else:
        #     self.AutoFocusing_Example()

        image_url = r'D:\Development\HoloLab\test_data\focusing\test.png'
        image = cv2.imread(image_url, cv2.IMREAD_GRAYSCALE)

        self.focusing = image

        return self.focusing

    def AutoFocusing_Example(self):
        self.focusing = np.random.rand(50, 50)
        time.sleep(2)

    def AutoFocusing_WaveLet_CPU(self):
        a = 1
    def AutoFocusing_Gradient_Variance_CPU(self):
        a = 1
    def AutoFocusing_Machine_Learning_CPU(self):
        a = 1
    def AutoFocusing_WaveLet_GPU(self):
        a = 1
    def AutoFocusing_Gradient_Variance_GPU(self):
        a = 1
    def AutoFocusing_Machine_Learning_GPU(self):
        a = 1


'''DongJY@2025.06.03'''
class RCFProcessor:
    def __init__(self, rcf_model, device, stacks, stacks_ori, rcf_scale, z_list):
        self.rcf_model = rcf_model
        self.device = device
        self.stacks = stacks
        self.stacks_ori = stacks_ori
        self.rcf_scale = rcf_scale
        self.z_list = z_list  # 重建时的z序列
        # 注意：这里不再初始化 focusing_z，因为它应该是进程局部的

    def process_stack(self, stack_idx):
        stack = self.stacks[stack_idx]
        stack_ori = self.stacks_ori[stack_idx]

        # 执行预测
        img_tmp, index_tmp = rcf_predict(
            self.rcf_model,
            get_dataset(stack, stack_ori, k_size=self.rcf_scale),
            device=self.device
        )

        # 计算当前stack的聚焦z值
        focusing_z = self.z_list[index_tmp]

        # 返回结果：聚焦后的图像和对应的z值
        return torch.squeeze(img_tmp.squeeze()).cpu().numpy(), focusing_z


class get_dataset():
    def __init__(self, stack, stack_ori, k_size=6):
        self.stack = stack
        self.stack_ori = stack_ori
        self.k_size = k_size
        self.length = len(stack)

    # 启动Dataloader似乎会耗费大量时间，没有必要
    def get_data(self, index):
        img = self.stack[index]
        # img = np.array(self.stack[index], dtype=np.float32)
        img_ori = self.stack_ori[index]
        # img_ori = np.array(self.stack_ori[index], dtype=np.float32)

        img = convert_to_rgb(img)  # 确保图像是RGB格式
        img = cv2.resize(img, (scaled_dimension(img.shape[1], self.k_size),
                               scaled_dimension(img.shape[0], self.k_size)),
                         interpolation=cv2.INTER_NEAREST)
        # img = cv2.resize(img, (224, 224),
        #                  interpolation=cv2.INTER_NEAREST)
        img = prepare_image_PIL(img)

        # 转 tensor: CxHxW, 归一化到 [0,1]
        img = torch.from_numpy(img).float().unsqueeze(0)
        # 原始图直接转 tensor
        img_ori = torch.from_numpy(img_ori).unsqueeze(0).float()

        return img, img_ori


class Focusing:
    _model_loaded = False
    _yolo_model = None
    _rcf_model = None
    _rcf_model_key = None

    def __init__(self, hologram, config, **kwargs):

        a = time.time()

        self.focusing        = None
        self.focusing_z      = []   # 每个颗粒的聚焦深度位置
        self.focusing_xy     = []   # 每个颗粒的位置框坐标，嵌套列表[[x1,y1,x2,y2],
        self.focusing_each   = {}
        self.details_save_path = None

        _t = time.time()
        _reconstruction      = hologram.reconstruction
        _reconstruction_list = [_reconstruction[i] for i in _reconstruction.keys()]
        print(f"[Focusing.init] reconstruction_list ({len(_reconstruction_list)} 层): {time.time()-_t:.3f}s")

        # 提前读 method：stack_full（原分辨率）只给梯度/小波融合用，按需构建
        _method = kwargs.get('method', config.focusing['method'])
        if (config.fast_focus_multi.get('save_details', False)
                and _method in ('PCHIP', 'PCHIP_GPU')):
            _method = 'Multi_PCHIP_GPU' if _method == 'PCHIP_GPU' else 'Multi_PCHIP'
        # high_res：勾选=原分辨率 stack_full（默认）；不勾=下采样融合(提速)，末尾放大回原图
        _high_res = config.reconstruction.get('high_res', True)

        # ★ 保留两份 stack：
        #   - self.stack_full：融合用（高分辨=原分辨率；低分辨=复用下采样 stack）
        #   - self.stack     ：rcf_scale 下采样版，给 AI/RCF 用
        if len(_reconstruction_list) > 0:
            h_full, w_full = _reconstruction_list[0].shape[:2]
            self._full_h, self._full_w = h_full, w_full  # 记住原图尺寸（供融合末尾 resize）

            if _method in ('PCHIP', 'PCHIP_GPU', 'Multi_PCHIP', 'Multi_PCHIP_GPU'):
                # PCHIP 直接使用频谱按需重建，不读取融合 stack
                self.stack = None
                self.stack_full = None
                print("[Focusing.init] PCHIP 路径跳过 stack 构建")
            else:
                # ★ 下采样 stack（AI/RCF 用，低分辨模式下也供 stack_full 复用）—— 先建
                _t = time.time()
                scale = normalize_rcf_scale(config.focusing['rcf_scale'])
                h_small, w_small = scaled_shape(h_full, w_full, scale)
                _reconstruction_list_small = [
                    cv2.resize(img, (w_small, h_small), interpolation=cv2.INTER_LINEAR)
                    for img in _reconstruction_list
                ]
                self.stack = np.stack(_reconstruction_list_small, axis=2).astype(np.float32)  # reconstruction 已 [0,255]，不再 ×255
                print(f"[Focusing.init] 下采样 stack ({h_small}x{w_small}x{len(_reconstruction_list)}, rcf_scale={scale}): {time.time()-_t:.3f}s")

                # ★ stack_full —— 仅融合方法构建；method=AI/PCHIP 等跳过
                if _method in ('Gradient', 'Wavelet', 'AI_Gradient', 'AI_Wavelet'):
                    if _high_res:
                        _t = time.time()
                        # reconstruction 已是 uint8 [0,255]（modify 阶段归一化），这里只 cast 成 float32
                        # 连续读写，cache 友好。不再 ×255（否则 [0,65025]，clip 后全白）。
                        num = len(_reconstruction_list)
                        _layers = [np.ascontiguousarray(img, dtype=np.float32) for img in _reconstruction_list]
                        self.stack_full = np.stack(_layers, axis=2)
                        del _layers
                        print(f"[Focusing.init] stack_full ({h_full}x{w_full}x{num}, src_dtype={_reconstruction_list[0].dtype}): {time.time()-_t:.3f}s")
                    else:
                        # 低分辨：复用下采样 stack，不建原分辨率（省 ~6s），融合末尾放大回原图
                        self.stack_full = self.stack
                        print(f"[Focusing.init] stack_full 复用下采样 stack ({h_small}x{w_small}x{len(_reconstruction_list)}, high_res=False)")
                else:
                    self.stack_full = None
        else:
            self._full_h, self._full_w = None, None
            self.stack_full = None
            self.stack = None

        _t = time.time()
        self.method         = _method
        if self.method in ('PCHIP', 'PCHIP_GPU'):
            self.score_method = normalize_score_method(
                config.fast_focus.get('metric', config.focusing.get('score_method', 'Edge'))
            )
            self.eigen_k_percent = float(config.fast_focus.get(
                'eigen_k_percent', config.focusing.get('eigen_k_percent', 0.01)))
            self.gaussian_sigma = float(config.fast_focus.get(
                'gaussian_sigma', config.focusing.get('gaussian_sigma', 1.0)))
        else:
            self.score_method = normalize_score_method(
                config.focusing.get('score_method', 'Edge')
            )
            self.eigen_k_percent = float(config.focusing.get('eigen_k_percent', 0.01))
            self.gaussian_sigma = float(config.focusing.get('gaussian_sigma', 1.0))
        self.device         = torch.device(config.focusing['device'])
        self.gpu_id         = config.focusing['gpu_id']
        self.cpu_num        = config.focusing['cpu_num']        # cpu线程数

        self.yoloModel_path = config.focusing['yolo_model_path']
        self.edge_model     = get_selected_focus_model(config)
        self.rcfModel_path  = resolve_focus_model_path(config)
        self._edge_model_key = (
            self.edge_model,
            os.path.abspath(self.rcfModel_path) if self.rcfModel_path else '',
            str(self.device),
        )
        self.rcf_scale      = normalize_rcf_scale(
            config.focusing['rcf_scale'])                       # 用于rcf图像缩放
        # ★ 融合工作缩放，与 rcf_scale 解耦。默认 1 = 原分辨率；
        #   若内存/速度吃紧，可在 config.focusing 里加 'focus_scale': 2 或 3
        self.focus_scale    = config.focusing.get('focus_scale', 1)
        self.min_particle_area = config.focusing.get('min_particle_area', 1600)  # AI+Wavelet/Gradient 颗粒最小面积

        self.get_model      = config.focusing['get_model']      # 如果为True，将直接给Focus类传入模型本身，而不是根据路径加载模型

        if 1:
            self.save_action    = config.save_and_load['save_focusing']
            self.creat_sub_dir  = config.save_and_load['creat_sub_dir']

            self.save_path      = config.save_and_load['data_save_path']
            self.image_name     = os.path.splitext(config.file_info['image_name'])[0]
        print(f"[Focusing.init] config 读取: {time.time()-_t:.3f}s")

        _t = time.time()
        if 'yoloModel' in kwargs:
            # 检查**kwargs中是否传入了yoloModel参数
            self.yoloModel  = kwargs['yoloModel']
            self.rcfModel   = kwargs.get('rcfModel')

        elif self.method in ['AI', 'AI_Wavelet', 'AI_Gradient']:
            # AI 方法需要 YOLO；Edge 评分还需要 RCF/DLEP 边缘模型
            needs_edge_model = (self.score_method == 'Edge')
            if (Focusing._yolo_model is None
                    or (needs_edge_model and (
                        Focusing._rcf_model is None
                        or Focusing._rcf_model_key != self._edge_model_key))):
                self.load_model()  # 按需加载 YOLO 与边缘模型
            else:
                self.yoloModel = Focusing._yolo_model
                self.yoloModel.net.to(self.device)
                if needs_edge_model:
                    self.rcfModel = Focusing._rcf_model
                    if self.rcfModel is not None:
                        self.rcfModel.to(self.device)
                else:
                    self.rcfModel = None

        elif self.method in ['PCHIP', 'PCHIP_GPU']:
            # PCHIP 方法只需要 RCF 模型，不需要 YOLO
            self.yoloModel = None
            if self.score_method == 'Edge':
                if (Focusing._rcf_model is None
                        or Focusing._rcf_model_key != self._edge_model_key):
                    self.load_rcf_model()
                else:
                    self.rcfModel = Focusing._rcf_model
                    if self.rcfModel is not None:
                        self.rcfModel.to(self.device)
            else:
                self.rcfModel = None

        elif self.method in ['Multi_PCHIP', 'Multi_PCHIP_GPU']:
            # Multi_PCHIP 内部自行管理模型加载
            self.yoloModel = None
            self.rcfModel = None

        else:
            # Wavelet / Gradient 等方法不需要模型
            self.yoloModel = None
            self.rcfModel = None
        print(f"[Focusing.init] 模型加载/准备 (method={self.method}): {time.time()-_t:.3f}s")

        '''保留原始对象用于修改'''
        self._hologram      = hologram
        self._config        = config

        b = time.time()
        print(f"[Focusing.init] 总耗时: {b - a:.3f}s")

    # 执行函数，需要输入方法名称
    def run(self):
        _t_total = timer_start()
        _t = timer_start()

        if   self.method == 'Wavelet' and self.device.type == 'cpu':
            result = self.AutoFocusing_WaveLet_CPU()
        elif self.method == 'Wavelet' and self.device.type == 'cuda':
            result = self.AutoFocusing_WaveLet_GPU()

        elif self.method == 'Gradient' and self.device.type == 'cpu':
            result = self.AutoFocusing_Gradient_Variance_CPU()
        elif self.method == 'Gradient' and self.device.type == 'cuda':
            result = self.AutoFocusing_Gradient_Variance_GPU()

        elif self.method == 'AI' and self.device.type == 'cpu':
            self.AutoFocusing_AI_CPU()
        elif self.method == 'AI' and self.device.type == 'cuda':
            self.AutoFocusing_AI_GPU()

        elif self.method == 'AI_Wavelet' and self.device.type == 'cpu':
            result = self.AutoFocusing_Wavelet_AI_CPU()
        elif self.method == 'AI_Wavelet' and self.device.type == 'cuda':
            result = self.AutoFocusing_Wavelet_AI_GPU()

        elif self.method == 'AI_Gradient' and self.device.type == 'cpu':
            result = self.AutoFocusing_Gradient_Variance_AI_CPU()
        elif self.method == 'AI_Gradient' and self.device.type == 'cuda':
            result = self.AutoFocusing_Gradient_Variance_AI_GPU()

        elif self.method == 'PCHIP':
            result = self.AutoFocusing_PCHIP()
        elif self.method == 'PCHIP_GPU':
            result = self.AutoFocusing_PCHIP_GPU()

        elif self.method == 'Multi_PCHIP':
            result = self.AutoFocusing_Multi_PCHIP()
        elif self.method == 'Multi_PCHIP_GPU':
            result = self.AutoFocusing_Multi_PCHIP_GPU()

        else:
            print('No such choice!')
        timer_print("focusing", "auto_focus", _t)
        _t = timer_start()
        self.modify_hologram_and_config()
        timer_print("focusing", "update", _t)
        _t = timer_start()
        self.save_to_file()
        timer_print("focusing", "save", _t)
        timer_print("focusing", "total", _t_total)

    def modify_hologram_and_config(self):
        self._hologram.focusing            = self.focusing
        self._hologram.focusing_z          = self.focusing_z
        self._hologram.focusing_xy         = self.focusing_xy
        self._hologram.focusing_each       = self.focusing_each
        self._hologram.focusing_sobolev    = getattr(self, 'focusing_sobolev', None)
        self._hologram.focusing_rcf_edge   = getattr(self, 'focusing_rcf_edge', None)
        self._hologram.focusing_score_curve= getattr(self, 'focusing_score_curve', None)
        status_msg = "Focusing Finished."
        if getattr(self, 'details_save_path', None):
            status_msg += f" Details saved to: {self.details_save_path}"
        self._hologram.status_msg          = status_msg

    def save_to_file(self):

        if self.creat_sub_dir:
            save_path = os.path.join(self.save_path, self.image_name)
            save_path = os.path.join(save_path, 'Focusing')
        else:
            save_path = os.path.join(self.save_path, 'Focusing')

        if self.save_action:
            if not os.path.exists(save_path):
                os.makedirs(save_path)

            '''子图归一化（CPU，快）'''
            focusing_each = self.focusing_each
            for _key, _value in focusing_each.items():
                abs_v = np.abs(_value.copy())
                normalized = (abs_v - np.min(abs_v)) / (np.max(abs_v) - np.min(abs_v) + 1e-10)
                focusing_each[_key] = (normalized * 255).astype(np.uint8)

            '''★ 异步写盘：总体 + 子图 PNG 用 daemon 线程后台写，不阻塞 focusing 步骤返回'''
            total_img  = self.focusing.copy()  # 副本，避免与下游竞争
            each_items = [(name, img) for name, img in focusing_each.items()]
            def _write():
                cv2.imwrite(os.path.join(save_path, "Focusing.png"), total_img)
                for _name, image in each_items:
                    cv2.imwrite(os.path.join(save_path, f"{_name}.png"), image)
            import threading
            threading.Thread(target=_write, daemon=True).start()

    # 只加载 RCF 模型（用于 PCHIP 方法），不加载 YOLO
    def load_rcf_model(self):
        """加载 RCF 边缘检测模型（用于 PCHIP 快速自聚焦的聚焦分数计算）"""
        self.rcfModel = load_focus_model(
            self.rcfModel_path, self.device, expected_arch=self.edge_model
        )
        Focusing._rcf_model = self.rcfModel
        Focusing._rcf_model_key = self._edge_model_key

    # 在没有外部传入模型时，根据模型路径加载模型
    def load_model(self):
        if self.get_model:
            pass
        else:
            CUDA_Available = (self.device.type == 'cuda')
            # print(CUDA_Available)

            self.yoloModel = YOLO(input_shape=[640, 640],
                                  phi='s',
                                  model_path=self.yoloModel_path,
                                  cuda=CUDA_Available,
                                  letterbox_image=True,
                                  confidence=0.5,
                                  nms_iou=0.3,
                                  device=self.device)

            Focusing._yolo_model = self.yoloModel
            if self.score_method == 'Edge':
                # 边缘预测及图像拼接，13截面5颗粒的情况下耗时2s，暂时不做修改；get_data耗费时间和模型预测耗费时间各占一半
                self.rcfModel = load_focus_model(
                    self.rcfModel_path, self.device, expected_arch=self.edge_model
                )
                Focusing._rcf_model = self.rcfModel
                Focusing._rcf_model_key = self._edge_model_key
            else:
                self.rcfModel = None

    # ========================================================================
    # 小波法：在 focus_scale 分辨率融合一次，最后只放大回原图一次
    # ========================================================================
    def AutoFocusing_WaveLet_CPU(self):
        # ★ 用原分辨率 stack，按 focus_scale 只缩放一次
        h_full, w_full, num_images = self.stack_full.shape
        fs = max(1, int(self.focus_scale))
        h_small, w_small = h_full // fs, w_full // fs

        if (h_small, w_small) == (h_full, w_full):
            stack_small = self.stack_full.astype(np.float32)
        else:
            stack_small = np.stack([
                cv2.resize(self.stack_full[:, :, i], (w_small, h_small),
                           interpolation=cv2.INTER_AREA)
                for i in range(num_images)
            ], axis=-1).astype(np.float32)

        wavelet = 'db2'
        window_size = 5
        level = 3

        # pad 量只依赖尺寸，提前算一次
        min_size = 2 ** (level + 1)
        pad_h = (min_size - (h_small % min_size)) % min_size
        pad_w = (min_size - (w_small % min_size)) % min_size

        def _dwt_one(img):
            padded = np.pad(img, ((0, pad_h), (0, pad_w)), mode='symmetric')
            current_img = padded
            coeffs = []
            for _ in range(level):
                cA, (cH, cV, cD) = pywt.dwt2(current_img, wavelet, mode='periodization')
                coeffs.append((cH, cV, cD))
                current_img = cA
            coeffs.append(current_img)
            return coeffs

        # ★ 逐图 DWT 用线程池并行（pywt.dwt2 释放 GIL）
        imgs = [np.ascontiguousarray(stack_small[:, :, i], dtype=np.float32) for i in range(num_images)]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, self.cpu_num)) as _ex:
            coeffs_list = list(_ex.map(_dwt_one, imgs))

        # 低频融合（★ uniform_filter 批量化：一次 (H,W,N) 沿前两轴滤波）
        cA_list = [c[-1] for c in coeffs_list]
        window_size_low = max(3, window_size // 2)
        cA_stack = np.stack(cA_list, axis=-1)  # (H_l, W_l, N)
        local_mean = uniform_filter(cA_stack, size=(window_size_low, window_size_low, 1), mode='mirror')
        local_sq_mean = uniform_filter(cA_stack ** 2, size=(window_size_low, window_size_low, 1), mode='mirror')
        var_stack = local_sq_mean - local_mean ** 2
        max_indices = np.argmax(var_stack, axis=-1)
        fused_cA = np.take_along_axis(cA_stack, max_indices[..., None], axis=-1).squeeze()
        fused_coeffs = [fused_cA]

        # 高频融合
        def local_fusion(stack, w_size=window_size):
            if w_size == 1:
                max_indices = np.argmax(np.abs(stack), axis=-1)
                return np.take_along_axis(stack, max_indices[..., None], axis=-1).squeeze()
            # ★ uniform_filter 批量化：一次 (H,W,N) 沿前两轴滤波
            energy = uniform_filter(np.abs(stack), size=(w_size, w_size, 1), mode='mirror') * (w_size ** 2)
            max_indices = np.argmax(energy, axis=-1)
            return np.take_along_axis(stack, max_indices[..., None], axis=-1).squeeze()

        for l in range(level - 1, -1, -1):
            all_cH = [c[l][0] for c in coeffs_list]
            all_cV = [c[l][1] for c in coeffs_list]
            all_cD = [c[l][2] for c in coeffs_list]
            stack_cH = np.stack(all_cH, axis=-1)
            stack_cV = np.stack(all_cV, axis=-1)
            stack_cD = np.stack(all_cD, axis=-1)
            fused_cH = local_fusion(stack_cH, w_size=window_size)
            fused_cV = local_fusion(stack_cV, w_size=window_size)
            fused_cD = local_fusion(stack_cD, w_size=window_size)
            fused_coeffs.insert(0, (fused_cH, fused_cV, fused_cD))

        reconstructed = fused_coeffs[-1]
        for l in range(level):
            cH, cV, cD = fused_coeffs[len(fused_coeffs) - l - 2]
            reconstructed = pywt.idwt2((reconstructed, (cH, cV, cD)), wavelet, mode='periodization')
        reconstructed = reconstructed[:h_small, :w_small]

        # ★ 只在最后放大一次回原图
        if (h_small, w_small) != (h_full, w_full):
            reconstructed = cv2.resize(reconstructed, (w_full, h_full),
                                       interpolation=cv2.INTER_LINEAR)

        # ★ 放大回原分辨率（high_res=False 时 stack_full 是下采样，融合输出需放大）
        if reconstructed.shape[:2] != (self._full_h, self._full_w):
            reconstructed = cv2.resize(reconstructed, (self._full_w, self._full_h),
                                       interpolation=cv2.INTER_LINEAR)
        self.focusing = np.clip(reconstructed, 0, 255).astype(np.uint8)
        return self.focusing

    def AutoFocusing_WaveLet_GPU(self):
        # ★ 用原分辨率 stack，按 focus_scale 只缩放一次
        h_full, w_full, num_images = self.stack_full.shape
        fs = max(1, int(self.focus_scale))
        h_small, w_small = h_full // fs, w_full // fs

        if (h_small, w_small) == (h_full, w_full):
            stack_np = self.stack_full.astype(np.float32)
        else:
            stack_np = np.stack([
                cv2.resize(self.stack_full[:, :, i], (w_small, h_small),
                           interpolation=cv2.INTER_AREA)
                for i in range(num_images)
            ], axis=-1).astype(np.float32)

        wavelet = 'db2'
        window_size = 5
        level = 3

        stack_tensor = torch.from_numpy(stack_np).permute(2, 0, 1).unsqueeze(1).to(self.device)

        min_size = 2 ** (level + 1)
        pad_h = (min_size - (h_small % min_size)) % min_size
        pad_w = (min_size - (w_small % min_size)) % min_size
        padded = F.pad(stack_tensor, (0, pad_w, 0, pad_h), mode='reflect')

        dwt = DWTForward(J=level, wave=wavelet, mode='periodization').to(self.device)
        yl, yh = dwt(padded)

        window_size_low = max(3, window_size // 2)
        pad_size = (window_size_low - 1) // 2
        padded_yl = F.pad(yl, (pad_size,) * 4, mode='reflect')
        local_mean = F.avg_pool2d(padded_yl, window_size_low, stride=1)
        local_sq_mean = F.avg_pool2d(padded_yl ** 2, window_size_low, stride=1)
        var = local_sq_mean - local_mean ** 2
        max_indices = torch.argmax(var, dim=0, keepdim=True)
        fused_cA = torch.gather(yl, 0, max_indices)
        fused_coeffs = [fused_cA]

        def fuse_high(coeff_stack, w_size):
            if w_size == 1:
                return coeff_stack.max(dim=0, keepdim=True)[0]
            pad_size = (w_size - 1) // 2
            padded = F.pad(torch.abs(coeff_stack), (pad_size,) * 4, mode='reflect')
            energy = F.avg_pool2d(padded, w_size, stride=1) * (w_size ** 2)
            max_indices = torch.argmax(energy, dim=0, keepdim=True)
            return torch.gather(coeff_stack, 0, max_indices)

        fused_yh = []
        for l in range(level):
            cH = yh[l][:, :, 0, :, :]
            cV = yh[l][:, :, 1, :, :]
            cD = yh[l][:, :, 2, :, :]
            fused_cH = fuse_high(cH, window_size)
            fused_cV = fuse_high(cV, window_size)
            fused_cD = fuse_high(cD, window_size)
            fused_high = torch.stack([fused_cH, fused_cV, fused_cD], dim=2)
            fused_yh.append(fused_high)

        idwt = DWTInverse(wave=wavelet, mode='periodization').to(self.device)
        reconstructed = idwt((fused_coeffs[-1], fused_yh))
        reconstructed = reconstructed[:, :, :h_small, :w_small]
        # ★ 删掉原来那个 no-op 的 F.interpolate
        result = reconstructed.squeeze().cpu().numpy()

        # ★ 只在最后放大一次回原图
        if (h_small, w_small) != (h_full, w_full):
            result = cv2.resize(result, (w_full, h_full),
                                interpolation=cv2.INTER_LINEAR)

        # ★ 放大回原分辨率（high_res=False 时 stack_full 是下采样，融合输出需放大）
        if result.shape[:2] != (self._full_h, self._full_w):
            result = cv2.resize(result, (self._full_w, self._full_h),
                                interpolation=cv2.INTER_LINEAR)
        self.focusing = np.clip(result, 0, 255).astype(np.uint8)
        return self.focusing

    def _paste_particles_fullres(self, canvas, particles, positions):
        """将颗粒贴到原图分辨率画布上。
        canvas 为全分辨率；particles/positions 为 self.stack（rcf_scale 下采样）尺寸，
        所以用 rcf_scale 映射回原图。"""
        ch, cw = canvas.shape[:2]
        s = self.rcf_scale
        for i in range(len(particles)):
            left, top, right, bottom = positions[i]
            if (bottom - top) * (right - left) <= self.min_particle_area:
                continue
            particle = particles[i]
            if particle.ndim == 3:
                particle = cv2.cvtColor(particle, cv2.COLOR_BGR2GRAY) if particle.shape[2] == 3 else particle[:, :, 0]
            particle = particle.astype(np.uint8)
            # 坐标和颗粒放大到原图分辨率
            l2, t2 = max(0, int(round(left * s))), max(0, int(round(top * s)))
            r2, b2 = min(cw, int(round(right * s))), min(ch, int(round(bottom * s)))
            if r2 <= l2 or b2 <= t2:
                continue
            particle_fit = cv2.resize(particle, (r2 - l2, b2 - t2), interpolation=cv2.INTER_LINEAR)
            canvas[t2:b2, l2:r2] = particle_fit

    def AutoFocusing_Wavelet_AI_CPU(self):
        wavelet_processed = self.AutoFocusing_WaveLet_CPU()
        particles, positions = self.AutoFocusing_AI_CPU(get_position=True)
        self._paste_particles_fullres(wavelet_processed, particles, positions)
        self.focusing = wavelet_processed

    def AutoFocusing_Wavelet_AI_GPU(self):
        wavelet_processed = self.AutoFocusing_WaveLet_GPU()
        particles, positions = self.AutoFocusing_AI_GPU(get_position=True)
        self._paste_particles_fullres(wavelet_processed, particles, positions)
        self.focusing = wavelet_processed

    # ========================================================================
    # 梯度法：低分辨率算 mask -> INTER_NEAREST 放大 mask -> 从原分辨率 stack 取像素
    # ========================================================================
    def AutoFocusing_Gradient_Variance_CPU(self):
        # ★ 用原分辨率 stack，按 focus_scale 只缩放一次
        h_full, w_full, num_images = self.stack_full.shape
        fs = max(1, int(self.focus_scale))
        h_small, w_small = h_full // fs, w_full // fs

        if (h_small, w_small) == (h_full, w_full):
            images = [self.stack_full[:, :, i].astype(np.float32) for i in range(num_images)]
        else:
            images = [
                cv2.resize(self.stack_full[:, :, i], (w_small, h_small),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
                for i in range(num_images)
            ]

        window_size = 5  # 与小波方法中的window_size保持一致
        kernel = np.ones((window_size, window_size), np.float32) / (window_size ** 2)

        var_maps = []
        for img in images:
            mean = cv2.filter2D(img, -1, kernel)
            sq_mean = cv2.filter2D(img ** 2, -1, kernel)
            variance = sq_mean - mean ** 2
            var_maps.append(variance)

        var_stack = np.dstack(var_maps)
        max_indices = np.argmax(var_stack, axis=2)

        if (h_small, w_small) == (h_full, w_full):
            # ★ 原分辨率：零循环按 mask 一次取像素
            img_stack = np.stack(images, axis=-1)  # (H, W, N)
            fused = np.take_along_axis(img_stack, max_indices[..., None], axis=-1).squeeze(-1)
        else:
            # ★ 低分辨率 mask 最近邻放大到原分辨率，然后从原分辨率 stack 一次取像素
            mask_full = cv2.resize(max_indices.astype(np.uint8), (w_full, h_full),
                                   interpolation=cv2.INTER_NEAREST).astype(np.int32)
            fused = np.take_along_axis(self.stack_full, mask_full[..., None], axis=-1).squeeze(-1)

        # ★ 放大回原分辨率（high_res=False 时 stack_full 是下采样，融合输出需放大）
        if fused.shape[:2] != (self._full_h, self._full_w):
            fused = cv2.resize(fused, (self._full_w, self._full_h),
                               interpolation=cv2.INTER_LINEAR)
        self.focusing = np.clip(fused, 0, 255).astype(np.uint8)
        return self.focusing

    def AutoFocusing_Gradient_Variance_GPU(self):
        # ★ 单次上传 stack_full -> (1,N,H,W)，全程 GPU：avg_pool2d 算方差、gather 融合，一次 D2H
        #   原实现：逐层 astype 拷贝 + 30 次 H2D + 60 次 conv2d + 二次 H2D(stack_t)，约 0.8-1.0s
        h_full, w_full, num_images = self.stack_full.shape
        fs = max(1, int(self.focus_scale))
        h_small, w_small = h_full // fs, w_full // fs

        device = torch.device('cuda')
        window_size = 5
        pad = window_size // 2

        # 一次上传（H2D 2.2GB，仅此一次）
        stack_t = torch.from_numpy(np.ascontiguousarray(self.stack_full)).to(device).permute(2, 0, 1).unsqueeze(0)  # (1,N,H,W)

        # focus_scale 下采样到工作分辨率（mode='area' 等价 INTER_AREA）
        if (h_small, w_small) != (h_full, w_full):
            stack_s = F.interpolate(stack_t, size=(h_small, w_small), mode='area')
        else:
            stack_s = stack_t

        # 方差图：reflect pad + avg_pool2d（等价 5×5 均值），一次处理所有层
        padded = F.pad(stack_s, (pad,) * 4, mode='reflect')
        mean = F.avg_pool2d(padded, window_size, stride=1)
        sq_mean = F.avg_pool2d(padded ** 2, window_size, stride=1)
        var = sq_mean - mean ** 2                       # (1,N,Hs,Ws)

        max_indices = torch.argmax(var, dim=1, keepdim=True)  # (1,1,Hs,Ws)

        # mask 放大到原分辨率（如 focus_scale>1）并从原分辨率 stack 取像素
        if (h_small, w_small) == (h_full, w_full):
            idx_full = max_indices
        else:
            idx_full = F.interpolate(max_indices.float(), size=(h_full, w_full), mode='nearest').long()

        fused = torch.gather(stack_t, 1, idx_full).squeeze(0).squeeze(0)  # (H,W)

        # 放大回原分辨率（high_res=False 时 stack_full 是下采样）
        _out = fused.cpu().numpy()
        if _out.shape[:2] != (self._full_h, self._full_w):
            _out = cv2.resize(_out, (self._full_w, self._full_h), interpolation=cv2.INTER_LINEAR)
        self.focusing = np.clip(_out, 0, 255).astype(np.uint8)
        return self.focusing

    def AutoFocusing_Gradient_Variance_AI_CPU(self):
        wavelet_processed = self.AutoFocusing_Gradient_Variance_CPU()
        particles, positions = self.AutoFocusing_AI_CPU(get_position=True)
        self._paste_particles_fullres(wavelet_processed, particles, positions)
        self.focusing = wavelet_processed

    def AutoFocusing_Gradient_Variance_AI_GPU(self):
        _t0 = time.time()
        wavelet_processed = self.AutoFocusing_Gradient_Variance_GPU()
        _t1 = time.time()
        particles, positions = self.AutoFocusing_AI_GPU(get_position=True)
        _t2 = time.time()
        self._paste_particles_fullres(wavelet_processed, particles, positions)
        _t3 = time.time()
        self.focusing = wavelet_processed
        print(f'[AI_Gradient] 融合 {_t1-_t0:.3f}s | AI(追踪+预测) {_t2-_t1:.3f}s | paste {_t3-_t2:.3f}s')

    def AutoFocusing_AI_CPU(self, get_position=False):
        # 强制使用 CPU 设备
        device = torch.device('cpu')
        if self.score_method == 'Edge':
            self.rcfModel.to(device)
            self.rcfModel.eval()

        # 设置 CPU 推理线程数
        if self.score_method == 'Edge' and hasattr(self, 'cpu_num') and self.cpu_num:
            torch.set_num_threads(self.cpu_num)

        def create_square_mosaic(images, fill_value=128):
            """（保持不变）"""
            if not images:
                return None
            heights = [img.shape[0] for img in images]
            widths = [img.shape[1] for img in images]
            max_height = max(heights)
            max_width = max(widths)
            num_images = len(images)
            num_rows = int(np.sqrt(num_images))
            num_cols = (num_images + num_rows - 1) // num_rows
            mosaic_height = num_rows * max_height
            mosaic_width = num_cols * max_width
            mosaic = np.full((mosaic_height, mosaic_width), fill_value, dtype=np.uint8)
            for idx, img in enumerate(images):
                height, width = img.shape
                row = idx // num_cols
                col = idx % num_cols
                start_row = row * max_height
                start_col = col * max_width
                mosaic[start_row:start_row + height, start_col:start_col + width] = img
            return mosaic

        # 颗粒追踪
        mot_tracker = Sort(max_age=15, min_hits=3, iou_threshold=0.3, distance_threshold=30)
        tracker = Kalman_tracker(image_folder=None,
                                 output_folder=None,
                                 yolo_model=self.yoloModel,
                                 sort=mot_tracker,
                                 image_stack=self.stack,
                                 device=device)
        if get_position:
            stacks, stacks_ori, names, positions = tracker.get_stacks(get_position=get_position)
            self.focusing_xy = positions
        else:
            stacks, stacks_ori, names = tracker.get_stacks()

        focused_particles = []
        focusing_zs = []
        if self.score_method == 'Edge':
            processor = RCFProcessor(self.rcfModel, device, stacks, stacks_ori, rcf_scale=1,
                                     z_list=self._hologram.reconstruction_z)

            # ★ 使用线程池代替进程池，避免 GPU/CPU 跨设备错误
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=self.cpu_num if self.cpu_num else 4) as executor:
                results = list(executor.map(processor.process_stack, range(len(stacks))))

            for focused_img, focusing_z in results:
                focused_particles.append(focused_img)
                focusing_zs.append(focusing_z)
        else:
            scorer = ParticleFocusScorer(
                method=self.score_method,
                device=device,
                eigen_k_percent=self.eigen_k_percent,
                gaussian_sigma=self.gaussian_sigma,
            )
            z_list = self._hologram.reconstruction_z
            for stack, stack_ori in zip(stacks, stacks_ori):
                scores = [scorer.score(img) for img in stack]
                best_idx = select_best_index(scores)
                focused_img = stack_ori[best_idx]
                if isinstance(focused_img, torch.Tensor):
                    focused_img = focused_img.detach().cpu().numpy()
                focused_particles.append(np.squeeze(np.asarray(focused_img)))
                focusing_zs.append(z_list[best_idx])

        self.focusing_z = focusing_zs

        if get_position:
            return focused_particles, positions
        else:
            self.focusing = create_square_mosaic(focused_particles)
            for i in range(len(focused_particles)):
                self.focusing_each[str(i)] = focused_particles[i]

    def AutoFocusing_AI_GPU(self, get_position=False):
        # 颗粒子图拼接函数
        def create_square_mosaic(images, fill_value=128):
            """
            将灰度图像列表拼接成一张趋于方形的灰度图，保持原有子图尺寸，缺失部分用指定灰度值填充。

            参数:
            images (list of np.ndarray): 灰度图像列表
            fill_value (int): 填充空缺区域的灰度值，默认为128

            返回:
            np.ndarray: 拼接后的灰度图
            """
            if not images:
                return None

            # 获取所有子图的最大高度和宽度
            heights = [img.shape[0] for img in images]
            widths = [img.shape[1] for img in images]
            max_height = max(heights)
            max_width = max(widths)

            # 计算行数和列数，使得排列趋于方形
            num_images = len(images)
            num_rows = int(np.sqrt(num_images))
            num_cols = (num_images + num_rows - 1) // num_rows  # 向上取整

            # 创建空白画布
            mosaic_height = num_rows * max_height
            mosaic_width = num_cols * max_width
            mosaic = np.full((mosaic_height, mosaic_width), fill_value, dtype=np.uint8)

            # 将子图逐个放置到画布上
            for idx, img in enumerate(images):
                # 获取子图的高度和宽度
                height, width = img.shape

                # 计算放置位置
                row = idx // num_cols
                col = idx % num_cols

                # 计算子图在画布上的起始行和列
                start_row = row * max_height
                start_col = col * max_width

                # 将子图放置到画布上
                mosaic[start_row:start_row + height, start_col:start_col + width] = img

            return mosaic

        focused_particles = []
        c = time.time()
        # 颗粒追踪，get_tracks函数耗时3s
        mot_tracker = Sort(max_age=15, min_hits=3, iou_threshold=0.3, distance_threshold=30)
        tracker = Kalman_tracker(image_folder=None, output_folder=None,
                                 yolo_model=self.yoloModel, sort=mot_tracker, image_stack=self.stack)

        if get_position:
            stacks, stacks_ori, names, positions = tracker.get_stacks(get_position=get_position)    # positions为列表，储存元组(left_ori, top_ori, right_ori, bottom_ori)
            self.focusing_xy = positions    # 列表[[x1,y1,x2,y2]
        else:
            stacks, stacks_ori, names = tracker.get_stacks()
        d = time.time()

        e = time.time()
        t_loader = 0.0; t_rcf = 0.0; t_sq = 0.0
        direct_scorer = None
        if self.score_method != 'Edge':
            direct_scorer = ParticleFocusScorer(
                method=self.score_method,
                device=self.device,
                eigen_k_percent=self.eigen_k_percent,
                gaussian_sigma=self.gaussian_sigma,
            )
        for i, stack in enumerate(stacks):
            stack_ori = stacks_ori[i]
            if self.score_method == 'Edge':
                # V1
                _t = time.time()
                dataset = RCFLoader(stack, stack_ori, k_size=1)
                loader = DataLoader(dataset, batch_size=64, num_workers=0, pin_memory=True)
                t_loader += time.time() - _t

                _t = time.time()
                img_tmp, index_tmp = rcf_predict_V1(self.rcfModel, loader, device=self.device)
                t_rcf += time.time() - _t

                _t = time.time()
                img_tmp = torch.squeeze(img_tmp.squeeze()).cpu().numpy()
                focused_particles.append(img_tmp)  # 聚焦颗粒图像列表, note
                self.focusing_z.append(self._hologram.reconstruction_z[index_tmp])      # 各个颗粒的聚焦z
                t_sq += time.time() - _t
            else:
                _t = time.time()
                scores = [direct_scorer.score(img) for img in stack]
                index_tmp = select_best_index(scores)
                t_rcf += time.time() - _t

                _t = time.time()
                img_tmp = stack_ori[index_tmp]
                if isinstance(img_tmp, torch.Tensor):
                    img_tmp = img_tmp.detach().cpu().numpy()
                img_tmp = np.squeeze(np.asarray(img_tmp))
                focused_particles.append(img_tmp)
                self.focusing_z.append(self._hologram.reconstruction_z[index_tmp])
                t_sq += time.time() - _t
        f = time.time()
        print('追踪', f'{d - c:.3f}s',
              '预测', f'{f - e:.3f}s', f'(颗粒数 {len(stacks)})')
        if self.score_method == 'Edge':
            print(f'  预测细分: RCFLoader+DataLoader {t_loader:.3f}s | rcf_predict_V1 {t_rcf:.3f}s | squeeze+cpu {t_sq:.3f}s')
        else:
            print(f'  评分细分: {self.score_method} score {t_rcf:.3f}s')
        if get_position:
            return focused_particles, positions
        else:
            # 拼接图
            self.focusing = create_square_mosaic(focused_particles)
            # 单个颗粒
            for i in range(len(focused_particles)):
                self.focusing_each[str(i)] = focused_particles[i]

    def AutoFocusing_AI_GPU_V1(self, get_position: bool = False):
        """一次性完成所有颗粒的自动聚焦，输出每个颗粒的最清晰图像
        参数
        ----
        get_position : bool
            若为 True，则同时返回各颗粒在原始帧中的坐标。
        返回
        ----
        focused_particles : List[np.ndarray]
            每颗粒 1 张聚焦图（与原 img 相同尺寸）。
        positions : List[Tuple[int, int, int, int]]  (仅当 get_position 为 True)
            Sort/Kalman 给出的 (x1, y1, x2, y2) 位置。
        """

        # --------------------------- 辅助函数 ---------------------------
        def create_square_mosaic(images, fill_value=128):
            """把若干单通道图拼成接近正方形的马赛克图，调试/展示用"""
            if not images:
                return None
            heights = [img.shape[0] for img in images]
            widths = [img.shape[1] for img in images]
            h_max, w_max = max(heights), max(widths)
            n = len(images)
            rows = int(np.ceil(np.sqrt(n)))
            cols = int(np.ceil(n / rows))
            mosaic = np.full((rows * h_max, cols * w_max), fill_value, np.uint8)

            for idx, img in enumerate(images):
                r, c = divmod(idx, cols)
                h, w = img.shape
                mosaic[r * h_max: r * h_max + h, c * w_max: c * w_max + w] = img
            return mosaic

        # --------------------- 颗粒追踪，生成 stack ----------------------
        mot_tracker = Sort(max_age=15, min_hits=3, iou_threshold=0.3, distance_threshold=30)
        tracker = Kalman_tracker(
            image_folder=None,
            output_folder=None,
            yolo_model=self.yoloModel,
            sort=mot_tracker,
            image_stack=self.stack
        )

        if get_position:
            stacks, stacks_ori, names, positions = tracker.get_stacks(get_position=True)
        else:
            stacks, stacks_ori, names = tracker.get_stacks()

        # ---------------------- 构建数据集列表 --------------------------
        all_datasets, particle_sizes = [], []
        H_max, W_max = 0, 0
        for stack, stack_ori in zip(stacks, stacks_ori):
            # stack[0] 就代表该颗粒内所有 img 的统一尺寸
            h_img, w_img = stack[0].shape  # img 尺寸
            h_ori, w_ori = stack_ori[0].shape  # img_ori 尺寸

            H_max = max(H_max, h_img, h_ori)
            W_max = max(W_max, w_img, w_ori)

            ds = RCFLoader(stack, stack_ori, k_size=1)
            all_datasets.append(ds)
            particle_sizes.append(len(ds))  # 一般是 26

        combined_dataset = ConcatDataset(all_datasets)

        # ----------- 2. 自定义 collate_fn，实现零填充 + 原尺寸记录 --------
        # ============================================
        # 适用 img:(3,H,W) ；img_ori:(H,W) 的 pad_collate
        # ============================================
        def pad_collate(batch):
            """
            返回：
                imgs_padded     (N, 3, H_max, W_max)
                img_oris_padded (N, 1, H_max, W_max)
                orig_sizes      [(H_img, W_img, H_ori, W_ori), ...]
            """
            imgs, img_oris, orig_sizes = [], [], []

            for img, img_ori in batch:
                # ---------------- img (3CH) ----------------
                _, h_i, w_i = img.shape
                pad_h_i, pad_w_i = H_max - h_i, W_max - w_i
                img_padded = F.pad(img, (0, pad_w_i, 0, pad_h_i), value=0)

                # ---------------- img_ori (1CH) -------------
                if img_ori.ndim == 2:  # 先扩一维到 1×H×W
                    img_ori = img_ori.unsqueeze(0)
                _, h_o, w_o = img_ori.shape
                pad_h_o, pad_w_o = H_max - h_o, W_max - w_o
                img_ori_padded = F.pad(img_ori, (0, pad_w_o, 0, pad_h_o), value=0)
                img_ori_padded = img_ori_padded.squeeze()

                # ---------------- collect -------------------
                imgs.append(img_padded)
                img_oris.append(img_ori_padded)
                orig_sizes.append((h_i, w_i, h_o, w_o))

            return torch.stack(imgs), torch.stack(img_oris), orig_sizes

        combined_loader = DataLoader(
            combined_dataset,
            batch_size=256,
            num_workers=0,
            pin_memory=True,
            collate_fn=pad_collate
        )

        # ------------------------ 3. 模型推理 --------------------------
        self.rcfModel.eval()
        focused_tensors = rcf_predict_V2(  # ← 你已有的推理函数
            self.rcfModel,
            combined_loader,
            particle_sizes,  # 用于 rcf_predict_V2 拆分
            device=self.device
        )  # 返回 torch.Tensor 列表，每张大小 (1, H_max, W_max)

        # -------------------- 4. 剪裁回原始尺寸 ------------------------
        focused_particles = []
        idx = 0
        for size in particle_sizes:  # 按颗粒拆分
            best_img = focused_tensors[idx]  # 每颗粒只保留 1 张最聚焦
            idx += 1
            H_pad, W_pad = best_img.shape
            # 裁掉填充。因为每颗粒内部 img 尺寸相同，用第一张记录的尺寸即可
            h0, w0 = stacks[0][0].shape  # 原尺寸（同颗粒同尺寸）
            if isinstance(best_img, torch.Tensor):  # 兼容老版本返回 tensor 的情况
                best_img = best_img.squeeze().cpu().numpy()
                # 若已是 numpy，则什么都不用做

            focused_particles.append(best_img)

        # ------------------- 5. 结果组织 & 返回 ------------------------
        if get_position:
            return focused_particles, positions
        else:
            self.focusing = create_square_mosaic(focused_particles)
            for i, img in enumerate(focused_particles):
                self.focusing_each[str(i)] = img

    # ========================================================================
    # PCHIP 快速自聚焦方法
    # ========================================================================
    def AutoFocusing_PCHIP(self):
        _t0 = time.time()
        fast_focus = FastFocusPCHIP(
            hologram=self._hologram, config=self._config,
            rcf_model=(self.rcfModel if hasattr(self, 'rcfModel') else None),
            device=self.device, k_size=self.rcf_scale)
        image, optimal_z = fast_focus.run()

        self.focusing = image
        self.focusing_z = [optimal_z]
        self.focusing_each = {}
        self.focusing_sobolev = getattr(fast_focus, '_sobolev_image_full', None)
        self.focusing_rcf_edge = getattr(fast_focus, '_rcf_edge_map_full', None)
        self.focusing_score_curve = getattr(fast_focus, '_score_curve_image', None)
        print(f"[PCHIP-Time] AutoFocusing_PCHIP total: {time.time() - _t0:.3f}s")
        return image

    def AutoFocusing_PCHIP_GPU(self):
        try:
            _t0 = time.time()
            fast_focus = FastFocusPCHIP_GPU(
                hologram=self._hologram, config=self._config,
                rcf_model=(self.rcfModel if hasattr(self, 'rcfModel') else None),
                device=self.device, k_size=self.rcf_scale)
            image, optimal_z = fast_focus.run()

            self.focusing = image
            self.focusing_z = [optimal_z]
            self.focusing_each = {}
            self.focusing_sobolev = getattr(fast_focus, '_sobolev_image_full', None)
            self.focusing_rcf_edge = getattr(fast_focus, '_rcf_edge_map_full', None)
            self.focusing_score_curve = getattr(fast_focus, '_score_curve_image', None)
            print(f"[PCHIP-Time] AutoFocusing_PCHIP_GPU total: {time.time() - _t0:.3f}s")
            return image
        except ImportError:
            return self.AutoFocusing_PCHIP()

    # ========================================================================
    # Multi_PCHIP 多颗粒 PCHIP 自聚焦
    # ========================================================================
    def AutoFocusing_Multi_PCHIP(self):
        _t0 = time.time()
        focuser = MultiFocusPCHIP(self._hologram, self._config)
        focuser.run()
        self.focusing = focuser.focusing
        self.focusing_z = focuser.focusing_z
        self.focusing_xy = focuser.focusing_xy
        self.focusing_each = focuser.focusing_each
        self.focusing_sobolev = getattr(focuser, 'focusing_sobolev', None)
        self.focusing_each_sobolev = getattr(focuser, 'focusing_each_sobolev', {})
        if focuser.save_details and focuser._detail_counts:
            self.details_save_path = focuser.save_details_root
        print(f"[PCHIP-Time] AutoFocusing_Multi_PCHIP total: {time.time() - _t0:.3f}s")
        return self.focusing

    def AutoFocusing_Multi_PCHIP_GPU(self):
        try:
            _t0 = time.time()
            focuser = MultiFocusPCHIP_GPU(self._hologram, self._config)
            focuser.run()
            self.focusing = focuser.focusing
            self.focusing_z = focuser.focusing_z
            self.focusing_xy = focuser.focusing_xy
            self.focusing_each = focuser.focusing_each
            self.focusing_sobolev = getattr(focuser, 'focusing_sobolev', None)
            self.focusing_each_sobolev = getattr(focuser, 'focusing_each_sobolev', {})
            if focuser.save_details and focuser._detail_counts:
                self.details_save_path = focuser.save_details_root
            print(f"[PCHIP-Time] AutoFocusing_Multi_PCHIP_GPU total: {time.time() - _t0:.3f}s")
            return self.focusing
        except ImportError:
            return self.AutoFocusing_Multi_PCHIP()


def batch_Focusing(root=r'F:\lichenghao\data', method='AI_GPU'):
    # 指定使用的GPU
    import os
    gpu_id = 5
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    # 设置设备为指定GPU
    # device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device('cpu')
    # print(f"Using device: {device} (GPU {gpu_id})")
    CUDA_Available = (device.type == 'cuda')
    # print(CUDA_Available)

    yolo_pth = r'F:\dongjiayao\Pycharm\HoloLab\models\yolo_detection.pth'

    yolo_model = YOLO(input_shape=[640, 640],
                      phi='s',
                      model_path=yolo_pth,
                      cuda=CUDA_Available,
                      letterbox_image=True,
                      confidence=0.5,
                      nms_iou=0.3,
                      device=device)

    sub_roots = os.listdir(root)

    for sub_root in sub_roots:
        save_pth = os.path.join(root, sub_root, 'single_DJY_ASPP')
        if not os.path.exists(save_pth):
            os.makedirs(save_pth)

        hologram = MockData(data_path=os.path.join(root, sub_root))
        reconstruction_stack = hologram.holo.reconstruction  # 形状为(4096, 4508, num)

        # yolo_model外部传入，避免重复加载
        Focus = Focusing(reconstruction_stack, gpu_id=gpu_id, yoloModel=yolo_model, device=device)

        # start0 = time.time()
        gpu_result = Focus.run(method=method)

        idx = 0
        for img in gpu_result:
            idx += 1
            cv2.imwrite(os.path.join(save_pth, "{}.png".format(idx)), img)

        # cv2.imwrite(os.path.join(r'F:\dongjiayao\Data\HoloLab_testData\autofocus\output', "{}.png".format(idx)), gpu_result)

        # end0 = time.time()
        # print("GPU耗时：{:.2f}".format(end0 - start0))


def batch_Focusing_with_bar(config):
    # F:\lichenghao\data\2025.0429,9.2xSSC,PSDtry\2-nachangshi\chuli\5\chuli
    # F:\lichenghao\data\2025.0429,9.2xSSC,PSDtry\2-nachangshi\chuli\5again\150
    # F:\lichenghao\data\2025.0429,9.2xSSC,PSDtry\2-nachangshi\chuli\5\tmp
    from tqdm import tqdm

    # 指定使用的GPU
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = str(config.focusing['gpu_id'])
    # os.environ['CUDA_VISIBLE_DEVICES'] = "-1"

    # 设置设备为指定GPU
    device = torch.device(config.focusing['device'])
    # print(f"Using device: {device} (GPU {config.focusing['gpu_id']})")
    CUDA_Available = (device.type == 'cuda')

    # if True:
    #     # 强制设置设备为CPU
    #     device = torch.device('cpu')
    #     print(f"Using device: {device}")
    #     torch.backends.cudnn.enabled = False  # 禁用cuDNN

    root = config.focusing['batch_root']

    # 模型定义和加载
    yolo_model = YOLO(input_shape=[640, 640],
                      phi='s',
                      model_path=config.focusing['yolo_model_path'],
                      cuda=CUDA_Available,
                      letterbox_image=True,
                      confidence=0.5,
                      nms_iou=0.3,
                      device=device)
    rcf_model = load_selected_focus_model(config, device)

    sub_roots = [
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    ]

    # 新增：创建进度条
    progress_bar = tqdm(
        sub_roots,
        desc="Processing directories",
        unit="dir",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
    )

    for sub_root in progress_bar:  # 修改循环为使用进度条
        save_pth = os.path.join(root, sub_root, 'dof_result')
        if not os.path.exists(save_pth):
            os.makedirs(save_pth)

        progress_bar.set_postfix_str(f"Processing {sub_root}")

        # 定义数据和方法
        hologram = Hologram(config=HoloConfig())
        Focus = Focusing(hologram, config=config, yoloModel=yolo_model, rcfModel=rcf_model)

        # 根据文件路径读取保存的重建图
        data_path = os.path.join(root, sub_root, 'reconstruction')
        recons_files = os.listdir(data_path)
        reconstruction = {}
        idx = 0
        for recons_file in recons_files:
            idx += 1
            recons = cv2.imread(os.path.join(data_path, recons_file), 0)
            reconstruction[idx] = recons

        # 不从hologram类中读取，而是在这里外部赋值
        stack_list = [reconstruction[i] for i in reconstruction.keys()]
        # ★ 原分辨率 stack（融合用）
        stack_arr = np.stack(stack_list, axis=2).astype(np.float32)
        Focus.stack_full = stack_arr
        # ★ rcf_scale 下采样 stack（AI/RCF 用）
        scale = normalize_rcf_scale(config.focusing['rcf_scale'])
        h_full, w_full = stack_arr.shape[:2]
        h_small, w_small = scaled_shape(h_full, w_full, scale)
        Focus.stack = np.stack([
            cv2.resize(stack_arr[:, :, i], (w_small, h_small), interpolation=cv2.INTER_LINEAR)
            for i in range(stack_arr.shape[2])
        ], axis=2)
        Focus._full_h, Focus._full_w = h_full, w_full

        # 运行
        gpu_result = Focus.run()

        # TODO 如果返回单张图像
        cv2.imwrite(os.path.join(save_pth, f"GPU.png"), gpu_result)

    # 处理完成提示
    progress_bar.close()
    print("\nAll directories processed successfully!")


if __name__ == '__main__':
    print('Utils Focusing Module', end='\n\n')

    '''
        预定义一个全息，并加载模拟数据，用于测试，包括
        - 原始全息图
        - 预处理后的图
        - 重建完成的图
        - 聚焦完成的图
        - 波前和相位
    '''
    hologram = MockData()
    print(f'- Hologram Data loaded successfully: {hologram.data_path}')
