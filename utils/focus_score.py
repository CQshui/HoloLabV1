"""Shared particle focus-score metrics for regular Focusing and PCHIP.

The eigen / GoG / ToG implementations below are ported from the user's
reference scripts ``eig.py`` and ``GoG_ToG.py``.  They operate directly on
particle amplitude images (no edge model required), while the ``Edge`` scorer
retains the existing DLEP/RCF brightness-concentration score.
"""
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.utils_for_focusing.rcf.rcf_predict import calculate_brightness_concentration


SCORE_METHODS = ['Edge', 'Eigen', 'GoG', 'ToG']
DEFAULT_SCORE_METHOD = 'Edge'

# Fixed input shapes for Edge scoring.  With CUDA these shapes are prewarmed
# once, so a new particle/crop size no longer triggers a slow shape-specific
# cuDNN initialization or CUDA Graph capture on the first PCHIP evaluation.
EDGE_SHAPE_BUCKETS = (64, 96, 128, 160, 192, 224, 256, 288, 320, 360)


def get_edge_bucket_shapes(limit: int = 0) -> Tuple[int, ...]:
    """Return bucket sizes, optionally capped for faster/lower-accuracy scoring."""
    try:
        cap = int(limit or 0)
    except (TypeError, ValueError):
        cap = 0
    if cap <= 0:
        return EDGE_SHAPE_BUCKETS
    filtered = tuple(size for size in EDGE_SHAPE_BUCKETS if size <= cap)
    return filtered if filtered else (EDGE_SHAPE_BUCKETS[0],)

_SCORE_ALIASES = {
    'edge': 'Edge',
    'rcf': 'Edge',
    'dlep': 'Edge',
    'eigen': 'Eigen',
    'eig': 'Eigen',
    'gog': 'GoG',
    'tog': 'ToG',
}

# Legacy fast_focus.metric values that were never wired into scoring.
_LEGACY_METRICS = {
    'variance', 'gradient', 'laplacian', 'tenengrad', 'energy', 'brenner',
}


def normalize_score_method(method: Optional[str],
                           default: str = DEFAULT_SCORE_METHOD) -> str:
    """Normalize a score method name; unknown/legacy values fall back to Edge."""
    if method is None:
        return default
    key = str(method).strip().lower()
    if key in _LEGACY_METRICS:
        return default
    return _SCORE_ALIASES.get(key, default)


def _as_2d_float_tensor(amplitude, device: Optional[torch.device] = None) -> torch.Tensor:
    """Convert a grayscale amplitude image to a 2-D float tensor on device."""
    if isinstance(amplitude, torch.Tensor):
        tensor = amplitude.detach()
        if tensor.is_complex():
            tensor = tensor.abs()
        tensor = tensor.to(device=device, dtype=torch.float32)
    else:
        array = np.asarray(amplitude)
        if np.iscomplexobj(array):
            array = np.abs(array)
        array = array.astype(np.float32, copy=False)
        if array.ndim == 3 and array.shape[-1] in (3, 4):
            array = array[..., :3].mean(axis=-1)
        tensor = torch.as_tensor(array, device=device, dtype=torch.float32)

    while tensor.dim() > 2:
        if tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        elif tensor.shape[-1] in (3, 4):
            tensor = tensor[..., :3].mean(dim=-1)
        elif tensor.shape[0] in (3, 4):
            tensor = tensor[:3].mean(dim=0)
        else:
            tensor = tensor.squeeze(0)

    if tensor.dim() != 2:
        raise ValueError(f"Expected a 2-D amplitude image, got shape {tuple(tensor.shape)}")
    return tensor


def _default_device(device) -> torch.device:
    if device is None:
        return torch.device('cpu')
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


# ---------------------------------------------------------------------------
# Eigen focus metric (ported from eig.py)
# ---------------------------------------------------------------------------
def eigenvalue_focus_metric(amplitude, k_percent: float = 0.01,
                            device=None) -> float:
    """Eigenvalue focus score computed directly from an amplitude image.

    Matches ``eig.py::eigenvalue_focus_metric`` for a 2-D image.
    """
    tensor = _as_2d_float_tensor(amplitude, _default_device(device))
    rows, _cols = tensor.shape

    energy = torch.sqrt(torch.sum(tensor ** 2))
    if float(energy.detach().cpu().item()) == 0.0:
        return 0.0

    a_bar = tensor / energy
    a_centered = a_bar - torch.mean(a_bar)
    singular_values = torch.linalg.svdvals(a_centered)
    eigenvalues = singular_values ** 2 / max(rows - 1, 1)
    eigenvalues, _ = torch.sort(eigenvalues)

    k = int(k_percent * rows)
    keep = max(rows - k, 0)
    value = torch.sum(eigenvalues[:keep])
    return float(value.detach().cpu().item())


# ---------------------------------------------------------------------------
# GoG / ToG focus metrics (ported from GoG_ToG.py)
# ---------------------------------------------------------------------------
class _ToGGoGCalculator:
    """Gradient-based focus metrics: ToG and GoG.

    Follows ``GoG_ToG.py::ToGGoGAutoFocus`` with the wrapper defaults
    (``gaussian_sigma=1.0``, 5x5 Gaussian kernel, Sobel gradient).
    """
    def __init__(self, device: torch.device, gaussian_sigma: float = 1.0):
        self.device = device
        self.gaussian_sigma = float(gaussian_sigma)
        self._gaussian_kernel = self._make_gaussian_kernel()
        self._sobel_x, self._sobel_y = self._make_sobel_kernels()

    def _make_gaussian_kernel(self, kernel_size: int = 5) -> torch.Tensor:
        axis = torch.arange(kernel_size, dtype=torch.float32, device=self.device)
        axis = axis - kernel_size // 2
        xx, yy = torch.meshgrid(axis, axis, indexing='ij')
        kernel = torch.exp(
            -(xx ** 2 + yy ** 2) / (2 * self.gaussian_sigma * self.gaussian_sigma)
        )
        kernel = kernel / kernel.sum()
        return kernel.reshape(1, 1, kernel_size, kernel_size)

    def _make_sobel_kernels(self) -> Tuple[torch.Tensor, torch.Tensor]:
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            dtype=torch.float32, device=self.device,
        ).reshape(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            dtype=torch.float32, device=self.device,
        ).reshape(1, 1, 3, 3)
        return sobel_x, sobel_y

    def gradient_map(self, amplitude) -> torch.Tensor:
        image = _as_2d_float_tensor(amplitude, self.device).abs()
        mean = image.mean()
        std = image.std()
        image = (image - mean) / (std + 1e-8)
        smoothed = F.conv2d(image[None, None], self._gaussian_kernel, padding=2)[0, 0]
        gx = F.conv2d(smoothed[None, None], self._sobel_x, padding=1)
        gy = F.conv2d(smoothed[None, None], self._sobel_y, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)[0, 0]

    @staticmethod
    def tog(grad: torch.Tensor) -> float:
        mean = grad.mean()
        std = grad.std()
        value = std / (mean + 1e-12)
        return float(value.detach().cpu().item())

    def gog(self, grad: torch.Tensor) -> float:
        values = grad.reshape(-1)
        values = values[values >= 0]
        if values.numel() == 0:
            return 0.0
        values, _ = torch.sort(values)
        n = values.numel()
        index = torch.arange(1, n + 1, device=self.device, dtype=torch.float32)
        numerator = ((2 * index - n - 1) * values).sum()
        denominator = n * values.sum() + 1e-12
        value = numerator / denominator
        return float(value.detach().cpu().item())


_GRADIENT_METRIC_CACHE = {}


def _get_gradient_calculator(device: torch.device, gaussian_sigma: float) -> _ToGGoGCalculator:
    key = (str(device), float(gaussian_sigma))
    calculator = _GRADIENT_METRIC_CACHE.get(key)
    if calculator is None:
        calculator = _ToGGoGCalculator(device=device, gaussian_sigma=gaussian_sigma)
        _GRADIENT_METRIC_CACHE[key] = calculator
    return calculator


def calculate_gog(amplitude, device=None, gaussian_sigma: float = 1.0) -> float:
    dev = _default_device(device)
    calculator = _get_gradient_calculator(dev, gaussian_sigma)
    return calculator.gog(calculator.gradient_map(amplitude))


def calculate_tog(amplitude, device=None, gaussian_sigma: float = 1.0) -> float:
    dev = _default_device(device)
    calculator = _get_gradient_calculator(dev, gaussian_sigma)
    return calculator.tog(calculator.gradient_map(amplitude))


def calculate_direct_focus_score(method: str, amplitude, device=None,
                                 eigen_k_percent: float = 0.01,
                                 gaussian_sigma: float = 1.0) -> float:
    """Calculate Eigen / GoG / ToG score directly from an amplitude image."""
    method = normalize_score_method(method)
    if method == 'Eigen':
        return eigenvalue_focus_metric(amplitude, k_percent=eigen_k_percent, device=device)
    if method == 'GoG':
        return calculate_gog(amplitude, device=device, gaussian_sigma=gaussian_sigma)
    if method == 'ToG':
        return calculate_tog(amplitude, device=device, gaussian_sigma=gaussian_sigma)
    raise ValueError(f"{method} is not a direct amplitude focus metric")


# ---------------------------------------------------------------------------
# Shared scorer used by regular Focusing, single PCHIP and Multi PCHIP
# ---------------------------------------------------------------------------
class ParticleFocusScorer:
    """Unified focus scorer for particle amplitude images.

    ``method='Edge'`` uses the selected DLEP/RCF edge model plus brightness
    concentration (legacy behaviour).  ``Eigen`` / ``GoG`` / ``ToG`` act
    directly on the amplitude image and do not require an edge model.
    """
    def __init__(self, method: str = DEFAULT_SCORE_METHOD, device=None,
                 edge_model=None, eigen_k_percent: float = 0.01,
                 gaussian_sigma: float = 1.0,
                 bucket_shapes: Optional[Sequence[int]] = None):
        self.method = normalize_score_method(method)
        self.device = _default_device(device)
        self.edge_model = edge_model
        self.eigen_k_percent = float(eigen_k_percent)
        self.gaussian_sigma = float(gaussian_sigma)
        self.timing = False
        if bucket_shapes:
            cleaned = sorted({int(size) for size in bucket_shapes if int(size) > 0})
            self.bucket_shapes = tuple(cleaned)
        else:
            self.bucket_shapes = ()
        self._async_slots = []

        if self.method == 'Edge':
            if self.edge_model is None:
                raise ValueError("Edge focus score requires an edge model")
            self.edge_model.to(self.device)
            self.edge_model.eval()

    _BGR_MEAN = np.array((104.00698793, 116.66876762, 122.67891434), dtype=np.float64)

    @property
    def uses_edge_model(self) -> bool:
        return self.method == 'Edge'

    @staticmethod
    def _to_grayscale_array(image) -> np.ndarray:
        if isinstance(image, torch.Tensor):
            array = image.detach().cpu().numpy()
        else:
            array = np.asarray(image)
        if np.iscomplexobj(array):
            array = np.abs(array)
        array = array.astype(np.float32, copy=False)
        while array.ndim > 2:
            if array.shape[0] == 1:
                array = array.squeeze(0)
            elif array.shape[-1] in (3, 4):
                array = array[..., :3].mean(axis=-1)
            elif array.shape[0] in (3, 4):
                array = array[:3].mean(axis=0)
            else:
                array = array.squeeze(0)
        if array.ndim != 2:
            raise ValueError(f"Expected grayscale image, got shape {array.shape}")
        return array

    @staticmethod
    def _normalize_to_uint8(array: np.ndarray) -> np.ndarray:
        values = np.abs(array).astype(np.float32, copy=False)
        vmin = float(values.min())
        vmax = float(values.max())
        if vmax > vmin:
            np.subtract(values, vmin, out=values)
            np.divide(values, vmax - vmin, out=values)
        elif vmax > 0:
            np.divide(values, vmax, out=values)
        else:
            values.fill(0.0)
        np.multiply(values, 255.0, out=values)
        np.clip(values, 0.0, 255.0, out=values)
        return values.astype(np.uint8)

    def _select_bucket_size(self, height: int, width: int) -> Optional[int]:
        if not self.bucket_shapes:
            return None
        longest = max(int(height), int(width))
        return min(self.bucket_shapes, key=lambda size: abs(size - longest))

    @staticmethod
    def _letterbox_reflect(image: np.ndarray, target_size: int):
        """Resize into a square bucket without distortion and reflect-pad."""
        height, width = image.shape[:2]
        if height == target_size and width == target_size:
            return image, None

        scale = float(target_size) / float(max(height, width))
        content_h = max(1, min(target_size, int(round(height * scale))))
        content_w = max(1, min(target_size, int(round(width * scale))))
        if content_h == height and content_w == width:
            resized = image
        else:
            interpolation = (
                cv2.INTER_AREA
                if max(height, width) >= int(target_size * 1.25)
                else cv2.INTER_LINEAR
            )
            resized = cv2.resize(
                image, (content_w, content_h), interpolation=interpolation
            )

        pad_y = target_size - content_h
        pad_x = target_size - content_w
        top = pad_y // 2
        bottom = pad_y - top
        left = pad_x // 2
        right = pad_x - left
        if pad_y or pad_x:
            if (max(top, bottom) < resized.shape[0]
                    and max(left, right) < resized.shape[1]):
                padded = cv2.copyMakeBorder(
                    resized, top, bottom, left, right,
                    cv2.BORDER_REFLECT_101,
                )
            else:
                try:
                    padded = np.pad(
                        resized,
                        ((top, bottom), (left, right)),
                        mode='reflect',
                    )
                except ValueError:
                    padded = np.pad(
                        resized,
                        ((top, bottom), (left, right)),
                        mode='edge',
                    )
        else:
            padded = resized

        geometry = {
            'original_h': int(height),
            'original_w': int(width),
            'content_h': int(content_h),
            'content_w': int(content_w),
            'top': int(top),
            'left': int(left),
        }
        return np.ascontiguousarray(padded), geometry

    @staticmethod
    def _restore_edge_to_original(edge_uint8: np.ndarray,
                                  geometry: Optional[dict]) -> np.ndarray:
        if geometry is None:
            return edge_uint8
        top = geometry['top']
        left = geometry['left']
        content_h = geometry['content_h']
        content_w = geometry['content_w']
        original_h = geometry['original_h']
        original_w = geometry['original_w']
        content = edge_uint8[top:top + content_h, left:left + content_w]
        if content.shape[:2] != (original_h, original_w):
            content = cv2.resize(
                content, (original_w, original_h), interpolation=cv2.INTER_LINEAR
            )
        return np.ascontiguousarray(content)

    def _prepare_edge_gray(self, image, normalize_to_uint8: bool = True,
                           quantize: bool = True,
                           apply_bucket: bool = True):
        array = self._to_grayscale_array(image)
        if normalize_to_uint8:
            img_gray = self._normalize_to_uint8(array)
        elif quantize:
            img_gray = np.clip(array, 0, 255).astype(np.uint8)
        else:
            img_gray = array.astype(np.float32, copy=False)

        geometry = None
        if apply_bucket and self.bucket_shapes:
            target_size = self._select_bucket_size(*img_gray.shape[:2])
            img_gray, geometry = self._letterbox_reflect(img_gray, target_size)
        return img_gray, geometry

    def _fill_edge_bgr(self, img_gray: np.ndarray,
                       out: np.ndarray) -> np.ndarray:
        gray_f64 = img_gray.astype(np.float64)
        for channel, mean in enumerate(self._BGR_MEAN):
            np.subtract(gray_f64, mean, out=out[channel], casting='unsafe')
        return out

    def _prepare_edge_input(self, image, normalize_to_uint8: bool = True,
                            quantize: bool = True,
                            apply_bucket: bool = True):
        img_gray, geometry = self._prepare_edge_gray(
            image,
            normalize_to_uint8=normalize_to_uint8,
            quantize=quantize,
            apply_bucket=apply_bucket,
        )
        gray_f = img_gray.astype(np.float32, copy=False)
        img_bgr = np.empty(
            (3, gray_f.shape[0], gray_f.shape[1]), dtype=np.float32
        )
        self._fill_edge_bgr(gray_f, img_bgr)
        tensor = torch.from_numpy(img_bgr).unsqueeze(0).to(self.device)
        return tensor, geometry

    def _prepare_edge_tensor(self, image, normalize_to_uint8: bool = True,
                             quantize: bool = True,
                             apply_bucket: bool = True) -> torch.Tensor:
        tensor, _ = self._prepare_edge_input(
            image,
            normalize_to_uint8=normalize_to_uint8,
            quantize=quantize,
            apply_bucket=apply_bucket,
        )
        return tensor

    def _forward_edge_last(self, img_tensor: torch.Tensor,
                           allow_cuda_graph: bool = True) -> torch.Tensor:
        runner = self._get_edge_cuda_graph(img_tensor) if allow_cuda_graph else None
        if runner is not None:
            graph, static_input, static_output = runner
            with torch.cuda.device(img_tensor.device):
                static_input.copy_(img_tensor)
                graph.replay()
            return static_output
        return self._edge_model_last(img_tensor)

    def _edge_model_last(self, img_tensor: torch.Tensor) -> torch.Tensor:
        forward_last = getattr(self.edge_model, "forward_last", None)
        if callable(forward_last):
            return forward_last(img_tensor)
        results = self.edge_model(img_tensor)
        if isinstance(results, (list, tuple)):
            return results[-1]
        return results

    _CUDA_GRAPH_CACHE_ATTR = "_hololab_edge_cuda_graph_cache"
    _CUDA_GRAPH_MIN_CALLS = 2
    _CUDA_GRAPH_MAX_ENTRIES = 32
    _CUDA_GRAPH_STALE_SECONDS = 0.25

    def _get_edge_cuda_graph(self, img_tensor: torch.Tensor):
        """Return a cached CUDA graph runner for a fixed batch-1 input shape.

        The edge model is reused across PCHIP runs, so graphs are attached to
        the model object and reused on subsequent runs. Any unsupported case
        silently falls back to normal eager inference.
        """
        if (self.device.type != 'cuda' or img_tensor.device.type != 'cuda'
                or img_tensor.shape[0] != 1):
            return None
        if not getattr(self.edge_model, "CUDA_GRAPH_SAFE", False):
            return None

        try:
            cache = getattr(self.edge_model, self._CUDA_GRAPH_CACHE_ATTR)
        except AttributeError:
            cache = {}
            try:
                setattr(self.edge_model, self._CUDA_GRAPH_CACHE_ATTR, cache)
            except Exception:
                return None

        key = (tuple(img_tensor.shape), img_tensor.dtype, img_tensor.device.index)
        entry = cache.get(key)
        if entry is None:
            if len(cache) >= self._CUDA_GRAPH_MAX_ENTRIES:
                now = time.monotonic()
                stale_key = None
                stale_used = None
                for old_key, old_entry in cache.items():
                    if old_entry.get("disabled", False):
                        stale_key = old_key
                        break
                    old_used = old_entry.get("last_used", 0.0)
                    if now - old_used >= self._CUDA_GRAPH_STALE_SECONDS:
                        if stale_used is None or old_used < stale_used:
                            stale_key = old_key
                            stale_used = old_used
                if stale_key is None:
                    return None
                cache.pop(stale_key, None)
            now = time.monotonic()
            entry = {
                "calls": 0,
                "runner": None,
                "disabled": False,
                "last_used": now,
            }
            cache[key] = entry
        elif entry.get("disabled", False) or entry.get("runner") is not None:
            entry["last_used"] = time.monotonic()
            return entry.get("runner")
        else:
            entry["last_used"] = time.monotonic()
        entry["calls"] = entry.get("calls", 0) + 1
        if entry["calls"] < self._CUDA_GRAPH_MIN_CALLS:
            return None

        t_capture = time.perf_counter() if self.timing else None
        try:
            with torch.cuda.device(img_tensor.device):
                entry["runner"] = self._capture_edge_cuda_graph(img_tensor)
        except Exception as exc:
            entry["disabled"] = True
            if self.timing:
                print(
                    f"[PCHIP-Time] CUDA graph unavailable for "
                    f"{tuple(img_tensor.shape)}, fallback to eager: {exc}"
                )
        else:
            if self.timing and t_capture is not None:
                print(
                    f"[PCHIP-Time] CUDA graph captured "
                    f"shape={tuple(img_tensor.shape)} "
                    f"in {(time.perf_counter() - t_capture) * 1000:.1f}ms"
                )
        return entry.get("runner")

    def _capture_edge_cuda_graph(self, img_tensor: torch.Tensor):
        device = img_tensor.device
        static_input = img_tensor.detach().clone()
        capture_stream = torch.cuda.Stream(device=device)
        current_stream = torch.cuda.current_stream(device=device)
        capture_stream.wait_stream(current_stream)
        with torch.cuda.stream(capture_stream):
            with torch.inference_mode():
                for _ in range(2):
                    self._edge_model_last(static_input)
        current_stream.wait_stream(capture_stream)
        torch.cuda.synchronize(device)

        # Capture directly without torch.cuda.graph() context: its enter()
        # calls gc.collect() + empty_cache(), costing ~60ms per shape.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture_stream):
            with torch.inference_mode():
                graph.capture_begin()
                try:
                    static_output = self._edge_model_last(static_input)
                except Exception:
                    graph.capture_end()
                    raise
                graph.capture_end()
        current_stream.wait_stream(capture_stream)
        torch.cuda.synchronize(device)
        return graph, static_input, static_output.detach()

    def prewarm_edge_shapes(self, batch_sizes: Sequence[int] = (1,)) -> int:
        """Warm/capture the configured edge input shapes once per model.

        The warmed-shape marker lives on the shared model instance, so opening
        a new image or creating a new PCHIP worker does not repeat this cost.
        """
        if self.method != 'Edge' or not self.bucket_shapes:
            return 0
        if self.device.type != 'cuda' or self.edge_model is None:
            return 0

        attr = '_hololab_edge_prewarmed_shapes'
        try:
            warmed = set(getattr(self.edge_model, attr))
        except AttributeError:
            warmed = set()
            try:
                setattr(self.edge_model, attr, warmed)
            except Exception:
                pass

        device_index = torch.cuda.current_device()
        warmed_count = 0
        for batch_size in batch_sizes:
            batch_size = int(batch_size)
            if batch_size <= 0:
                continue
            for size in self.bucket_shapes:
                key = (batch_size, int(size), device_index)
                if key in warmed:
                    continue
                dummy = torch.zeros(
                    (batch_size, 3, size, size),
                    device=self.device,
                    dtype=torch.float32,
                )
                with torch.inference_mode():
                    if getattr(self.edge_model, 'CUDA_GRAPH_SAFE', False):
                        # First call warms cuDNN; second captures the CUDA Graph.
                        self._forward_edge_last(dummy)
                        self._forward_edge_last(dummy)
                    else:
                        self._edge_model_last(dummy)
                        self._edge_model_last(dummy)
                if self.device.type == 'cuda':
                    torch.cuda.synchronize(self.device)
                warmed.add(key)
                warmed_count += 1

        # Keep the model-side set in sync even if setattr previously failed.
        try:
            setattr(self.edge_model, attr, warmed)
        except Exception:
            pass
        return warmed_count

    def get_ready_bucket_shapes(self) -> Tuple[int, ...]:
        """Return bucket sizes that actually have a usable CUDA Graph."""
        if not self.bucket_shapes:
            return ()
        if (self.device.type != 'cuda'
                or not getattr(self.edge_model, 'CUDA_GRAPH_SAFE', False)):
            return self.bucket_shapes
        cache = getattr(self.edge_model, self._CUDA_GRAPH_CACHE_ATTR, {}) or {}
        device_index = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        ready = []
        for size in self.bucket_shapes:
            key = ((1, 3, int(size), int(size)), torch.float32, device_index)
            entry = cache.get(key)
            if entry is not None and entry.get('runner') is not None:
                ready.append(int(size))
        return tuple(ready)

    def _edge_from_tensor(self, img_tensor: torch.Tensor,
                          allow_cuda_graph: bool = True
                          ) -> Tuple[float, np.ndarray]:
        with torch.inference_mode():
            edge_map = torch.squeeze(
                self._forward_edge_last(
                    img_tensor, allow_cuda_graph=allow_cuda_graph
                ).detach()
            ).cpu().numpy()
        edge_uint8 = np.clip(edge_map * 255.0, 0, 255).astype(np.uint8)
        score = calculate_brightness_concentration(edge_uint8)
        return float(score), edge_uint8

    def score(self, amplitude) -> float:
        """Return the focus score for one particle amplitude image."""
        if self.method == 'Edge':
            score, _ = self.score_with_edge(amplitude)
            return score
        return calculate_direct_focus_score(
            self.method,
            amplitude,
            device=self.device,
            eigen_k_percent=self.eigen_k_percent,
            gaussian_sigma=self.gaussian_sigma,
        )

    def score_with_edge(self, amplitude, normalize_to_uint8: bool = True
                        ) -> Tuple[float, Optional[np.ndarray]]:
        """Return ``(score, edge_uint8)``; edge is None for direct metrics."""
        if self.method != 'Edge':
            return self.score(amplitude), None
        if self.timing:
            t_prep_start = time.time()
        tensor, geometry = self._prepare_edge_input(
            amplitude, normalize_to_uint8=normalize_to_uint8
        )
        if self.timing:
            t_prep = time.time() - t_prep_start
            t_fwd_start = time.time()
            score, edge = self._edge_from_tensor(tensor)
            t_fwd = time.time() - t_fwd_start
            edge = self._restore_edge_to_original(edge, geometry)
            print(
                f"[PCHIP-Time] scorer: prep={t_prep * 1000:6.1f}ms "
                f"| forward={t_fwd * 1000:6.1f}ms"
            )
            return score, edge
        score, edge = self._edge_from_tensor(tensor)
        return score, self._restore_edge_to_original(edge, geometry)

    def edge_map(self, amplitude, normalize_to_uint8: bool = True) -> np.ndarray:
        """Run only the edge model for visualisation (requires Edge model)."""
        if self.edge_model is None:
            raise ValueError("edge_map requires an edge model")
        self.edge_model.to(self.device)
        self.edge_model.eval()
        tensor, geometry = self._prepare_edge_input(
            amplitude, normalize_to_uint8=normalize_to_uint8
        )
        _, edge_uint8 = self._edge_from_tensor(tensor, allow_cuda_graph=False)
        return self._restore_edge_to_original(edge_uint8, geometry)

    def _get_ready_edge_runner(self, bucket_size: int):
        cache = getattr(self.edge_model, self._CUDA_GRAPH_CACHE_ATTR, None)
        if not cache:
            return None
        device_index = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        key = (
            (1, 3, int(bucket_size), int(bucket_size)),
            torch.float32,
            device_index,
        )
        entry = cache.get(key)
        if not entry:
            return None
        return entry.get("runner")

    def _can_use_async_edge_batch(self) -> bool:
        if self.method != 'Edge' or self.device.type != 'cuda':
            return False
        if not self.bucket_shapes:
            return False
        if not getattr(self.edge_model, 'CUDA_GRAPH_SAFE', False):
            return False
        ready = set(self.get_ready_bucket_shapes())
        return all(int(size) in ready for size in self.bucket_shapes)

    def _ensure_async_slots(self, count: int):
        if len(self._async_slots) >= count:
            return
        max_bucket = max(int(size) for size in self.bucket_shapes)
        capacity = max(1, 4 * max_bucket * max_bucket)
        while len(self._async_slots) < count:
            with torch.cuda.device(self.device):
                buffer = torch.empty(
                    capacity, dtype=torch.float32, pin_memory=True
                )
                event = torch.cuda.Event()
            self._async_slots.append((buffer, event))

    def _consume_async_edge_item(self, item, scores, edges):
        idx, event, buffer, out_shape, geometry = item
        if not event.query():
            event.synchronize()
        out_numel = int(np.prod(out_shape))
        arr = np.squeeze(buffer[:out_numel].view(out_shape).numpy())
        edge_uint8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        scores[idx] = float(calculate_brightness_concentration(edge_uint8))
        if edges is not None:
            edges[idx] = self._restore_edge_to_original(edge_uint8, geometry)

    def _score_edge_batch_async(self, images, normalize_to_uint8: bool,
                                quantize: bool, return_edge: bool):
        n = len(images)
        scores: List[float] = [0.0] * n
        edges = [None] * n if return_edge else None
        self._ensure_async_slots(n)
        pending = []
        timing = self.timing
        t_start = time.perf_counter() if timing else None
        prep_total = 0.0

        with torch.inference_mode():
            with torch.cuda.device(self.device):
                for idx, image in enumerate(images):
                    t_prep = time.perf_counter() if timing else None
                    img_gray, geometry = self._prepare_edge_gray(
                        image,
                        normalize_to_uint8=normalize_to_uint8,
                        quantize=quantize,
                        apply_bucket=True,
                    )
                    size = int(img_gray.shape[0])
                    runner = self._get_ready_edge_runner(size)
                    if runner is None:
                        raise RuntimeError(
                            f"No prewarmed CUDA Graph runner for bucket {size}"
                        )
                    graph, static_input, static_output = runner
                    out_shape = tuple(int(dim) for dim in static_output.shape)
                    out_numel = int(static_output.numel())
                    buffer, event = self._async_slots[idx]
                    in_numel = 3 * size * size
                    if buffer.numel() < max(in_numel, out_numel):
                        raise RuntimeError(
                            f"Pinned staging buffer too small: "
                            f"need {max(in_numel, out_numel)}, got {buffer.numel()}"
                        )

                    host_bgr = buffer[:in_numel].view(3, size, size)
                    self._fill_edge_bgr(img_gray, host_bgr.numpy())
                    if timing:
                        prep_total += time.perf_counter() - t_prep
                    static_input.copy_(host_bgr.unsqueeze(0), non_blocking=True)
                    graph.replay()
                    buffer[:out_numel].view_as(static_output).copy_(
                        static_output, non_blocking=True
                    )
                    event.record(torch.cuda.current_stream(self.device))
                    pending.append((idx, event, buffer, out_shape, geometry))

                    still_pending = []
                    for item in pending[:-1]:
                        if item[1].query():
                            self._consume_async_edge_item(item, scores, edges)
                        else:
                            still_pending.append(item)
                    pending = still_pending + [pending[-1]]

        for item in pending:
            self._consume_async_edge_item(item, scores, edges)

        if timing and t_start is not None:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            print(
                f"[PCHIP-Time] scorer-batch: n={n} "
                f"prep={prep_total * 1000.0:6.1f}ms "
                f"| total={elapsed_ms:6.1f}ms"
            )
        if return_edge:
            return scores, edges
        return scores

    def score_batch(self, images: Sequence, normalize_to_uint8: bool = True,
                    quantize: bool = True, batch_size: int = 64,
                    return_edge: bool = False):
        """Score a sequence of images; optionally return restored edge maps."""
        if self.method != 'Edge':
            scores = [self.score(image) for image in images]
            if return_edge:
                return scores, [None] * len(scores)
            return scores

        images = list(images)
        if not images:
            return ([], []) if return_edge else []

        if self._can_use_async_edge_batch():
            chunk_size = max(1, int(batch_size))
            all_scores: List[float] = []
            all_edges = [] if return_edge else None
            for start in range(0, len(images), chunk_size):
                chunk = images[start:start + chunk_size]
                if return_edge:
                    chunk_scores, chunk_edges = self._score_edge_batch_async(
                        chunk,
                        normalize_to_uint8=normalize_to_uint8,
                        quantize=quantize,
                        return_edge=True,
                    )
                    all_scores.extend(chunk_scores)
                    all_edges.extend(chunk_edges)
                else:
                    chunk_scores = self._score_edge_batch_async(
                        chunk,
                        normalize_to_uint8=normalize_to_uint8,
                        quantize=quantize,
                        return_edge=False,
                    )
                    all_scores.extend(chunk_scores)
            if return_edge:
                return all_scores, all_edges
            return all_scores

        if return_edge:
            scores = []
            edges = []
            for image in images:
                score, edge = self.score_with_edge(
                    image, normalize_to_uint8=normalize_to_uint8
                )
                scores.append(score)
                edges.append(edge)
            return scores, edges

        # Fallback for CPU or models without CUDA Graph support.
        batch_size = max(1, int(batch_size))
        scores = [0.0] * len(images)
        buckets = {}
        for idx, image in enumerate(images):
            tensor = self._prepare_edge_tensor(
                image, normalize_to_uint8=normalize_to_uint8, quantize=quantize
            )
            key = tuple(tensor.shape)
            buckets.setdefault(key, []).append((idx, tensor))

        for items in buckets.values():
            for start in range(0, len(items), batch_size):
                chunk = items[start:start + batch_size]
                batch = torch.cat([tensor for _, tensor in chunk], dim=0).to(self.device)
                with torch.inference_mode():
                    last = self._forward_edge_last(batch).detach().cpu().numpy()
                for j, (idx, _) in enumerate(chunk):
                    result = last[j][0] if last[j].ndim == 3 else last[j]
                    edge_uint8 = np.clip(result * 255.0, 0, 255).astype(np.uint8)
                    scores[idx] = float(calculate_brightness_concentration(edge_uint8))
        return scores


def select_best_index(scores: Sequence[float]) -> int:
    """Return the index of the highest focus score (first on ties)."""
    if not scores:
        raise ValueError("Cannot select best focus from an empty score sequence")
    return int(np.argmax(np.asarray(scores, dtype=np.float64)))
