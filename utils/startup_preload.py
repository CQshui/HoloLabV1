"""Warm up CUDA, FFT plans and focus models during application startup.

The heavy work is intentionally executed from the processor's worker thread,
not from ``MainWindow.__init__``.  This keeps the GUI responsive while moving
one-time CUDA/cuDNN/cuFFT/model initialization out of the first image action.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

from utils.focus_score import (
    ParticleFocusScorer,
    get_edge_bucket_shapes,
    normalize_score_method,
)
from utils.fft_scale import (
    GPU_BATCH_COMPLEX_ELEMENTS,
    normalize_rcf_scale,
    scaled_shape,
)
from utils.utils_for_focusing.rcf.models.model_loader import (
    get_selected_focus_model,
    load_selected_focus_model,
    resolve_focus_model_path,
)
from utils.utils_for_focusing.yoloV8.yolo import YOLO


ProgressCallback = Optional[Callable[[str], None]]


def _notify(progress: ProgressCallback, message: str) -> None:
    print(message)
    if progress is not None:
        try:
            progress(message)
        except Exception:
            pass


def _positive_int(value) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _configured_image_shape(config) -> Optional[Tuple[int, int]]:
    """Return the saved image (height, width) if it is already known."""
    image_info = getattr(config, "image_info", {}) or {}
    height = _positive_int(image_info.get("pixel_num_x"))
    width = _positive_int(image_info.get("pixel_num_y"))
    if height is not None and width is not None:
        return height, width
    return None


def _effective_pchip_method(config) -> str:
    method = str(
        (getattr(config, "fast_focus", {}) or {}).get("method", "PCHIP_GPU")
    ).strip()
    save_details = bool(
        (getattr(config, "fast_focus_multi", {}) or {}).get("save_details", False)
    )
    if save_details and method in ("PCHIP", "PCHIP_GPU"):
        return "Multi_PCHIP_GPU" if method == "PCHIP_GPU" else "Multi_PCHIP"
    return method


def _resolve_work(config) -> Dict[str, object]:
    focusing = getattr(config, "focusing", {}) or {}
    fast_focus = getattr(config, "fast_focus", {}) or {}

    focus_method = str(focusing.get("method", "")).strip()
    pchip_method = _effective_pchip_method(config)
    focus_score = normalize_score_method(
        focusing.get("score_method", "Edge")
    )
    pchip_score = normalize_score_method(
        fast_focus.get("metric", focusing.get("score_method", "Edge"))
    )

    focus_uses_ai = focus_method in ("AI", "AI_Wavelet", "AI_Gradient")
    pchip_uses_multi = pchip_method in ("Multi_PCHIP", "Multi_PCHIP_GPU")
    pchip_uses_single = pchip_method in ("PCHIP", "PCHIP_GPU")
    pchip_save_details = bool(
        (getattr(config, "fast_focus_multi", {}) or {}).get("save_details", False)
    )
    needs_yolo = focus_uses_ai or pchip_uses_multi
    needs_edge = (
        (focus_uses_ai and focus_score == "Edge")
        or ((pchip_uses_multi or pchip_uses_single) and pchip_score == "Edge")
        or (pchip_save_details and (pchip_uses_multi or pchip_uses_single))
    )

    focus_device = torch.device(
        str(focusing.get("device", "cpu"))
        if torch.cuda.is_available() or str(focusing.get("device", "cpu")) == "cpu"
        else "cpu"
    )
    if pchip_uses_multi or pchip_uses_single:
        pchip_device = torch.device(
            "cuda"
            if pchip_method.endswith("_GPU") and torch.cuda.is_available()
            else "cpu"
        )
        model_device = pchip_device
    else:
        pchip_device = focus_device
        model_device = focus_device

    return {
        "focus_method": focus_method,
        "pchip_method": pchip_method,
        "focus_uses_ai": focus_uses_ai,
        "pchip_uses_multi": pchip_uses_multi,
        "pchip_uses_single": pchip_uses_single,
        "needs_yolo": needs_yolo,
        "needs_edge": needs_edge,
        "focus_device": focus_device,
        "pchip_device": pchip_device,
        "model_device": model_device,
        "initial_global_planes": int(
            (getattr(config, "fast_focus_multi", {}) or {}).get(
                "initial_global_planes", 5
            )
        ),
    }


def _warmup_cuda_base(device: torch.device) -> None:
    if device.type != "cuda":
        return
    torch.cuda.init()
    with torch.inference_mode():
        warm = torch.ones((64, 64), device=device, dtype=torch.float32)
        warm = warm + 1.0
        warm = warm * 2.0
    torch.cuda.synchronize(device)


def _warmup_fft_cache(
    device: torch.device,
    image_shape: Optional[Tuple[int, int]],
    config,
    work: Dict[str, object],
) -> None:
    if device.type != "cuda":
        return
    if image_shape is None:
        return

    height, width = image_shape
    scale = normalize_rcf_scale(
        (getattr(config, "focusing", {}) or {}).get("rcf_scale", 8)
    )
    crop_h, crop_w = scaled_shape(height, width, scale)

    with torch.inference_mode():
        # Match Spectrum.Get_Spectrum's real uint8 -> complex64 conversion
        # and Get_Spectrum_Auto_Define's GPU post-processing exactly.
        full_raw = np.zeros((height, width), dtype=np.uint8)
        full = torch.as_tensor(full_raw, device=device).to(torch.complex64)
        spectrum = torch.fft.fftshift(torch.fft.fft2(full))
        log_spectrum = torch.log1p(torch.abs(spectrum))
        mask_center = torch.ones_like(log_spectrum)
        cy, cx = height // 2, width // 2
        mask_center[
            max(0, cy - 20):min(height, cy + 20),
            max(0, cx - 20):min(width, cx + 20),
        ] = 0
        _ = torch.argmax(log_spectrum * mask_center).item()
        spectrum.cpu().numpy()
        host_spec = np.zeros((height, width), dtype=np.complex64)
        spec_on_gpu = torch.as_tensor(
            host_spec, device=device, dtype=torch.complex64
        )
        torch.log1p(torch.abs(spec_on_gpu))
        del full_raw, full, spectrum, log_spectrum, mask_center
        del host_spec, spec_on_gpu

        # Reconstruction_Angular_Spectrum_GPU operates on the centre crop.
        fx = torch.fft.fftfreq(crop_w, d=1.0, device=device)
        fy = torch.fft.fftfreq(crop_h, d=1.0, device=device)
        fx, fy = torch.meshgrid(fx, fy, indexing="xy")
        freq_sq = fx ** 2 + fy ** 2
        term = 1.0 - freq_sq
        sqrt_term = torch.sqrt(torch.clamp(term, min=0.0))
        mask = (term >= 0.0).to(torch.complex64)
        ones = torch.ones_like(sqrt_term)
        phase_base = (2 * torch.pi) * sqrt_term
        transfer = torch.polar(ones, phase_base) * mask
        crop_complex = torch.zeros(
            (crop_h, crop_w), device=device, dtype=torch.complex64
        )
        shifted = torch.fft.ifftshift(crop_complex)
        propagated = shifted * transfer
        max_val = torch.amax(torch.abs(propagated))
        propagated = propagated / torch.clamp(max_val / 1e3, min=1.0)
        recon = torch.abs(
            torch.fft.fft2(torch.conj(propagated))
        ) / float(crop_h * crop_w)
        max_per_plane = torch.amax(recon)
        recon = recon / (max_per_plane + 1e-7)
        min_per_plane = torch.amin(recon)
        max_per_plane = torch.amax(recon)
        span = max_per_plane - min_per_plane
        safe_span = torch.where(span > 0, span, torch.ones_like(span))
        normalized = torch.where(
            span > 0, (recon - min_per_plane) / safe_span, recon
        )
        torch.clamp(normalized * 255.0, 0.0, 255.0).to(torch.uint8).cpu().numpy()
        del (
            fx, fy, freq_sq, term, sqrt_term, mask, ones, phase_base,
            transfer, crop_complex, shifted, propagated, max_val, recon,
            max_per_plane, min_per_plane, span, safe_span, normalized,
        )

        # Multi-PCHIP propagates batches of z planes, which creates batched
        # cuFFT plans distinct from the 2-D plans above.
        if work["pchip_uses_multi"] or work["pchip_uses_single"]:
            if work["pchip_uses_multi"]:
                max_batch = max(
                    8, int(work.get("initial_global_planes", 5))
                )
                plane_elems = max(1, crop_h * crop_w)
                chunk_planes = max(
                    1, GPU_BATCH_COMPLEX_ELEMENTS // plane_elems
                )
                max_batch = min(max_batch, chunk_planes)
                batch_sizes = range(max_batch, 0, -1)
            else:
                batch_sizes = (1,)
            host_spec_crop = np.zeros(
                (crop_h, crop_w), dtype=np.complex64
            )
            spec_2d = torch.as_tensor(
                host_spec_crop, device=device, dtype=torch.complex64
            )
            spec_unshifted = torch.fft.ifftshift(spec_2d, dim=(-2, -1))
            fft_squa = torch.zeros(
                (crop_h, crop_w), device=device, dtype=torch.float32
            )
            k0 = 2 * torch.pi
            wavelength = 1.0
            phase_base = (-torch.pi * wavelength) * fft_squa
            phase_ones = torch.ones_like(fft_squa)
            warmed_d2h = False
            warmed_yolo_norm = False
            for batch_size in batch_sizes:
                z_tensor = torch.zeros(
                    batch_size, device=device, dtype=torch.float32
                )
                with torch.no_grad():
                    phase = (
                        z_tensor[:, None, None] * phase_base[None, :, :]
                        + (k0 * z_tensor)[:, None, None]
                    )
                    transfer_batch = torch.polar(
                        phase_ones.expand_as(phase), phase
                    )
                    field = transfer_batch * spec_unshifted[None, :, :]
                    propagated_batch = torch.fft.ifft2(
                        field, dim=(-2, -1)
                    )
                    amplitude_batch = torch.abs(propagated_batch)
                    if not warmed_yolo_norm:
                        mins = amplitude_batch.amin(
                            dim=(1, 2), keepdim=True
                        )
                        maxs = amplitude_batch.amax(
                            dim=(1, 2), keepdim=True
                        )
                        span = maxs - mins
                        safe_span = torch.where(
                            span > 0, span, torch.ones_like(span)
                        )
                        norm = torch.where(
                            span > 0,
                            (amplitude_batch - mins) / safe_span,
                            amplitude_batch,
                        )
                        _ = (
                            (norm * 255.0)
                            .to(torch.uint8)
                            .permute(1, 2, 0)
                            .contiguous()
                        )
                        del _
                        warmed_yolo_norm = True
                if not warmed_d2h:
                    amplitude_batch.detach().cpu().numpy()
                    warmed_d2h = True
                del (
                    z_tensor, phase, transfer_batch, field,
                    propagated_batch, amplitude_batch,
                )
            del (host_spec_crop, spec_2d, spec_unshifted, fft_squa,
                 phase_base, phase_ones)
    torch.cuda.synchronize(device)


def _yolo_cache_key(yolo_path: str, device: torch.device) -> Tuple[object, ...]:
    stat = os.stat(yolo_path)
    return (
        os.path.abspath(yolo_path),
        str(device),
        device.type == "cuda",
        stat.st_mtime_ns,
        stat.st_size,
    )


def _edge_cache_key(
    selected_name: str, model_path: str, device: torch.device
) -> Tuple[object, ...]:
    stat = os.stat(model_path)
    return (
        selected_name,
        os.path.abspath(model_path),
        str(device),
        stat.st_mtime_ns,
        stat.st_size,
    )


def _preload_yolo(
    config,
    device: torch.device,
    image_shape: Optional[Tuple[int, int]],
    work: Dict[str, object],
    progress: ProgressCallback = None,
) -> None:
    focusing = getattr(config, "focusing", {}) or {}
    yolo_path = str(focusing.get("yolo_model_path", "") or "")
    if not yolo_path or not os.path.isfile(yolo_path):
        return

    t0 = time.time()
    cuda_available = device.type == "cuda"
    yolo = YOLO(
        input_shape=[640, 640],
        phi="s",
        model_path=yolo_path,
        cuda=cuda_available,
        letterbox_image=True,
        confidence=0.5,
        nms_iou=0.3,
        device=device,
    )

    # Exercise the same batch path used by stage-1 YOLO+SORT so cuDNN kernels
    # and interpolation plans are ready before the first image arrives.
    if image_shape is not None:
        height, width = image_shape
        scale = normalize_rcf_scale(
            (getattr(config, "focusing", {}) or {}).get("rcf_scale", 8)
        )
        test_h, test_w = scaled_shape(height, width, scale)
    else:
        test_h, test_w = 640, 640
    planes = max(1, int(work.get("initial_global_planes", 5)))
    dummy_stack = np.zeros((test_h, test_w, planes), dtype=np.uint8)
    with torch.inference_mode():
        yolo.detect_batch_np(dummy_stack, device=str(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    from utils.focusing import Focusing
    from utils.fast_focus_multi import MultiFocusPCHIP

    Focusing._yolo_model = yolo
    MultiFocusPCHIP._yolo_model = yolo
    MultiFocusPCHIP._yolo_model_key = _yolo_cache_key(yolo_path, device)
    _notify(
        progress,
        f"[Preload] YOLO load + warmup: {time.time() - t0:.3f}s "
        f"(test_input={test_h}x{test_w}x{planes})",
    )


def _preload_edge_model(
    config,
    device: torch.device,
    work: Dict[str, object],
    progress: ProgressCallback = None,
) -> None:
    selected = get_selected_focus_model(config)
    model_path = str(resolve_focus_model_path(config) or "")
    if not model_path or not os.path.isfile(model_path):
        return

    t0 = time.time()
    edge_model = load_selected_focus_model(config, device)
    edge_key = _edge_cache_key(selected, model_path, device)
    focus_key = (selected, os.path.abspath(model_path), str(device))

    from utils.focusing import Focusing
    from utils.fast_focus import FastFocusPCHIP
    from utils.fast_focus_multi import MultiFocusPCHIP

    Focusing._rcf_model = edge_model
    Focusing._rcf_model_key = focus_key
    FastFocusPCHIP._rcf_model = edge_model
    FastFocusPCHIP._rcf_model_loaded = True
    FastFocusPCHIP._rcf_model_key = focus_key
    MultiFocusPCHIP._edge_model_cache = edge_model
    MultiFocusPCHIP._edge_model_cache_key = edge_key

    warmed = 0
    if device.type == "cuda":
        scorer = ParticleFocusScorer(
            method="Edge",
            device=device,
            edge_model=edge_model,
            bucket_shapes=get_edge_bucket_shapes(
                (getattr(config, "fast_focus_multi", {}) or {}).get(
                    "edge_max_bucket", 0
                )
            ),
        )
        warmed = scorer.prewarm_edge_shapes(batch_sizes=(1,))
    _notify(
        progress,
        f"[Preload] edge model {selected} load + warmup: "
        f"{time.time() - t0:.3f}s (new_shapes={warmed})",
    )


def preload_runtime(
    config,
    progress: ProgressCallback = None,
) -> Dict[str, float]:
    """Preload runtime resources in the current (worker) thread."""
    started = time.time()
    work = _resolve_work(config)
    image_shape = _configured_image_shape(config)

    cuda_available = torch.cuda.is_available()
    target_device = (
        torch.device("cuda") if cuda_available else torch.device("cpu")
    )
    _notify(progress, "[Preload] preparing CUDA and FFT caches ...")
    _warmup_cuda_base(target_device)
    t_fft = time.time()
    try:
        _warmup_fft_cache(target_device, image_shape, config, work)
    except Exception as exc:
        _notify(progress, f"[Preload] FFT warmup skipped: {exc}")
    else:
        _notify(
            progress,
            f"[Preload] FFT warmup: {time.time() - t_fft:.3f}s "
            f"(image_shape={image_shape}, device={target_device})",
        )

    if work["needs_yolo"]:
        _notify(progress, "[Preload] loading YOLO and warming detector ...")
        try:
            _preload_yolo(
                config, work["model_device"], image_shape, work, progress
            )
        except Exception as exc:
            _notify(progress, f"[Preload] YOLO preload skipped: {exc}")

    if work["needs_edge"]:
        _notify(progress, "[Preload] loading edge model and warming shapes ...")
        try:
            _preload_edge_model(
                config, work["model_device"], work, progress
            )
        except Exception as exc:
            _notify(progress, f"[Preload] edge model preload skipped: {exc}")

    elapsed = time.time() - started
    _notify(progress, f"[Preload] startup preload finished in {elapsed:.3f}s")
    return {"total": elapsed}
