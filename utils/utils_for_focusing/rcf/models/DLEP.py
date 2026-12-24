import time
import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import torch.nn.functional as F
from segmentation_models_pytorch.encoders.mobileone import SEBlock
from timm.layers import HardSwish


# 辅助函数保持不变
def crop(variable, th, tw):
    h, w = variable.shape[2], variable.shape[3]
    x1 = int(round((w - tw) / 2.))
    y1 = int(round((h - th) / 2.))
    return variable[:, :, y1: y1 + th, x1: x1 + tw]


def make_bilinear_weights(size, num_channels):
    factor = (size + 1) // 2
    if size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = np.ogrid[:size, :size]
    filt = (1 - abs(og[0] - center) / factor) * (1 - abs(og[1] - center) / factor)
    filt = torch.from_numpy(filt)
    w = torch.zeros(num_channels, num_channels, size, size)
    w.requires_grad = False
    for i in range(num_channels):
        for j in range(num_channels):
            if i == j:
                w[i, j] = filt
    return w


# ===== 原始教师模型 =====
class Teacher(nn.Module):
    def __init__(self, device='cuda'):
        super(Teacher, self).__init__()
        # lr 1 2 decay 1 0
        self.device = device
        self.conv1_1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv1_2 = nn.Conv2d(64, 64, 3, padding=1)

        self.conv2_1 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv2_2 = nn.Conv2d(128, 128, 3, padding=1)

        self.conv3_1 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv3_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv3_3 = nn.Conv2d(256, 256, 3, padding=1)

        self.conv4_1 = nn.Conv2d(256, 512, 3, padding=1)
        self.conv4_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv4_3 = nn.Conv2d(512, 512, 3, padding=1)

        self.conv5_1 = nn.Conv2d(512, 512, kernel_size=3,
                                 stride=1, padding=2, dilation=2)
        self.conv5_2 = nn.Conv2d(512, 512, kernel_size=3,
                                 stride=1, padding=2, dilation=2)
        self.conv5_3 = nn.Conv2d(512, 512, kernel_size=3,
                                 stride=1, padding=2, dilation=2)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.maxpool4 = nn.MaxPool2d(2, stride=1, ceil_mode=True)

        # lr 0.1 0.2 decay 1 0
        self.conv1_1_down = nn.Conv2d(64, 21, 1, padding=0)
        self.conv1_2_down = nn.Conv2d(64, 21, 1, padding=0)

        self.conv2_1_down = nn.Conv2d(128, 21, 1, padding=0)
        self.conv2_2_down = nn.Conv2d(128, 21, 1, padding=0)

        self.conv3_1_down = nn.Conv2d(256, 21, 1, padding=0)
        self.conv3_2_down = nn.Conv2d(256, 21, 1, padding=0)
        self.conv3_3_down = nn.Conv2d(256, 21, 1, padding=0)

        self.conv4_1_down = nn.Conv2d(512, 21, 1, padding=0)
        self.conv4_2_down = nn.Conv2d(512, 21, 1, padding=0)
        self.conv4_3_down = nn.Conv2d(512, 21, 1, padding=0)

        self.conv5_1_down = nn.Conv2d(512, 21, 1, padding=0)
        self.conv5_2_down = nn.Conv2d(512, 21, 1, padding=0)
        self.conv5_3_down = nn.Conv2d(512, 21, 1, padding=0)

        # lr 0.01 0.02 decay 1 0
        self.score_dsn1 = nn.Conv2d(21, 1, 1)
        self.score_dsn2 = nn.Conv2d(21, 1, 1)
        self.score_dsn3 = nn.Conv2d(21, 1, 1)
        self.score_dsn4 = nn.Conv2d(21, 1, 1)
        self.score_dsn5 = nn.Conv2d(21, 1, 1)
        # lr 0.001 0.002 decay 1 0
        self.score_final_1 = nn.Conv2d(3, 1, 1)

    def forward(self, x):
        # VGG
        img_H, img_W = x.shape[2], x.shape[3]
        conv1_1 = self.relu(self.conv1_1(x))
        conv1_2 = self.relu(self.conv1_2(conv1_1))
        pool1 = self.maxpool(conv1_2)

        conv2_1 = self.relu(self.conv2_1(pool1))
        conv2_2 = self.relu(self.conv2_2(conv2_1))
        pool2 = self.maxpool(conv2_2)

        conv3_1 = self.relu(self.conv3_1(pool2))
        conv3_2 = self.relu(self.conv3_2(conv3_1))
        conv3_3 = self.relu(self.conv3_3(conv3_2))

        conv1_1_down = self.conv1_1_down(conv1_1)
        conv1_2_down = self.conv1_2_down(conv1_2)
        conv2_1_down = self.conv2_1_down(conv2_1)
        conv2_2_down = self.conv2_2_down(conv2_2)
        conv3_1_down = self.conv3_1_down(conv3_1)
        conv3_2_down = self.conv3_2_down(conv3_2)
        conv3_3_down = self.conv3_3_down(conv3_3)

        so1_out = self.score_dsn1(conv1_1_down + conv1_2_down)
        so2_out = self.score_dsn2(conv2_1_down + conv2_2_down)
        so3_out = self.score_dsn3(conv3_1_down + conv3_2_down + conv3_3_down)

        # transpose and crop way
        weight_deconv2 = make_bilinear_weights(4, 1).to(self.device)
        weight_deconv3 = make_bilinear_weights(8, 1).to(self.device)

        upsample2 = torch.nn.functional.conv_transpose2d(so2_out, weight_deconv2, stride=2)
        upsample3 = torch.nn.functional.conv_transpose2d(so3_out, weight_deconv3, stride=4)

        # center crop
        so1 = crop(so1_out, img_H, img_W)
        so2 = crop(upsample2, img_H, img_W)
        so3 = crop(upsample3, img_H, img_W)

        # 创建边框遮罩
        def create_border_mask(h, w, border_size=5, device='cuda'):
            mask = torch.ones((1, 1, h, w), device=device)
            mask[:, :, :border_size, :] = 0
            mask[:, :, -border_size:, :] = 0
            mask[:, :, :, :border_size] = 0
            mask[:, :, :, -border_size:] = 0
            return mask

        # 对每个输出应用遮罩
        border_mask = create_border_mask(img_H, img_W, border_size=10, device=x.device)

        # fusecat = torch.cat((so1, so2, so3), dim=1)
        # fuse = self.score_final_1(fusecat)
        results = [so1, so2, so3]
        results = [torch.sigmoid(r) * border_mask for r in results]  # 先激活再遮罩

        return results


import torch
import torch.nn as nn
import torch.nn.functional as F

class DLEP__(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device

        # 特征提取层
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            self._make_efficient_block(48),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            self._make_efficient_block(64)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            self._make_efficient_block(96)
        )

        self.conv5 = nn.Sequential(
            nn.Conv2d(96, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            self._make_efficient_block(128)
        )

        # 深度可分离输出层
        self.dsn1 = self._make_ds_layer(32)
        self.dsn2 = self._make_ds_layer(48)
        self.dsn3 = self._make_ds_layer(64)
        self.dsn4 = self._make_ds_layer(96)
        self.dsn5 = self._make_ds_layer(128)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(5, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1)
        )

    def create_border_mask(self, h, w, border_size=5, device='cuda'):
        mask = torch.ones((1, 1, h, w), device=device)
        mask[:, :, :border_size, :] = 0
        mask[:, :, -border_size:, :] = 0
        mask[:, :, :, :border_size] = 0
        mask[:, :, :, -border_size:] = 0
        return mask

    def _make_efficient_block(self, channels):
        """带 BN 的高效块"""
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def _make_ds_layer(self, in_channels):
        """带 BN 的深度可分离输出层"""
        hidden = max(8, in_channels // 4)
        return nn.Sequential(
            # depthwise
            nn.Conv2d(in_channels, in_channels, 3,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # pointwise 1
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            # pointwise 2
            nn.Conv2d(hidden, 1, 1)
        )

    def _crop_to_size(self, tensor, target_h, target_w):
        """高效的中心裁剪"""
        _, _, h, w = tensor.shape
        return tensor[:, :, (h - target_h) // 2:(h + target_h) // 2,
                      (w - target_w) // 2:(w + target_w) // 2]

    def forward(self, x):
        # 特征提取
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        f4 = self.conv4(f3)
        f5 = self.conv5(f4)

        # 多尺度输出
        s1 = self.dsn1(f1)
        s2 = self.dsn2(f2)
        s3 = self.dsn3(f3)
        s4 = self.dsn4(f4)
        s5 = self.dsn5(f5)

        # 高效上采样
        img_H, img_W = x.shape[2], x.shape[3]
        s1_up = F.interpolate(s1, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s2_up = F.interpolate(s2, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s3_up = F.interpolate(s3, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s4_up = F.interpolate(s4, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s5_up = F.interpolate(s5, size=(img_H, img_W), mode='bilinear', align_corners=False)

        # 智能融合
        fused = torch.cat([s1_up, s2_up, s3_up, s4_up, s5_up], dim=1)
        output = self.fusion(fused)

        border_mask = self.create_border_mask(img_H, img_W, border_size=0, device=x.device)

        results = [s1_up, s2_up, s3_up, s4_up, s5_up, output]

        results = [torch.sigmoid(r) * border_mask for r in results]  # 先激活再遮罩

        return results

class DLEP(nn.Module):
    """Student_113328 with BatchNorm"""
    CUDA_GRAPH_SAFE = True

    def __init__(self, device='cuda', temperature=1.0):
        super().__init__()
        self.device = device
        self.temperature = temperature

        # 特征提取层
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            self._make_efficient_block(48),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            self._make_efficient_block(64)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            self._make_efficient_block(96)
        )

        self.conv5 = nn.Sequential(
            nn.Conv2d(96, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            self._make_efficient_block(128)
        )

        # 深度可分离输出层
        self.dsn1 = self._make_ds_layer(32)
        self.dsn2 = self._make_ds_layer(48)
        self.dsn3 = self._make_ds_layer(64)
        self.dsn4 = self._make_ds_layer(96)
        self.dsn5 = self._make_ds_layer(128)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(5, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1)
        )

    def create_border_mask(self, h, w, border_size=5, device='cuda'):
        cache = self.__dict__.get("_border_mask_cache")
        if cache is None:
            cache = {}
            self.__dict__["_border_mask_cache"] = cache
        key = (int(h), int(w), int(border_size), str(device))
        mask = cache.get(key)
        if mask is None:
            mask = torch.ones((1, 1, h, w), device=device)
            mask[:, :, :border_size, :] = 0
            mask[:, :, -border_size:, :] = 0
            mask[:, :, :, :border_size] = 0
            mask[:, :, :, -border_size:] = 0
            cache[key] = mask
        return mask

    def _make_efficient_block(self, channels):
        """带 BN 的高效块"""
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def _make_ds_layer(self, in_channels):
        """带 BN 的深度可分离输出层"""
        hidden = max(8, in_channels // 4)
        return nn.Sequential(
            # depthwise
            nn.Conv2d(in_channels, in_channels, 3,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # pointwise 1
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            # pointwise 2
            nn.Conv2d(hidden, 1, 1)
        )

    def _crop_to_size(self, tensor, target_h, target_w):
        """高效的中心裁剪"""
        _, _, h, w = tensor.shape
        return tensor[:, :, (h - target_h) // 2:(h + target_h) // 2,
                      (w - target_w) // 2:(w + target_w) // 2]

    def forward(self, x):
        # 特征提取
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        f4 = self.conv4(f3)
        f5 = self.conv5(f4)

        # 多尺度输出
        s1 = self.dsn1(f1)
        s2 = self.dsn2(f2)
        s3 = self.dsn3(f3)
        s4 = self.dsn4(f4)
        s5 = self.dsn5(f5)

        # 高效上采样
        img_H, img_W = x.shape[2], x.shape[3]
        s1_up = F.interpolate(s1, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s2_up = F.interpolate(s2, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s3_up = F.interpolate(s3, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s4_up = F.interpolate(s4, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s5_up = F.interpolate(s5, size=(img_H, img_W), mode='bilinear', align_corners=False)

        # 智能融合
        fused = torch.cat([s1_up, s2_up, s3_up, s4_up, s5_up], dim=1)
        output = self.fusion(fused)

        border_mask = self.create_border_mask(img_H, img_W, border_size=20, device=x.device)

        results = [s1_up, s2_up, s3_up, s4_up, s5_up, output]
        # results = [s4_up, s5_up, output]

        results = [torch.sigmoid(r / self.temperature) * border_mask for r in results]  # 先激活再遮罩

        # 是否保留梯度
        # results = [torch.sigmoid(r) for r in results]  # 先激活再遮罩

        return results

    def _forward_raw(self, x):
        """Raw fused edge logits->sigmoid without the border mask."""
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        f4 = self.conv4(f3)
        f5 = self.conv5(f4)

        s1 = self.dsn1(f1)
        s2 = self.dsn2(f2)
        s3 = self.dsn3(f3)
        s4 = self.dsn4(f4)
        s5 = self.dsn5(f5)

        img_H, img_W = x.shape[2], x.shape[3]
        s1_up = F.interpolate(s1, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s2_up = F.interpolate(s2, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s3_up = F.interpolate(s3, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s4_up = F.interpolate(s4, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s5_up = F.interpolate(s5, size=(img_H, img_W), mode='bilinear', align_corners=False)

        fused = torch.cat([s1_up, s2_up, s3_up, s4_up, s5_up], dim=1)
        output = self.fusion(fused)
        return torch.sigmoid(output / self.temperature)

    def forward_last(self, x):
        """Return only the fused output; mathematically identical to forward(x)[-1]."""
        jit_raw = self.__dict__.get('_jit_raw_forward')
        if callable(jit_raw):
            raw = jit_raw(x)
        else:
            raw = self._forward_raw(x)
        border_mask = self.create_border_mask(
            x.shape[2], x.shape[3], border_size=20, device=x.device
        )
        return raw * border_mask

class DLEPLite(nn.Module):
    """Student_113328 with BatchNorm"""

    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device

        # 特征提取层
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            self._make_efficient_block(48),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            self._make_efficient_block(64)
        )

        # 深度可分离输出层
        self.dsn1 = self._make_ds_layer(32)
        self.dsn2 = self._make_ds_layer(48)
        self.dsn3 = self._make_ds_layer(64)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(3, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1)
        )

    def create_border_mask(self, h, w, border_size=5, device='cuda'):
        mask = torch.ones((1, 1, h, w), device=device)
        mask[:, :, :border_size, :] = 0
        mask[:, :, -border_size:, :] = 0
        mask[:, :, :, :border_size] = 0
        mask[:, :, :, -border_size:] = 0
        return mask

    def _make_efficient_block(self, channels):
        """带 BN 的高效块"""
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def _make_ds_layer(self, in_channels):
        """带 BN 的深度可分离输出层"""
        hidden = max(8, in_channels // 4)
        return nn.Sequential(
            # depthwise
            nn.Conv2d(in_channels, in_channels, 3,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # pointwise 1
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            # pointwise 2
            nn.Conv2d(hidden, 1, 1)
        )

    def _crop_to_size(self, tensor, target_h, target_w):
        """高效的中心裁剪"""
        _, _, h, w = tensor.shape
        return tensor[:, :, (h - target_h) // 2:(h + target_h) // 2,
                      (w - target_w) // 2:(w + target_w) // 2]

    def forward(self, x):
        # 特征提取
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)

        # 多尺度输出
        s1 = self.dsn1(f1)
        s2 = self.dsn2(f2)
        s3 = self.dsn3(f3)

        # 高效上采样
        img_H, img_W = x.shape[2], x.shape[3]
        s1_up = F.interpolate(s1, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s2_up = F.interpolate(s2, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s3_up = F.interpolate(s3, size=(img_H, img_W), mode='bilinear', align_corners=False)

        # 智能融合
        fused = torch.cat([s1_up, s2_up, s3_up], dim=1)
        output = self.fusion(fused)

        # border_mask = self.create_border_mask(img_H, img_W, border_size=1, device=x.device)

        results = [s1_up, s2_up, s3_up, output]
        # results = [s4_up, s5_up, output]

        # results = [torch.sigmoid(r) * border_mask for r in results]  # 先激活再遮罩

        # 是否保留梯度
        results = [torch.sigmoid(r) for r in results]  # 先激活再遮罩

        return results


class DLEPLite1(nn.Module):
    """Student_113328 with BatchNorm"""

    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device

        # 特征提取层
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            self._make_efficient_block(48),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        # 深度可分离输出层
        self.dsn1 = self._make_ds_layer(32)
        self.dsn2 = self._make_ds_layer(48)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(2, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1)
        )

    def create_border_mask(self, h, w, border_size=5, device='cuda'):
        mask = torch.ones((1, 1, h, w), device=device)
        mask[:, :, :border_size, :] = 0
        mask[:, :, -border_size:, :] = 0
        mask[:, :, :, :border_size] = 0
        mask[:, :, :, -border_size:] = 0
        return mask

    def _make_efficient_block(self, channels):
        """带 BN 的高效块"""
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def _make_ds_layer(self, in_channels):
        """带 BN 的深度可分离输出层"""
        hidden = max(8, in_channels // 4)
        return nn.Sequential(
            # depthwise
            nn.Conv2d(in_channels, in_channels, 3,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # pointwise 1
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            # pointwise 2
            nn.Conv2d(hidden, 1, 1)
        )

    def _crop_to_size(self, tensor, target_h, target_w):
        """高效的中心裁剪"""
        _, _, h, w = tensor.shape
        return tensor[:, :, (h - target_h) // 2:(h + target_h) // 2,
                      (w - target_w) // 2:(w + target_w) // 2]

    def forward(self, x):
        # 特征提取
        f1 = self.conv1(x)
        f2 = self.conv2(f1)

        # 多尺度输出
        s1 = self.dsn1(f1)
        s2 = self.dsn2(f2)

        # 高效上采样
        img_H, img_W = x.shape[2], x.shape[3]
        s1_up = F.interpolate(s1, size=(img_H, img_W), mode='bilinear', align_corners=False)
        s2_up = F.interpolate(s2, size=(img_H, img_W), mode='bilinear', align_corners=False)

        # 智能融合
        fused = torch.cat([s1_up, s2_up], dim=1)
        output = self.fusion(fused)

        border_mask = self.create_border_mask(img_H, img_W, border_size=20, device=x.device)

        results = [s1_up, s2_up, output]
        # results = [s4_up, s5_up, output]

        results = [torch.sigmoid(r) * border_mask for r in results]  # 先激活再遮罩

        # 是否保留梯度
        # results = [torch.sigmoid(r) for r in results]  # 先激活再遮罩

        return results


class DLEPLite2(nn.Module):
    """Student_113328 with BatchNorm"""

    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device

        # 特征提取层
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        # 深度可分离输出层
        self.dsn1 = self._make_ds_layer(64)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(1, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1)
        )

    def create_border_mask(self, h, w, border_size=5, device='cuda'):
        mask = torch.ones((1, 1, h, w), device=device)
        mask[:, :, :border_size, :] = 0
        mask[:, :, -border_size:, :] = 0
        mask[:, :, :, :border_size] = 0
        mask[:, :, :, -border_size:] = 0
        return mask

    def _make_efficient_block(self, channels):
        """带 BN 的高效块"""
        return nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def _make_ds_layer(self, in_channels):
        """带 BN 的深度可分离输出层"""
        hidden = max(8, in_channels // 4)
        return nn.Sequential(
            # depthwise
            nn.Conv2d(in_channels, in_channels, 3,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # pointwise 1
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            # pointwise 2
            nn.Conv2d(hidden, 1, 1)
        )

    def _crop_to_size(self, tensor, target_h, target_w):
        """高效的中心裁剪"""
        _, _, h, w = tensor.shape
        return tensor[:, :, (h - target_h) // 2:(h + target_h) // 2,
                      (w - target_w) // 2:(w + target_w) // 2]

    def forward(self, x):
        # 特征提取
        f1 = self.conv1(x)
        # 多尺度输出
        s1 = self.dsn1(f1)

        # 高效上采样
        img_H, img_W = x.shape[2], x.shape[3]
        s1_up = F.interpolate(s1, size=(img_H, img_W), mode='bilinear', align_corners=False)

        # border_mask = self.create_border_mask(img_H, img_W, border_size=1, device=x.device)

        results = [s1_up]
        # results = [s4_up, s5_up, output]

        # results = [torch.sigmoid(r) * border_mask for r in results]  # 先激活再遮罩

        # 是否保留梯度
        results = [torch.sigmoid(r) for r in results]  # 先激活再遮罩

        return results


class DLEP_Extreme(nn.Module):
    """Deliberately extreme-quantized DLEP"""

    def __init__(self, device='cuda', temperature=1.0):
        super().__init__()
        self.device = device
        self.temperature = temperature

        Act = HardSwish  # 关键点 1：硬激活

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            Act(),
            SEBlock(32),                      # 关键点 2：SE
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            Act(),
            SEBlock(48),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            Act(),
            SEBlock(64)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            Act(),
            SEBlock(96)
        )

        self.conv5 = nn.Sequential(
            nn.Conv2d(96, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            Act(),
            SEBlock(128)
        )

        self.dsn1 = self._make_extreme_ds(32)
        self.dsn2 = self._make_extreme_ds(48)
        self.dsn3 = self._make_extreme_ds(64)
        self.dsn4 = self._make_extreme_ds(96)
        self.dsn5 = self._make_extreme_ds(128)

        self.fusion = nn.Sequential(
            nn.Conv2d(5, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            Act(),
            nn.Conv2d(8, 1, 1)
        )

    def _make_extreme_ds(self, in_channels):
        hidden = max(8, in_channels // 4)
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            HardSwish(),                      # 关键点 3
            SEBlock(in_channels),             # 关键点 4
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            HardSwish(),
            nn.Conv2d(hidden, 1, 1)
        )

    def forward(self, x):
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        f4 = self.conv4(f3)
        f5 = self.conv5(f4)

        s1 = self.dsn1(f1)
        s2 = self.dsn2(f2)
        s3 = self.dsn3(f3)
        s4 = self.dsn4(f4)
        s5 = self.dsn5(f5)

        H, W = x.shape[2], x.shape[3]
        s = [F.interpolate(si, (H, W), mode='bilinear', align_corners=False)
             for si in (s1, s2, s3, s4, s5)]

        fused = torch.cat(s, dim=1)
        out = self.fusion(fused)

        results = s + [out]

        # 保持你原来的 sigmoid，不动
        results = [torch.sigmoid(r / self.temperature) for r in results]
        return results



# 计算模型参数量的辅助函数
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


# 测试代码
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 创建所有模型
    teacher = Teacher(device=device).to(device)
    student = DLEP(device=device).to(device)

    # 计算参数量
    teacher_total, teacher_trainable = count_parameters(teacher)
    student_total, student_trainable = count_parameters(student)

    # 打印结果
    print("=" * 70)
    print(f"教师模型参数量:     {teacher_total:,} (总参数) | {teacher_trainable:,} (可训练参数)")
    print(f"精简学生模型参数量: {student_total:,} (总参数) | {student_trainable:,} (可训练参数)")
    print(f"参数减少比例:        {100 * (1 - student_total / teacher_total):.2f}%")
    print("=" * 70)

    # 准备测试数据
    input_tensor = torch.rand(100, 3, 256, 256).to(device)

    # 预热模型
    print("预热模型...")
    with torch.no_grad():
        # 教师模型预热
        _ = teacher(input_tensor)
        _ = teacher(input_tensor)

        # 学生模型预热
        _ = student(input_tensor)
        _ = student(input_tensor)

    # 教师模型测试
    teacher_times = []
    print("测试教师模型...")
    with torch.no_grad():
        for _ in range(20):
            start = time.time()
            _ = teacher(input_tensor)
            torch.cuda.synchronize()  # 确保CUDA操作完成
            end = time.time()
            teacher_times.append(end - start)

    # 学生模型测试
    student_times = []
    print("测试学生模型...")
    with torch.no_grad():
        for _ in range(20):
            start = time.time()
            _ = student(input_tensor)
            torch.cuda.synchronize()  # 确保CUDA操作完成
            end = time.time()
            student_times.append(end - start)

    # 计算平均时间
    avg_teacher_time = sum(teacher_times) / len(teacher_times)
    avg_student_time = sum(student_times) / len(student_times)

    print("\n" + "=" * 70)
    print(f"教师模型平均推理时间: {avg_teacher_time:.7f}秒 (20次平均)")
    print(f"学生模型平均推理时间: {avg_student_time:.7f}秒 (20次平均)")
    print(f"速度提升:            {avg_teacher_time / avg_student_time:.2f}x")
    print("=" * 70)

    # # 输出详细时间
    # print("\n详细时间记录:")
    # print("教师模型: " + ", ".join(f"{t:.6f}" for t in teacher_times))
    # print("学生模型: " + ", ".join(f"{t:.6f}" for t in student_times))
