import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthReliableGeometryAdapter(nn.Module):
    """DFormerV2-inspired local geometry adapter for CLIP visual features.

    Queries receive reliable depth features, while keys and values remain RGB
    features.  Pairwise depth and spatial distances reduce attention only when
    both tokens have valid depth.  The residual path is deliberately tiny at
    initialization so an existing RGB CLIP checkpoint remains a stable start.
    """

    def __init__(self,
                 in_channels=512,
                 adapter_channels=128,
                 num_heads=4,
                 residual_init=1e-3):
        super().__init__()
        if adapter_channels % num_heads != 0:
            raise ValueError('adapter_channels must be divisible by num_heads.')
        if adapter_channels % 8 != 0:
            raise ValueError('adapter_channels must be divisible by 8 for GroupNorm.')

        self.adapter_channels = adapter_channels
        self.num_heads = num_heads
        self.head_dim = adapter_channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.depth_encoder = nn.Sequential(
            nn.Conv2d(2, adapter_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, adapter_channels),
            nn.GELU(),
            nn.Conv2d(adapter_channels, adapter_channels, kernel_size=3,
                      padding=1, bias=False),
            nn.GroupNorm(8, adapter_channels),
            nn.GELU(),
        )
        self.depth_to_visual = nn.Conv2d(adapter_channels, in_channels, kernel_size=1)
        self.reliability_head = nn.Conv2d(adapter_channels, 1, kernel_size=1)

        self.q_proj = nn.Conv2d(in_channels, adapter_channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(in_channels, adapter_channels, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(in_channels, adapter_channels, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(adapter_channels, in_channels, kernel_size=1, bias=False)

        self.depth_distance_weight = nn.Parameter(torch.tensor(1.0))
        self.spatial_distance_weight = nn.Parameter(torch.tensor(1.0))
        # Starts from an RGB-only attention map. Each head can learn a separate
        # amount of geometry suppression after the first optimization step.
        self.geometry_gamma = nn.Parameter(torch.zeros(num_heads))
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))

        nn.init.zeros_(self.reliability_head.weight)
        nn.init.zeros_(self.reliability_head.bias)

    @staticmethod
    def _as_single_channel(tensor, name):
        if tensor is None:
            return None
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(1)
        if tensor.dim() != 4 or tensor.shape[1] != 1:
            raise ValueError('{} must have shape [B, 1, H, W].'.format(name))
        return tensor

    @staticmethod
    def _spatial_distance(height, width, device, dtype):
        rows = torch.linspace(0, 1, height, device=device, dtype=dtype)
        cols = torch.linspace(0, 1, width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(rows, cols)
        coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)
        return (coords[:, None, :] - coords[None, :, :]).abs().sum(dim=-1)

    def forward(self, visual_features, depth, depth_valid=None):
        """Apply a reliability-gated geometry attention residual.

        Args:
            visual_features: RGB CLIP map [B, C, H, W].
            depth: normalized depth map [B, 1, Hd, Wd].
            depth_valid: binary validity map with the same spatial layout.
        """
        depth = self._as_single_channel(depth, 'depth')
        depth = depth.to(device=visual_features.device, dtype=visual_features.dtype)
        if depth_valid is None:
            depth_valid = (depth > 0).to(dtype=visual_features.dtype)
        else:
            depth_valid = self._as_single_channel(depth_valid, 'depth_valid')
            depth_valid = depth_valid.to(device=visual_features.device,
                                         dtype=visual_features.dtype)
            depth_valid = (depth_valid > 0.5).to(dtype=visual_features.dtype)

        batch_size, _, height, width = visual_features.shape
        depth = F.interpolate(depth, size=(height, width), mode='nearest')
        depth_valid = F.interpolate(depth_valid, size=(height, width), mode='nearest')
        depth = depth * depth_valid

        depth_features = self.depth_encoder(torch.cat([depth, depth_valid], dim=1))
        reliability = torch.sigmoid(self.reliability_head(depth_features)) * depth_valid
        query_input = visual_features + reliability * self.depth_to_visual(depth_features)

        num_tokens = height * width
        query = self.q_proj(query_input).reshape(
            batch_size, self.num_heads, self.head_dim, num_tokens).permute(0, 1, 3, 2)
        key = self.k_proj(visual_features).reshape(
            batch_size, self.num_heads, self.head_dim, num_tokens).permute(0, 1, 3, 2)
        value = self.v_proj(visual_features).reshape(
            batch_size, self.num_heads, self.head_dim, num_tokens).permute(0, 1, 3, 2)

        content_attention = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        depth_distance = (depth.flatten(2).transpose(1, 2) -
                          depth.flatten(2)).abs()
        spatial_distance = self._spatial_distance(
            height, width, visual_features.device, visual_features.dtype)
        pair_reliability = torch.matmul(
            reliability.flatten(2).transpose(1, 2), reliability.flatten(2))
        geometry_distance = pair_reliability * (
            self.depth_distance_weight.abs() * depth_distance +
            self.spatial_distance_weight.abs() * spatial_distance.unsqueeze(0))
        geometry_bias = self.geometry_gamma.view(1, self.num_heads, 1, 1) * \
            geometry_distance.unsqueeze(1)
        attention = F.softmax(content_attention - geometry_bias, dim=-1)

        output = torch.matmul(attention, value).permute(0, 1, 3, 2).reshape(
            batch_size, self.adapter_channels, height, width)
        output = self.out_proj(output)
        return visual_features + self.residual_scale * output
