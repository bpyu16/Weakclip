import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .untils import tokenize


def _run_kmeans(samples, num_clusters, num_iters):
    num_samples = samples.size(0)
    num_clusters = max(1, min(num_clusters, num_samples))

    initial_indices = torch.linspace(
        0, num_samples - 1, steps=num_clusters, device=samples.device
    ).round().long()
    centers = samples[initial_indices].clone()

    for _ in range(num_iters):
        distances = torch.cdist(samples, centers)
        labels = distances.argmin(dim=1)

        new_centers = []
        for cluster_idx in range(num_clusters):
            cluster_mask = labels == cluster_idx
            if cluster_mask.any():
                new_centers.append(samples[cluster_mask].mean(dim=0))
            else:
                new_centers.append(centers[cluster_idx])
        new_centers = torch.stack(new_centers, dim=0)

        if torch.allclose(new_centers, centers, atol=1e-4, rtol=0.0):
            centers = new_centers
            break
        centers = new_centers

    distances = torch.cdist(samples, centers)
    labels = distances.argmin(dim=1)
    return centers, labels


class TSETextEnricher(nn.Module):
    def __init__(
        self,
        enabled=False,
        descriptor_json='',
        attr_bank_path='',
        num_fg_classes=15,
        bg_index=0,
        num_attr_clusters=64,
        topk_keep_ratio=0.9,
        fuse_weight=1.0,
        kmeans_iters=50,
    ):
        super().__init__()
        self.enabled = enabled
        self.descriptor_json = descriptor_json
        self.attr_bank_path = attr_bank_path
        self.num_fg_classes = num_fg_classes
        self.bg_index = bg_index
        self.num_attr_clusters = num_attr_clusters
        self.topk_keep_ratio = topk_keep_ratio
        self.fuse_weight = fuse_weight
        self.kmeans_iters = kmeans_iters
        self._bank_ready = False
        self._fg_class_names = None

        self.register_buffer('_attr_features', torch.empty(0), persistent=False)
        self.register_buffer('_attr_flag', torch.empty(0), persistent=False)

    def _get_fg_class_names(self, class_names):
        if len(class_names) != self.num_fg_classes + 1:
            raise ValueError(
                f'TSE expects {self.num_fg_classes + 1} classes, got {len(class_names)}.'
            )
        if not (0 <= self.bg_index < len(class_names)):
            raise ValueError(f'Invalid bg_index={self.bg_index} for {len(class_names)} classes.')
        return [name for idx, name in enumerate(class_names) if idx != self.bg_index]

    def _load_descriptors(self):
        if not self.descriptor_json:
            raise ValueError('descriptor_json must be set when TSE is enabled.')
        with open(self.descriptor_json, 'r', encoding='utf-8') as handle:
            return json.load(handle)

    def _encode_sentences(self, text_encoder, sentences, device):
        tokens = tokenize(
            sentences,
            context_length=text_encoder.context_length,
            truncate=True,
        ).to(device)
        with torch.no_grad():
            embeddings = text_encoder(tokens, context=None).float()
            embeddings = F.normalize(embeddings, dim=-1)
        return embeddings

    def _build_bank(self, text_encoder, class_names, device):
        descriptors = self._load_descriptors()
        fg_class_names = self._get_fg_class_names(class_names)

        missing = [name for name in fg_class_names if name not in descriptors]
        if missing:
            raise KeyError(f'Missing descriptors for classes: {missing}')

        description_embeddings = []
        description_class_ids = []
        for class_idx, class_name in enumerate(fg_class_names):
            sentences = descriptors[class_name]
            if not sentences:
                raise ValueError(f'Class "{class_name}" must contain at least one descriptor.')
            class_embeddings = self._encode_sentences(text_encoder, sentences, device)
            description_embeddings.append(class_embeddings)
            description_class_ids.append(
                torch.full(
                    (class_embeddings.size(0),),
                    class_idx,
                    dtype=torch.long,
                    device=device,
                )
            )

        description_embeddings = torch.cat(description_embeddings, dim=0)
        description_class_ids = torch.cat(description_class_ids, dim=0)
        centers, labels = _run_kmeans(
            description_embeddings, self.num_attr_clusters, self.kmeans_iters
        )

        attr_flag = torch.zeros(
            self.num_fg_classes, centers.size(0), dtype=torch.float32, device=device
        )
        for class_idx in range(self.num_fg_classes):
            active = labels[description_class_ids == class_idx].unique()
            attr_flag[class_idx, active] = 1.0

        attr_features = F.normalize(centers, dim=-1).transpose(0, 1).contiguous()

        bank_payload = {
            'attr_features': attr_features.cpu(),
            'attr_flag': attr_flag.cpu(),
            'fg_class_names': fg_class_names,
            'bg_index': self.bg_index,
            'num_fg_classes': self.num_fg_classes,
        }
        if self.attr_bank_path:
            bank_dir = os.path.dirname(self.attr_bank_path)
            if bank_dir:
                os.makedirs(bank_dir, exist_ok=True)
            torch.save(bank_payload, self.attr_bank_path)
        return bank_payload

    def _load_bank(self, class_names, device):
        if not self.attr_bank_path or not os.path.exists(self.attr_bank_path):
            return None

        payload = torch.load(self.attr_bank_path, map_location=device)
        if not isinstance(payload, dict):
            return None

        expected_fg_class_names = self._get_fg_class_names(class_names)
        saved_fg_class_names = payload.get('fg_class_names')
        if saved_fg_class_names != expected_fg_class_names:
            return None
        attr_features = payload.get('attr_features')
        attr_flag = payload.get('attr_flag')
        if not isinstance(attr_features, torch.Tensor) or not isinstance(attr_flag, torch.Tensor):
            return None
        if attr_features.ndim != 2 or attr_flag.ndim != 2:
            return None
        if attr_features.size(1) != self.num_attr_clusters:
            return None
        if attr_flag.shape != (self.num_fg_classes, self.num_attr_clusters):
            return None
        if payload.get('num_fg_classes') != self.num_fg_classes:
            return None
        if payload.get('bg_index') != self.bg_index:
            return None
        return payload

    def _ensure_bank(self, text_encoder, class_names, device):
        if not self.enabled or self._bank_ready:
            return

        payload = self._load_bank(class_names, device)
        if payload is None:
            payload = self._build_bank(text_encoder, class_names, device)

        self._attr_features = payload['attr_features'].to(device)
        self._attr_flag = payload['attr_flag'].to(device)
        self._fg_class_names = payload['fg_class_names']
        self._bank_ready = True

    def _split_bg_fg(self, text_embeddings):
        bg_embedding = text_embeddings[:, self.bg_index:self.bg_index + 1, :]
        fg_embeddings = torch.cat(
            [
                text_embeddings[:, :self.bg_index, :],
                text_embeddings[:, self.bg_index + 1:, :],
            ],
            dim=1,
        )
        return bg_embedding, fg_embeddings

    def _merge_bg_fg(self, fg_embeddings, bg_embedding):
        parts = []
        if self.bg_index > 0:
            parts.append(fg_embeddings[:, :self.bg_index, :])
        parts.append(bg_embedding)
        if self.bg_index < self.num_fg_classes:
            parts.append(fg_embeddings[:, self.bg_index:, :])
        return torch.cat(parts, dim=1)

    def _filter_attn_logits(self, attn_logits):
        if self._attr_flag.shape != attn_logits.shape[1:]:
            raise ValueError(
                'attr_flag shape must match [num_fg_classes, num_attr_clusters], '
                f'got {tuple(self._attr_flag.shape)} for logits {tuple(attn_logits.shape)}.'
            )

        active_mask = self._attr_flag.to(device=attn_logits.device, dtype=torch.bool)
        filtered_logits = torch.full_like(attn_logits, float('-inf'))

        for class_idx in range(attn_logits.size(1)):
            active_indices = torch.where(active_mask[class_idx])[0]
            active_count = active_indices.numel()
            if active_count == 0:
                raise ValueError(
                    f'Foreground class {class_idx} has no active attribute clusters.'
                )

            class_logits = attn_logits[:, class_idx, active_indices]
            if self.topk_keep_ratio is None:
                filtered_logits[:, class_idx, active_indices] = class_logits
                continue

            if not 0 < self.topk_keep_ratio <= 1:
                raise ValueError(
                    f'topk_keep_ratio must be in (0, 1], got {self.topk_keep_ratio}.'
                )
            keep_count = max(
                1,
                min(
                    active_count,
                    int(math.ceil(self.topk_keep_ratio * active_count)),
                ),
            )
            keep_logits, local_indices = torch.topk(
                class_logits, k=keep_count, dim=-1
            )
            selected_indices = active_indices[local_indices]
            filtered_logits[:, class_idx, :].scatter_(
                1, selected_indices, keep_logits
            )

        return filtered_logits

    def forward(self, text_embeddings, text_encoder, class_names):
        if not self.enabled:
            return text_embeddings

        self._ensure_bank(text_encoder, class_names, text_embeddings.device)
        bg_embedding, fg_embeddings = self._split_bg_fg(text_embeddings)

        fg_embeddings = F.normalize(fg_embeddings, dim=-1)
        attn_logits = torch.einsum('bkc,cm->bkm', fg_embeddings, self._attr_features)
        attn_logits = self._filter_attn_logits(attn_logits)

        corr = attn_logits.softmax(dim=-1)
        attr_context = torch.einsum('bkm,cm->bkc', corr, self._attr_features)
        fg_embeddings = F.normalize(
            fg_embeddings + self.fuse_weight * attr_context,
            dim=-1,
        )
        return self._merge_bg_fg(fg_embeddings, bg_embedding)
