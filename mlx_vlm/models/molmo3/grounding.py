"""Molmo3 pointing and segmentation heads (adapted from Ai2's Apache-2.0 implementation)."""

import math
from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .language import rope

SMALL_VALUE = -1000000.0
MASK_EDGES = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


@dataclass
class Molmo3Grounding:
    point_ids: list
    mask_anchors: list
    mask_scores: list
    no_point: Optional[float] = None


class GroundingState:
    def __init__(self, batch_size):
        for name in ("patch", "subpatch", "loc", "rotate_by"):
            setattr(self, name, [0] * batch_size)
        self.patch_resolved = [False] * batch_size
        self.list_started = [False] * batch_size
        self.last_patch_token = [None] * batch_size
        self.prev_token = [None] * batch_size
        self.results = [Molmo3Grounding([], [], []) for _ in range(batch_size)]
        self.image = None


@dataclass
class ImageContext:
    token_pooling: mx.array
    image_features: mx.array
    vit_features: mx.array
    conv: mx.array
    diffusion_weights: mx.array
    input_ids: mx.array


class MlpMerge(nn.Module):
    def __init__(self, in1, in2, hidden, out):
        super().__init__()
        self.w_in1 = nn.Linear(in1, 2 * hidden, bias=False)
        self.w_in2 = nn.Linear(in2, 2 * hidden, bias=False)
        self.w_out = nn.Linear(hidden, out)

    def __call__(self, x1, x2):
        x, gate = mx.split(self.w_in1(x1) + self.w_in2(x2), 2, axis=-1)
        return self.w_out(x * nn.silu(gate))


class SubpatchConv(nn.Module):
    def __init__(self, dim, hidden, kernel):
        super().__init__()
        self.proj = nn.Conv2d(dim, hidden, 1)
        self.conv = nn.Conv2d(hidden, hidden, kernel, padding=kernel // 2)

    def __call__(self, features, grid):
        batch, n, dim = features.shape
        x = features.reshape(-1, grid, grid, dim)
        return self.conv(nn.gelu(self.proj(x))).reshape(batch, n, -1)


class MaskAffinity(nn.Module):
    def __init__(self, dim, n_locations):
        super().__init__()
        self.upscale = math.isqrt(n_locations)
        self.conv = nn.Conv2d(dim, len(MASK_EDGES) * n_locations, 3, padding=1)

    def __call__(self, features, grid):
        x = self.conv(features.reshape(-1, grid, grid, features.shape[-1]))
        r = self.upscale
        return (
            x.reshape(-1, grid, grid, 8, r, r)
            .transpose(0, 3, 1, 4, 2, 5)
            .reshape(-1, 8, grid * r, grid * r)
        )


def diffuse_mask(mask, weights, steps):
    h, w = mask.shape[-2:]
    bounded = mx.tanh(weights) / len(MASK_EDGES)
    for _ in range(steps):
        # Replicate padding, including corners.
        padded = mx.concatenate([mask[..., :1, :], mask, mask[..., -1:, :]], -2)
        padded = mx.concatenate([padded[..., :1], padded, padded[..., -1:]], -1)
        delta = mx.zeros_like(mask)
        for i, (dy, dx) in enumerate(MASK_EDGES):
            delta = delta + bounded[:, i : i + 1] * (
                padded[..., 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] - mask
            )
        mask = mask + delta
    return mask


class GroundingMixin:
    """Methods shared by prefill feedback and autoregressive grounding."""

    def image_pos_ids(self, input_ids, n_tokens):
        cfg = self.config
        ids = np.array(input_ids)
        result = np.zeros((ids.shape[0], n_tokens), dtype=np.int32)
        for b, row in enumerate(ids):
            high = row == cfg.image_patch_id
            image = high | (row == cfg.image_low_res_id)
            starts = (row == cfg.low_res_image_start_token_id) | (
                row == cfg.frame_start_token_id
            )
            owner = (np.cumsum(starts) - 1)[image]
            high = high[image]
            pos = np.zeros(len(owner), dtype=np.int32)
            offset = 0
            for i in np.unique(owner):
                rows = owner == i
                local = np.maximum(np.cumsum(high[rows]) - 1, 0)
                pos[rows] = local + offset
                offset += int(local.max()) + 1
            result[b, : len(pos)] = pos
        return mx.array(result)

    def build_image_cache(self, hidden, context):
        c = self.config
        pooling = context.token_pooling
        b, p, s = pooling.shape
        q, sub, loc = c.point_query_dims
        n_locs = c.subpatch_location_size**2
        valid = np.array((pooling >= 0).any(-1))
        ids = np.array(context.input_ids)
        is_high = ids == c.image_patch_id
        is_image = is_high | (ids == c.image_low_res_id)
        token_rows = tuple(mx.array(x) for x in np.nonzero(valid))
        image_rows = tuple(mx.array(x) for x in np.nonzero(is_image))
        x_image = mx.zeros((b, p, hidden.shape[-1]), dtype=hidden.dtype)
        x_image[token_rows] = self.x_norm(hidden)[image_rows]
        positions = self.image_pos_ids(context.input_ids, p)
        patch_k = (
            rope(self.patch_k(x_image), positions, c.pointer_rope_theta)
            * mx.array(valid)[..., None]
        )
        high_tokens = np.zeros_like(valid)
        high_tokens[valid] = is_high[is_image]
        patch_mask = (pooling >= 0) & mx.array(high_tokens)[..., None]
        vit = self.subpatch_hidden(context.vit_features)
        keys = self.subpatch_loc_k(
            vit + context.conv.astype(vit.dtype), x_image[:, :, None]
        )
        subpatch_k, loc_k = mx.split(keys, [sub], axis=-1)
        counts = valid.sum(-1)
        return dict(
            patch_k=patch_k,
            patch_mask=patch_mask,
            subpatch_k=subpatch_k,
            loc_k=loc_k.reshape(b, p, s, n_locs, loc),
            vit_features=vit,
            image_features=context.image_features,
            token_offset=np.r_[0, counts.cumsum()[:-1]].tolist(),
            image_pos_ids=positions,
            token_pooling=pooling,
            diffusion_weights=context.diffusion_weights,
        )

    def add_grounding_feedback(self, x, state):
        c, image = self.config, state.image
        for b, token in enumerate(state.prev_token):
            if (
                token in (c.point_patch_id, c.center_patch_id)
                and state.patch_resolved[b]
            ):
                x[b, -1] = x[b, -1] + image["image_features"][
                    image["token_offset"][b] + state.patch[b]
                ].astype(x.dtype)
            elif token == c.point_subpatch_id:
                features = image["vit_features"][b, state.patch[b], state.subpatch[b]]
                x[b, -1] = x[b, -1] + self.build_subpatch_embeddings(features).astype(
                    x.dtype
                )
            elif token == c.point_loc_id:
                x[b, -1] = x[b, -1] + self.build_location_embeddings(
                    mx.array(state.loc[b])
                ).astype(x.dtype)
        return x

    def add_input_point_feedback(self, x, input_ids, input_point_ids, context):
        c = self.config
        ids = np.array(input_ids)
        counts = np.array((context.token_pooling >= 0).any(-1)).sum(-1)
        offsets = np.r_[0, counts.cumsum()[:-1]]
        for b, row in enumerate(ids):
            nxt = np.r_[row[1:], -1]
            patches = np.flatnonzero(
                np.isin(row, [c.point_patch_id, c.center_patch_id])
                & np.isin(nxt, [c.point_subpatch_id, c.seg_mask_id])
            )
            subs = np.flatnonzero(row == c.point_subpatch_id)
            locs = np.flatnonzero(row == c.point_loc_id)
            points = (
                np.array(input_point_ids[b])
                if input_point_ids is not None
                else np.zeros((0, 3), dtype=np.int32)
            )
            points = points[points[:, 0] >= 0]
            real_points = points[points[:, 1] >= 0]
            if (
                len(points) != len(patches)
                or len(real_points) != len(subs)
                or len(subs) != len(locs)
            ):
                raise ValueError(
                    "Grounding tokens need matching input_point_ids from the processor"
                )
            for i, (patch, sub, loc) in enumerate(points.tolist()):
                x[b, patches[i] + 1] = x[b, patches[i] + 1] + context.image_features[
                    int(offsets[b]) + patch
                ].astype(x.dtype)
            for i, (patch, sub, loc) in enumerate(real_points.tolist()):
                features = self.subpatch_hidden(context.vit_features[b, patch, sub])
                x[b, subs[i] + 1] = x[b, subs[i] + 1] + self.build_subpatch_embeddings(
                    features
                ).astype(x.dtype)
                x[b, locs[i] + 1] = x[b, locs[i] + 1] + self.build_location_embeddings(
                    mx.array(loc)
                ).astype(x.dtype)
        return x

    def patch_logits(self, h, b, state):
        image = state.image
        query = self.patch_q(h)
        query = rope(
            query,
            image["image_pos_ids"][b, state.rotate_by[b]],
            self.config.pointer_rope_theta,
        )
        logits = (
            image["patch_k"][b].astype(mx.float32)
            @ query.astype(mx.float32)
            / math.sqrt(query.shape[-1])
        )
        logits = mx.where(image["patch_mask"][b].any(-1), logits, SMALL_VALUE)
        return mx.concatenate([logits, mx.zeros((1,))])

    def mask_scores(self, h, b, state):
        c, image = self.config, state.image
        q, s, _ = c.point_query_dims
        tok, vit, loc = mx.split(self.mask_q(h).astype(mx.float32), [q, q + s], -1)
        tok = rope(tok, image["image_pos_ids"][b, state.patch[b]], c.pointer_rope_theta)
        scores = (
            (image["patch_k"][b].astype(mx.float32) @ tok)[:, None, None] / math.sqrt(q)
            + (image["subpatch_k"][b].astype(mx.float32) @ vit)[..., None]
            / math.sqrt(s)
            + (image["loc_k"][b].astype(mx.float32) @ loc) / math.sqrt(loc.shape[-1])
        )
        grid, r = c.vision_config.grid_size, c.subpatch_location_size
        weights = image["diffusion_weights"]
        n_crops = weights.shape[0] // image["token_pooling"].shape[0]
        weights = weights[b * n_crops : (b + 1) * n_crops]
        pooling = image["token_pooling"][b]
        rows = tuple(mx.array(x) for x in np.nonzero(np.array(pooling >= 0)))
        indices = pooling[rows]
        raster = mx.zeros((n_crops * grid * grid, r * r), dtype=scores.dtype)
        raster[indices] = scores[rows]
        mask = (
            raster.reshape(n_crops, grid, grid, r, r)
            .transpose(0, 1, 3, 2, 4)
            .reshape(n_crops, 1, grid * r, grid * r)
        )
        mask = diffuse_mask(mask, weights.astype(mask.dtype), c.mask_diffusion_steps)
        mask = (
            mask.reshape(n_crops, grid, r, grid, r)
            .transpose(0, 1, 3, 2, 4)
            .reshape(-1, r * r)
        )
        scores[rows] = mask[indices]
        return mx.where(image["patch_mask"][b][..., None], mx.sigmoid(scores), -1.0)

    def resolve_grounding(self, tokens, hidden, logits, state):
        c = self.config
        ground = mx.array(c.grounding_token_ids)
        hidden = self.x_norm(hidden)
        for b, token in enumerate(tokens.tolist()):
            row = logits[b, -1]
            if c.corresponding_patch_id is not None:
                row[c.corresponding_patch_id] = SMALL_VALUE
            if token in (c.point_patch_id, c.center_patch_id):
                state.last_patch_token[b] = token
                picks = self.patch_logits(hidden[b], b, state)
                end = picks.shape[0] - 1
                if token == c.center_patch_id:
                    choice = int(mx.argmax(picks[:-1]))
                else:
                    no_point = float(mx.softmax(picks)[-1])
                    if state.results[b].no_point is None:
                        state.results[b].no_point = no_point
                    if not state.list_started[b]:
                        if 1 - no_point > c.presence_threshold:
                            picks[-1] = SMALL_VALUE
                        else:
                            picks[:-1] = SMALL_VALUE
                    choice = int(mx.argmax(picks))
                    state.list_started[b] = choice != end
                state.patch_resolved[b] = choice != end
                if choice == end:
                    state.patch[b] = state.rotate_by[b] = 0
                    row[ground] = SMALL_VALUE
                else:
                    state.patch[b] = choice
                    if token != c.center_patch_id:
                        state.rotate_by[b] = choice
                    allowed = row[ground]
                    row = mx.full(row.shape, SMALL_VALUE, dtype=row.dtype)
                    row[ground] = allowed
            elif token == c.seg_mask_id:
                state.results[b].mask_scores.append(
                    np.array(self.mask_scores(hidden[b], b, state))
                )
                state.results[b].mask_anchors.append(state.patch[b])
            elif token == c.point_subpatch_id:
                keys = state.image["subpatch_k"][b, state.patch[b]]
                query = self.subpatch_q(hidden[b])
                state.subpatch[b] = int(
                    mx.argmax(keys.astype(mx.float32) @ query.astype(mx.float32))
                )
                row[c.point_loc_id] = 100000
            elif token == c.point_loc_id:
                state.loc[b] = int(mx.argmax(self.loc_q(hidden[b])))
                state.results[b].point_ids.append(
                    (state.patch[b], state.subpatch[b], state.loc[b])
                )
                if state.last_patch_token[b] == c.center_patch_id:
                    row[c.center_patch_id] = SMALL_VALUE
            else:
                row[mx.array([c.seg_mask_id, c.point_subpatch_id, c.point_loc_id])] = (
                    SMALL_VALUE
                )
            logits[b, -1] = row
            state.prev_token[b] = token
        return logits
