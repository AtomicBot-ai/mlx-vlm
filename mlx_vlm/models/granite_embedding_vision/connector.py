from dataclasses import fields

import mlx.core as mx
import mlx.nn as nn

from ..granite4_vision.qformer import Blip2QFormerModel, QFormerConfig
from ..interpolate import resize_bilinear_nhwc


class Connector(nn.Module):
    """Window Q-Former over rectangular NaFlex grids, followed by row separators."""

    def __init__(self, config):
        super().__init__()
        self.query_side, self.window_side = map(int, config.downsample_rate.split("/"))
        q, w = self.query_side, self.window_side
        if q < 1 or w % q:
            raise ValueError(
                "downsample_rate must have a positive query side dividing the window"
            )
        self.spatial_offset = config.qformer_spatial_offset
        if self.spatial_offset is not None and (
            w != 2 * q or self.spatial_offset not in range(4)
        ):
            raise ValueError(
                "qformer_spatial_offset requires a 2x reduction and an offset in [0, 3]"
            )
        vision_dim, text_dim = (
            config.vision_config.hidden_size,
            config.text_config.hidden_size,
        )
        self.norm = nn.LayerNorm(vision_dim, eps=1e-6)
        self.query = mx.zeros((1, q * q, vision_dim))
        self.image_positions = mx.zeros((1, w * w, vision_dim))
        allowed = {f.name for f in fields(QFormerConfig)}
        self.qformer = Blip2QFormerModel(
            QFormerConfig(
                **{k: v for k, v in config.qformer_config.items() if k in allowed}
            )
        )
        self.out_linear = nn.Linear(vision_dim, text_dim)
        self.pos_embed = (
            mx.zeros((config.projector_pos_embed_grid_size**2, text_dim))
            if config.use_projector_pos_embed
            else None
        )
        self.newline = mx.zeros((text_dim,)) if config.use_image_newline else None

    @staticmethod
    def _window(x, h, w, side):
        return (
            x.reshape(-1, h // side, side, w // side, side, x.shape[-1])
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(-1, side * side, x.shape[-1])
        )

    def __call__(self, image_features, spatial_shapes):
        enc, queries, shapes = [], [], []
        q, w = self.query_side, self.window_side
        for i, (h, width) in enumerate(spatial_shapes.tolist()):
            if (
                h <= 0
                or width <= 0
                or h % w
                or width % w
                or h * width > image_features.shape[1]
            ):
                raise ValueError(
                    f"Invalid or unaligned patch grid {h}x{width} for window {w}"
                )
            x = self.norm(image_features[i, : h * width])
            nh, nw, ratio = h // w * q, width // w * q, w // q
            blocks = x.reshape(nh, ratio, nw, ratio, -1)
            if self.spatial_offset is None:
                down = blocks.mean(axis=(1, 3))
            else:
                row, col = divmod(self.spatial_offset, 2)
                down = blocks[:, row, :, col]
            enc.append(self._window(x, h, width, w))
            queries.append(self._window(down, nh, nw, q))
            shapes.append((nh, nw, (h // w) * (width // w)))
        out = self.qformer(
            mx.concatenate(queries) + self.query,
            mx.concatenate(enc) + self.image_positions,
        )
        outputs, offset = [], 0
        for h, width, count in shapes:
            x = out[offset : offset + count].reshape(h // q, width // q, q, q, -1)
            x = x.transpose(0, 2, 1, 3, 4).reshape(h, width, -1)
            x = self.out_linear(x)
            if self.pos_embed is not None:
                g = int(self.pos_embed.shape[0] ** 0.5)
                pe = resize_bilinear_nhwc(
                    self.pos_embed.reshape(1, g, g, -1).astype(mx.float32),
                    (h, width),
                    align_corners=False,
                    antialias=True,
                    training=self.training,
                )
                x = x + pe[0].astype(x.dtype)
            if self.newline is not None:
                x = mx.concatenate(
                    [x, mx.broadcast_to(self.newline, (h, 1, x.shape[-1]))], axis=1
                )
            outputs.append(x.reshape(-1, x.shape[-1]))
            offset += count
        return mx.concatenate(outputs)
