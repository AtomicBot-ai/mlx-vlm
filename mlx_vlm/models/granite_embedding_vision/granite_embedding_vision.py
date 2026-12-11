from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..modernbert.modernbert import Model as ModernBert
from ..phi4mm.vision import SigLip2VisionModel
from ..pooling import EmbeddingOutput, cls_pooling, normalize_embeddings
from .config import ModelConfig
from .connector import Connector


@dataclass
class GraniteEmbeddingOutput(EmbeddingOutput):
    sentence_embedding: Optional[mx.array] = None
    token_embeddings: Optional[mx.array] = None
    attention_mask: Optional[mx.array] = None
    image_embeds: Optional[mx.array] = None


class VisionModel(SigLip2VisionModel):
    def __init__(self, config):
        super().__init__(config)
        if config.hidden_act != "gelu_pytorch_tanh":
            raise ValueError(f"Unsupported vision activation: {config.hidden_act}")
        for layer in self.encoder.layers:
            layer.mlp.activation_fn = nn.GELU(approx="tanh")

    def __call__(self, pixels, spatial_shapes, pixel_attention_mask):
        # Do not use the packed weight dtype when the patch projection is quantized.
        x = self.embeddings(
            pixels.astype(self.post_layernorm.weight.dtype), spatial_shapes
        )
        mask = pixel_attention_mask[:, None, None, :].astype(mx.bool_)
        x, _ = self.encoder(x, mask=mask)
        return self.post_layernorm(x) * pixel_attention_mask[..., None]


class Model(nn.Module):
    # Images are independent samples; the embeddings endpoint can batch them.
    is_dual_encoder = True

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.vision_model = VisionModel(config.vision_config)
        self.connector = Connector(config)
        self.text_model = ModernBert(config.text_config)
        self.additional_embedding = nn.Embedding(
            config.additional_vocab_size, config.text_config.hidden_size
        )
        self.projection = nn.Linear(
            config.text_config.hidden_size, config.embedding_dim, bias=False
        )

    def __call__(
        self,
        input_ids,
        pixel_values=None,
        attention_mask=None,
        pixel_attention_mask=None,
        spatial_shapes=None,
        position_ids=None,
        **kwargs,
    ):
        if attention_mask is None:
            attention_mask = mx.ones(input_ids.shape, mx.int32)
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                "input_ids and attention_mask must have matching (batch, sequence) shapes"
            )
        if bool(mx.any(attention_mask.sum(axis=1) == 0)):
            raise ValueError("Each input must contain at least one unmasked token")
        if position_ids is not None and position_ids.shape not in (
            (1, input_ids.shape[1]),
            input_ids.shape,
        ):
            raise ValueError("position_ids must have shape (1 or batch, sequence)")
        vocab = self.config.text_config.vocab_size
        if bool(
            mx.any(
                (input_ids < 0)
                | (input_ids >= vocab + self.config.additional_vocab_size)
            )
        ):
            raise ValueError("input_ids contains a token outside the model vocabulary")
        extra = input_ids >= vocab
        x = self.text_model.embeddings.tok_embeddings(mx.where(extra, 0, input_ids))
        x = mx.where(
            extra[..., None],
            self.additional_embedding(mx.maximum(input_ids - vocab, 0)),
            x,
        )
        image_mask = input_ids == self.config.image_token_id
        if pixel_values is not None:
            if spatial_shapes is None:
                raise ValueError("spatial_shapes is required with pixel_values")
            if spatial_shapes.shape != (pixel_values.shape[0], 2):
                raise ValueError("Expected one spatial shape per image")
            counts = spatial_shapes[:, 0] * spatial_shapes[:, 1]
            valid = mx.arange(pixel_values.shape[1])[None, :] < counts[:, None]
            if pixel_attention_mask is not None and not bool(
                mx.array_equal(pixel_attention_mask.astype(mx.bool_), valid)
            ):
                raise ValueError(
                    "pixel_attention_mask must match the contiguous spatial grids"
                )
            features = self.connector(
                self.vision_model(pixel_values, spatial_shapes, valid), spatial_shapes
            )
            slots = [
                i for i, flag in enumerate(image_mask.reshape(-1).tolist()) if flag
            ]
            if len(slots) != features.shape[0]:
                raise ValueError(
                    "Number of image tokens does not match image features; check truncation and patch budget"
                )
            flat = x.reshape(-1, x.shape[-1])
            flat[mx.array(slots)] = features.astype(x.dtype)
            x = flat.reshape(x.shape)
        elif bool(mx.any(image_mask)):
            raise ValueError("Image tokens require pixel_values")
        h = self.text_model.embeddings.norm(x)
        masks = self.text_model._masks(attention_mask, h.dtype)
        for layer in self.text_model.layers:
            h = layer(h, *masks, position_ids=position_ids)
        h = self.text_model.final_norm(h)
        single = normalize_embeddings(cls_pooling(h, attention_mask).astype(mx.float32))
        tokens = (
            normalize_embeddings(self.projection(h).astype(mx.float32))
            * attention_mask[..., None]
        )
        return GraniteEmbeddingOutput(
            last_hidden_state=h,
            text_embeds=single,
            sentence_embedding=single,
            token_embeddings=tokens,
            attention_mask=attention_mask,
            image_embeds=single if pixel_values is not None else None,
        )

    def sanitize(self, weights):
        weights = dict(weights)
        # Native load/convert reads root weights; the embedding loader also reads
        # Sentence Transformers module directories. Converted weights take priority.
        if (
            "projection.weight" not in weights
            and "2_Dense.linear.weight" not in weights
            and self.config.model_path
        ):
            sidecar = Path(self.config.model_path) / "2_Dense" / "model.safetensors"
            if sidecar.exists():
                weights.update(
                    {"2_Dense." + k: v for k, v in mx.load(str(sidecar)).items()}
                )
        out = {}
        for key, value in weights.items():
            if key.startswith("2_Dense.linear."):
                if "projection.weight" in weights:
                    continue
                key = key.replace("2_Dense.linear.", "projection.", 1)
            key = key.replace(
                "text_model.embeddings.tok_embeddings.additional_embedding.",
                "additional_embedding.",
            )
            out[key] = value
        return out

    @staticmethod
    def quant_predicate(path, module, **kwargs):
        return not any(
            name in path for name in ("position_embedding", "additional_embedding")
        )


def score_multi_vector(queries, documents, query_mask=None, document_mask=None):
    """Pairwise ColBERT MaxSim for padded (batch, tokens, dimensions) arrays."""
    if (
        queries.ndim != 3
        or documents.ndim != 3
        or queries.shape[-1] != documents.shape[-1]
    ):
        raise ValueError(
            "Expected query/document arrays of shape (batch, tokens, matching dimensions)"
        )
    if query_mask is None:
        query_mask = mx.any(queries != 0, axis=-1)
    if document_mask is None:
        document_mask = mx.any(documents != 0, axis=-1)
    if (
        query_mask.shape != queries.shape[:2]
        or document_mask.shape != documents.shape[:2]
    ):
        raise ValueError("Masks must match the embedding batch and token dimensions")
    if bool(mx.any(document_mask.sum(axis=1) == 0)):
        raise ValueError("Documents must contain at least one valid token")
    scores = mx.einsum("qih,djh->qdij", queries, documents)
    scores = mx.where(document_mask[None, :, None, :], scores, -float("inf"))
    return mx.where(query_mask[:, None, :], scores.max(axis=-1), 0).sum(axis=-1)
