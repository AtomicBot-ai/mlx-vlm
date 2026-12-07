# Granite Embedding Vision R2

Native MLX support for [ibm-granite/granite-embedding-748m-vision-r2](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2), a bidirectional text and document-image retrieval model. A SigLIP2 NaFlex vision encoder and rectangular window Q-Former feed a ModernBERT text encoder.

Each forward pass returns:

- `text_embeds` / `sentence_embedding`: normalized 768-dimensional CLS vectors for cosine similarity.
- `token_embeddings`: normalized 128-dimensional token vectors for late interaction (MaxSim), with padding zeroed.
- `attention_mask`: the valid-token mask. Image outputs also expose `image_embeds` as an alias of the single-vector output.

## Text and page retrieval

```python
import mlx.core as mx
from PIL import Image

from mlx_vlm import load
from mlx_vlm.models.granite_embedding_vision import score_multi_vector

model, processor = load("ibm-granite/granite-embedding-748m-vision-r2")

queries = model(**processor(
    text=["How much did revenue grow in the third quarter?", "Hotel allowance"],
    task="query",
))
pages = model(**processor(images=[Image.open("report.png"), Image.open("policy.png")]))
text_documents = model(**processor(text=[
    "Revenue grew 17% in Q3, to $5.6 million.",
    "Hotel stays are capped at $250 per night.",
]))

single_scores = queries.text_embeds @ pages.text_embeds.T
multi_scores = score_multi_vector(queries.token_embeddings, pages.token_embeddings)
mx.eval(single_scores, multi_scores)
print(single_scores, multi_scores)
```

Use `task="query"` for query preprocessing: upstream expands one- and two-word queries and short queries in scripts without spaces. `query_language="fr"`, for example, selects the French template. Text documents use the default preprocessing.

Images retain their aspect ratio, with patch grids aligned to the connector's 4×4 windows. The default patch budget is 576–2880. Override it with `images_kwargs={"min_num_patches": 576, "max_num_patches": 1440}`. Batch padding is excluded from attention and MaxSim. Text-plus-image samples can use explicit `<image>` placeholders, in image order; truncating through an image raises an error.

The native processor uses Pillow/NumPy and does not require PyTorch or `trust_remote_code=True`. Call the processor directly for retrieval: the chat/generation API is not applicable to this encoder.

## Conversion and serving

The loader reads the upstream `2_Dense/model.safetensors` projection as well as the root checkpoint. Converted checkpoints contain this projection in the root weights.

```bash
python -m mlx_vlm.convert \
  --hf-path ibm-granite/granite-embedding-748m-vision-r2 \
  --mlx-path granite-vision-r2-4bit -q --q-bits 4

python -m mlx_vlm.server --embedding-model granite-vision-r2-4bit
```

The existing `/v1/embeddings` endpoint returns the 768-dimensional single vectors for text or image inputs. Use the Python API for query expansion, token vectors, and MaxSim scoring. Conversion keeps the vision tower in its original precision by default and quantizes eligible text/connector layers. Both 4-bit and 8-bit conversion are supported.

## Retrieval accuracy

On complete ViDoRe DocVQA, InfoVQA, and TabFQuAD test subsets (1,225 distinct queries, 1,070 pages), the three-dataset mean nDCG@5 was:

| Model | Multi-vector | Single-vector |
|---|---:|---:|
| Upstream PyTorch FP32 | 0.8169 | 0.7141 |
| MLX BF16 | 0.8178 | 0.7160 |
| MLX 8-bit | 0.8175 | 0.7162 |
| MLX 4-bit | 0.8139 | 0.7032 |

BF16 and 8-bit stayed close to upstream on this scope. The 4-bit single-vector score fell by 0.0108 (paired 95% interval: -0.0185 to -0.0033). Quantized variants retain BF16 vision weights. These are not full-suite ViDoRe scores.

## Functional validation

Validated against upstream revision `7998c8b63ecc66aa266005eff1bba8b920c1b2d5`: five queries (including short English/Chinese queries and a sequence crossing the local attention window), two text documents, and three synthetic document images with different aspect ratios.

- Native and upstream token IDs, attention masks, and patch grids matched. Normalized pixels differed by at most `1.2e-7` on this sample.
- FP32 single-vector cosine similarity exceeded `0.999998`; mean token-vector similarity exceeded `0.999990` on each input group.
- BF16, 8-bit, and 4-bit preserved all five complete image-retrieval rankings on this sample. Maximum relative MaxSim score differences from the FP32 reference were 0.25%, 0.20%, and 3.37%, respectively.
- A few BF16 image-token vectors differed more (minimum cosine 0.8105, mean 0.9989). This small functional check does not establish benchmark-level retrieval accuracy or output identity.

Tests cover padded text and rectangular image batches, both output heads, explicit positions, short-query processing, invalid image slots, MaxSim padding, original/converted checkpoint loading, and quantized round trips.

## Source

Architecture and preprocessing follow IBM's [checkpoint implementation](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2/tree/main), released under [Apache 2.0](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2/blob/main/LICENSE). Shared ModernBERT, SigLIP2, interpolation, and Q-Former components are reused from MLX-VLM.
