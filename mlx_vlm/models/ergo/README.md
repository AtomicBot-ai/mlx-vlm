# Amazon Ergo

Text generation, reasoning, and tool calling for
[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo).
The model supports Amazon's serving tensor layout and the normalized MLX layout.
Packed MXFP4 expert weights and E8M0 scales are preserved, along with the
checkpoint's BF16 and FP32 parameters.

The full checkpoint is approximately 626 GB. Expert parallelism partitions
routed experts and their output normalization across workers; attention, shared
experts, embeddings, and the output head remain replicated. Every worker needs
access to the complete checkpoint on disk.

## Distributed generation

With the same MLX-VLM checkout and checkpoint available on each host:

```sh
MLX_METAL_FAST_SYNCH=1 mlx.launch --backend jaccl --hostfile /path/to/hosts.json \
  examples/sharded_generate.py \
  --backend jaccl --model /path/to/Ergo-MXFP4 \
  --cache-limit 0 --max-tokens 128 --temperature 0 \
  --prompt "Explain why the sky is blue."
```

The full model was tested across two 512 GB Apple M3 Ultra Macs with MLX 0.32.4
and fast synchronization enabled. This does not establish support for the
checkpoint's full advertised context length. The standard
[cluster APIs](../../../docs/cluster-api.md) also support this model.

## Response parsing

The model processor loads the checkpoint's tokenizer and chat template, separates
reasoning from answer text, and recognizes both end-of-turn tokens. The server
parses `<ctrl3>…<ctrl4>` JSON blocks into structured tool calls for streaming
and non-streaming requests. Send tool schemas in the standard `tools` field.

Keep the tokenizer files, chat template, and configuration with the weights.
See the source [model card and license](https://huggingface.co/Amazon-FMR/Ergo/tree/main)
for checkpoint usage terms.
