import os

import pytest

# float32 matmul runs at TF32 precision on hardware with matrix units, which is
# looser than the float32 references these tests compare against. Set rather than
# setdefault, so an inherited MLX_ENABLE_TF32=1 doesn't leak into the test run.
os.environ["MLX_ENABLE_TF32"] = "0"


def pytest_sessionfinish(session, exitstatus):
    """Release thread-local MLX resources before Python finalization."""
    del session, exitstatus

    import mlx.core as mx

    clear_streams = getattr(mx, "clear_streams", None)
    if clear_streams is not None:
        clear_streams()


@pytest.fixture
def mistral5_params():
    """Tiny native model with all four sublayer types and a bundled draft."""
    dsa = dict(topk=3, n_heads=2, head_dim=32, norm_eps=1e-6)
    return dict(
        dim=64,
        hidden_dim=128,
        vocab_size=96,
        n_heads=2,
        n_kv_heads=1,
        head_dim=32,
        n_layers=7,
        hybrid_layer_pattern="M-M*EME",
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        max_position_embeddings=4096,
        gdp=dict(
            n_qk_heads=2,
            n_v_heads=2,
            qk_head_dim=32,
            v_head_dim=16,
            conv_kernel_size=4,
            num_householder=3,
            decay={"lower_bound": -20.0},
        ),
        dsa=dsa,
        moe=dict(
            num_experts=4,
            num_experts_per_tok=2,
            expert_latent_dim=64,
            expert_hidden_dim=128,
            routed_scale=3.16,
            router_bias_space="score",
        ),
        mtp=dict(n_layers=1, dsa=dsa.copy(), shortcut_moe=True, depth=3),
        residual=dict(
            wide_residual=dict(num_residuals=3, retention=dict(max_forget=0.1))
        ),
        vision_encoder=dict(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_hidden_layers=1,
            patch_size=4,
            image_size=32,
            spatial_merge_size=2,
            image_token_id=10,
        ),
    )
