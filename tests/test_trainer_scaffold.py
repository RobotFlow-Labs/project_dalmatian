import pytest

torch = pytest.importorskip("torch")

from anima_dalmatian.trainer import UAVGenConditioning, build_scheduler


def test_conditioning_encoder_shapes():
    dim = 64
    module = UAVGenConditioning(dim=dim, prototype_dim=32, num_fourier_bands=4, heads=4)
    batch, num_proto, num_tokens = 2, 5, 3
    proto_emb = torch.randn(batch, num_proto, 32)
    proto_boxes = torch.rand(batch, num_proto, 4)
    text_global = torch.randn(batch, num_tokens, dim)
    text_instance = torch.randn(batch, num_tokens, dim)

    bundle = module(proto_emb, proto_boxes, text_global, text_instance)

    assert bundle.prototype_tokens.shape == (batch, num_proto, dim)
    assert bundle.text_global.shape == (batch, num_tokens, dim)
    assert bundle.text_instance.shape == (batch, num_tokens, dim)
    fused = bundle.fused()
    assert fused.shape == (batch, num_tokens * 2 + num_proto, dim)


def test_scheduler_flow_matching_interp_matches_paper_interpretation():
    sched = build_scheduler("flow_matching", total_steps=100)
    clean = torch.zeros(2, 3, 4, 4)
    noise = torch.ones_like(clean)
    timesteps = torch.tensor([0.0, 1.0])
    noisy = sched.add_noise(clean, noise, timesteps)
    assert torch.allclose(noisy[0], torch.zeros_like(clean[0]))
    assert torch.allclose(noisy[1], torch.ones_like(clean[1]))
    target = sched.target(clean, noise)
    assert torch.allclose(target, noise - clean)
