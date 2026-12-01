import math

import torch

from torch_geometric.nn import DMoNPooling


def test_dmon_pooling():
    batch_size, num_nodes, channels, num_clusters = (2, 20, 16, 10)
    x = torch.randn((batch_size, num_nodes, channels))
    adj = torch.ones((batch_size, num_nodes, num_nodes))
    mask = torch.randint(0, 2, (batch_size, num_nodes), dtype=torch.bool)

    pool = DMoNPooling([channels, channels], num_clusters)
    assert str(pool) == 'DMoNPooling(16, num_clusters=10)'

    s, x, adj, spectral_loss, ortho_loss, cluster_loss = pool(x, adj, mask)
    assert s.size() == (2, 20, 10)
    assert x.size() == (2, 10, 16)
    assert adj.size() == (2, 10, 10)
    assert -1 <= spectral_loss <= 0.5
    assert 0 <= ortho_loss <= math.sqrt(2)
    assert 0 <= cluster_loss <= math.sqrt(num_clusters) - 1


def test_dmon_pooling_batched_losses_match_single_graphs():
    num_nodes, channels, num_clusters = [10, 6, 3], 8, 4
    max_num_nodes = max(num_nodes)
    batch_size = len(num_nodes)

    x = torch.randn(batch_size, max_num_nodes, channels)
    adj = torch.rand(batch_size, max_num_nodes, max_num_nodes) > 0.5
    adj = (adj | adj.transpose(1, 2)).float()
    mask = torch.zeros(batch_size, max_num_nodes, dtype=torch.bool)
    for i, n in enumerate(num_nodes):
        mask[i, :n] = True
    adj = adj * mask.unsqueeze(1) * mask.unsqueeze(2)

    pool = DMoNPooling([channels, channels], num_clusters)
    pool.eval()

    out = pool(x, adj, mask)
    assert out[5].dim() == 0

    outs = [
        pool(x[i:i + 1, :n], adj[i:i + 1, :n, :n])
        for i, n in enumerate(num_nodes)
    ]
    for j in [3, 4, 5]:  # spectral_loss, ortho_loss, cluster_loss
        expected = torch.stack([o[j] for o in outs]).mean()
        assert torch.allclose(out[j], expected, atol=1e-6)
