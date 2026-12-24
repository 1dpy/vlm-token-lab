import pytest
import torch

from vlm_lab.compression import fuse, select, shorten


def test_topk_keeps_raster_order_and_breaks_ties_by_position():
    assert select(torch.tensor([2, 2, 8, 0]), count=2).tolist() == [0, 2]


def test_concentration_changes_budget():
    assert select(torch.tensor([0.8, 0.1, 0.1]), mass=0.7).tolist() == [0]
    assert len(select(torch.ones(10), mass=0.7)) == 7
    assert len(select(torch.ones(10), mass=1.0)) == 10


@pytest.mark.parametrize("values", [[], [0, 0], [-1, 1], [float("nan")], [float("inf")]])
def test_invalid_scores(values):
    with pytest.raises(ValueError):
        select(torch.tensor(values))


def test_locality_and_weight():
    # Last feature is nearly identical but outside the anchor neighborhood.
    x = torch.tensor([[1., 0.], [0.8, 0.6], [1., 0.]])
    out = fuse(x, torch.tensor([0]), grid=(1, 3), threshold=0.7)
    assert out.owner.tolist() == [0, 0, -1]
    torch.testing.assert_close(out.features[0], (x[0] + 0.8 * x[1]) / 1.8)


def test_low_similarity_is_not_merged():
    x = torch.eye(2)
    out = fuse(x, torch.tensor([0]), grid=(2, 1))
    assert out.owner.tolist() == [0, -1]
    torch.testing.assert_close(out.features, x[:1])


def test_unique_owner_for_equal_neighbors():
    x = torch.tensor([[1., 0.], [2., 0.], [1., 0.]])
    out = fuse(x, torch.tensor([0, 2]), grid=(1, 3))
    assert out.owner.tolist() == [0, 0, 2]
    torch.testing.assert_close(out.features[:, 0], torch.tensor([1.5, 1.]))


def test_preserve_all_is_identity():
    x = torch.randn(6, 3)
    torch.testing.assert_close(fuse(x, torch.arange(6), grid=(2, 3)).features, x)


@pytest.mark.parametrize("bad", [[-1], [0, 0], [2], [1, 0]])
def test_reject_illegal_indices(bad):
    with pytest.raises(ValueError):
        fuse(torch.eye(2), torch.tensor(bad), grid=(2, 1))


def test_slot_alignment():
    ids = torch.tensor([10, 99, 99, 99, 11, 12])
    assert shorten(ids, 99, torch.tensor([0, 2]), 3).tolist() == [10, 99, 99, 11, 12]
    with pytest.raises(ValueError):
        shorten(ids, 99, torch.tensor([0, 2]), 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_gpu_agree():
    x = torch.tensor([[1., 0.], [0.9, 0.3], [0.1, 0.95], [0., 1.]])
    keep = torch.tensor([0, 3])
    cpu = fuse(x, keep, grid=(2, 2))
    gpu = fuse(x.cuda().half(), keep.cuda(), grid=(2, 2))
    torch.testing.assert_close(gpu.features.float().cpu(), cpu.features, atol=1e-3, rtol=0)
    assert gpu.owner.tolist() == cpu.owner.tolist()
