"""Tests for device selection and seeding."""

import torch

from breastcancer.device import get_device, seed_everything


def test_get_device_returns_torch_device() -> None:
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in {"cuda", "mps", "cpu"}


def test_get_device_can_be_forced_to_cpu() -> None:
    assert get_device("cpu") == torch.device("cpu")


def test_seeding_makes_torch_rand_reproducible() -> None:
    seed_everything(42)
    first = torch.rand(5)
    seed_everything(42)
    second = torch.rand(5)
    assert torch.equal(first, second)
