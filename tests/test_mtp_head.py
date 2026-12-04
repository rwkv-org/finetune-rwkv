"""CPU-only tests for the LightMTP head."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtp.head import MTPHead, probabilistic_acceptance  # noqa: E402


def test_mtp_head_loss_and_backward():
    torch.manual_seed(0)
    hidden, ffn, depth, seq = 8, 16, 2, 10
    head = MTPHead(hidden, ffn, depth=depth, loss_chunk=4)
    output_head = nn.Linear(hidden, 32, bias=False)

    hidden_states = torch.randn(1, seq, hidden)
    token_embeds = torch.randn(1, seq, hidden)
    targets = torch.randint(0, 32, (1, seq - 1))
    targets[:, :2] = -100

    loss = head.loss(
        hidden_states, token_embeds, targets, output_head,
        nn.CrossEntropyLoss(), step_weights=[0.5, 0.5],
    )
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()

    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_probabilistic_acceptance_bounds():
    draft = torch.randn(2, 5, 11)
    target = torch.randn(2, 5, 11)
    accept = probabilistic_acceptance(draft, target)
    assert accept.shape == (2, 5)
    assert (accept >= 0).all() and (accept <= 1).all()
