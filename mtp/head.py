"""LightMTP draft head: a shared MLP-only block, reused at every depth.

Layout matches RWKV-PEFT / DeepSpec ``lightmlp``::

    x = proj([norm_e(token_emb), norm_h(hidden)])
    x = hidden + x
    x = x + down(silu(gate(norm_mlp(x))) * up(norm_mlp(x)))
    logits = lm_head(norm_out(x))

The base model and its LM head are frozen; only the block is trained.
"""
from __future__ import annotations

import torch
from torch import nn


def probabilistic_acceptance(draft_logits: torch.Tensor,
                              target_logits: torch.Tensor) -> torch.Tensor:
    """DeepSpec acceptance: ``1 - TV(p_draft, p_target)`` per position."""
    draft = torch.softmax(draft_logits.detach().float(), dim=-1)
    target = torch.softmax(target_logits.detach().float(), dim=-1)
    return (1.0 - 0.5 * (draft - target).abs().sum(dim=-1)).clamp_(0.0, 1.0)


class LightMTPBlock(nn.Module):
    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.norm_e = nn.LayerNorm(hidden)
        self.norm_h = nn.LayerNorm(hidden)
        self.proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.norm_mlp = nn.LayerNorm(hidden)
        self.gate = nn.Linear(hidden, ffn, bias=False)
        self.up = nn.Linear(hidden, ffn, bias=False)
        self.down = nn.Linear(ffn, hidden, bias=False)
        self.norm_out = nn.LayerNorm(hidden)

    def forward(self, hidden: torch.Tensor,
                token_emb: torch.Tensor) -> torch.Tensor:
        x = self.proj(torch.cat([self.norm_e(token_emb),
                                 self.norm_h(hidden)], dim=-1))
        x = hidden + x
        mlp_in = self.norm_mlp(x)
        x = x + self.down(torch.nn.functional.silu(self.gate(mlp_in))
                          * self.up(mlp_in))
        return x

    def head_logits(self, hidden: torch.Tensor,
                    head: nn.Module) -> torch.Tensor:
        return head(self.norm_out(hidden))


class MTPHead(nn.Module):
    def __init__(self, hidden: int, ffn: int, depth: int = 4,
                 loop: bool = True, loss_chunk: int = 2048):
        super().__init__()
        if depth < 1:
            raise ValueError("MTP depth must be >= 1")
        self.depth = depth
        self.loop = loop
        self.blocks = nn.ModuleList(
            [LightMTPBlock(hidden, ffn) for _ in range(1 if loop else depth)]
        )
        self.loss_chunk = loss_chunk
        self.last_step_losses: list[float] = []
        self.last_step_accept: list[float] = []
        self.last_step_accept_sums: list[float] = []
        self.last_step_accept_counts: list[int] = []
        self.last_step_accuracy: list[float] = []
        self.last_step_correct_sums: list[int] = []
        self.last_step_correct_counts: list[int] = []
        self.last_tau_sum = 0.0
        self.last_tau_count = 0
        self.last_tau_greedy_sum = 0.0
        self.last_tau_greedy_count = 0
        self.last_step_expected_tokens: float | None = None
        self.last_step_tau_greedy: float | None = None

    @staticmethod
    def step_weights(beta: float, num_steps: int) -> list[float]:
        if num_steps <= 0:
            return []
        raw = [beta ** k for k in range(num_steps)]
        total = sum(raw)
        return [w / total for w in raw]

    def _block_for(self, depth: int) -> LightMTPBlock:
        return self.blocks[0] if self.loop else self.blocks[depth - 1]

    def iter_hidden(self, hidden: torch.Tensor, token_embeds: torch.Tensor):
        total = hidden.size(1)
        h = hidden
        for depth in range(1, self.depth + 1):
            span = total - depth - 1
            if span <= 0:
                break
            block = self._block_for(depth)
            h = block(h[:, :span], token_embeds[:, depth:depth + span])
            yield depth, block, h

    def loss(self, hidden: torch.Tensor, token_embeds: torch.Tensor,
             targets: torch.Tensor, head: nn.Module, criterion: nn.Module,
             step_weights: list[float] | None = None,
             base_logits: torch.Tensor | None = None) -> torch.Tensor:
        """``targets[i] == input_ids[i+1]``; -100 is ignored."""
        losses: list[torch.Tensor] = []
        accept_series: list[torch.Tensor] = []
        valid_series: list[torch.Tensor] = []
        correct_series: list[torch.Tensor] = []
        accepts: list[float] = []
        accept_sums: list[float] = []
        accept_counts: list[int] = []
        accuracies: list[float] = []
        correct_sums: list[int] = []
        correct_counts: list[int] = []
        vocab = head.out_features

        for depth, block, h in self.iter_hidden(hidden, token_embeds):
            span = h.size(1)
            bsz = h.size(0)
            depth_loss = None
            valid_total = 0
            accept_positions = None
            valid_positions = None
            correct_positions = None
            if base_logits is not None:
                accept_positions = torch.zeros(
                    (bsz, span), dtype=torch.float32, device=h.device)
                valid_positions = torch.zeros(
                    (bsz, span), dtype=torch.bool, device=h.device)
                correct_positions = torch.zeros(
                    (bsz, span), dtype=torch.bool, device=h.device)

            for start in range(0, span, self.loss_chunk):
                stop = min(start + self.loss_chunk, span)
                logits = block.head_logits(h[:, start:stop], head)
                tgt = targets[:, depth + start:depth + stop].reshape(-1)
                valid = tgt != -100
                count = int(valid.sum())
                if not count:
                    continue
                chunk_loss = criterion(
                    logits.float().reshape(-1, vocab)[valid], tgt[valid])
                term = chunk_loss * count
                depth_loss = term if depth_loss is None else depth_loss + term
                valid_total += count
                if base_logits is not None:
                    verify = base_logits[:, depth + start:depth + stop]
                    acc = probabilistic_acceptance(logits, verify)
                    correct = ((logits.argmax(dim=-1)
                                == verify.argmax(dim=-1))
                               & valid.reshape(acc.shape))
                    accept_positions[:, start:stop] = acc
                    valid_positions[:, start:stop] = valid.reshape(acc.shape)
                    correct_positions[:, start:stop] = correct
            if depth_loss is None:
                continue
            losses.append(depth_loss / valid_total)
            if base_logits is not None:
                accept_sum = float(accept_positions[valid_positions].sum())
                correct_sum = int(correct_positions[valid_positions].sum())
                accepts.append(accept_sum / valid_total)
                accept_sums.append(accept_sum)
                accept_counts.append(valid_total)
                accuracies.append(correct_sum / valid_total)
                correct_sums.append(correct_sum)
                correct_counts.append(valid_total)
                accept_series.append(accept_positions)
                valid_series.append(valid_positions)
                correct_series.append(correct_positions)

        if not losses:
            raise ValueError("sequence too short for this MTP depth")

        self.last_step_losses = [float(loss.detach()) for loss in losses]
        self.last_step_accept = accepts
        self.last_step_accept_sums = accept_sums
        self.last_step_accept_counts = accept_counts
        self.last_step_accuracy = accuracies
        self.last_step_correct_sums = correct_sums
        self.last_step_correct_counts = correct_counts
        self.last_tau_sum = 0.0
        self.last_tau_count = 0
        self.last_tau_greedy_sum = 0.0
        self.last_tau_greedy_count = 0
        self.last_step_expected_tokens = None
        self.last_step_tau_greedy = None
        if accept_series:
            length = min(series.size(1) for series in accept_series)
            stacked = torch.stack([s[:, :length] for s in accept_series])
            valid_all = torch.stack(
                [m[:, :length] for m in valid_series]).all(dim=0)
            tau = 1.0 + stacked.cumprod(dim=0).sum(dim=0)
            tau_greedy = 1.0 + torch.stack(
                [s[:, :length] for s in correct_series]
            ).cumprod(dim=0).sum(dim=0)
            count = int(valid_all.sum())
            if count:
                self.last_tau_sum = float(tau[valid_all].sum())
                self.last_tau_count = count
                self.last_tau_greedy_sum = float(tau_greedy[valid_all].sum())
                self.last_tau_greedy_count = count
                self.last_step_expected_tokens = self.last_tau_sum / count
                self.last_step_tau_greedy = self.last_tau_greedy_sum / count

        if step_weights is None:
            return torch.stack(losses).mean()
        weights = list(step_weights)[:len(losses)]
        norm = sum(weights)
        weights = [w / norm for w in weights]
        total = losses[0] * weights[0]
        for loss, weight in zip(losses[1:], weights[1:], strict=True):
            total = total + loss * weight
        return total
