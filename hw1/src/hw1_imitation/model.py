"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn
import numpy as np


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(self, state_dim: int, action_dim: int, chunk_size: int, hidden_dims: tuple[int, ...] = (128, 128),) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        self.hidden_dims = hidden_dims

        layers = []
        prev_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, action_dim * chunk_size))
        self.model = nn.Sequential(*layers)

    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor,) -> torch.Tensor:
        a_pred = self.model(state)
        a_pred = a_pred.reshape(-1, self.chunk_size, self.action_dim)
        loss = torch.mean((action_chunk - a_pred) ** 2)
        return loss

    def sample_actions(self, state: torch.Tensor, *, num_steps: int = 10,) -> torch.Tensor:
        a_pred = self.model(state)
        a_pred = a_pred.reshape(-1, self.chunk_size, self.action_dim)
        return a_pred


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(self, state_dim: int, action_dim: int, chunk_size: int, hidden_dims: tuple[int, ...] = (128, 128),) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        self.hidden_dims = hidden_dims

        layers = []
        prev_dim = state_dim + action_dim * chunk_size + 1

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, action_dim * chunk_size))
        self.model = nn.Sequential(*layers)


    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor,) -> torch.Tensor:
        batch_size = action_chunk.shape[0]
        action_chunk = action_chunk.reshape(-1, self.chunk_size, self.action_dim)
        device = action_chunk.device
        random_taus = torch.rand(batch_size, 1, 1, device=device)
        random_noise = torch.randn(batch_size, self.chunk_size, self.action_dim, device=device)
        A_at_tau = random_taus * action_chunk + (1 - random_taus) * random_noise
        vector_to_evaluate = torch.cat([state, A_at_tau.reshape(-1, self.chunk_size * self.action_dim), random_taus.reshape(-1, 1)], dim = 1)
        a_pred = self.model(vector_to_evaluate)
        a_pred = a_pred.reshape(-1, self.chunk_size, self.action_dim)
        loss = torch.mean((a_pred - (action_chunk - random_noise)) ** 2)
        return loss

    def sample_actions(self, state: torch.Tensor, *, num_steps: int = 10) -> torch.Tensor:
        batch_size = state.shape[0]
        device = state.device
        dt = 1.0 / num_steps
        # Start from noise (tau=0); integrate to tau=1
        A = torch.randn(
            batch_size, self.chunk_size, self.action_dim, device=device, dtype=state.dtype
        )
        for i in range(num_steps):
            tau = torch.full(
                (batch_size, 1), i * dt, device=device, dtype=state.dtype
            )
            vector = torch.cat(
                [state, A.reshape(batch_size, -1), tau], dim=1
            )
            vel = self.model(vector)
            vel = vel.reshape(batch_size, self.chunk_size, self.action_dim)
            A = A + dt * vel
        return A


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
