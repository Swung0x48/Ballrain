"""Custom fused CUDA sm_89 MLP + PPO + Adam extension for Ballrain."""
from ballrain.train.fused_ppo_cuda.api import (
    can_fuse,
    fused_forward,
    fused_ppo_minibatch_grads,
    fused_ppo_update,
)
from ballrain.train.fused_ppo_cuda.build import get_extension, is_available

__all__ = [
    "can_fuse",
    "fused_forward",
    "fused_ppo_minibatch_grads",
    "fused_ppo_update",
    "get_extension",
    "is_available",
]
