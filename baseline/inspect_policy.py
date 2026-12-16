"""Day 1, step 1: load the pretrained ACT policy and print what it really consumes/produces."""
import torch
from lerobot.policies.act.modeling_act import ACTPolicy

REPO = "lerobot/act_aloha_sim_transfer_cube_human"
policy = ACTPolicy.from_pretrained(REPO)
policy.eval()
cfg = policy.config

n = sum(p.numel() for p in policy.parameters())
print(f"parameters: {n/1e6:.1f} M")
print("input_features :", {k: tuple(v.shape) for k, v in cfg.input_features.items()})
print("output_features:", {k: tuple(v.shape) for k, v in cfg.output_features.items()})
print("chunk_size     :", cfg.chunk_size)
print("n_action_steps :", cfg.n_action_steps)
print("temporal_ensemble_coeff:", cfg.temporal_ensemble_coeff)
print("vision backbone:", cfg.vision_backbone)
print("dim_model / heads / enc layers / dec layers:",
      cfg.dim_model, cfg.n_heads, cfg.n_encoder_layers, cfg.n_decoder_layers)
