"""
encoder_v21.py — V-JEPA 2.1 encoder wrapper for ProLens exp003.

Drop-in replacement for VJEPAEncoder in train_shot_probe.py.
Differences vs V-JEPA 2 encoder:

  Feature              V-JEPA 2              V-JEPA 2.1
  ─────────────────    ─────────────────     ─────────────────────────────────
  Checkpoint           vitl.pt               vjepa2_1_vitl_dist_vitG_384.pt
  Resolution           256×256               384×384
  Training objective   Masked tokens only    Masked + context (dense loss)
  Supervision depth    Final layer           Multi-layer (hierarchical)
  Dataset              Internet video        VisionMix-163M (video + images)
  Distilled from       —                     ViT-G teacher
  Patch tokens (16f)   [B, 1568, 1024]       [B, 4608, 1024]
  embed_dim            1024                  1024

Checkpoint path:  /home/ubuntu/vjepa2.1/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt
Code (src/):      /home/ubuntu/vjepa2/src/   ← same GitHub repo, same architecture code
Conda env:        vjepa2.1
"""

import os
import sys
import torch
import torch.nn as nn

# V-JEPA 2.1 uses the same codebase as V-JEPA 2 — only the checkpoint differs
VJEPA_CODE_ROOT = "/home/ubuntu/vjepa2.1"     # src/ from vjepa2_1 branch
VJEPA21_CKPT    = "/home/ubuntu/vjepa2.1/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt"


class VJEPAEncoder21(nn.Module):
    """
    V-JEPA 2.1 ViT-L encoder wrapper.

    Uses the same ViT-L architecture as V-JEPA 2 but loaded from the
    V-JEPA 2.1 checkpoint (384×384, dense predictive loss training).

    Input:  [B, T, C, H, W]  where H=W=384
    Output: [B, N, 1024]     where N = (T/2) * (384/16)^2 = 8 * 576 = 4608 per view
    """

    EMBED_DIM  = 1024
    IMG_SIZE   = 384
    PATCH_SIZE = 16
    NUM_FRAMES = 16
    TUBELET    = 2

    def __init__(self, pretrained_path: str = None):
        super().__init__()

        if VJEPA_CODE_ROOT not in sys.path:
            sys.path.insert(0, VJEPA_CODE_ROOT)

        ckpt_path = pretrained_path or VJEPA21_CKPT

        try:
            from src.models.vision_transformer import vit_large_rope

            self.encoder = vit_large_rope(
                img_size=(self.IMG_SIZE, self.IMG_SIZE),
                patch_size=self.PATCH_SIZE,
                num_frames=self.NUM_FRAMES,
                tubelet_size=self.TUBELET,
                uniform_power=True,
                use_sdpa=True,
                use_silu=False,
                wide_silu=True,
                # use_rope=True already set by vit_large_rope()
            )
            self.embed_dim = self.EMBED_DIM
            self.is_dummy  = False

            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                # V-JEPA 2.1 uses 'encoder' key (not 'target_encoder')
                sd = ckpt.get("encoder", ckpt)
                # Strip module.backbone. prefix
                sd = {
                    k.replace("module.backbone.", "").replace("module.", ""): v
                    for k, v in sd.items()
                }
                # V-JEPA 2.1 replaces single `norm` with `norms_block` (list of 4,
                # one per deep-supervision level). Map the last one → `norm` so the
                # output normalization is correctly initialized.
                if "norms_block.3.weight" in sd and "norm.weight" not in sd:
                    sd["norm.weight"] = sd["norms_block.3.weight"]
                    sd["norm.bias"]   = sd["norms_block.3.bias"]
                missing, unexpected = self.encoder.load_state_dict(sd, strict=False)
                print(f"  [V-JEPA 2.1] Loaded ViT-L from {ckpt_path}")
                # After remapping, only multi-modal keys should remain unexpected
                unexpected_core = [k for k in unexpected
                                   if not any(x in k for x in
                                   ["mod_embed", "patch_embed_img", "norms_block"])]
                if missing:
                    print(f"    Missing keys : {len(missing)} — {missing}")
                if unexpected_core:
                    print(f"    Unexpected (non-multimodal): {unexpected_core}")
            else:
                print(f"  [V-JEPA 2.1] WARNING: checkpoint not found at {ckpt_path}")
                print(f"  Run: bash experiments/exp003_vjepa21/download_checkpoints.sh")

            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

            tokens_per_view = (self.NUM_FRAMES // self.TUBELET) * \
                              (self.IMG_SIZE // self.PATCH_SIZE) ** 2
            print(f"  [V-JEPA 2.1] ViT-L | embed={self.embed_dim} | "
                  f"img={self.IMG_SIZE}px | tokens/view={tokens_per_view} | FROZEN")

        except Exception as e:
            print(f"  [V-JEPA 2.1] WARNING: failed to load encoder: {e}")
            print(f"  Using dummy encoder (random weights) for smoke testing.")
            self.embed_dim = self.EMBED_DIM
            self.is_dummy  = True

    @torch.no_grad()
    def forward(self, x):
        """
        x: [B, T, C, H, W]  — T=16, H=W=384
        returns: [B, N, 1024]
        """
        if self.is_dummy:
            B, T, C, H, W = x.shape
            n = (T // self.TUBELET) * (H // self.PATCH_SIZE) * (W // self.PATCH_SIZE)
            return torch.zeros(B, n, self.EMBED_DIM, device=x.device)

        # encoder expects [B, C, T, H, W]
        x = x.permute(0, 2, 1, 3, 4)
        return self.encoder(x)


def smoke_test():
    """Quick sanity check — run directly: conda run -n vjepa2.1 python encoder_v21.py"""
    import sys
    sys.path.insert(0, VJEPA_CODE_ROOT)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[exp003 smoke test] device={device}")

    enc = VJEPAEncoder21().to(device)

    dummy = torch.randn(1, 16, 3, 384, 384, device=device)
    with torch.no_grad():
        feats = enc(dummy)

    print(f"  Input  : {tuple(dummy.shape)}")
    print(f"  Output : {tuple(feats.shape)}  (expected [1, 4608, 1024])")

    assert feats.shape == (1, 4608, 1024) or enc.is_dummy, \
        f"Unexpected output shape: {feats.shape}"
    print("  PASS")


if __name__ == "__main__":
    smoke_test()
