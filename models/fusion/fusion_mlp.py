"""
Fusion module for combining rgb/srm/dct stream embeddings before the set head.

--------------------------------------------------------------------------
CHANGE (see chat discussion): the original fusion was plain concat -> MLP,
which the review correctly flagged as "no interaction between streams before
concatenation" - a real but LOW-CONFIDENCE-to-fix issue, since whether a
richer fusion actually helps is an empirical question on your data, not a
certainty.

So: concat_mlp remains the DEFAULT and is byte-for-byte the same computation
as before. A second option, gated_cross_attention, is added and only used if
you explicitly set fusion.type: "gated_cross_attention" in model_config.yaml.
Treat this as something to A/B against your current best checkpoint, not an
assumed improvement - swap back to concat_mlp any time by changing one config
line, no code changes needed either way.
--------------------------------------------------------------------------
"""
import torch
import torch.nn as nn


class ConcatMLPFusion(nn.Module):
    """Original fusion: concatenate all three stream embeddings, pass through
    an MLP. Unchanged from the original implementation."""

    def __init__(self, input_dim: int, hidden_dims: list, dropout: float):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev_dim, h), nn.LayerNorm(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev_dim = h
        self.mlp = nn.Sequential(*layers)
        self.output_dim = prev_dim

    def forward(self, rgb_emb: torch.Tensor, srm_emb: torch.Tensor, dct_emb: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([rgb_emb, srm_emb, dct_emb], dim=-1)
        return self.mlp(fused)


class GatedCrossAttentionFusion(nn.Module):
    """
    Optional richer fusion: treats the 3 stream embeddings as a length-3
    "sequence", lets them attend to each other once (so e.g. the DCT stream's
    contribution can be weighted differently depending on what RGB/SRM are
    seeing), then a learned gate per stream before the same concat -> MLP
    tail as ConcatMLPFusion. Kept deliberately small (1 attention layer) given
    the 93-identity dataset size - a large fusion transformer would just be
    another thing to overfit.
    """

    def __init__(self, input_dim: int, hidden_dims: list, dropout: float,
                 stream_dims: tuple = None, num_heads: int = 4):
        super().__init__()
        # stream_dims lets each stream keep its native embedding_dim (e.g.
        # rgb=768, srm=512, dct=512) rather than forcing them to a shared
        # size before this module - if not given, assume 3 equal splits of
        # input_dim (only valid if all three streams already share a dim).
        if stream_dims is None:
            assert input_dim % 3 == 0, (
                "stream_dims not given and input_dim isn't divisible by 3 - "
                "pass stream_dims=(rgb_dim, srm_dim, dct_dim) explicitly."
            )
            stream_dims = (input_dim // 3, input_dim // 3, input_dim // 3)

        # project each stream to a common attention dim so they can attend
        attn_dim = min(stream_dims)
        self.proj_rgb = nn.Linear(stream_dims[0], attn_dim)
        self.proj_srm = nn.Linear(stream_dims[1], attn_dim)
        self.proj_dct = nn.Linear(stream_dims[2], attn_dim)

        self.attn = nn.MultiheadAttention(embed_dim=attn_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(attn_dim)

        # learned per-stream gate (scalar in [0,1]) applied to the ORIGINAL
        # (non-attended) embedding, so attention can down/up-weight a stream
        # without destroying its raw signal
        self.gate_rgb = nn.Linear(attn_dim, 1)
        self.gate_srm = nn.Linear(attn_dim, 1)
        self.gate_dct = nn.Linear(attn_dim, 1)

        tail_input_dim = stream_dims[0] + stream_dims[1] + stream_dims[2]
        layers = []
        prev_dim = tail_input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev_dim, h), nn.LayerNorm(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev_dim = h
        self.mlp = nn.Sequential(*layers)
        self.output_dim = prev_dim

    def forward(self, rgb_emb: torch.Tensor, srm_emb: torch.Tensor, dct_emb: torch.Tensor) -> torch.Tensor:
        B = rgb_emb.shape[0]

        rgb_p = self.proj_rgb(rgb_emb).unsqueeze(1)  # (B, 1, attn_dim)
        srm_p = self.proj_srm(srm_emb).unsqueeze(1)
        dct_p = self.proj_dct(dct_emb).unsqueeze(1)
        seq = torch.cat([rgb_p, srm_p, dct_p], dim=1)  # (B, 3, attn_dim)

        attended, _ = self.attn(seq, seq, seq)  # (B, 3, attn_dim)
        attended = self.norm(attended + seq)  # residual

        gate_rgb = torch.sigmoid(self.gate_rgb(attended[:, 0]))  # (B, 1)
        gate_srm = torch.sigmoid(self.gate_srm(attended[:, 1]))
        gate_dct = torch.sigmoid(self.gate_dct(attended[:, 2]))

        gated_rgb = rgb_emb * gate_rgb
        gated_srm = srm_emb * gate_srm
        gated_dct = dct_emb * gate_dct

        fused = torch.cat([gated_rgb, gated_srm, gated_dct], dim=-1)
        return self.mlp(fused)


def build_fusion(fusion_cfg: dict, stream_dims: tuple = None) -> nn.Module:
    """
    Factory so SeqDFModel doesn't need to know about fusion internals.

    fusion_cfg expects: input_dim, hidden_dims, dropout, and optionally
    type ("concat_mlp" [default] or "gated_cross_attention").
    """
    fusion_type = fusion_cfg.get("type", "concat_mlp")

    if fusion_type == "concat_mlp":
        return ConcatMLPFusion(
            input_dim=fusion_cfg["input_dim"],
            hidden_dims=fusion_cfg["hidden_dims"],
            dropout=fusion_cfg["dropout"],
        )
    elif fusion_type == "gated_cross_attention":
        return GatedCrossAttentionFusion(
            input_dim=fusion_cfg["input_dim"],
            hidden_dims=fusion_cfg["hidden_dims"],
            dropout=fusion_cfg["dropout"],
            stream_dims=stream_dims,
        )
    else:
        raise ValueError(f"Unknown fusion.type '{fusion_type}' - expected "
                          f"'concat_mlp' or 'gated_cross_attention'.")


# Backward-compat alias: some code may still `from models.fusion.fusion_mlp import FusionMLP`
FusionMLP = ConcatMLPFusion