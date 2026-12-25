import torch
import torch.nn as nn
from transformers import HubertConfig, HubertModel

from data.labels import NUM_CLASSES


def masked_mean(h, mask):
    """h: (B, T, D), mask: (B, T) bool -> (B, D), averaged over the real frames only"""
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


class HuBERTClassifier(nn.Module):
    """HuBERT backbone -> one hidden state (or a learned weighted sum of all of them)
    -> masked mean pooling over time -> head -> 4 logits.

    Inputs are zero-padded waveforms; HuBERT base is used without an attention mask (as it was
    pre-trained), and the padding is only excluded from the pooling.
    """

    def __init__(self, cfg):
        super().__init__()
        m = cfg.MODEL
        try:
            hcfg = HubertConfig.from_pretrained(m.PRETRAINED)
        except OSError:
            if m.PRETRAIN_CHOICE != "random":
                raise
            hcfg = HubertConfig()  # base architecture, no download needed
        hcfg.layerdrop = m.LAYERDROP
        hcfg.mask_time_prob = m.MASK_TIME_PROB
        hcfg.apply_spec_augment = m.MASK_TIME_PROB > 0
        hcfg.hidden_dropout = m.HIDDEN_DROPOUT
        if m.PRETRAIN_CHOICE == "pretrained":
            self.backbone = HubertModel.from_pretrained(m.PRETRAINED, config=hcfg)
        elif m.PRETRAIN_CHOICE == "random":
            self.backbone = HubertModel(hcfg)
        else:
            raise ValueError("MODEL.PRETRAIN_CHOICE must be 'pretrained' or 'random'")
        if hcfg.do_stable_layer_norm:
            raise NotImplementedError("pre-LayerNorm HuBERT (large / xlarge) is not supported by _encode")
        if m.GRAD_CKPT:
            self.backbone.gradient_checkpointing_enable()

        self.freeze_backbone = m.FREEZE_BACKBONE
        if m.FREEZE_FEATURE_ENCODER or m.FREEZE_BACKBONE:
            for p in self.backbone.feature_extractor.parameters():
                p.requires_grad = False
        if m.FREEZE_BACKBONE:
            for p in self.backbone.parameters():
                p.requires_grad = False
        if m.FREEZE_LAYERS > 0:  # partial fine-tuning: states 0..FREEZE_LAYERS stay pretrained
            if not 0 < m.FREEZE_LAYERS <= hcfg.num_hidden_layers:
                raise ValueError("MODEL.FREEZE_LAYERS must be in 1..{}".format(hcfg.num_hidden_layers))
            bb, enc = self.backbone, self.backbone.encoder
            frozen = [bb.feature_extractor, bb.feature_projection, enc.pos_conv_embed, enc.layer_norm,
                      *enc.layers[:m.FREEZE_LAYERS]]
            for module in frozen:
                for p in module.parameters():
                    p.requires_grad = False
            if getattr(bb, "masked_spec_embed", None) is not None:
                bb.masked_spec_embed.requires_grad = False

        self.num_states = hcfg.num_hidden_layers + 1  # 13 for base: index 0 = before the transformer
        self.layer_fusion = m.LAYER_FUSION
        self.layer = m.LAYER if m.LAYER >= 0 else self.num_states + m.LAYER
        if not 0 <= self.layer < self.num_states:
            raise ValueError("MODEL.LAYER {} out of range for {} hidden states".format(m.LAYER, self.num_states))
        if self.layer_fusion:
            self.layer_logits = nn.Parameter(torch.zeros(self.num_states))

        d = hcfg.hidden_size
        if m.HEAD_HIDDEN > 0:
            self.head = nn.Sequential(nn.Dropout(m.HEAD_DROPOUT), nn.Linear(d, m.HEAD_HIDDEN), nn.GELU(),
                                      nn.Dropout(m.HEAD_DROPOUT), nn.Linear(m.HEAD_HIDDEN, NUM_CLASSES))
        else:
            self.head = nn.Sequential(nn.Dropout(m.HEAD_DROPOUT), nn.Linear(d, NUM_CLASSES))

    def frame_mask(self, lengths, num_frames):
        """bool (B, T): True for frames computed from real (non-padded) samples"""
        n = self.backbone._get_feat_extract_output_lengths(lengths).clamp(max=num_frames)
        return torch.arange(num_frames, device=lengths.device)[None, :] < n[:, None]

    def _encode(self, wav, last=None):
        """Same computation as HubertModel.forward (no attention mask), but returns every hidden state.

        Done explicitly because `output_hidden_states=True` in recent transformers versions leaves out
        the layers skipped by LayerDrop, which would shift the layer indices during training. Here a
        skipped layer passes its input through, so there are always num_states states:
        index 0 = CNN + projection + positional conv + LayerNorm, index i = output of transformer layer i.
        """
        bb = self.backbone
        h = bb.feature_extractor(wav).transpose(1, 2)
        h = bb.feature_projection(h)
        if isinstance(h, tuple):  # some versions also return the un-projected features
            h = h[0]
        h = bb._mask_hidden_states(h)  # SpecAugment time masking, training only
        enc = bb.encoder
        h = h + enc.pos_conv_embed(h)
        h = enc.layer_norm(h)
        h = enc.dropout(h)
        states = [h]
        for layer in enc.layers[:last]:  # last = stop after this transformer layer (None = all)
            skip = self.training and bb.config.layerdrop > 0 and torch.rand([]).item() < bb.config.layerdrop
            if not skip:
                out = layer(h)
                h = out[0] if isinstance(out, tuple) else out
            states.append(h)
        return states

    def hidden_states(self, wav, lengths, last=None):
        """hidden states 0..last (all if None; list of tensors (B, T, D)) and the frame mask"""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            hs = self._encode(wav, last)
        return hs, self.frame_mask(lengths, hs[0].shape[1])

    def layer_weights(self):
        return torch.softmax(self.layer_logits, 0) if self.layer_fusion else None

    def forward(self, wav, lengths):
        # a single layer feeds the head: the layers above it cannot change the output, so skip them
        hs, mask = self.hidden_states(wav, lengths, last=None if self.layer_fusion else self.layer)
        if self.layer_fusion:
            w = self.layer_weights().to(hs[0].dtype)
            h = sum(w[i] * hs[i] for i in range(self.num_states))
        else:
            h = hs[self.layer]
        pooled = masked_mean(h.float(), mask)
        return self.head(pooled)

    @torch.no_grad()
    def pooled_hidden_states(self, wav, lengths):
        """(B, num_states, D) time-averaged features of every layer -- for the layer probing (RQ1/RQ2)"""
        hs, mask = self.hidden_states(wav, lengths)
        return torch.stack([masked_mean(h.float(), mask) for h in hs], dim=1)

    def head_parameters(self):
        """parameters trained with the head learning rate"""
        return list(self.head.parameters())

    def fusion_parameters(self):
        """layer-fusion logits, trained with their own learning rate"""
        return [self.layer_logits] if self.layer_fusion else []
