# ------------------------------------------------------------------------
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from Mask2Former https://github.com/facebookresearch/Mask2Former by Feng Li and Hao Zhang.
# Converted to pure PyTorch (no detectron2) by feature/pure-pytorch

import logging
from typing import Dict, List, Optional

from torch import nn

from ..transformer_decoder.maskdino_decoder import build_transformer_decoder
from ..pixel_decoder.maskdino_encoder import build_pixel_decoder, ShapeSpec


class MaskDINOHead(nn.Module):
    """
    MaskDINO segmentation / detection head.
    Accepts plain Python dicts for configuration instead of detectron2 CfgNode.
    """

    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        num_classes: int,
        pixel_decoder: nn.Module,
        loss_weight: float = 1.0,
        ignore_value: int = -1,
        transformer_predictor: nn.Module,
    ):
        super().__init__()
        input_shape_sorted = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, v in input_shape_sorted]
        self.ignore_value = ignore_value
        self.common_stride = 4
        self.loss_weight = loss_weight

        self.pixel_decoder = pixel_decoder
        self.predictor = transformer_predictor
        self.num_classes = num_classes

    @classmethod
    def build(
        cls,
        input_shape: Dict[str, ShapeSpec],
        num_classes: int,
        conv_dim: int,
        mask_dim: int,
        norm,
        transformer_dropout: float,
        transformer_nheads: int,
        transformer_dim_feedforward: int,
        transformer_enc_layers: int,
        transformer_in_features: List[str],
        common_stride: int,
        total_num_feature_levels: int,
        num_feature_levels: int,
        feature_order: str,
        hidden_dim: int,
        num_queries: int,
        nheads: int,
        dim_feedforward: int,
        dec_layers: int,
        enforce_input_project: bool,
        two_stage: bool,
        dn: str,
        noise_scale: float,
        dn_num: int,
        initialize_box_type: bool,
        initial_pred: bool,
        learn_tgt: bool,
        loss_weight: float = 1.0,
        ignore_value: int = -1,
        semantic_ce_loss: bool = False,
    ):
        """Factory method replacing detectron2 from_config."""
        pixel_decoder = build_pixel_decoder(
            input_shape=input_shape,
            transformer_dropout=transformer_dropout,
            transformer_nheads=transformer_nheads,
            transformer_dim_feedforward=transformer_dim_feedforward,
            transformer_enc_layers=transformer_enc_layers,
            conv_dim=conv_dim,
            mask_dim=mask_dim,
            norm=norm,
            transformer_in_features=transformer_in_features,
            common_stride=common_stride,
            num_feature_levels=num_feature_levels,
            total_num_feature_levels=total_num_feature_levels,
            feature_order=feature_order,
        )
        transformer_predictor = build_transformer_decoder(
            in_channels=conv_dim,
            num_classes=num_classes,
            mask_classification=True,
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            nheads=nheads,
            dim_feedforward=dim_feedforward,
            dec_layers=dec_layers,
            mask_dim=mask_dim,
            enforce_input_project=enforce_input_project,
            two_stage=two_stage,
            dn=dn,
            noise_scale=noise_scale,
            dn_num=dn_num,
            initialize_box_type=initialize_box_type,
            initial_pred=initial_pred,
            learn_tgt=learn_tgt,
            total_num_feature_levels=total_num_feature_levels,
            semantic_ce_loss=semantic_ce_loss,
        )
        return cls(
            input_shape=input_shape,
            num_classes=num_classes,
            pixel_decoder=pixel_decoder,
            loss_weight=loss_weight,
            ignore_value=ignore_value,
            transformer_predictor=transformer_predictor,
        )

    def forward(self, features, mask=None, targets=None):
        return self.layers(features, mask, targets=targets)

    def layers(self, features, mask=None, targets=None):
        mask_features, transformer_encoder_features, multi_scale_features = \
            self.pixel_decoder.forward_features(features, mask)
        predictions = self.predictor(multi_scale_features, mask_features, mask, targets=targets)
        return predictions
