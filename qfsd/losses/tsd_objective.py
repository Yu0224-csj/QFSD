from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from qfsd.models.ops import ensure_nonempty_mask, masked_mean
from qfsd.models.tsd_anchor import MODALITIES, PAIR_MEMBERS
from qfsd.types import MultimodalBatch, TSDOutput

from .hsic import linear_hsic, rbf_hsic


class TSDObjective(nn.Module):
    """Tri-subspace objective reconstructed from TSD Eqs. (8)--(13), (22)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        loss_cfg = config.get("loss", {})
        self.task_loss = str(loss_cfg.get("task_loss", "mse")).lower()
        self.hsic_kernel = str(loss_cfg.get("hsic_kernel", "linear")).lower()
        self.hsic_normalized = bool(loss_cfg.get("hsic_normalized", False))
        self.rbf_sigma = loss_cfg.get("hsic_rbf_sigma")
        # Orthogonality reduction modes:
        #   cov_mean  : legacy covariance Frobenius mean (very small at d=128)
        #   cov_fro   : covariance Frobenius sum, stable and faithful to ||.||_F^2
        #   raw_fro   : raw cross-product Frobenius sum (closest literal Eq. 12,
        #               but highly length/width dependent)
        legacy_normalize = bool(loss_cfg.get("tsd_orth_normalize", True))
        default_reduction = "cov_mean" if legacy_normalize else "raw_fro"
        self.orth_reduction = str(
            loss_cfg.get("tsd_orth_reduction", default_reduction)
        ).lower()
        valid_reductions = {"cov_mean", "cov_fro", "raw_fro"}
        if self.orth_reduction not in valid_reductions:
            raise ValueError(
                "loss.tsd_orth_reduction must be one of "
                f"{sorted(valid_reductions)}, got {self.orth_reduction!r}"
            )
        self.weights = {
            "com": float(loss_cfg.get("lambda_com", 1.0)),
            "pair": float(loss_cfg.get("lambda_pair", 1.0)),
            "pri": float(loss_cfg.get("lambda_pri", 0.01)),
            "orth": float(loss_cfg.get("lambda_orth", 0.001)),
            "sup": float(loss_cfg.get("lambda_sup", 0.1)),
        }

    def _regression(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.task_loss in {"mse", "l2"}:
            return F.mse_loss(prediction, target)
        if self.task_loss in {"l1", "mae"}:
            return F.l1_loss(prediction, target)
        if self.task_loss in {"smooth_l1", "huber"}:
            return F.smooth_l1_loss(prediction, target)
        raise ValueError(f"Unsupported TSD task loss: {self.task_loss}")

    def _hsic(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if self.hsic_kernel == "linear":
            return linear_hsic(left, right, normalized=self.hsic_normalized)
        if self.hsic_kernel == "rbf":
            return rbf_hsic(
                left,
                right,
                sigma_x=self.rbf_sigma,
                sigma_y=self.rbf_sigma,
                normalized=self.hsic_normalized,
            )
        raise ValueError(f"Unsupported HSIC kernel: {self.hsic_kernel}")

    def _cross_orthogonality(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = ensure_nonempty_mask(mask)
        weight = mask.unsqueeze(-1).to(left.dtype)
        left = left * weight
        right = right * weight
        gram = torch.bmm(left.transpose(1, 2), right)
        if self.orth_reduction in {"cov_mean", "cov_fro"}:
            # Convert the cross-product to a masked cross-covariance-like
            # matrix so the penalty is not dominated by sequence length.
            count = weight.sum(dim=1, keepdim=False).clamp_min(1.0).unsqueeze(-1)
            gram = gram / count
        if self.orth_reduction == "cov_mean":
            # Legacy implementation: mean over d^2 entries.  At d=128 this
            # suppresses the gradient by 16,384 relative to Frobenius sum.
            return gram.square().mean()
        # cov_fro and raw_fro both implement a true Frobenius norm squared;
        # cov_fro is the recommended stable reconstruction setting.
        return gram.square().sum(dim=(1, 2)).mean()

    def _supervisor_loss(self, output: TSDOutput) -> torch.Tensor:
        losses: list[torch.Tensor] = []
        for name, logits in output.supervisor_logits.items():
            if name.startswith("C_"):
                label = 0
            elif name.startswith("S_"):
                label = 1
            elif name.startswith("P_"):
                label = 2
            else:
                raise RuntimeError(f"Unknown supervisor item: {name}")
            target = torch.full(
                (logits.shape[0],),
                label,
                device=logits.device,
                dtype=torch.long,
            )
            losses.append(F.cross_entropy(logits, target))
        return torch.stack(losses).mean()

    def forward(self, output: TSDOutput, batch: MultimodalBatch) -> dict[str, torch.Tensor]:
        labels = batch.labels.reshape(-1, 1)
        task = self._regression(output.prediction, labels)

        global_summaries = {
            modality: masked_mean(
                output.raw_subspaces[f"C_{modality}"],
                output.modality_masks[modality],
            )
            for modality in MODALITIES
        }
        modality_pairs = [("L", "A"), ("L", "V"), ("A", "V")]
        com = torch.stack(
            [
                F.mse_loss(global_summaries[left], global_summaries[right])
                for left, right in modality_pairs
            ]
        ).mean()

        pair_terms: list[torch.Tensor] = []
        for pair, (left, right) in PAIR_MEMBERS.items():
            left_view, right_view = output.directional_pairs[pair]
            left_summary = masked_mean(left_view, output.modality_masks[left])
            right_summary = masked_mean(right_view, output.modality_masks[right])
            pair_terms.append(F.mse_loss(left_summary, right_summary))
        pair_loss = torch.stack(pair_terms).mean()

        private = {
            modality: masked_mean(
                output.raw_subspaces[f"P_{modality}"],
                output.modality_masks[modality],
            )
            for modality in MODALITIES
        }
        pri = torch.stack(
            [self._hsic(private[left], private[right]) for left, right in modality_pairs]
        ).mean()

        orth_terms: list[torch.Tensor] = []
        relevant_pairs = {
            "L": (("LA", 0), ("LV", 0)),
            "A": (("LA", 1), ("AV", 0)),
            "V": (("LV", 1), ("AV", 1)),
        }
        for modality in MODALITIES:
            common = output.raw_subspaces[f"C_{modality}"]
            private_view = output.raw_subspaces[f"P_{modality}"]
            mask = output.modality_masks[modality]
            orth_terms.append(self._cross_orthogonality(common, private_view, mask))
            for pair, side in relevant_pairs[modality]:
                pair_view = output.directional_pairs[pair][side]
                orth_terms.append(self._cross_orthogonality(pair_view, private_view, mask))
                orth_terms.append(self._cross_orthogonality(pair_view, common, mask))
        orth = torch.stack(orth_terms).mean()
        sup = self._supervisor_loss(output)

        total = (
            task
            + self.weights["com"] * com
            + self.weights["pair"] * pair_loss
            + self.weights["pri"] * pri
            + self.weights["orth"] * orth
            + self.weights["sup"] * sup
        )

        return {
            "total": total,
            "task": task,
            "com": com,
            "pair": pair_loss,
            "pri": pri,
            "orth": orth,
            "sup": sup,
        }
