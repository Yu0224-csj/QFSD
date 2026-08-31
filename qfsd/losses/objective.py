from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from qfsd.models.cre import CRE_EXPERT_NAMES, CRE_RESIDUAL_NAMES
from qfsd.models.factorization import MODALITIES, PAIRS, PAIR_MEMBERS
from qfsd.models.lfhe import EXPERT_NAMES
from qfsd.models.ops import masked_mean
from qfsd.models.sai import AFFECTIVE_NAMES
from qfsd.types import MultimodalBatch, QFSDOutput

from .hsic import linear_hsic, rbf_hsic
from .structural import cross_covariance_penalty, masked_reconstruction_loss


class QFSDObjective(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        loss_cfg = config["loss"] if "loss" in config else config
        self.weights = {
            "com": float(loss_cfg.get("lambda_com", 0.10)),
            "pair": float(loss_cfg.get("lambda_pair", 0.10)),
            "pri": float(loss_cfg.get("lambda_pri", 0.01)),
            "aff": float(loss_cfg.get("lambda_aff", 0.10)),
            "nui": float(loss_cfg.get("lambda_nui", 0.01)),
            "orth": float(loss_cfg.get("lambda_orth", 0.01)),
            "rec": float(loss_cfg.get("lambda_rec", 0.10)),
            "bal": float(loss_cfg.get("lambda_bal", 0.01)),
            "fusion_bal": float(loss_cfg.get("lambda_fusion_bal", 0.0)),
            "ord": float(loss_cfg.get("lambda_ord", 0.0)),
            "bin": float(loss_cfg.get("lambda_bin", 0.0)),
            "group": float(loss_cfg.get("lambda_group", 0.0)),
            "modality": float(loss_cfg.get("lambda_modality", 0.0)),
            "trust": float(loss_cfg.get("lambda_trust", 0.0)),
            "pair_nce": float(loss_cfg.get("lambda_pair_nce", 0.0)),
            "global_nce": float(loss_cfg.get("lambda_global_nce", 0.0)),
            "consistency": float(loss_cfg.get("lambda_prediction_consistency", 0.0)),
            "language": float(loss_cfg.get("lambda_language_base", 0.0)),
            "ordinal_monotonic": float(loss_cfg.get("lambda_ordinal_monotonic", 0.0)),
            "sup": float(loss_cfg.get("lambda_sup", 0.0)),
            "expert": float(loss_cfg.get("lambda_expert", 0.0)),
            "expert_router": float(loss_cfg.get("lambda_expert_router", 0.0)),
            "expert_balance": float(loss_cfg.get("lambda_expert_balance", 0.0)),
            "expert_residual": float(loss_cfg.get("lambda_expert_residual", 0.0)),
            "expert_router_ce": float(loss_cfg.get("lambda_expert_router_ce", 0.0)),
            "attractor_utility": float(loss_cfg.get("lambda_attractor_utility", 0.0)),
            "expert_diversity": float(loss_cfg.get("lambda_expert_diversity", 0.0)),
        }
        self.task_loss = loss_cfg.get("task_loss", "l1")
        self.hsic_kernel = loss_cfg.get("hsic_kernel", "linear")
        self.hsic_normalized = bool(loss_cfg.get("hsic_normalized", True))
        self.rbf_sigma = loss_cfg.get("hsic_rbf_sigma")
        self.contrastive_temperature = float(loss_cfg.get("contrastive_temperature", 0.10))
        self.trust_target_temperature = float(loss_cfg.get("trust_target_temperature", 0.50))
        self.expert_router_target_temperature = float(
            loss_cfg.get("expert_router_target_temperature", 0.35)
        )
        self.expert_router_target_prior_mix = float(
            loss_cfg.get("expert_router_target_prior_mix", 0.10)
        )
        self.expert_router_entropy_floor = float(
            loss_cfg.get("expert_router_entropy_floor", 1.20)
        )
        self.prediction_mode = str(config.get("model", {}).get("prediction_mode", "plain"))
        self.cre_router_target_temperature = float(
            loss_cfg.get("cre_router_target_temperature", 0.20)
        )
        self.cre_attractor_utility_temperature = float(
            loss_cfg.get("cre_attractor_utility_temperature", 0.15)
        )
        self.cre_candidate_loss_mix = float(
            loss_cfg.get("cre_candidate_loss_mix", 0.35)
        )
        self.cre_router_kl_mix = float(loss_cfg.get("cre_router_kl_mix", 1.0))
        self.cre_router_ce_mix = float(loss_cfg.get("cre_router_ce_mix", 1.0))
        raw_expert_weights = loss_cfg.get(
            "expert_loss_weights",
            {
                "language": 2.0,
                "audio_to_language": 1.0,
                "vision_to_language": 1.0,
                "global": 1.0,
                "pair": 1.0,
                "private": 1.0,
                "fused": 2.0,
            },
        )
        self.expert_loss_weights = {
            name: float(raw_expert_weights.get(name, 1.0)) for name in EXPERT_NAMES
        }
        model_cfg = config.get("model", {})
        expert_prior = torch.tensor(
            model_cfg.get(
                "hierarchical_router_prior",
                [0.24, 0.11, 0.11, 0.12, 0.10, 0.10, 0.22],
            ),
            dtype=torch.float32,
        )
        if expert_prior.numel() != len(EXPERT_NAMES) or bool((expert_prior <= 0).any()):
            raise ValueError(
                "model.hierarchical_router_prior must contain seven positive values"
            )
        self.register_buffer("expert_router_prior", expert_prior / expert_prior.sum())

    def _regression(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.task_loss == "l1":
            return F.l1_loss(prediction, target)
        if self.task_loss == "mse":
            return F.mse_loss(prediction, target)
        if self.task_loss == "huber":
            return F.smooth_l1_loss(prediction, target)
        raise ValueError(f"Unsupported task_loss: {self.task_loss}")

    def _hsic(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.hsic_kernel == "linear":
            return linear_hsic(x, y, normalized=self.hsic_normalized)
        if self.hsic_kernel == "rbf":
            return rbf_hsic(
                x,
                y,
                sigma_x=self.rbf_sigma,
                sigma_y=self.rbf_sigma,
                normalized=self.hsic_normalized,
            )
        raise ValueError(f"Unsupported HSIC kernel: {self.hsic_kernel}")

    def _symmetric_nce(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        left = F.normalize(left, dim=1)
        right = F.normalize(right, dim=1)
        logits = left @ right.transpose(0, 1) / self.contrastive_temperature
        target = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))

    @staticmethod
    def _zero(reference: torch.Tensor) -> torch.Tensor:
        return reference.sum() * 0.0

    def _ordinal_loss(
        self, logits: torch.Tensor | None, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if logits is None:
            zero = self._zero(labels)
            return zero, zero
        classes = torch.round(labels.squeeze(1)).long().add(3).clamp(0, 6)
        thresholds = torch.arange(6, device=labels.device).unsqueeze(0)
        targets = (classes.unsqueeze(1) > thresholds).to(logits.dtype)
        ordinal = F.binary_cross_entropy_with_logits(logits, targets)
        # Cumulative probabilities P(y > k) should be non-increasing in k.
        monotonic = torch.relu(logits[:, 1:] - logits[:, :-1]).mean()
        return ordinal, monotonic

    def _binary_loss(self, logit: torch.Tensor | None, labels: torch.Tensor) -> torch.Tensor:
        if logit is None:
            return self._zero(labels)
        keep = labels.squeeze(1) != 0
        if not bool(keep.any()):
            return self._zero(logit)
        target = (labels[keep] > 0).to(logit.dtype)
        return F.binary_cross_entropy_with_logits(logit[keep], target)

    def _trust_loss(self, output: QFSDOutput, labels: torch.Tensor) -> torch.Tensor:
        if not output.modality_predictions:
            return self._zero(labels)
        errors = torch.cat(
            [
                (labels - output.modality_predictions[m].detach()).abs()
                for m in MODALITIES
            ],
            dim=1,
        )
        target = torch.softmax(-errors / self.trust_target_temperature, dim=1).detach()
        predicted = torch.cat([output.trust[m] for m in MODALITIES], dim=1).clamp_min(1.0e-8)
        return F.kl_div(torch.log(predicted), target, reduction="batchmean")

    def _hierarchical_expert_losses(
        self, output: QFSDOutput, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not output.expert_predictions or output.expert_weights is None:
            zero = self._zero(labels)
            return zero, zero, zero

        predictions = torch.cat(
            [output.expert_predictions[name] for name in EXPERT_NAMES], dim=1
        )
        expert_terms = []
        expert_weights = []
        for name in EXPERT_NAMES:
            expert_terms.append(self._regression(output.expert_predictions[name], labels))
            expert_weights.append(self.expert_loss_weights[name])
        expert_weight_tensor = torch.tensor(
            expert_weights, device=labels.device, dtype=labels.dtype
        )
        expert = (
            torch.stack(expert_terms) * expert_weight_tensor
        ).sum() / expert_weight_tensor.sum().clamp_min(1.0e-8)

        errors = (labels - predictions.detach()).abs()
        target = torch.softmax(
            -errors / max(self.expert_router_target_temperature, 1.0e-6), dim=1
        )
        prior = self.expert_router_prior.to(target)
        mix = min(max(self.expert_router_target_prior_mix, 0.0), 1.0)
        target = ((1.0 - mix) * target + mix * prior.unsqueeze(0)).detach()
        weights = output.expert_weights.clamp_min(1.0e-8)
        router = F.kl_div(torch.log(weights), target, reduction="batchmean")

        mean_weights = weights.mean(dim=0).clamp_min(1.0e-8)
        balance_kl = torch.sum(
            prior * (torch.log(prior.clamp_min(1.0e-8)) - torch.log(mean_weights))
        )
        entropy = -(weights * torch.log(weights)).sum(dim=1)
        entropy_floor = torch.relu(
            self.expert_router_entropy_floor - entropy
        ).square().mean()
        balance = balance_kl + entropy_floor
        return expert, router, balance

    def _complementary_residual_losses(
        self, output: QFSDOutput, labels: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Losses for v0.8 language-base complementary residual experts.

        The language action predicts the complete label.  Every other action is
        interpreted as ``language + residual``.  The residual heads are trained
        against the language error with the baseline detached, and the router
        is supervised by detached per-action errors.  Disabled actions are
        identified by their large negative router logits and excluded from the
        target distribution.
        """
        if (
            not output.expert_predictions
            or output.expert_weights is None
            or output.expert_router_logits is None
        ):
            zero = self._zero(labels)
            return zero, zero, zero, zero, zero, zero, zero

        predictions = torch.cat(
            [output.expert_predictions[name] for name in CRE_EXPERT_NAMES], dim=1
        )
        base = output.expert_predictions["language"]
        base_loss = self._regression(base, labels)

        candidate_terms = [
            self._regression(output.expert_predictions[name], labels)
            for name in CRE_RESIDUAL_NAMES
        ]
        candidate_loss = torch.stack(candidate_terms).mean()
        mix = min(max(self.cre_candidate_loss_mix, 0.0), 1.0)
        expert = (1.0 - mix) * base_loss + mix * candidate_loss

        residual_target = labels - base.detach()
        residual_terms = []
        residual_predictions = []
        for name in CRE_RESIDUAL_NAMES:
            delta = output.expert_predictions[name] - base
            residual_predictions.append(delta)
            residual_terms.append(F.smooth_l1_loss(delta, residual_target))
        residual = torch.stack(residual_terms).mean()

        logits = output.expert_router_logits
        enabled = logits > -1.0e3
        errors = (labels - predictions.detach()).abs()
        masked_errors = errors.masked_fill(~enabled, float("inf"))
        target_temperature = max(self.cre_router_target_temperature, 1.0e-6)
        target_logits = -masked_errors / target_temperature
        target_logits = target_logits.masked_fill(~enabled, -1.0e4)
        target = torch.softmax(target_logits, dim=1).detach()
        log_prob = torch.log_softmax(logits, dim=1)
        router_kl = F.kl_div(log_prob, target, reduction="batchmean")
        best_action = masked_errors.argmin(dim=1)
        router_ce = F.cross_entropy(logits, best_action)
        router = self.cre_router_kl_mix * router_kl
        router_ce = self.cre_router_ce_mix * router_ce

        # Directly supervise the A->L and V->L gates by whether the candidate
        # reduces absolute error relative to the language baseline.
        utility_temperature = max(self.cre_attractor_utility_temperature, 1.0e-6)
        base_error = (labels - base.detach()).abs()
        utility_terms = []
        for name, gate_name in (
            ("audio_to_language", "A_to_L"),
            ("vision_to_language", "V_to_L"),
        ):
            if gate_name not in output.attractor_gates:
                continue
            candidate_error = (
                labels - output.expert_predictions[name].detach()
            ).abs()
            utility_target = torch.sigmoid(
                (base_error - candidate_error) / utility_temperature
            ).detach()
            logit_name = f"{gate_name}_logit"
            if logit_name in output.attractor_gates:
                gate_logit = output.attractor_gates[logit_name]
                utility_terms.append(
                    F.binary_cross_entropy_with_logits(
                        gate_logit,
                        utility_target.to(dtype=gate_logit.dtype),
                    )
                )
            else:
                # Backward-compatible fallback for older checkpoints/models that
                # export only sigmoid probabilities. BCE on probabilities is not
                # autocast-safe, so evaluate this small loss in float32.
                gate = output.attractor_gates[gate_name].clamp(
                    1.0e-6, 1.0 - 1.0e-6
                )
                with torch.autocast(device_type=gate.device.type, enabled=False):
                    utility_terms.append(
                        F.binary_cross_entropy(
                            gate.float(), utility_target.float()
                        )
                    )
        attractor_utility = (
            torch.stack(utility_terms).mean()
            if utility_terms
            else self._zero(labels)
        )

        # A very weak optional decorrelation term can be used to prevent all
        # residual heads from producing identical corrections.  It is disabled
        # by default because excessive diversity can conflict with the common
        # residual target.
        residual_matrix = torch.cat(residual_predictions, dim=1)
        centered = residual_matrix - residual_matrix.mean(dim=0, keepdim=True)
        # Clamp the squared norm before sqrt/rsqrt.  sqrt(0).clamp_min(eps)
        # has a finite forward value but can produce NaN gradients.
        centered32 = centered.float()
        energy = centered32.square().sum(dim=0, keepdim=True)
        normalized = centered32 * torch.rsqrt(energy.clamp_min(1.0e-12))
        correlation = normalized.transpose(0, 1) @ normalized
        eye = torch.eye(correlation.shape[0], device=correlation.device, dtype=correlation.dtype)
        diversity = ((correlation - eye) * (1.0 - eye)).square().mean()

        # No entropy floor or uniform prior is used in CRE.  Returning a zero
        # balance term keeps the public loss dictionary backward compatible.
        balance = self._zero(labels)
        return expert, router, balance, residual, router_ce, attractor_utility, diversity

    def forward(self, output: QFSDOutput, batch: MultimodalBatch) -> dict[str, torch.Tensor]:
        labels = batch.labels.reshape(-1, 1)
        task = self._regression(output.prediction, labels)

        global_summaries = {
            m: masked_mean(output.raw_factors[f"C_{m}"], output.raw_masks[f"C_{m}"])
            for m in MODALITIES
        }
        global_pairs = [("L", "A"), ("L", "V"), ("A", "V")]
        com = torch.stack(
            [F.mse_loss(global_summaries[m], global_summaries[n]) for m, n in global_pairs]
        ).mean()
        global_nce = torch.stack(
            [self._symmetric_nce(global_summaries[m], global_summaries[n]) for m, n in global_pairs]
        ).mean()

        pair_losses = []
        pair_nce_losses = []
        for pair, (m, n) in PAIR_MEMBERS.items():
            m_view, n_view = output.directional_pairs[pair]
            m_summary = masked_mean(m_view, output.modality_masks[m])
            n_summary = masked_mean(n_view, output.modality_masks[n])
            pair_losses.append(F.mse_loss(m_summary, n_summary))
            pair_nce_losses.append(self._symmetric_nce(m_summary, n_summary))
        pair_loss = torch.stack(pair_losses).mean()
        pair_nce = torch.stack(pair_nce_losses).mean()

        private = {
            m: masked_mean(output.raw_factors[f"P_{m}"], output.raw_masks[f"P_{m}"])
            for m in MODALITIES
        }
        pri = torch.stack(
            [self._hsic(private[m], private[n]) for m, n in global_pairs]
        ).mean()

        aff = torch.stack(
            [self._regression(output.auxiliary_predictions[name], labels) for name in AFFECTIVE_NAMES]
        ).mean()

        nuisance = {m: output.pooled_factors[f"N_{m}"] for m in MODALITIES}
        nui = torch.stack([self._hsic(nuisance[m], labels) for m in MODALITIES]).mean()

        source_pairs: dict[str, list[torch.Tensor]] = {m: [] for m in MODALITIES}
        for pair_name, members in PAIR_MEMBERS.items():
            views = output.directional_pairs[pair_name]
            source_pairs[members[0]].append(views[0])
            source_pairs[members[1]].append(views[1])
        factor_sets = {
            m: [
                output.raw_factors[f"C_{m}"],
                source_pairs[m][0],
                source_pairs[m][1],
                output.raw_factors[f"P_{m}"],
                output.raw_factors[f"N_{m}"],
            ]
            for m in MODALITIES
        }
        orth = cross_covariance_penalty(factor_sets, output.modality_masks)
        rec = masked_reconstruction_loss(
            output.reconstructions, output.encoded_modalities, output.modality_masks
        )
        bal = output.mbsa_balance_loss
        fusion_bal = output.fusion_balance_loss

        ordinal, ordinal_monotonic = self._ordinal_loss(output.ordinal_logits, labels)
        binary = self._binary_loss(output.binary_logit, labels)
        group = (
            torch.stack(
                [self._regression(prediction, labels) for prediction in output.group_predictions.values()]
            ).mean()
            if output.group_predictions
            else self._zero(labels)
        )
        modality = (
            torch.stack(
                [
                    self._regression(prediction, labels)
                    for prediction in output.modality_predictions.values()
                ]
            ).mean()
            if output.modality_predictions
            else self._zero(labels)
        )
        trust = self._trust_loss(output, labels)
        consistency = (
            F.smooth_l1_loss(output.regression_prediction, output.ordinal_prediction.detach())
            if output.ordinal_prediction is not None
            else self._zero(labels)
        )
        language = (
            self._regression(output.language_base_prediction, labels)
            if output.language_base_prediction is not None
            else self._zero(labels)
        )
        supervisor_losses = []
        type_index = {"C": 0, "S": 1, "P": 2, "N": 3}
        for name, logits in output.factor_type_logits.items():
            target = torch.full(
                (logits.shape[0],),
                type_index[name.split("_", 1)[0]],
                device=logits.device,
                dtype=torch.long,
            )
            supervisor_losses.append(F.cross_entropy(logits, target))
        sup = (
            torch.stack(supervisor_losses).mean()
            if supervisor_losses
            else self._zero(labels)
        )
        if self.prediction_mode == "complementary_residual_experts":
            (
                expert,
                expert_router,
                expert_balance,
                expert_residual,
                expert_router_ce,
                attractor_utility,
                expert_diversity,
            ) = self._complementary_residual_losses(output, labels)
        else:
            expert, expert_router, expert_balance = self._hierarchical_expert_losses(
                output, labels
            )
            expert_residual = self._zero(labels)
            expert_router_ce = self._zero(labels)
            attractor_utility = self._zero(labels)
            expert_diversity = self._zero(labels)

        total = task
        for key, value in {
            "com": com,
            "pair": pair_loss,
            "pri": pri,
            "aff": aff,
            "nui": nui,
            "orth": orth,
            "rec": rec,
            "bal": bal,
            "fusion_bal": fusion_bal,
            "ord": ordinal,
            "bin": binary,
            "group": group,
            "modality": modality,
            "trust": trust,
            "pair_nce": pair_nce,
            "global_nce": global_nce,
            "consistency": consistency,
            "language": language,
            "ordinal_monotonic": ordinal_monotonic,
            "sup": sup,
            "expert": expert,
            "expert_router": expert_router,
            "expert_balance": expert_balance,
            "expert_residual": expert_residual,
            "expert_router_ce": expert_router_ce,
            "attractor_utility": attractor_utility,
            "expert_diversity": expert_diversity,
        }.items():
            total = total + self.weights[key] * value

        return {
            "total": total,
            "task": task,
            "com": com,
            "pair": pair_loss,
            "pri": pri,
            "aff": aff,
            "nui": nui,
            "orth": orth,
            "rec": rec,
            "bal": bal,
            "fusion_bal": fusion_bal,
            "ord": ordinal,
            "bin": binary,
            "group": group,
            "modality": modality,
            "trust": trust,
            "pair_nce": pair_nce,
            "global_nce": global_nce,
            "consistency": consistency,
            "language": language,
            "ordinal_monotonic": ordinal_monotonic,
            "sup": sup,
            "expert": expert,
            "expert_router": expert_router,
            "expert_balance": expert_balance,
            "expert_residual": expert_residual,
            "expert_router_ce": expert_router_ce,
            "attractor_utility": attractor_utility,
            "expert_diversity": expert_diversity,
        }
