# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for FlashHead clustering, parameters, and Qwen MTP integration."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters

from hyperflare_recipes.components.flash_head import (
    FlashHeadWeight,
    balanced_spherical_kmeans,
    build_flash_head_weight,
    flash_head_gather_columns,
    flash_head_local_probes,
    flash_head_logits_reference,
    flash_head_weight_bytes,
)
from hyperflare_recipes.parameters import FlashHeadParameters
from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE, Qwen38Parameters, RECIPE


def _gpu(free_gib: int = 96, *, capability=(12, 0)):
    return SimpleNamespace(free_bytes=free_gib << 30, total_bytes=free_gib << 30, capability=capability)


@pytest.mark.parametrize("vocab,cluster_size", [(256, 32), (300, 32), (64, 64), (17, 32)])
def test_balanced_spherical_kmeans_partitions_all_tokens_within_capacity(vocab, cluster_size):
    torch.manual_seed(42)
    weight = torch.randn((vocab, 64), dtype=torch.bfloat16)
    weight[0].zero_()  # Exercise zero-norm row handling.
    assignments, centroids = balanced_spherical_kmeans(weight, cluster_size=cluster_size, iterations=6, seed=7)
    expected_clusters = (vocab + cluster_size - 1) // cluster_size
    assert assignments.shape == (vocab,)
    assert centroids.shape == (expected_clusters, 64)
    assert bool((assignments >= 0).all()) and bool((assignments < expected_clusters).all())
    counts = torch.bincount(assignments, minlength=expected_clusters)
    assert int(counts.sum()) == vocab
    assert int(counts.max()) <= cluster_size
    assert bool(torch.isfinite(centroids).all())

    # Same seed yields identical assignments.
    assignments_repeat, _ = balanced_spherical_kmeans(weight, cluster_size=cluster_size, iterations=6, seed=7)
    assert torch.equal(assignments, assignments_repeat)


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
@pytest.mark.parametrize("vocab,cluster_size,offset", [(256, 32, 0), (300, 32, 1000)])
def test_build_flash_head_weight_preserves_target_and_matches_dense_logits(precision, vocab, cluster_size, offset):
    torch.manual_seed(123)
    # Construct clustered embeddings so top-k retrieval recall is well-defined.
    num_centers = 8
    centers = torch.randn((num_centers, 128), dtype=torch.float32)
    centers = centers / centers.norm(dim=-1, keepdim=True)
    member_center = torch.arange(vocab) % num_centers
    raw = (centers[member_center] + 0.08 * torch.randn((vocab, 128))).to(torch.bfloat16).contiguous()
    original = raw.clone()

    fh = build_flash_head_weight(
        raw, token_offset=offset, cluster_size=cluster_size, precision=precision, iterations=10, seed=0,
    )
    assert isinstance(fh, FlashHeadWeight)
    assert torch.equal(raw, original)
    assert fh.precision == precision
    assert fh.local_vocab_size == vocab
    assert fh.token_offset == offset
    assert (fh.scales is not None) == (precision == "fp8")
    assert fh.nbytes == flash_head_weight_bytes(vocab, 128, cluster_size=cluster_size, precision=precision)
    # Coarse centroids are unit-normalized so wider clusters do not lose norm against tight ones.
    centroid_norms = fh.centroids.float().norm(dim=-1)
    torch.testing.assert_close(centroid_norms, torch.ones_like(centroid_norms), atol=2e-2, rtol=2e-2)

    # Every local token appears exactly once with its shifted global ID; remaining slots are -1.
    valid_ids = fh.token_ids[fh.token_ids >= 0]
    assert valid_ids.numel() == vocab
    assert torch.equal(valid_ids.sort().values, torch.arange(offset, offset + vocab, dtype=torch.int32))
    assert int((fh.token_ids == -1).sum()) == fh.padded_vocab_size - vocab

    # Probe logits match dense linear(hidden, original) on every probed valid token.
    hidden = (centers[:4] + 0.02 * torch.randn((4, 128))).to(torch.bfloat16).contiguous()
    dense_logits = torch.nn.functional.linear(hidden.float(), original.float())
    cand_logits, cand_ids = flash_head_logits_reference(hidden, fh, probes=min(3, fh.num_clusters))
    assert cand_logits.shape == (4, min(3, fh.num_clusters) * cluster_size)
    assert cand_ids.shape == cand_logits.shape

    for row in range(hidden.shape[0]):
        valid_mask = cand_ids[row] >= 0
        # All valid candidate IDs are unique.
        row_ids = cand_ids[row, valid_mask]
        assert row_ids.unique().numel() == row_ids.numel()
        # Padded slots carry -inf.
        assert bool(torch.isneginf(cand_logits[row, ~valid_mask]).all())
        expected = dense_logits[row, (row_ids - offset).long()]
        actual = cand_logits[row, valid_mask]
        tol = 5e-2 if precision == "fp8" else 1e-2
        rel_err = (actual - expected).norm() / expected.norm().clamp_min(1e-6)
        assert float(rel_err) < tol
        # Top-1 token from dense logits is retrieved in the probed clusters.
        dense_top1 = int(dense_logits[row].argmax()) + offset
        assert dense_top1 in set(row_ids.tolist())


def test_sparse_draft_distribution_preserves_exact_target_marginal():
    """Verify exactness of rejection sampling when draft q is nonzero only on probed clusters."""
    torch.manual_seed(99)
    vocab = 512
    target_logits = torch.randn(vocab, dtype=torch.float64)
    p = torch.softmax(target_logits, dim=-1)

    # Simulate a FlashHead draft distribution supported only on 64 probed tokens.
    probed = torch.topk(target_logits + 0.3 * torch.randn(vocab, dtype=torch.float64), 64).indices
    q = torch.zeros(vocab, dtype=torch.float64)
    q[probed] = torch.softmax(target_logits[probed], dim=-1)

    # Exact marginal output of rejection sampling:
    # P(output = x) = q(x) * min(1, p(x) / q(x)) + P(reject) * max(p(x) - q(x), 0) / Z
    accept_prob = torch.where(q > 0, torch.minimum(torch.ones_like(p), p / q.clamp_min(1e-30)), torch.zeros_like(p))
    accepted_mass = (q * accept_prob).sum()
    residual = torch.clamp(p - q, min=0.0)
    marginal = q * accept_prob + (1.0 - accepted_mass) * (residual / residual.sum())
    torch.testing.assert_close(marginal, p, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("recipe,geometry", [
    (QWEN4_35B_RECIPE, QWEN4_35B_GEOMETRY),
    (RECIPE, QWEN38_GEOMETRY),
])
def test_qwen_flash_head_parameters_validation_cli_memory_and_identity(recipe, geometry):
    # CLI round-trip for both Qwen4-35B-A3B and Qwen3.8-Flash-Next.
    parser = argparse.ArgumentParser()
    base_ctx = ParameterContext(
        recipe=recipe, checkpoint=recipe.checkpoints[0], root=recipe.parameters,
        defaults=recipe.parameters, world_size=1, gpus=(_gpu(96),),
    )
    recipe.parameters.add_arguments(parser, base_ctx)
    ns = parser.parse_args([
        "--flash-head", "--flash-head-cluster-size", "256",
        "--flash-head-probes", "48", "--flash-head-precision", "bf16",
    ])
    resolved = recipe.parameters.resolve(ns, None, recipe.checkpoints[0].alias, base_ctx)
    resolved_ctx = ParameterContext(
        recipe=recipe, checkpoint=recipe.checkpoints[0], root=resolved,
        defaults=recipe.parameters, world_size=1, gpus=(_gpu(96),),
    )
    resolved.validate(resolved_ctx)
    assert resolved.flash_head.enabled is True
    assert resolved.flash_head.cluster_size == 256
    assert resolved.flash_head.probes == 48
    assert resolved.flash_head.precision == "bf16"
    assert resolved.flash_head.reproduction_args(resolved_ctx) == [
        "--flash-head", "--flash-head-cluster-size", "256",
        "--flash-head-probes", "48", "--flash-head-precision", "bf16",
    ]
    manifest_entries = resolved.flash_head.manifest_parameters(resolved_ctx)
    assert ("speculation.flash_head", ParameterScope.DRAFT_WEIGHT, True) in manifest_entries
    assert resolved.flash_head.to_dict(resolved_ctx)["speculation"]["flash_head_probes"] == 48
    assert "FlashHead BF16 (48x256)" in resolved.flash_head.status_parts(resolved_ctx)

    # Sub-flags without --flash-head are rejected.
    bad_sub = Qwen38Parameters(
        speculation=SpeculationParameters(draft_tokens=5, method="mtp", supported_methods=("mtp", "dflash2")),
        flash_head=FlashHeadParameters(enabled=False, probes=16),
    )
    with pytest.raises(UsageError, match="require --flash-head"):
        bad_sub.validate(ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=bad_sub, world_size=1))

    # --flash-head with dflash2 is rejected.
    bad_method = Qwen38Parameters(
        speculation=SpeculationParameters(draft_tokens=5, method="dflash2", supported_methods=("mtp", "dflash2")),
        flash_head=FlashHeadParameters(enabled=True),
    )
    with pytest.raises(UsageError, match="--flash-head requires --speculative-method mtp"):
        bad_method.validate(ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=bad_method, world_size=1))

    # --flash-head with disabled speculation is rejected.
    bad_no_spec = Qwen38Parameters(speculation=None, flash_head=FlashHeadParameters(enabled=True))
    with pytest.raises(UsageError, match="positive learned draft depth"):
        bad_no_spec.validate(ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=bad_no_spec, world_size=1))

    # Probes exceeding rank-local clusters are rejected.
    bad_probes = Qwen38Parameters(
        speculation=SpeculationParameters(draft_tokens=5, method="mtp", supported_methods=("mtp", "dflash2")),
        flash_head=FlashHeadParameters(enabled=True, cluster_size=4096, probes=512),
    )
    with pytest.raises(UsageError, match="exceeds available clusters per rank"):
        bad_probes.validate(ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=bad_probes, world_size=4))

    # Weight memory adjustment reflects FP8/BF16 FlashHead replacing dense NVFP4 draft head.
    for world_size in (1, 2, 4):
        fp8_params = Qwen38Parameters(
            speculation=SpeculationParameters(draft_tokens=5, method="mtp", supported_methods=("mtp", "dflash2")),
            flash_head=FlashHeadParameters(enabled=True, cluster_size=128, probes=64, precision="fp8"),
        )
        bf16_params = Qwen38Parameters(
            speculation=SpeculationParameters(draft_tokens=5, method="mtp", supported_methods=("mtp", "dflash2")),
            flash_head=FlashHeadParameters(enabled=True, cluster_size=128, probes=64, precision="bf16"),
        )
        fp8_ctx = ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=fp8_params, world_size=world_size)
        bf16_ctx = ParameterContext(recipe=recipe, checkpoint=recipe.checkpoints[0], root=bf16_params, world_size=world_size)
        fp8_params.validate(fp8_ctx)
        bf16_params.validate(bf16_ctx)
        base_bytes = 25_000_000_000
        fp8_bytes = fp8_params.adjust_weights_bytes(base_bytes, fp8_ctx)
        bf16_bytes = bf16_params.adjust_weights_bytes(base_bytes, bf16_ctx)
        expected_fp8 = flash_head_weight_bytes(geometry.vocab_size, geometry.hidden_size, world_size=world_size, precision="fp8")
        nvfp4_bytes = (geometry.vocab_size // world_size) * geometry.hidden_size * 9 // 16
        assert fp8_bytes == base_bytes + expected_fp8 - nvfp4_bytes
        assert bf16_bytes > fp8_bytes

        # TP gather width is always 64-column-aligned per rank.
        gather_cols = flash_head_gather_columns(64, 128, world_size)
        assert gather_cols % 64 == 0
        assert flash_head_local_probes(64, world_size) * world_size >= 64


@pytest.mark.parametrize("geometry", [QWEN4_35B_GEOMETRY, QWEN38_GEOMETRY])
def test_qwen_bootstrap_config_and_identity_with_flash_head(geometry):
    pytest.importorskip("triton")
    from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity

    manifest = SimpleNamespace(
        geometry=geometry,
        headers_sha256="headers",
        metadata_sha256={"config.json": "cfg"},
    )
    cfg_default = PreparationConfig(
        geometry=geometry,
        parameters=Qwen38Parameters(
            max_concurrency=8,
            prefill_chunk=4096,
            speculation=SpeculationParameters(draft_tokens=5, method="mtp"),
        ),
    )
    cfg_fh_fp8 = PreparationConfig(
        geometry=geometry,
        parameters=Qwen38Parameters(
            max_concurrency=8,
            prefill_chunk=4096,
            speculation=SpeculationParameters(draft_tokens=5, method="mtp"),
            flash_head=FlashHeadParameters(enabled=True, cluster_size=256, probes=32, precision="fp8"),
        ),
    )
    cfg_fh_probes = PreparationConfig(
        geometry=geometry,
        parameters=Qwen38Parameters(
            max_concurrency=8,
            prefill_chunk=4096,
            speculation=SpeculationParameters(draft_tokens=5, method="mtp"),
            flash_head=FlashHeadParameters(enabled=True, cluster_size=256, probes=48, precision="fp8"),
        ),
    )
    assert _identity(manifest, 1, config=cfg_default) != _identity(manifest, 1, config=cfg_fh_fp8)
    assert _identity(manifest, 1, config=cfg_fh_fp8) != _identity(manifest, 1, config=cfg_fh_probes)

    # Direct PreparationConfig construction still rejects invalid FlashHead combinations.
    with pytest.raises(ValueError, match="requires MTP speculation"):
        PreparationConfig(
            geometry=geometry,
            parameters=Qwen38Parameters(
                max_concurrency=8,
                prefill_chunk=4096,
                speculation=None,
                flash_head=FlashHeadParameters(enabled=True),
            ),
        )


@pytest.mark.parametrize("recipe", [QWEN4_35B_RECIPE, RECIPE])
def test_cli_parse_and_plan_flash_head_for_qwen_models(recipe):
    from ignition.cli import parse_args
    from ignition.parameters import explicit_flags_from_args
    from ignition.planning import Gpu, plan

    qwen_recipes = (RECIPE, QWEN4_35B_RECIPE)
    ckpt = recipe.checkpoints[0]
    gpu = Gpu(index=0, name="RTX PRO 6000", uuid="GPU-0", free_bytes=96 << 30, total_bytes=96 << 30, capability=(12, 0))

    def resolve_and_plan(cli_args):
        args = parse_args(["export", ckpt.alias, *cli_args], recipes=qwen_recipes)
        explicit = explicit_flags_from_args(args)
        ctx = ParameterContext(
            recipe=recipe, checkpoint=ckpt, root=recipe.parameters, defaults=recipe.parameters,
            explicit_flags=explicit, command="export",
        )
        params = recipe.parameters.resolve(args, None, ckpt.alias, ctx)
        return plan(recipe, ckpt, (gpu,), parameters=params, explicit_flags=explicit)

    base_plan = resolve_and_plan([])
    fh_plan = resolve_and_plan([
        "--flash-head", "--flash-head-cluster-size", "128",
        "--flash-head-probes", "48", "--flash-head-precision", "fp8",
    ])
    assert fh_plan.parameters.flash_head.enabled is True
    assert fh_plan.parameters.flash_head.cluster_size == 128
    assert fh_plan.parameters.flash_head.probes == 48
    assert fh_plan.weights_bytes > base_plan.weights_bytes

    # Explicit sub-flag at its default value without --flash-head is rejected.
    with pytest.raises(UsageError, match="require --flash-head"):
        resolve_and_plan(["--flash-head-probes", "64"])

    # Combining --flash-head with --no-mtp is rejected.
    with pytest.raises(UsageError):
        resolve_and_plan(["--no-mtp", "--flash-head"])
