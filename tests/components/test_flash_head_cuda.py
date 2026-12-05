# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA kernel, graph-replay, and sparse draft-sampling tests for FlashHead."""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.flash_head import (
    PreparedFlashHead,
    build_flash_head_weight,
    flash_head_logits_reference,
)
from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import bind_scratch
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("vocab,cluster_size,probes", [(1024, 64, 4), (1100, 64, 4)])
@torch.no_grad()
def test_prepared_flash_head_matches_reference_and_replays_in_cuda_graph(
    precision, rows, vocab, cluster_size, probes,
):
    device = torch.device("cuda:0")
    torch.manual_seed(2026)
    hidden_size = 256
    target = torch.randn((vocab, hidden_size), device=device, dtype=torch.bfloat16) * 0.05
    original = target.clone()
    weight = build_flash_head_weight(target, cluster_size=cluster_size, precision=precision, iterations=6, seed=0)
    assert torch.equal(target, original)

    source = torch.randn((rows, hidden_size), device=device, dtype=torch.bfloat16) * 0.2
    with RecordedPreparationSession(
        device=device, checkpoint="flash-head-test", workload_schema="flash-head",
        numerical_policy=precision, compile_workers=4,
    ) as session:
        op = PreparedFlashHead(source, weight, probes=probes, session=session, name="flash_head")
        op.functional(session=session)
        session.tune(show_progress=False)
        compiled = compile_forward(lambda: op(source))
        out_logits, out_ids = compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            g_logits, g_ids = compiled()
        for scale in (1.0, -0.75):
            source.mul_(scale)
            ref_logits, ref_ids = flash_head_logits_reference(source, weight, probes=probes)
            allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
            # Compare per row sorted by token ID so non-sorted topk cluster order is canonical.
            for r in range(rows):
                g_valid = g_ids[r] >= 0
                ref_valid = ref_ids[r] >= 0
                g_sorted_ids, g_order = g_ids[r, g_valid].sort()
                r_sorted_ids, r_order = ref_ids[r, ref_valid].sort()
                assert torch.equal(g_sorted_ids, r_sorted_ids)
                torch.testing.assert_close(
                    g_logits[r, g_valid][g_order],
                    ref_logits[r, ref_valid][r_order],
                    atol=1e-2, rtol=1e-2,
                )
                assert bool(torch.isneginf(g_logits[r, ~g_valid]).all())
        graph.reset()


@pytest.mark.parametrize("batch,candidates", [(1, 256), (4, 2048)])
@torch.no_grad()
def test_sparse_draft_distribution_matches_dense_filtered_probabilities(batch, candidates):
    device = torch.device("cuda:0")
    torch.manual_seed(777)
    vocab = 4096
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    for slot in range(batch):
        state.admit(
            slot,
            RequestAdmission(
                generation=slot + 1, seed=100 + slot, max_new_tokens=32,
                temperature=0.8, top_k=20, top_p=0.95, min_p=0.05,
                repetition_penalty=1.1, presence_penalty=0.2, frequency_penalty=0.1,
            ),
            [1, 2, 3, 2],
        )
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    generations = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    prefix = torch.zeros((batch, 5), dtype=torch.int64, device=device)
    seed = torch.arange(10, 10 + batch, dtype=torch.int64, device=device)
    offset = torch.zeros((batch,), dtype=torch.int64, device=device)
    sampled_sparse = torch.zeros((batch,), dtype=torch.int64, device=device)
    sampled_dense = torch.zeros((batch,), dtype=torch.int64, device=device)

    # Unique candidate IDs per row with a padded -1 tail.
    sparse_ids = torch.stack([torch.randperm(vocab, device=device)[:candidates] for _ in range(batch)]).to(torch.int32)
    sparse_ids[:, -5:] = -1
    sparse_scores = torch.randn((batch, candidates), dtype=torch.float32, device=device) * 2.0
    sparse_scores[:, -5:] = -float("inf")

    dense_logits = torch.full((batch, 1, vocab), -float("inf"), dtype=torch.float32, device=device)
    for r in range(batch):
        mask = sparse_ids[r] >= 0
        dense_logits[r, 0, sparse_ids[r, mask].long()] = sparse_scores[r, mask]

    sparse_prop = PreparedDraftDistribution(
        torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device),
        state, slots, generations, live, prefix, prefix_offset=1,
        seed=seed, offset=offset, sampled=sampled_sparse,
    )
    sparse_prop.bind_sparse_logits(sparse_scores, sparse_ids)
    sparse_prop.prepare()
    sparse_prop.functional(dynamic_inputs=True)

    dense_prop = PreparedDraftDistribution(
        dense_logits.clone(),
        state, slots, generations, live, prefix, prefix_offset=1,
        seed=seed, offset=offset, sampled=sampled_dense,
    )
    dense_prop.prepare()
    dense_prop.functional(dynamic_inputs=True)

    sparse_scratch = bind_scratch(sparse_prop.layout, device=device)
    dense_scratch = bind_scratch(dense_prop.layout, device=device)
    p_sparse = sparse_prop.run(
        sparse_scratch, sparse_scores=sparse_scores, sparse_ids=sparse_ids,
        candidates=prefix, seed=seed, offset=offset, sampled=sampled_sparse,
        slots=slots, generations=generations, live_rows=live,
    )
    p_dense = dense_prop.run(
        dense_scratch, dense_logits,
        candidates=prefix, seed=seed, offset=offset, sampled=sampled_dense,
        slots=slots, generations=generations, live_rows=live,
    )
    assert torch.equal(sampled_sparse, sampled_dense)
    assert torch.equal(sparse_scratch["valid"], dense_scratch["valid"])
    torch.testing.assert_close(p_sparse, p_dense, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p_sparse.sum(dim=-1), torch.ones((batch, 1), device=device), atol=1e-5, rtol=1e-5)
