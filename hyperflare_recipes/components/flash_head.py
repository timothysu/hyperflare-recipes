# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FlashHead clustered multi-probe draft vocabulary projection (arXiv:2603.14591).

Offline balanced spherical k-means partitions each rank's vocabulary head into
equal-sized clusters of ``cluster_size`` rows. During speculative drafting, a
small coarse projection scores cluster centroids and selects the top ``probes``
clusters per row; a fused Triton kernel evaluates dot products only for tokens
inside those probed clusters without materializing full-vocabulary logits or
gathering weight rows through HBM. Target verification retains the checkpoint's
full BF16 head, so exact stochastic chain verification preserves target output
quality.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments without Triton.
    triton = None
    tl = None


FLASH_HEAD_PRECISIONS = ("fp8", "bf16")
DEFAULT_FLASH_HEAD_CLUSTER_SIZE = 128
DEFAULT_FLASH_HEAD_PROBES = 64
DEFAULT_FLASH_HEAD_PRECISION = "fp8"
DEFAULT_FLASH_HEAD_ITERATIONS = 12


@weight_container(("centroids", "values", "scales", "token_ids"))
@dataclass(frozen=True)
class FlashHeadWeight:
    """Clustered draft vocabulary projection weights for one tensor-parallel rank.

    ``centroids`` holds unit-normalized BF16 cluster direction vectors
    ``[num_clusters, hidden_size]`` used for coarse cluster selection.
    ``values`` holds cluster-contiguous token rows
    ``[num_clusters * cluster_size, hidden_size]`` in row-scaled FP8 E4M3
    (with FP32 ``scales``) or BF16 (with ``scales=None``). ``token_ids`` maps
    each ``(cluster, slot)`` to its global vocabulary ID or ``-1`` for padded
    tail slots.
    """

    centroids: torch.Tensor
    values: torch.Tensor
    scales: torch.Tensor | None
    token_ids: torch.Tensor
    num_clusters: int
    cluster_size: int
    local_vocab_size: int
    token_offset: int
    precision: str = DEFAULT_FLASH_HEAD_PRECISION

    def __post_init__(self):
        if self.precision not in FLASH_HEAD_PRECISIONS:
            raise ValueError(f"FlashHead precision must be one of {FLASH_HEAD_PRECISIONS}")
        if type(self.num_clusters) is not int or self.num_clusters < 1:
            raise ValueError("FlashHead num_clusters must be a positive integer")
        if type(self.cluster_size) is not int or self.cluster_size < 16 or self.cluster_size % 16:
            raise ValueError("FlashHead cluster_size must be a positive multiple of 16")
        if type(self.local_vocab_size) is not int or self.local_vocab_size < 1:
            raise ValueError("FlashHead local_vocab_size must be a positive integer")
        if type(self.token_offset) is not int or self.token_offset < 0:
            raise ValueError("FlashHead token_offset must be a nonnegative integer")
        padded = self.num_clusters * self.cluster_size
        if padded < self.local_vocab_size:
            raise ValueError("FlashHead clusters must cover local_vocab_size")
        centroids, values, scales, token_ids = self.centroids, self.values, self.scales, self.token_ids
        if centroids.ndim != 2 or centroids.dtype != torch.bfloat16 or not centroids.is_contiguous():
            raise ValueError("FlashHead centroids require contiguous BF16 [num_clusters, hidden_size]")
        hidden = centroids.shape[1]
        if centroids.shape[0] != self.num_clusters or hidden < 64 or hidden % 64:
            raise ValueError("FlashHead centroids require hidden_size to be a positive multiple of 64")
        expected_dtype = torch.float8_e4m3fn if self.precision == "fp8" else torch.bfloat16
        if (values.shape != (padded, hidden) or values.dtype != expected_dtype
                or not values.is_contiguous() or values.device != centroids.device):
            raise ValueError(
                f"FlashHead values require contiguous {expected_dtype} [{padded}, {hidden}] on {centroids.device}"
            )
        if self.precision == "fp8":
            if (scales is None or scales.shape != (padded,) or scales.dtype != torch.float32
                    or not scales.is_contiguous() or scales.device != centroids.device):
                raise ValueError("FP8 FlashHead requires contiguous FP32 row scales matching padded rows")
        elif scales is not None:
            raise ValueError("BF16 FlashHead does not carry row scales")
        if (token_ids.shape != (padded,) or token_ids.dtype != torch.int32
                or not token_ids.is_contiguous() or token_ids.device != centroids.device):
            raise ValueError("FlashHead token_ids require contiguous int32 [num_clusters * cluster_size]")

    @property
    def hidden_size(self) -> int:
        return self.centroids.shape[1]

    @property
    def padded_vocab_size(self) -> int:
        return self.num_clusters * self.cluster_size

    @property
    def nbytes(self) -> int:
        total = self.centroids.nbytes + self.values.nbytes + self.token_ids.nbytes
        if self.scales is not None:
            total += self.scales.nbytes
        return total


def flash_head_weight_bytes(
    vocab_size: int,
    hidden_size: int,
    *,
    world_size: int = 1,
    cluster_size: int = DEFAULT_FLASH_HEAD_CLUSTER_SIZE,
    precision: str = DEFAULT_FLASH_HEAD_PRECISION,
) -> int:
    """Estimate one tensor-parallel rank's FlashHead weight footprint in bytes."""
    local_vocab = vocab_size // world_size
    num_clusters = math.ceil(local_vocab / cluster_size)
    padded = num_clusters * cluster_size
    centroids_bytes = num_clusters * hidden_size * 2
    token_id_bytes = padded * 4
    if precision == "fp8":
        return centroids_bytes + padded * hidden_size + padded * 4 + token_id_bytes
    if precision == "bf16":
        return centroids_bytes + padded * hidden_size * 2 + token_id_bytes
    raise ValueError(f"unsupported FlashHead precision {precision!r}")


def flash_head_local_probes(probes: int, world_size: int = 1) -> int:
    """Number of clusters each tensor-parallel rank probes to meet the global probe budget."""
    if type(probes) is not int or probes < 1:
        raise ValueError("FlashHead probes must be a positive integer")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    return max(1, math.ceil(probes / world_size))


def flash_head_gather_columns(probes: int, cluster_size: int, world_size: int) -> int:
    """BF16 column count per rank for packed (score_fp32, token_id_int32) TP all-gather."""
    local_candidates = flash_head_local_probes(probes, world_size) * cluster_size
    # Each candidate packs 8 bytes (FP32 score + int32 global ID) = 4 BF16 elements.
    return local_candidates * 4


def _normalize_rows(rows: torch.Tensor) -> torch.Tensor:
    fp32 = rows.float()
    norms = fp32.norm(dim=-1, keepdim=True)
    return torch.where(norms > 0, fp32 / norms.clamp_min(1e-12), torch.zeros_like(fp32))


def _balanced_assign_from_topk(
    top_clusters: torch.Tensor,
    top_scores: torch.Tensor,
    *,
    num_clusters: int,
    cluster_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized capacity-constrained assignment using precomputed top-k cluster preferences."""
    n_rows, top_k = top_clusters.shape
    device = top_clusters.device
    assigned = torch.full((n_rows,), -1, dtype=torch.int64, device=device)
    remaining = torch.full((num_clusters,), cluster_size, dtype=torch.int64, device=device)
    for rank in range(top_k):
        unassigned = (assigned < 0).nonzero(as_tuple=False).squeeze(1)
        if unassigned.numel() == 0:
            break
        cand_c = top_clusters[unassigned, rank].to(torch.int64)
        cand_s = top_scores[unassigned, rank]
        open_mask = remaining[cand_c] > 0
        if not bool(open_mask.any()):
            continue
        cand_tokens = unassigned[open_mask]
        cand_c = cand_c[open_mask]
        cand_s = cand_s[open_mask]
        # Order each cluster's candidates by descending similarity while breaking ties deterministically.
        by_score = torch.argsort(cand_s, descending=True, stable=True)
        cand_tokens = cand_tokens[by_score]
        cand_c = cand_c[by_score]
        by_cluster = torch.argsort(cand_c, stable=True)
        cand_tokens = cand_tokens[by_cluster]
        cand_c = cand_c[by_cluster]
        counts = torch.bincount(cand_c, minlength=num_clusters)
        offsets = torch.cumsum(counts, dim=0) - counts
        rank_in_cluster = torch.arange(cand_c.numel(), device=device) - offsets[cand_c]
        take = rank_in_cluster < remaining[cand_c]
        taken_tokens = cand_tokens[take]
        taken_clusters = cand_c[take]
        assigned[taken_tokens] = taken_clusters
        remaining -= torch.bincount(taken_clusters, minlength=num_clusters)
    return assigned, remaining


@torch.no_grad()
def balanced_spherical_kmeans(
    weight: torch.Tensor,
    *,
    cluster_size: int = DEFAULT_FLASH_HEAD_CLUSTER_SIZE,
    iterations: int = DEFAULT_FLASH_HEAD_ITERATIONS,
    seed: int = 0,
    chunk_rows: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition ``weight`` rows into balanced clusters via spherical k-means.

    Returns ``(assignments, unit_centroids)`` where ``assignments`` is an
    ``int64[vocab]`` vector mapping each local row to a cluster in
    ``[0, ceil(vocab / cluster_size))`` with at most ``cluster_size`` members
    per cluster, and ``unit_centroids`` holds the final normalized centroids.
    Chunked evaluation keeps peak memory bounded during model preparation.
    """
    if weight.ndim != 2 or weight.shape[0] < 1 or weight.shape[1] < 1:
        raise ValueError("balanced spherical k-means requires a nonempty 2D weight matrix")
    if type(cluster_size) is not int or cluster_size < 1:
        raise ValueError("cluster_size must be a positive integer")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer")

    n_rows, hidden = weight.shape
    device = weight.device
    num_clusters = math.ceil(n_rows / cluster_size)
    if num_clusters == 1:
        unit = _normalize_rows(weight)
        mean = unit.mean(dim=0, keepdim=True)
        centroid = _normalize_rows(mean)
        return torch.zeros(n_rows, dtype=torch.int64, device=device), centroid

    # Deterministic CPU permutation ensures identical cluster initialization across devices.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    init_indices = torch.randperm(n_rows, generator=generator)[:num_clusters].to(device)
    centroids = _normalize_rows(weight[init_indices])
    # Replace any zero-norm initial centroid with a deterministic unit basis vector.
    zero_centroids = centroids.norm(dim=-1) == 0
    if bool(zero_centroids.any()):
        zero_idx = zero_centroids.nonzero(as_tuple=False).squeeze(1)
        centroids[zero_idx, zero_idx % hidden] = 1.0

    top_k = min(num_clusters, 16)
    assignments = torch.zeros(n_rows, dtype=torch.int64, device=device)

    for _ in range(iterations):
        centroids_t = centroids.T.contiguous()
        top_clusters = torch.empty((n_rows, top_k), dtype=torch.int32, device=device)
        top_scores = torch.empty((n_rows, top_k), dtype=torch.float32, device=device)
        for start in range(0, n_rows, chunk_rows):
            end = min(n_rows, start + chunk_rows)
            unit_chunk = _normalize_rows(weight[start:end])
            sims = torch.mm(unit_chunk, centroids_t)
            scores, indices = torch.topk(sims, top_k, dim=-1, sorted=True)
            top_scores[start:end] = scores
            top_clusters[start:end] = indices.to(torch.int32)

        assignments, remaining = _balanced_assign_from_topk(
            top_clusters, top_scores, num_clusters=num_clusters, cluster_size=cluster_size,
        )

        # Assign any residual tokens directly against remaining open clusters.
        while True:
            unassigned = (assignments < 0).nonzero(as_tuple=False).squeeze(1)
            if unassigned.numel() == 0:
                break
            open_clusters = (remaining > 0).nonzero(as_tuple=False).squeeze(1)
            open_centroids_t = centroids[open_clusters].T.contiguous()
            open_count = open_clusters.numel()
            if open_count == 1:
                assignments[unassigned] = open_clusters[0]
                remaining[open_clusters[0]] -= unassigned.numel()
                break
            local_k = min(open_count, 8)
            sub_clusters = torch.empty((unassigned.numel(), local_k), dtype=torch.int64, device=device)
            sub_scores = torch.empty((unassigned.numel(), local_k), dtype=torch.float32, device=device)
            for start in range(0, unassigned.numel(), chunk_rows):
                end = min(unassigned.numel(), start + chunk_rows)
                unit_chunk = _normalize_rows(weight[unassigned[start:end]])
                sims = torch.mm(unit_chunk, open_centroids_t)
                scores, local_idx = torch.topk(sims, local_k, dim=-1, sorted=True)
                sub_scores[start:end] = scores
                sub_clusters[start:end] = open_clusters[local_idx]
            cand_c = sub_clusters[:, 0]
            cand_s = sub_scores[:, 0]
            by_score = torch.argsort(cand_s, descending=True, stable=True)
            cand_tokens = unassigned[by_score]
            cand_c = cand_c[by_score]
            by_cluster = torch.argsort(cand_c, stable=True)
            cand_tokens = cand_tokens[by_cluster]
            cand_c = cand_c[by_cluster]
            counts = torch.bincount(cand_c, minlength=num_clusters)
            offsets = torch.cumsum(counts, dim=0) - counts
            rank_in_cluster = torch.arange(cand_c.numel(), device=device) - offsets[cand_c]
            take = rank_in_cluster < remaining[cand_c]
            taken_tokens = cand_tokens[take]
            taken_clusters = cand_c[take]
            assignments[taken_tokens] = taken_clusters
            remaining -= torch.bincount(taken_clusters, minlength=num_clusters)

        # Recompute unit centroids from assigned unit vectors in chunks.
        new_centroids = torch.zeros((num_clusters, hidden), dtype=torch.float32, device=device)
        for start in range(0, n_rows, chunk_rows):
            end = min(n_rows, start + chunk_rows)
            unit_chunk = _normalize_rows(weight[start:end])
            new_centroids.index_add_(0, assignments[start:end], unit_chunk)
        norms = new_centroids.norm(dim=-1, keepdim=True)
        centroids = torch.where(norms > 0, new_centroids / norms.clamp_min(1e-12), centroids)

    return assignments, centroids


@torch.no_grad()
def build_flash_head_weight(
    weight: torch.Tensor,
    *,
    token_offset: int = 0,
    cluster_size: int = DEFAULT_FLASH_HEAD_CLUSTER_SIZE,
    precision: str = DEFAULT_FLASH_HEAD_PRECISION,
    iterations: int = DEFAULT_FLASH_HEAD_ITERATIONS,
    seed: int = 0,
    chunk_rows: int = 16384,
) -> FlashHeadWeight:
    """Cluster a BF16 ``[local_vocab, hidden_size]`` vocabulary shard into a FlashHead.

    Target checkpoint weights are read-only and never modified. Coarse centroids
    store the unit-normalized mean weight direction of each cluster so wider
    semantic clusters are not penalized by vector-cancellation norm shrinkage
    relative to tightly concentrated clusters during coarse top-k routing.
    """
    if (weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or weight.shape[0] < 1 or weight.shape[1] < 64 or weight.shape[1] % 64):
        raise ValueError("FlashHead requires contiguous BF16 [vocab, hidden] weights with 64-aligned hidden_size")
    if precision not in FLASH_HEAD_PRECISIONS:
        raise ValueError(f"FlashHead precision must be one of {FLASH_HEAD_PRECISIONS}")
    if type(cluster_size) is not int or cluster_size < 16 or cluster_size % 16:
        raise ValueError("FlashHead cluster_size must be a positive multiple of 16")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("FlashHead conversion requires finite checkpoint weights")

    local_vocab, hidden = weight.shape
    device = weight.device
    num_clusters = math.ceil(local_vocab / cluster_size)
    padded = num_clusters * cluster_size

    assignments, _ = balanced_spherical_kmeans(
        weight, cluster_size=cluster_size, iterations=iterations, seed=seed, chunk_rows=chunk_rows,
    )

    # Order tokens by cluster (preserving ascending local token ID within each cluster).
    order = torch.argsort(assignments, stable=True)
    sorted_clusters = assignments[order]
    counts = torch.bincount(sorted_clusters, minlength=num_clusters)
    offsets = torch.cumsum(counts, dim=0) - counts
    slot_in_cluster = torch.arange(local_vocab, device=device) - offsets[sorted_clusters]
    flat_dst = sorted_clusters * cluster_size + slot_in_cluster

    local_ids = torch.full((padded,), -1, dtype=torch.int64, device=device)
    local_ids[flat_dst] = order

    token_ids = persistent_empty((padded,), dtype=torch.int32, device=device)
    token_ids.copy_(torch.where(local_ids >= 0, local_ids + token_offset, -1).to(torch.int32))

    # Coarse centroids hold the unit-normalized mean weight direction per cluster so
    # inter-cluster variance does not shrink semantic cluster norms relative to tight clusters.
    raw_sums = torch.zeros((num_clusters, hidden), dtype=torch.float32, device=device)
    for start in range(0, local_vocab, chunk_rows):
        end = min(local_vocab, start + chunk_rows)
        raw_sums.index_add_(0, assignments[start:end], weight[start:end].float())
    centroids = persistent_empty((num_clusters, hidden), dtype=torch.bfloat16, device=device)
    centroids.copy_(_normalize_rows(raw_sums).to(torch.bfloat16))

    if precision == "fp8":
        values = persistent_empty((padded, hidden), dtype=torch.float8_e4m3fn, device=device)
        scales = persistent_empty((padded,), dtype=torch.float32, device=device)
        for start in range(0, padded, chunk_rows):
            end = min(padded, start + chunk_rows)
            ids_chunk = local_ids[start:end]
            valid = ids_chunk >= 0
            safe_ids = ids_chunk.clamp_min(0)
            block = weight[safe_ids].float()
            block = torch.where(valid[:, None], block, torch.zeros_like(block))
            scale = block.abs().amax(dim=1).clamp_min(1e-12) / 448.0
            scale = torch.where(valid, scale, torch.zeros_like(scale))
            q_scale = torch.where(valid, scale, torch.ones_like(scale))
            values[start:end].copy_((block / q_scale[:, None]).to(torch.float8_e4m3fn))
            scales[start:end].copy_(scale)
    else:
        values = persistent_empty((padded, hidden), dtype=torch.bfloat16, device=device)
        scales = None
        for start in range(0, padded, chunk_rows):
            end = min(padded, start + chunk_rows)
            ids_chunk = local_ids[start:end]
            valid = ids_chunk >= 0
            safe_ids = ids_chunk.clamp_min(0)
            block = weight[safe_ids]
            values[start:end].copy_(torch.where(valid[:, None], block, torch.zeros_like(block)))

    for tensor in (centroids, values, scales, token_ids):
        if tensor is not None:
            record_numeric_tensor(tensor)

    return FlashHeadWeight(
        centroids=centroids,
        values=values,
        scales=scales,
        token_ids=token_ids,
        num_clusters=num_clusters,
        cluster_size=cluster_size,
        local_vocab_size=local_vocab,
        token_offset=token_offset,
        precision=precision,
    )


@torch.no_grad()
def flash_head_logits_reference(
    hidden: torch.Tensor,
    weight: FlashHeadWeight,
    *,
    probes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for FlashHead coarse cluster selection and fine scoring."""
    if not 1 <= probes <= weight.num_clusters:
        raise ValueError(f"FlashHead probes must lie in [1, {weight.num_clusters}]")
    rows = hidden.shape[0]
    coarse = torch.nn.functional.linear(hidden.to(torch.bfloat16), weight.centroids).float()
    _, cluster_ids = torch.topk(coarse, probes, dim=-1, sorted=False)
    slots = torch.arange(weight.cluster_size, device=hidden.device)
    flat_rows = (cluster_ids.long().unsqueeze(-1) * weight.cluster_size + slots).reshape(rows, -1)
    cand_ids = weight.token_ids[flat_rows]
    gathered = weight.values[flat_rows].float()
    if weight.scales is not None:
        gathered = gathered * weight.scales[flat_rows].unsqueeze(-1)
    logits = torch.einsum("bd,bmd->bm", hidden.float(), gathered)
    logits = torch.where(cand_ids >= 0, logits, torch.full_like(logits, -float("inf")))
    return logits, cand_ids


if triton is not None:
    @triton.jit
    def _flash_head_cluster_logits(
        Hidden,
        ClusterIds,
        Weights,
        Scales,
        TokenIds,
        OutLogits,
        OutIds,
        OutPacked,
        K_PROBE: tl.constexpr,
        CLUSTER_SIZE: tl.constexpr,
        HIDDEN: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FP8: tl.constexpr,
        PACKED: tl.constexpr,
    ):
        """Evaluate dot products only for tokens inside each row's probed clusters."""
        pid_bk = tl.program_id(0)
        pid_n = tl.program_id(1)
        row = pid_bk // K_PROBE
        probe = pid_bk % K_PROBE
        slot = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        inside_n = slot < CLUSTER_SIZE
        cluster = tl.load(ClusterIds + row * K_PROBE + probe).to(tl.int64)
        weight_row = cluster * CLUSTER_SIZE + slot.to(tl.int64)
        token = tl.load(TokenIds + weight_row, mask=inside_n, other=-1)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        h_base = Hidden + row.to(tl.int64) * HIDDEN
        w_base = Weights + weight_row[:, None] * HIDDEN
        for k_start in tl.static_range(0, HIDDEN, BLOCK_K):
            cols = k_start + tl.arange(0, BLOCK_K)
            h = tl.load(h_base + cols).to(tl.float32)
            w = tl.load(w_base + cols[None, :], mask=inside_n[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(w * h[None, :], axis=1)
        if FP8:
            acc *= tl.load(Scales + weight_row, mask=inside_n, other=0.0)
        acc = tl.where(token >= 0, acc, -float("inf"))

        total_cols = K_PROBE * CLUSTER_SIZE
        out_col = probe * CLUSTER_SIZE + slot
        if PACKED:
            out_base = OutPacked + (row.to(tl.int64) * total_cols + out_col.to(tl.int64)) * 2
            tl.store(out_base, acc.to(tl.int32, bitcast=True), mask=inside_n)
            tl.store(out_base + 1, token, mask=inside_n)
        else:
            out_idx = row.to(tl.int64) * total_cols + out_col.to(tl.int64)
            tl.store(OutLogits + out_idx, acc, mask=inside_n)
            tl.store(OutIds + out_idx, token, mask=inside_n)


class PreparedFlashHead:
    """Prepared two-stage FlashHead draft projection for CUDA graph replay.

    Stage 1 runs b12x's tuned BF16 projection against cluster centroids and
    selects the top ``probes`` clusters per row. Stage 2 launches a fused
    Triton kernel scoring only tokens in those clusters directly from
    cluster-contiguous storage. When tensor-parallelism is active, each rank
    scores its local shard's clusters and all-gathers packed ``(score, id)``
    pairs into a compact global candidate pool.
    """

    def __init__(
        self,
        source: torch.Tensor,
        weight: FlashHeadWeight,
        *,
        probes: int,
        session,
        name: str,
        gather_runtime=None,
        coordinator=None,
    ):
        from hyperflare_recipes.components.linear import UnquantizedProjection

        if (source.ndim != 2 or source.dtype != torch.bfloat16 or not source.is_contiguous()
                or source.shape[1] != weight.hidden_size or source.device != weight.centroids.device):
            raise ValueError("PreparedFlashHead requires contiguous BF16 [rows, hidden_size] matching weights")
        if type(probes) is not int or not 1 <= probes <= weight.num_clusters:
            raise ValueError(f"FlashHead probes must be an integer in [1, {weight.num_clusters}]")
        if triton is None:
            raise RuntimeError("PreparedFlashHead requires Triton on CUDA")

        rows = source.shape[0]
        device = source.device
        self.rows = rows
        self.weight = weight
        self.probes = probes
        self.local_candidates = probes * weight.cluster_size
        self.world_size = 1 if gather_runtime is None else gather_runtime.world_size
        self.total_candidates = self.local_candidates * self.world_size
        self.fp8 = weight.precision == "fp8"
        self.packed = gather_runtime is not None

        self.coarse_output = torch.empty((rows, weight.num_clusters), dtype=torch.bfloat16, device=device)
        self.coarse = UnquantizedProjection(
            source, weight.centroids, self.coarse_output, session=session, name=f"{name}.coarse",
        )

        self.cluster_ids = torch.zeros((rows, probes), dtype=torch.int32, device=device)
        if weight.scales is not None:
            self._dummy_scales = weight.scales
        else:
            self._dummy_scales = persistent_empty((1,), dtype=torch.float32, device=device)
            self._dummy_scales.zero_()
            record_numeric_tensor(self._dummy_scales)
        if self.packed:
            from hyperflare_recipes.components.collectives import PreparedAllGather

            self.local_packed = torch.empty((rows, self.local_candidates, 2), dtype=torch.int32, device=device)
            self.gathered_packed = torch.empty((rows, self.total_candidates, 2), dtype=torch.int32, device=device)
            self.output_logits = torch.empty((1,), dtype=torch.float32, device=device)
            self.output_ids = torch.empty((1,), dtype=torch.int32, device=device)
            self.gather = PreparedAllGather(
                self.local_packed.view(torch.bfloat16).view(rows, -1),
                self.gathered_packed.view(torch.bfloat16).view(rows, -1),
                runtime=gather_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.gather",
            )
        else:
            self.local_packed = torch.empty((1,), dtype=torch.int32, device=device)
            self.gathered_packed = None
            self.output_logits = torch.empty((rows, self.local_candidates), dtype=torch.float32, device=device)
            self.output_ids = torch.empty((rows, self.local_candidates), dtype=torch.int32, device=device)
            self.gather = None

        block_n = min(32, weight.cluster_size)
        block_k = 128 if weight.hidden_size % 128 == 0 else 64
        grid = (rows * probes, triton.cdiv(weight.cluster_size, block_n), 1)
        self._kernel = prepare_triton(
            _flash_head_cluster_logits,
            (
                source,
                self.cluster_ids,
                weight.values,
                self._dummy_scales,
                weight.token_ids,
                self.output_logits,
                self.output_ids,
                self.local_packed,
            ),
            grid,
            K_PROBE=probes,
            CLUSTER_SIZE=weight.cluster_size,
            HIDDEN=weight.hidden_size,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            FP8=self.fp8,
            PACKED=self.packed,
            num_warps=4,
            enable_fp_fusion=False,
        )
        self._functional = False

    def functional(self, *, session):
        """Release declaration buffers while preserving tuned coarse projection and Triton binary."""
        if self._functional:
            return self
        self.coarse.functional(session=session)
        if self.gather is not None:
            self.gather.functional(session=session)
        self.coarse_output = None
        self.cluster_ids = None
        self.local_packed = None
        self.gathered_packed = None
        self.output_logits = None
        self.output_ids = None
        self._kernel.args = ()
        self._functional = True
        return self

    def __call__(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        device = source.device
        coarse = self.coarse(source)
        _, top_clusters = torch.topk(coarse.float(), self.probes, dim=-1, sorted=False)
        cluster_ids = top_clusters.to(torch.int32).contiguous()

        scales = self.weight.scales if self.weight.scales is not None else self._dummy_scales
        if self.packed:
            local_packed = (
                torch.empty((self.rows, self.local_candidates, 2), dtype=torch.int32, device=device)
                if self._functional else self.local_packed
            )
            dummy_logits = torch.empty((1,), dtype=torch.float32, device=device) if self._functional else self.output_logits
            dummy_ids = torch.empty((1,), dtype=torch.int32, device=device) if self._functional else self.output_ids
            launch_triton(
                self._kernel.kernel,
                self._kernel.compiled,
                (source, cluster_ids, self.weight.values, scales, self.weight.token_ids,
                 dummy_logits, dummy_ids, local_packed),
                self._kernel.grid,
                **self._kernel.options,
            )
            gathered_bf16 = self.gather(local_packed.view(torch.bfloat16).view(self.rows, -1))
            gathered = gathered_bf16.view(torch.int32).view(self.rows, self.total_candidates, 2)
            cand_logits = gathered[:, :, 0].contiguous().view(torch.float32)
            cand_ids = gathered[:, :, 1].contiguous()
            return cand_logits, cand_ids

        out_logits = (
            torch.empty((self.rows, self.local_candidates), dtype=torch.float32, device=device)
            if self._functional else self.output_logits
        )
        out_ids = (
            torch.empty((self.rows, self.local_candidates), dtype=torch.int32, device=device)
            if self._functional else self.output_ids
        )
        dummy_packed = torch.empty((1,), dtype=torch.int32, device=device) if self._functional else self.local_packed
        launch_triton(
            self._kernel.kernel,
            self._kernel.compiled,
            (source, cluster_ids, self.weight.values, scales, self.weight.token_ids,
             out_logits, out_ids, dummy_packed),
            self._kernel.grid,
            **self._kernel.options,
        )
        return out_logits, out_ids
