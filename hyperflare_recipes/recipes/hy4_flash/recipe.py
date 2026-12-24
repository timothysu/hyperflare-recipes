# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4-flash recipe declaration, serving range, and TP=1 Blackwell memory costs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.parameters import (
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
)

# 12 sparse indexed layers x (256 * 656 B GLM_NSA latent + 64 * 132 B C4 index) per 256-token page.
_PAGE_BYTES = 12 * (256 * 656 + 64 * 132)  # 2,116,608 B (2.02 MiB)
# Continuation row bytes (aligned via pool.continuation_layout): 30 SWA-512 BF16 rings
# (30 * 512 * 576 * 2 B = 17,694,720 B) + 12 sparse partial pages (2,116,608 B) +
# C4 pending keys/positions + last_hidden/consumed/rotary_offset/engram_history; DFly2
# adds [5, 2048] int32 logical target indices (40,960 B).
_PLAIN_STATE_ROW_BYTES = 19_830_528
_DFLY_STATE_ROW_BYTES = 19_871_488
# Captured CUDA graph pool, SigLIP2 vision weights (~933 MiB), and 16,384 x 3,072 BF16 feature slot.
_GRAPH_BYTES = 3 << 30
_VISION_BYTES = 933 << 20
_VISION_SLOT_BYTES = 16384 * 3072 * 2


@dataclass(frozen=True)
class Hy4FlashParameters(RecipeParameters):
    """Preparation parameters for Hy4-flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(encoding="csf")
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        enabled=False,
        default_scope="draft-head",
        supported_scopes=("all", "draft", "draft-head"),
        inherit_dflash2_draft_body=False,
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
    )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare the Hy4-flash TP=1 graph catalog on local GPU 0."""
    from .bootstrap import PreparationConfig, chat_template_asset, prepare_rank

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Hy4-flash recipe requires TP=1 on a single host")

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=(0,),
        minimum_pages=plan.minimum_pages,
    )
    config = replace(config, chat_template=chat_template_asset(Path(snapshot).resolve()))
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="hy4_flash",
    served_model_name="Hy4-Flash",
    prepare=prepare,
    usage=usage,
    # Sampling defaults from Tencent Hy4-flash model card quickstart
    # (https://huggingface.co/tencent/Hy4-flash#quickstart: temperature=0.9, top_p=1.0).
    sampling_defaults=SamplingDefaults(temperature=0.9, top_p=1.0, top_k=-1),
    checkpoints=(
        Checkpoint(
            alias="hy4-flash-nvfp4",
            repository="timbuksu/Hy4-flash-NVFP4-FLARE-src",
            revision="f3c5387d03d13b54d5eb1aa9efc09af0da60b0d5",
            architecture="HYV4FlashForConditionalGeneration",
            stored_bytes=131_277_825_766,
            # compact-1m checkpoint holds 89.07 GiB GPU weights before CSF and 33.19 GiB host NVFP4 Engram tables;
            # 84.1 GiB loaded weights measured under CSF + --online-mxfp8-scope draft-head.
            # Exact per-mode SM120 peak measurement is tracked in docs/TODO.txt.
            device_bytes=95_640_000_000,
            draft_bytes=1_950_000_000,
            scale_compressed_device_bytes={"csf": 90_300_000_000},
        ),
    ),
    context=1048576,
    page_tokens=256,
    parameters=Hy4FlashParameters(
        max_concurrency=8,
        max_concurrency_limit=16,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=48),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    ranks=MappingProxyType(
        {
            1: RankCosts(
                _DFLY_STATE_ROW_BYTES,
                _PAGE_BYTES,
                _GRAPH_BYTES,
                vision_bytes=_VISION_BYTES,
                vision_slot_bytes=_VISION_SLOT_BYTES,
            ),
        }
    ),
    plain_ranks=MappingProxyType(
        {
            1: RankCosts(
                _PLAIN_STATE_ROW_BYTES,
                _PAGE_BYTES,
                _GRAPH_BYTES,
                vision_bytes=_VISION_BYTES,
                vision_slot_bytes=_VISION_SLOT_BYTES,
            ),
        }
    ),
)
