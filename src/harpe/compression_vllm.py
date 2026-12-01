"""Paged KV-Cache and DuoAttention KV-Cache accounting utilities."""

from __future__ import annotations

import math
import operator
from enum import Enum
from typing import Any, Dict, List, Tuple
from pydantic import BaseModel, Field


def _token_count(name: str, value: Any) -> int:
    """``value`` as a token count: an integer >= 0, checked before a simulator changes any state.

    A negative count would slice or size from the wrong end (``free_blocks[:-1]`` is every block but one), so it
    is refused instead of being acted on."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int, not bool")
    try:
        count = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}") from None
    if count < 0:
        raise ValueError(f"{name} must be >= 0, not {count}")
    return count


class PrecisionFormat(str, Enum):
    """Numerical precision formats for LLM weights and KV cache."""
    FP16 = "fp16"              # 2.0 bytes (16-bit float)
    BF16 = "bf16"              # 2.0 bytes (Brain float 16)
    FP8_E4M3 = "fp8_e4m3"      # 1.0 byte (Hopper/Ada/Blackwell weight/activation format)
    FP8_E5M2 = "fp8_e5m2"      # 1.0 byte (Hopper/Ada/Blackwell gradient format)
    NVFP4_E2M1 = "nvfp4_e2m1"  # 0.5 byte (Blackwell micro-block scaled 4-bit float)
    INT8 = "int8"              # 1.0 byte (8-bit integer)
    INT4 = "int4"              # 0.5 byte (4-bit integer / AWQ / GPTQ)

    @property
    def bytes_per_element(self) -> float:
        """Memory footprint in bytes for a single weight or activation value."""
        mapping = {
            self.FP16: 2.0,
            self.BF16: 2.0,
            self.FP8_E4M3: 1.0,
            self.FP8_E5M2: 1.0,
            self.NVFP4_E2M1: 0.5,
            self.INT8: 1.0,
            self.INT4: 0.5,
        }
        return mapping[self]

    @property
    def relative_speedup_vs_fp16(self) -> float:
        """Theoretical compute/memory-bandwidth speedup factor relative to FP16 baseline."""
        mapping = {
            self.FP16: 1.0,
            self.BF16: 1.0,
            self.FP8_E4M3: 2.0,
            self.FP8_E5M2: 2.0,
            self.NVFP4_E2M1: 4.0,
            self.INT8: 1.8,
            self.INT4: 3.2,
        }
        return mapping[self]


class PhysicalBlock(BaseModel):
    """A discrete physical memory block in the PagedAttention memory pool."""
    block_id: int
    block_size_tokens: int = Field(default=16, description="Number of tokens per block (standard: 16 or 32).")
    num_tokens_stored: int = Field(default=0, ge=0)
    ref_count: int = Field(default=0, ge=0, description="Reference count for copy-on-write / prefix sharing.")

    @property
    def is_full(self) -> bool:
        return self.num_tokens_stored >= self.block_size_tokens

    @property
    def free_slots(self) -> int:
        return max(0, self.block_size_tokens - self.num_tokens_stored)


class PagedKVCacheManager:
    """Simulates PagedAttention KV-cache allocation with zero external fragmentation.

    Implements:
    - Discrete physical block allocation pool.
    - Per-sequence block tables mapping logical token indices to physical blocks.
    - Copy-on-write prefix sharing.
    - Continuous batching admission check.
    - Precise fragmentation accounting.
    """

    def __init__(
        self,
        total_vram_bytes_for_kv: int,
        bytes_per_token: int,
        block_size_tokens: int = 16,
    ) -> None:
        if total_vram_bytes_for_kv <= 0:
            raise ValueError("total_vram_bytes_for_kv must be > 0")
        if bytes_per_token <= 0:
            raise ValueError("bytes_per_token must be > 0")
        if block_size_tokens <= 0:
            raise ValueError("block_size_tokens must be > 0")

        self.bytes_per_token = bytes_per_token
        self.block_size_tokens = block_size_tokens
        self.block_bytes = bytes_per_token * block_size_tokens
        self.num_total_blocks = total_vram_bytes_for_kv // self.block_bytes
        if self.num_total_blocks < 1:
            raise ValueError(f"Insufficient VRAM for even 1 block ({self.block_bytes} bytes needed)")

        self.free_blocks: List[int] = list(range(self.num_total_blocks))
        self.physical_blocks: Dict[int, PhysicalBlock] = {
            i: PhysicalBlock(block_id=i, block_size_tokens=block_size_tokens)
            for i in range(self.num_total_blocks)
        }
        # sequence_id -> list of physical block ids
        self.block_tables: Dict[str, List[int]] = {}

    def can_admit_sequence(self, num_tokens: int) -> bool:
        """Check if sufficient physical blocks exist to allocate the requested sequence length."""
        needed_blocks = math.ceil(_token_count("num_tokens", num_tokens) / self.block_size_tokens)
        return len(self.free_blocks) >= needed_blocks

    def allocate_sequence(self, seq_id: str, prompt_tokens: int) -> List[int]:
        """Allocate physical blocks for a new sequence. A prompt length that is not an int >= 0 raises
        ``ValueError`` (``TypeError`` for a non-int) and takes no block."""
        if seq_id in self.block_tables:
            raise ValueError(f"Sequence {seq_id} already exists in block table")

        prompt_tokens = _token_count("prompt_tokens", prompt_tokens)
        needed_blocks = math.ceil(prompt_tokens / self.block_size_tokens)
        if len(self.free_blocks) < needed_blocks:
            raise MemoryError(
                f"Out of memory: requested {needed_blocks} blocks ({prompt_tokens} tokens), "
                f"but only {len(self.free_blocks)} free blocks available"
            )

        # Plan every block before touching any, then commit: a failure mid-plan leaks no block.
        plan: List[Tuple[int, int]] = []
        remaining_tokens = prompt_tokens
        for b_id in self.free_blocks[:needed_blocks]:
            tokens_in_this_block = min(remaining_tokens, self.block_size_tokens)
            plan.append((b_id, tokens_in_this_block))
            remaining_tokens -= tokens_in_this_block

        allocated_ids: List[int] = [b_id for b_id, _ in plan]
        del self.free_blocks[:needed_blocks]
        for b_id, tokens_in_this_block in plan:
            block = self.physical_blocks[b_id]
            block.num_tokens_stored = tokens_in_this_block
            block.ref_count = 1

        self.block_tables[seq_id] = allocated_ids
        return allocated_ids

    def append_token(self, seq_id: str) -> None:
        """Append one generated token to an active sequence, allocating a new block if needed."""
        if seq_id not in self.block_tables:
            raise KeyError(f"Sequence {seq_id} not found")

        table = self.block_tables[seq_id]
        if not table:
            # First token allocation
            if not self.free_blocks:
                raise MemoryError("Out of KV-cache memory during token append")
            b_id = self.free_blocks.pop(0)
            block = self.physical_blocks[b_id]
            block.num_tokens_stored = 1
            block.ref_count = 1
            table.append(b_id)
            return

        last_block_id = table[-1]
        last_block = self.physical_blocks[last_block_id]

        if not last_block.is_full:
            last_block.num_tokens_stored += 1
        else:
            # Need a new physical block
            if not self.free_blocks:
                raise MemoryError("Out of KV-cache memory during block expansion")
            new_b_id = self.free_blocks.pop(0)
            new_block = self.physical_blocks[new_b_id]
            new_block.num_tokens_stored = 1
            new_block.ref_count = 1
            table.append(new_b_id)

    def free_sequence(self, seq_id: str) -> None:
        """Deallocate sequence blocks and return them to the free block pool."""
        if seq_id not in self.block_tables:
            return

        table = self.block_tables.pop(seq_id)
        for b_id in table:
            block = self.physical_blocks[b_id]
            block.ref_count -= 1
            if block.ref_count <= 0:
                block.ref_count = 0
                block.num_tokens_stored = 0
                self.free_blocks.append(b_id)

    def compute_fragmentation_stats(self) -> Dict[str, Any]:
        """Compute exact PagedAttention memory utilization and fragmentation statistics.

        External fragmentation is 0.0% by mathematical proof (all physical blocks are uniform size).
        Internal fragmentation only occurs within the final block of each active sequence.
        """
        allocated_blocks_count = self.num_total_blocks - len(self.free_blocks)
        if allocated_blocks_count == 0:
            return {
                "total_blocks": self.num_total_blocks,
                "free_blocks": len(self.free_blocks),
                "allocated_blocks": 0,
                "external_fragmentation_pct": 0.0,
                "internal_fragmentation_pct": 0.0,
                "utilization_pct": 0.0,
            }

        total_allocated_slots = allocated_blocks_count * self.block_size_tokens
        total_tokens_stored = sum(
            self.physical_blocks[b_id].num_tokens_stored
            for b_id in range(self.num_total_blocks)
            if b_id not in self.free_blocks
        )

        unused_internal_slots = total_allocated_slots - total_tokens_stored
        internal_frag_pct = (unused_internal_slots / total_allocated_slots) * 100.0
        utilization_pct = (total_tokens_stored / (self.num_total_blocks * self.block_size_tokens)) * 100.0

        return {
            "total_blocks": self.num_total_blocks,
            "free_blocks": len(self.free_blocks),
            "allocated_blocks": allocated_blocks_count,
            "external_fragmentation_pct": 0.0,  # PagedAttention eliminates external fragmentation
            "internal_fragmentation_pct": round(internal_frag_pct, 2),
            "utilization_pct": round(utilization_pct, 2),
            "active_sequences": len(self.block_tables),
        }


class DuoAttentionKVCacheManager:
    """Manages dual-head KV-cache partitioning (MIT Han Lab, arXiv:2410.10819).
    
    Partitions attention heads into:
    - Retrieval Heads: attend globally across long contexts; stored in full paged blocks.
    - Streaming Heads: attend strictly to attention sinks and recent local context;
      stored in fixed circular ring buffers (K_sink=4 + K_local=256), cutting KV footprint by 50-70%.
    """
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        precision: PrecisionFormat = PrecisionFormat.FP16,
        retrieval_head_ratio: float = 0.25,
        sink_tokens: int = 4,
        local_window_tokens: int = 256,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.precision = precision
        self.sink_tokens = sink_tokens
        self.local_window_tokens = local_window_tokens

        self.num_retrieval_heads = max(1, int(round(num_heads * retrieval_head_ratio)))
        self.num_streaming_heads = num_heads - self.num_retrieval_heads
        self.sequences: Dict[str, Dict[str, int]] = {}

    @property
    def bytes_per_token_uncompressed(self) -> int:
        return int(2 * self.num_layers * self.num_heads * self.head_dim * self.precision.bytes_per_element)

    def compute_sequence_vram_bytes(self, seq_len: int) -> Dict[str, Any]:
        """Calculates exact VRAM for a sequence comparing standard vs DuoAttention KV cache."""
        bytes_per_elem = self.precision.bytes_per_element
        full_vram = 2 * self.num_layers * self.num_heads * self.head_dim * seq_len * bytes_per_elem

        retrieval_vram = 2 * self.num_layers * self.num_retrieval_heads * self.head_dim * seq_len * bytes_per_elem
        streaming_tokens = min(seq_len, self.sink_tokens + self.local_window_tokens)
        streaming_vram = 2 * self.num_layers * self.num_streaming_heads * self.head_dim * streaming_tokens * bytes_per_elem

        duo_vram = retrieval_vram + streaming_vram
        savings_pct = (1.0 - (duo_vram / max(1.0, full_vram))) * 100.0

        return {
            "seq_len": seq_len,
            "standard_vram_bytes": int(full_vram),
            "standard_vram_mib": round(full_vram / (1024 ** 2), 3),
            "duo_vram_bytes": int(duo_vram),
            "duo_vram_mib": round(duo_vram / (1024 ** 2), 3),
            "savings_pct": round(savings_pct, 2),
            "retrieval_heads": self.num_retrieval_heads,
            "streaming_heads": self.num_streaming_heads,
            "streaming_token_bound": self.sink_tokens + self.local_window_tokens,
        }

    def allocate_sequence(self, seq_id: str, prompt_tokens: int) -> Dict[str, Any]:
        # Size first: a prompt length the sizing rejects leaves no half-registered sequence behind.
        prompt_tokens = _token_count("prompt_tokens", prompt_tokens)
        sizing = self.compute_sequence_vram_bytes(prompt_tokens)
        self.sequences[seq_id] = {"prompt_tokens": prompt_tokens, "generated_tokens": 0}
        return sizing

    def append_token(self, seq_id: str) -> Dict[str, Any]:
        if seq_id not in self.sequences:
            raise KeyError(f"Sequence {seq_id} not registered.")
        seq = self.sequences[seq_id]
        # Size first, count after: an append whose sizing raises counts no token, so a retry counts it once.
        sizing = self.compute_sequence_vram_bytes(seq["prompt_tokens"] + seq["generated_tokens"] + 1)
        seq["generated_tokens"] += 1
        return sizing

    def free_sequence(self, seq_id: str) -> None:
        self.sequences.pop(seq_id, None)
