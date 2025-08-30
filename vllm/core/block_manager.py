# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A block manager that manages token blocks."""
from typing import Dict, List, Optional
from typing import Sequence as GenericSequence
from typing import Tuple

from vllm.core.block.block_table import BlockTable
from vllm.core.block.cpu_gpu_block_allocator import CpuGpuBlockAllocator
from vllm.core.block.interfaces import Block
from vllm.core.block.prefix_caching_block import (ComputedBlocksTracker,
                                                  LastAccessBlocksTracker)
from vllm.core.block.utils import check_no_caching_or_swa_for_blockmgr_encdec
from vllm.core.interfaces import AllocStatus, BlockSpaceManager
from vllm.sequence import Sequence, SequenceGroup, SequenceStatus
from vllm.utils import Device

SeqId = int
EncoderSeqId = str


class SelfAttnBlockSpaceManager(BlockSpaceManager):
    """BlockSpaceManager which manages the allocation of KV cache.

    It owns responsibility for allocation, swapping, allocating memory for
    autoregressively-generated tokens, and other advanced features such as
    prefix caching, forking/copy-on-write, and sliding-window memory allocation.

    This class implements the design described in
    https://github.com/vllm-project/vllm/pull/3492.

    Lookahead slots
        The block manager has the notion of a "lookahead slot". These are slots
        in the KV cache that are allocated for a sequence. Unlike the other
        allocated slots, the content of these slots is undefined -- the worker
        may use the memory allocations in any way.

        In practice, a worker could use these lookahead slots to run multiple
        forward passes for a single scheduler invocation. Each successive
        forward pass would write KV activations to the corresponding lookahead
        slot. This allows low inter-token latency use-cases, where the overhead
        of continuous batching scheduling is amortized over >1 generated tokens.

        Speculative decoding uses lookahead slots to store KV activations of
        proposal tokens.

        See https://github.com/vllm-project/vllm/pull/3250 for more information
        on lookahead scheduling.

    Args:
        block_size (int): The size of each memory block.
        num_gpu_blocks (int): The number of memory blocks allocated on GPU.
        num_cpu_blocks (int): The number of memory blocks allocated on CPU.
        watermark (float, optional): The threshold used for memory swapping.
            Defaults to 0.01.
        sliding_window (Optional[int], optional): The size of the sliding
            window. Defaults to None.
        enable_caching (bool, optional): Flag indicating whether caching is
            enabled. Defaults to False.

    管理KV缓存分配的BlockSpaceManager。

    它负责分配、交换、为自回归生成的token分配内存,以及其他高级功能,
    如前缀缓存、fork/写时复制和滑动窗口内存分配。

    这个类实现了在 https://github.com/vllm-project/vllm/pull/3492 中描述的设计。

    前瞻槽位(Lookahead slots):
        块管理器有"前瞻槽位"的概念。这些是为序列分配的KV缓存中的槽位。
        与其他分配的槽位不同,这些槽位的内容是未定义的——worker可以以任何方式使用这些内存分配。

        在实践中,worker可以使用这些前瞻槽位为单个调度器调用运行多个前向传递。
        每个连续的前向传递会将KV激活写入相应的前瞻槽位。
        这允许低令牌间延迟的用例，其中连续批处理调度的开销被分摊到>1个生成的令牌上。

        推测解码使用前瞻槽位来存储提案令牌的KV激活。

        有关前瞻调度的更多信息，请参见 https://github.com/vllm-project/vllm/pull/3250。

    参数:
        block_size (int): 每个内存块的大小。
        num_gpu_blocks (int): GPU上分配的内存块数量。
        num_cpu_blocks (int): CPU上分配的内存块数量。
        watermark (float, 可选): 用于内存交换的阈值。默认为0.01。
        sliding_window (Optional[int], 可选): 滑动窗口的大小。默认为None。
        enable_caching (bool, 可选): 指示是否启用缓存的标志。默认为False。
    """

    def __init__(
        self,
        block_size: int, # 每个block的槽位大小，默认为16
        num_gpu_blocks: int, # GPU上分配的内存块数量
        num_cpu_blocks: int, # CPU上分配的内存块数量
        watermark: float = 0.01, # 用于内存交换的阈值，默认为0.01
        sliding_window: Optional[int] = None, # 滑动窗口的大小，默认为None
        enable_caching: bool = False, # 指示是否启用缓存的标志，默认为False
    ) -> None:
        self.block_size = block_size
        self.num_total_gpu_blocks = num_gpu_blocks
        self.num_total_cpu_blocks = num_cpu_blocks

        self.sliding_window = sliding_window
        # max_block_sliding_window is the max number of blocks that need to be
        # allocated
        # max_block_sliding_window是需要分配的最大块数
        self.max_block_sliding_window = None

        # 滑动窗口（Sliding Window）是用于优化长序列处理的注意力机制限制技术，
        # 其核心作用是限制每个token只能关注最近的N个token（窗口大小），而非整个历史序列。
        # 传统注意力需要为所有历史token存储KV缓存（O(n²)内存），
        # 而滑动窗口将内存消耗限制为固定大小（O(window_size)），避免内存随序列长度无限增长。
        if sliding_window is not None:
            # +1 here because // rounds down
            # 这里+1是因为//会向下取整
            num_blocks = sliding_window // block_size + 1
            # +1 here because the last block may not be full,
            # and so the sequence stretches one more block at the beginning
            # For example, if sliding_window is 3 and block_size is 4,
            # we may need 2 blocks when the second block only holds 1 token.
            # 这里再+1是因为最后一个块可能不满，
            # 所以序列会在开始处多延伸一个块
            # 例如，如果sliding_window是3，block_size是4，
            # 当第二个块只持有1个token时，我们可能需要2个块。
            self.max_block_sliding_window = num_blocks + 1

        # 水位线设置
        self.watermark = watermark
        assert watermark >= 0.0

        self.enable_caching = enable_caching
        # 计算水位线块数
        self.watermark_blocks = int(watermark * num_gpu_blocks)

        # 创建块分配器
        # naive(普通)分配器：
        # 最基础的分配策略
        # 会为每个序列从头开始完整计算所有token的KV缓存
        # 不会尝试重用或共享任何已计算的prompt部分
        # 每次遇到相同或相似的prompt都需要重新计算
        # 实现简单但效率较低
        # prefix_caching(前缀缓存)分配器：
        # 更智能的分配策略，专门优化长prompt场景
        # 会将prompt分成多个块(block)进行管理
        # 可以识别和重用已经计算过的prompt前缀部分
        # 当多个序列共享相同prompt前缀时，可以避免重复计算
        # 特别适合以下场景：
        # 批量处理多个相似prompt的请求
        # 长prompt需要多次分块处理
        # 需要频繁访问prompt开头部分的情况
        self.block_allocator = CpuGpuBlockAllocator.create(
            allocator_type="prefix_caching" if enable_caching else "naive",
            num_gpu_blocks=num_gpu_blocks,
            num_cpu_blocks=num_cpu_blocks,
            block_size=block_size,
        )
        # 初始化块表
        # 创建block_tables字典，形式如{seq_id: block_table}, 记录每一个序列对应的block table
        # 其中seq_id是序列的id，block_table是序列对应的block table
        self.block_tables: Dict[SeqId, BlockTable] = {}
        self.cross_block_tables: Dict[EncoderSeqId, BlockTable] = {}

        # 初始化块跟踪器
        # ComputedBlocksTracker（已计算块跟踪器）
        # 核心作用
        # 标记不可变块：记录哪些块的 KV 缓存已经完成计算（例如预填充的 prompt 部分），后续推理可直接复用。
        # 支持前缀缓存：当 enable_caching=True 时，通过哈希匹配识别相同前缀的块，实现跨序列的 KV 缓存共享。
        # 优化计算量：跳过已计算块的重复注意力计算（例如在增量解码时直接读取缓存）。
        self._computed_blocks_tracker = ComputedBlocksTracker(
            self.block_allocator, self.block_size, self.enable_caching)

        # LastAccessBlocksTracker（最后访问块跟踪器）
        # 核心作用
        # LRU 策略基础：记录每个块的最后访问时间戳，供块分配器实现 LRU（最近最少使用）淘汰策略。
        # 内存回收依据：当 GPU 内存不足时，优先释放最久未访问的块。
        # 避免频繁交换：通过时间局部性预测哪些块可能被再次使用。
        self._last_access_blocks_tracker = LastAccessBlocksTracker(
            self.block_allocator)

    def can_allocate(self,
                     seq_group: SequenceGroup,
                     num_lookahead_slots: int = 0) -> AllocStatus:
        """
        检查是否可以为一个序列组分配所需的GPU块资源

        参数:
            seq_group (SequenceGroup): 需要检查的序列组
            num_lookahead_slots (int, optional): 需要预留的前瞻槽位数. 默认为0.

        返回:
            AllocStatus: 分配状态,可能是OK(可以分配),LATER(稍后分配)或NEVER(无法分配)
        """
        # FIXME(woosuk): Here we assume that all sequences in the group share
        # the same prompt. This may not be true for preempted sequences.

        # 检查是否启用了缓存或滑动窗口注意力机制，这些特性在编码器-解码器架构的块管理中不支持
        check_no_caching_or_swa_for_blockmgr_encdec(self, seq_group)
        # 获取序列组中第一个WAITING状态的序列
        seq = seq_group.get_seqs(status=SequenceStatus.WAITING)[0]

        # 计算该序列所需的块数量，考虑token数量和前瞻槽位
        num_required_blocks = BlockTable.get_num_required_blocks(
            seq.get_token_ids(),
            block_size=self.block_size,
            num_lookahead_slots=num_lookahead_slots,
        )
        # 如果序列组是编码器-解码器架构，则需要额外计算编码器序列所需的块数量
        if seq_group.is_encoder_decoder():
            encoder_seq = seq_group.get_encoder_seq()
            assert encoder_seq is not None
            num_required_blocks += BlockTable.get_num_required_blocks(
                encoder_seq.get_token_ids(),
                block_size=self.block_size,
            )
        # 如果启用了滑动窗口注意力机制，则需要限制所需的块数量
        if self.max_block_sliding_window is not None:
            num_required_blocks = min(num_required_blocks,
                                      self.max_block_sliding_window)
        # 获取GPU上的空闲块数量
        num_free_gpu_blocks = self.block_allocator.get_num_free_blocks(
            device=Device.GPU)

        # Use watermark to avoid frequent cache eviction.
        # 使用水位线机制来避免频繁的缓存驱逐:
        # 1. 如果分配后剩余块数低于水位线，则永远不分配
        # 2. 如果空闲块数减去所需块数仍高于水位线，则可以立即分配
        # 3. 否则需要稍后再尝试分配

        # 检查分配后是否会低于最低水位线
        if (self.num_total_gpu_blocks - num_required_blocks
                < self.watermark_blocks):
            return AllocStatus.NEVER
        # 检查分配后是否仍有足够的空闲块
        if num_free_gpu_blocks - num_required_blocks >= self.watermark_blocks:
            # 如果空闲块数减去所需块数仍高于水位线，则可以立即分配
            return AllocStatus.OK
        else:
            return AllocStatus.LATER

    def _allocate_sequence(self, seq: Sequence) -> BlockTable:
        """
        为给定序列分配一个块表

        参数:
            seq (Sequence): 需要分配的序列

        返回:
            BlockTable: 分配的块表
        """
        block_table = BlockTable(
            block_size=self.block_size,
            block_allocator=self.block_allocator,
            max_block_sliding_window=self.max_block_sliding_window,
        )
        if seq.get_token_ids():
            # NOTE: If there are any factors affecting the block besides
            # token_ids, they should be added as input to extra_hash.
            # 注意：如果有任何影响块的因素除了token_ids，
            # 它们应该作为extra_hash的输入添加。
            extra_hash = seq.extra_hash()

            # Add blocks to the block table only if the sequence is non empty.
            # 只有当序列非空时，才将块添加到块表中。
            block_table.allocate(token_ids=seq.get_token_ids(),
                                 extra_hash=extra_hash)

        return block_table

    def allocate(self, seq_group: SequenceGroup) -> None:
        """
        为给定序列组分配自注意力块表

        参数:
            seq_group (SequenceGroup): 需要分配的序列组
        """
        # Allocate self-attention block tables for decoder sequences
        # 为解码器序列分配自注意力块表
        waiting_seqs = seq_group.get_seqs(status=SequenceStatus.WAITING)
        # 检查是否存在重复的序列ID
        assert not (set(seq.seq_id for seq in waiting_seqs)
                    & self.block_tables.keys()), "block table already exists"

        # NOTE: Here we assume that all sequences in the group have the same
        # prompt.
         # 假设序列组中的所有序列具有相同的prompt。
        # waiting队列中所有的seq_group都没做过prefill，因此每个seq_group下面
        # 只有1条seq，这个seq即位prompt本身，所以我们取[0]即可拿出这个prompt
        # 然后为这个prompt分配一个block table
        seq = waiting_seqs[0]
        block_table: BlockTable = self._allocate_sequence(seq)
        self.block_tables[seq.seq_id] = block_table

        # Track seq
        # 跟踪序列，记录每个序列的最后访问时间戳
        self._last_access_blocks_tracker.add_seq(seq.seq_id)

        # Assign the block table for each sequence.
        # prefill阶段，这个seq_group下所有的seq共享一个prompt，也即共享这个prompt代表的物理块
        # 所以这里只需要为这个seq_group分配一个block table，然后fork这个block table给其他seq即可
        for seq in waiting_seqs[1:]:
            self.block_tables[seq.seq_id] = block_table.fork()

            # Track seq
            self._last_access_blocks_tracker.add_seq(seq.seq_id)

        # Allocate cross-attention block table for encoder sequence
        #
        # NOTE: Here we assume that all sequences in the group have the same
        # encoder prompt.
        # 为编码器序列分配交叉注意力块表
        #
        # 注意：这里我们假设组中的所有序列有相同的编码器prompt
        request_id = seq_group.request_id

        assert (request_id
                not in self.cross_block_tables), \
            "block table already exists"

        check_no_caching_or_swa_for_blockmgr_encdec(self, seq_group)

        if seq_group.is_encoder_decoder():
            encoder_seq = seq_group.get_encoder_seq()
            assert encoder_seq is not None
            block_table = self._allocate_sequence(encoder_seq)
            self.cross_block_tables[request_id] = block_table

    def can_append_slots(self, seq_group: SequenceGroup,
                         num_lookahead_slots: int) -> bool:
        """Determine if there is enough space in the GPU KV cache to continue
        generation of the specified sequence group.

        We use a worst-case heuristic: assume each touched block will require a
        new allocation (either via CoW or new block). We can append slots if the
        number of touched blocks is less than the number of free blocks.

        "Lookahead slots" are slots that are allocated in addition to the slots
        for known tokens. The contents of the lookahead slots are not defined.
        This is used by speculative decoding when speculating future tokens.
        确定GPU KV缓存中是否有足够的空间继续生成指定的序列组。

        我们使用最坏情况的启发式方法：假设每个被触及的块都需要新的分配
        (通过写时复制或新块)。如果被触及的块数小于空闲块数，我们可以追加槽位。

        "前瞻槽位"是为序列分配的额外槽位，除了已知令牌的槽位。
        前瞻槽位的内容是未定义的。这在推测解码时用于存储提案令牌的KV激活。
        """
        # 计算被触及的块数
        num_touched_blocks = 0
        # 遍历序列组中所有RUNNING状态的序列
        for seq in seq_group.get_seqs(status=SequenceStatus.RUNNING):
            # 获取序列对应的块表
            block_table = self.block_tables[seq.seq_id]
            # 计算被触及的块数
            num_touched_blocks += (
                block_table.get_num_blocks_touched_by_append_slots(
                    token_ids=block_table.get_unseen_token_ids(
                        seq.get_token_ids()),
                    num_lookahead_slots=num_lookahead_slots,
                ))

        # 获取GPU上的空闲块数量
        num_free_gpu_blocks = self.block_allocator.get_num_free_blocks(
            Device.GPU)
        # 如果被触及的块数小于空闲块数，则可以追加槽位
        return num_touched_blocks <= num_free_gpu_blocks

    def append_slots(
        self,
        seq: Sequence,
        num_lookahead_slots: int,
    ) -> List[Tuple[int, int]]:

        # 获取序列对应的块表
        block_table = self.block_tables[seq.seq_id]
        # 追加槽位
        block_table.append_token_ids(
            token_ids=block_table.get_unseen_token_ids(seq.get_token_ids()),
            num_lookahead_slots=num_lookahead_slots,
            num_computed_slots=seq.data.get_num_computed_tokens(),
            extra_hash=seq.extra_hash(),
        )
        # Return any new copy-on-writes.
        new_cows = self.block_allocator.clear_copy_on_writes()
        return new_cows

    def free(self, seq: Sequence) -> None:
        """
        释放给定序列占用的块资源

        参数:
            seq (Sequence): 需要释放的序列
        """
        seq_id = seq.seq_id
        # 如果序列对应的块表不存在，则已经释放或从未被调度过
        if seq_id not in self.block_tables:
            # Already freed or haven't been scheduled yet.
            return

        # Update seq block ids with the latest access time
        self._last_access_blocks_tracker.update_seq_blocks_last_access(
            seq_id, self.block_tables[seq.seq_id].physical_block_ids)

        # Untrack seq
        self._last_access_blocks_tracker.remove_seq(seq_id)
        self._computed_blocks_tracker.remove_seq(seq_id)

        # Free table/blocks
        self.block_tables[seq_id].free()
        del self.block_tables[seq_id]

    def remove_seq_from_computed_blocks_tracker(self, seq: Sequence) -> None:
        """
        从已计算块跟踪器中移除给定序列

        参数:
            seq (Sequence): 需要移除的序列
        """
        seq_id = seq.seq_id
        self._computed_blocks_tracker.remove_seq(seq_id)

    def free_cross(self, seq_group: SequenceGroup) -> None:
        """
        释放给定序列组的交叉注意力块表

        参数:
            seq_group (SequenceGroup): 需要释放的序列组
        """
        request_id = seq_group.request_id
        if request_id not in self.cross_block_tables:
            # Already freed or hasn't been scheduled yet.
            return
        self.cross_block_tables[request_id].free()
        del self.cross_block_tables[request_id]

    def get_block_table(self, seq: Sequence) -> List[int]:
        """
        获取给定序列的物理块ID列表

        参数:
            seq (Sequence): 需要获取的序列

        返回:
            List[int]: 序列的物理块ID列表
        """
        block_ids = self.block_tables[seq.seq_id].physical_block_ids
        return block_ids  # type: ignore

    def get_cross_block_table(self, seq_group: SequenceGroup) -> List[int]:
        """
        获取给定序列组的交叉注意力块表的物理块ID列表

        参数:
            seq_group (SequenceGroup): 需要获取的序列组

        返回:
            List[int]: 序列组的物理块ID列表
        """
        request_id = seq_group.request_id
        assert request_id in self.cross_block_tables
        block_ids = self.cross_block_tables[request_id].physical_block_ids
        assert all(b is not None for b in block_ids)
        return block_ids  # type: ignore

    def access_all_blocks_in_seq(self, seq: Sequence, now: float):
        """
        记录序列的最后访问时间戳

        参数:
            seq (Sequence): 需要记录的序列
            now (float): 当前时间戳
        """
        if self.enable_caching:
            # Record the latest access time for the sequence. The actual update
            # of the block ids is deferred to the sequence free(..) call, since
            # only during freeing of block ids, the blocks are actually added to
            # the evictor (which is when the most updated time is required)
            # (This avoids expensive calls to mark_blocks_as_accessed(..))
            # 记录序列的最新访问时间。块id的实际更新延迟到序列free(..)调用，
            # 因为只有在释放块id时，块才会真正添加到驱逐器中
            # (这是需要最新时间的时候)
            # (这避免了对mark_blocks_as_accessed(..)的昂贵调用)
            self._last_access_blocks_tracker.update_last_access(
                seq.seq_id, now)

    def mark_blocks_as_computed(self, seq_group: SequenceGroup,
                                token_chunk_size: int): 
        """
        标记序列组中的块为已计算

        参数:
            seq_group (SequenceGroup): 需要标记的序列组
            token_chunk_size (int): 标记的token块大小
        """
        # If prefix caching is enabled, mark immutable blocks as computed
        # right after they have been scheduled (for prefill). This assumes
        # the scheduler is synchronous so blocks are actually computed when
        # scheduling the next batch.
        # 如果启用了前缀缓存，则在调度后立即标记不可变块为已计算
        # (用于预填充)。假设调度器是同步的，所以块实际上是在调度下一个批次时计算的。
        self.block_allocator.mark_blocks_as_computed([])

    def get_common_computed_block_ids(
            self, seqs: List[Sequence]) -> GenericSequence[int]:
        """Determine which blocks for which we skip prefill.

        With prefix caching we can skip prefill for previously-generated blocks.
        Currently, the attention implementation only supports skipping cached
        blocks if they are a contiguous prefix of cached blocks.

        This method determines which blocks can be safely skipped for all
        sequences in the sequence group.
        确定我们可以跳过prefill的公共块。

        使用前缀缓存,我们可以跳过之前生成的块的prefill。
        目前，注意力实现只支持跳过连续前缀的缓存块。

        此方法确定可以安全跳过所有序列组中序列的块。
        """
        # 遍历序列组中的所有序列
        computed_seq_block_ids = []
        for seq in seqs:
            all_blocks = self.block_tables[seq.seq_id].physical_block_ids
            # 获取序列的已计算块数量
            num_cached_tokens = (
                self._computed_blocks_tracker.get_num_cached_tokens(seq))
            # 断言已计算块数量是block_size的整数倍
            assert num_cached_tokens % self.block_size == 0
            # 计算已计算块数量
            num_cached_blocks = num_cached_tokens // self.block_size
            # 获取已计算块的物理块ID列表
            computed_block_ids = all_blocks[:num_cached_blocks]
            computed_seq_block_ids.append(computed_block_ids)

        # NOTE(sang): This assumes seq_block_ids doesn't contain any None.
        return self.block_allocator.get_common_computed_block_ids(
            computed_seq_block_ids)  # type: ignore

    def fork(self, parent_seq: Sequence, child_seq: Sequence) -> None:
        """
        为给定序列创建一个新序列的块表,从父序列fork子序列的块表

        参数:
            parent_seq (Sequence): 父序列
            child_seq (Sequence): 子序列
        """
        if parent_seq.seq_id not in self.block_tables:
            # Parent sequence has either been freed or never existed.
            return
        src_block_table = self.block_tables[parent_seq.seq_id]
        self.block_tables[child_seq.seq_id] = src_block_table.fork()

        # Track child seq
        self._last_access_blocks_tracker.add_seq(child_seq.seq_id)

    def can_swap_in(self, seq_group: SequenceGroup,
                    num_lookahead_slots: int) -> AllocStatus:
        """Returns the AllocStatus for the given sequence_group 
        with num_lookahead_slots.

        Args:
            sequence_group (SequenceGroup): The sequence group to swap in.
            num_lookahead_slots (int): Number of lookahead slots used in 
                speculative decoding, default to 0.

        Returns:
            AllocStatus: The AllocStatus for the given sequence group.
        
        检查是否可以为给定序列组分配所需的GPU块资源。

        我们使用最坏情况的启发式方法：假设每个被触及的块都需要新的分配
        (通过写时复制或新块)。如果被触及的块数小于空闲块数，我们可以追加槽位。

        "前瞻槽位"是为序列分配的额外槽位，除了已知令牌的槽位。
        前瞻槽位的内容是未定义的。这在推测解码时用于存储提案令牌的KV激活。
        """
        # 检查是否可以为给定序列组分配所需的GPU块资源
        return self._can_swap(seq_group, Device.GPU, SequenceStatus.SWAPPED,
                              num_lookahead_slots)

    def swap_in(self, seq_group: SequenceGroup) -> List[Tuple[int, int]]:
        """Returns the block id mapping (from CPU to GPU) generated by
        swapping in the given seq_group with num_lookahead_slots.

        Args:
            seq_group (SequenceGroup): The sequence group to swap in.

        Returns:
            List[Tuple[int, int]]: The mapping of swapping block from CPU 
                to GPU.
        返回通过将给定seq_group与num_lookahead_slots交换入生成的块id映射(从CPU到GPU)。
        返回从CPU到GPU的块ID映射。
        """
        physical_block_id_mapping = []
        for seq in seq_group.get_seqs(status=SequenceStatus.SWAPPED):
            blocks = self.block_tables[seq.seq_id].blocks
            if len(blocks) == 0:
                continue

            seq_swap_mapping = self.block_allocator.swap(blocks=blocks,
                                                         src_device=Device.CPU,
                                                         dst_device=Device.GPU)

            # Refresh the block ids of the table (post-swap)
            # 刷新块表的块ID(交换后)
            self.block_tables[seq.seq_id].update(blocks)

            # 创建块ID映射
            seq_physical_block_id_mapping = {
                self.block_allocator.get_physical_block_id(
                    Device.CPU, cpu_block_id):
                self.block_allocator.get_physical_block_id(
                    Device.GPU, gpu_block_id)
                for cpu_block_id, gpu_block_id in seq_swap_mapping.items()
            }

            # 将块ID映射添加到物理块ID映射中
            physical_block_id_mapping.extend(
                list(seq_physical_block_id_mapping.items()))

        return physical_block_id_mapping

    def can_swap_out(self, seq_group: SequenceGroup) -> bool:
        """Returns whether we can swap out the given sequence_group 
        with num_lookahead_slots.

        Args:
            seq_group (SequenceGroup): The sequence group to swap out.
            num_lookahead_slots (int): Number of lookahead slots used in 
                speculative decoding, default to 0.

        Returns:
            bool: Whether it's possible to swap out current sequence group.
        """
        alloc_status = self._can_swap(seq_group, Device.CPU,
                                      SequenceStatus.RUNNING)
        return alloc_status == AllocStatus.OK

    def swap_out(self, seq_group: SequenceGroup) -> List[Tuple[int, int]]:
        """Returns the block id mapping (from GPU to CPU) generated by
        swapping out the given sequence_group with num_lookahead_slots.

        Args:
            sequence_group (SequenceGroup): The sequence group to swap out.

        Returns:
            List[Tuple[int, int]]: The mapping of swapping block from 
                GPU to CPU.
        """
        physical_block_id_mapping = []
        for seq in seq_group.get_seqs(status=SequenceStatus.RUNNING):
            blocks = self.block_tables[seq.seq_id].blocks
            if len(blocks) == 0:
                continue

            seq_swap_mapping = self.block_allocator.swap(blocks=blocks,
                                                         src_device=Device.GPU,
                                                         dst_device=Device.CPU)

            # Refresh the block ids of the table (post-swap)
            self.block_tables[seq.seq_id].update(blocks)

            seq_physical_block_id_mapping = {
                self.block_allocator.get_physical_block_id(
                    Device.GPU, gpu_block_id):
                self.block_allocator.get_physical_block_id(
                    Device.CPU, cpu_block_id)
                for gpu_block_id, cpu_block_id in seq_swap_mapping.items()
            }

            physical_block_id_mapping.extend(
                list(seq_physical_block_id_mapping.items()))

        return physical_block_id_mapping

    def get_num_free_gpu_blocks(self) -> int:
        return self.block_allocator.get_num_free_blocks(Device.GPU)

    def get_num_free_cpu_blocks(self) -> int:
        return self.block_allocator.get_num_free_blocks(Device.CPU)

    def get_prefix_cache_hit_rate(self, device: Device) -> float:
        return self.block_allocator.get_prefix_cache_hit_rate(device)

    def reset_prefix_cache(self, device: Optional[Device] = None) -> bool:
        return self.block_allocator.reset_prefix_cache(device)

    def _can_swap(self,
                  seq_group: SequenceGroup,
                  device: Device,
                  status: SequenceStatus,
                  num_lookahead_slots: int = 0) -> AllocStatus:
        """Returns the AllocStatus for swapping in/out the given sequence_group 
        on to the 'device'.

        Args:
            sequence_group (SequenceGroup): The sequence group to swap in/out.
            device (Device): device to swap the 'seq_group' on.
            status (SequenceStatus): The status of sequence which is needed
                for action. RUNNING for swap out and SWAPPED for swap in
            num_lookahead_slots (int): Number of lookahead slots used in 
                speculative decoding, default to 0.

        Returns:
            AllocStatus: The AllocStatus for swapping in/out the given 
                sequence_group on to the 'device'.
        """
        # First determine the number of blocks that will be touched by this
        # swap. Then verify if there are available blocks in the device
        # to perform the swap.
        num_blocks_touched = 0
        blocks: List[Block] = []
        for seq in seq_group.get_seqs(status=status):
            block_table = self.block_tables[seq.seq_id]
            if block_table.blocks is not None:
                # Compute the number blocks to touch for the tokens to be
                # appended. This does NOT include the full blocks that need
                # to be touched for the swap.
                num_blocks_touched += \
                    block_table.get_num_blocks_touched_by_append_slots(
                        block_table.get_unseen_token_ids(seq.get_token_ids()),
                        num_lookahead_slots=num_lookahead_slots)
                blocks.extend(block_table.blocks)
        # Compute the number of full blocks to touch and add it to the
        # existing count of blocks to touch.
        num_blocks_touched += self.block_allocator.get_num_full_blocks_touched(
            blocks, device=device)

        watermark_blocks = 0
        if device == Device.GPU:
            watermark_blocks = self.watermark_blocks

        if self.block_allocator.get_num_total_blocks(
                device) < num_blocks_touched:
            return AllocStatus.NEVER
        elif self.block_allocator.get_num_free_blocks(
                device) - num_blocks_touched >= watermark_blocks:
            return AllocStatus.OK
        else:
            return AllocStatus.LATER

    def get_num_cached_tokens(self, seq: Sequence) -> int:
        """Get the number of tokens in blocks that are already computed and
        cached in the block manager for the sequence.
        """
        return self._computed_blocks_tracker.get_num_cached_tokens(seq)
