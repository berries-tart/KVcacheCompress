# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from typing import List, Optional

from vllm.core.block.common import BlockList
from vllm.core.block.interfaces import Block, DeviceAwareBlockAllocator
from vllm.utils import Device, cdiv, chunk_list


class BlockTable:
    """A class to manage blocks for a specific sequence.

    The BlockTable maps a sequence of tokens to a list of blocks, where each
    block represents a contiguous memory allocation for a portion of the 
    sequence. The blocks are managed by a DeviceAwareBlockAllocator, which is
    responsible for allocating and freeing memory for the blocks.

    Args:
        block_size (int): The maximum number of tokens that can be stored in a
            single block.
        block_allocator (DeviceAwareBlockAllocator): The block allocator used to
            manage memory for the blocks.
        _blocks (Optional[List[Block]], optional): An optional list of existing
            blocks to initialize the BlockTable with. If not provided, an empty
            BlockTable is created.
        max_block_sliding_window (Optional[int], optional): The number of
            blocks to keep around for each sequence. If None, all blocks
            are kept (eg., when sliding window is not used).
            It should at least fit the sliding window size of the model.

    Attributes:
        _block_size (int): The maximum number of tokens that can be stored in a
            single block.
        _allocator (DeviceAwareBlockAllocator): The block allocator used to
            manage memory for the blocks.
        _blocks (Optional[List[Block]]): The list of blocks managed by this
            BlockTable.
        _num_full_slots (int): The number of tokens currently stored in the
            blocks.
    管理特定序列的块(block)的类。

    BlockTable将token序列映射到块列表,每个块代表序列一部分的连续内存分配。
    块由DeviceAwareBlockAllocator管理,负责块的分配和释放。

    Args:
        block_size (int): 单个块能存储的最大token数量。
        block_allocator (DeviceAwareBlockAllocator): 用于管理块内存的分配器。
        _blocks (Optional[List[Block]], optional): 初始化BlockTable的现有块列表。
            如果未提供,则创建空的BlockTable。
        max_block_sliding_window (Optional[int], optional): 为每个序列保留的块数量。
            如果为None,则保留所有块(例如不使用滑动窗口时)。
            应至少能容纳模型的滑动窗口大小。

    Attributes:
        _block_size (int): 单个块能存储的最大token数量。
        _allocator (DeviceAwareBlockAllocator): 用于管理块内存的分配器。
        _blocks (Optional[List[Block]]): 该BlockTable管理的块列表。
        _num_full_slots (int): 当前块中存储的token数量。
    """

    def __init__(
        self,
        block_size: int,
        block_allocator: DeviceAwareBlockAllocator,
        _blocks: Optional[List[Block]] = None,
        max_block_sliding_window: Optional[int] = None,
    ):
        self._block_size = block_size
        self._allocator = block_allocator # 块分配器
        if _blocks is None:
            _blocks = []
        self._blocks: BlockList = BlockList(_blocks) # 块列表

        self._max_block_sliding_window = max_block_sliding_window # 最大块滑动窗口
        self._num_full_slots = self._get_num_token_ids() # 当前块中存储的token数量

    @staticmethod
    def get_num_required_blocks(token_ids: List[int],
                                block_size: int,
                                num_lookahead_slots: int = 0) -> int:
        """Calculates the minimum number of blocks required to store a given
        sequence of token IDs along with any look-ahead slots that may be
        required (like in multi-step + chunked-prefill).

        This assumes worst-case scenario, where every block requires a new
        allocation (e.g. ignoring prefix caching).

        Args:
            token_ids (List[int]): The sequence of token IDs to be stored.
            block_size (int): The maximum number of tokens that can be stored in
                a single block.
            num_lookahead_slots (int): look-ahead slots that the sequence may
                require.

        Returns:
            int: The minimum number of blocks required to store the given
                sequence of token IDs along with any required look-ahead slots.
        计算存储给定token ID序列所需的最小块数(包括可能的look-ahead slots)。

        假设最坏情况(忽略前缀缓存)，每个块都需要新分配。

        Args:
            token_ids (List[int]): 要存储的token ID序列。
            block_size (int): 单个块能存储的最大token数量。
            num_lookahead_slots (int): 序列可能需要的look-ahead slots数量。

        Returns:
            int: 存储token ID序列和look-ahead slots所需的最小块数。
        """
        return cdiv(len(token_ids) + num_lookahead_slots, block_size)

    def allocate(self,
                 token_ids: List[int],
                 device: Device = Device.GPU,
                 extra_hash: Optional[int] = None) -> None:
        """Allocates memory blocks for storing the given sequence of token IDs.

        This method allocates the required number of blocks to store the given
        sequence of token IDs.

        Args:
            token_ids (List[int]): The sequence of token IDs to be stored.
            device (Device, optional): The device on which the blocks should be
                allocated. Defaults to Device.GPU.
            extra_hash (Optional[int]): The hash value of additional
                factors, such as adapters, that influence the block hash
                in the prefixcaching block.
        为存储token ID序列分配内存块。

        分配足够数量的块来存储给定的token ID序列。

        Args:
            token_ids (List[int]): 要存储的token ID序列。
            device (Device, optional): 分配块的设备,默认为GPU。
            extra_hash (Optional[int]): 影响块哈希的额外因素（如适配器）的哈希值。
        """
        assert not self._is_allocated # 断言块未分配
        assert token_ids # 断言token ID序列非空
        blocks = self._allocate_blocks_for_token_ids(prev_block=None,
                                                     token_ids=token_ids,
                                                     device=device,
                                                     extra_hash=extra_hash)
        self.update(blocks) # 更新块列表
        self._num_full_slots = len(token_ids) # 更新当前块中存储的token数量

    def update(self, blocks: List[Block]) -> None:
        """Resets the table to the newly provided blocks 
        (with their corresponding block ids)
        """
        self._blocks.update(blocks) # 更新块列表

    def append_token_ids(self,
                         token_ids: List[int],
                         num_lookahead_slots: int = 0,
                         num_computed_slots: Optional[int] = None,
                         extra_hash: Optional[int] = None) -> None:
        """Appends a sequence of token IDs to the existing blocks in the
        BlockTable.

        This method appends the given sequence of token IDs to the existing
        blocks in the BlockTable. If there is not enough space in the existing
        blocks, new blocks are allocated using the `ensure_num_empty_slots`
        method to accommodate the additional tokens.

        The token IDs are divided into chunks of size `block_size` (except for
        the first chunk, which may be smaller), and each chunk is appended to a
        separate block.

        Args:
            token_ids (List[int]): The sequence of token IDs to be appended.
            num_computed_slots (Optional[int]): The number of KV cache slots
                that are already filled (computed).
                When sliding window is enabled, this is used to compute how many
                blocks to drop at the front of the sequence.
                Without sliding window, None can be passed.
                Without chunked prefill, it should be the same as
                _num_full_slots.
            extra_hash (Optional[int]): The hash value of additional
                factors such as adapters that influence the block, apart
                from the token_ids.
        将token ID序列追加到现有块中。

        如果现有块空间不足,会调用ensure_num_empty_slots方法分配新块。
        token ID被分成block_size大小的块(第一个块可能较小),追加到不同块中。

        Args:
            token_ids (List[int]): 要追加的token ID序列。
            num_computed_slots (Optional[int]): 已填充的KV缓存槽数量。
                启用滑动窗口时,用于计算要丢弃的序列前端块数。
                未启用分块预填充时,应与_num_full_slots相同。
            extra_hash (Optional[int]): 影响块的额外因素（如适配器）的哈希值。
        """
        assert self._is_allocated, "no blocks have been allocated"
        assert len(self._blocks) > 0

        # Drop blocks that are no longer needed due to sliding window
        # 滑动窗口：丢弃不再需要的块
        if self._max_block_sliding_window is not None:
            null_block = self._allocator.allocate_or_get_null_block() # 获取空块
            assert num_computed_slots is not None # 断言num_computed_slots非空
            end_block_idx = (num_computed_slots //
                             self._block_size) - self._max_block_sliding_window
            for idx in range(0, end_block_idx):
                b = self._blocks[idx] # 获取块
                if b is not null_block: # 如果块不为空
                    self._allocator.free(b) # 释放块
                    self._blocks[idx] = null_block # 将块设置为空块

        # Ensure there are enough empty slots for the new tokens plus
        # lookahead slots
        # 确保有足够空间容纳新token和lookahead slots
        self.ensure_num_empty_slots(num_empty_slots=len(token_ids) +
                                    num_lookahead_slots,
                                    extra_hash=extra_hash)

        # Update the blocks with the new tokens
        # 将token分块并追加到对应块中
        first_block_idx = self._num_full_slots // self._block_size
        token_blocks = self._chunk_token_blocks_for_append(token_ids)

        for i, token_block in enumerate(token_blocks):
            self._blocks.append_token_ids(first_block_idx + i, token_block)

        self._num_full_slots += len(token_ids)

    def ensure_num_empty_slots(self,
                               num_empty_slots: int,
                               extra_hash: Optional[int] = None) -> None:
        """Ensures that the BlockTable has at least the specified number of
        empty slots available.

        This method checks if the BlockTable has enough empty slots (i.e.,
        available space) to accommodate the requested number of tokens. If not,
        it allocates additional blocks on the GPU to ensure that the required
        number of empty slots is available.

        Args:
            num_empty_slots (int): The minimum number of empty slots required.
            extra_hash (Optional[int]): The hash value of additional
                factors such as adapters that influence the block, apart
                from the token_ids.
        确保BlockTable至少有指定数量的空槽位。

        如果没有足够空间,会在GPU上分配额外块。

        Args:
            num_empty_slots (int): 需要的最小空槽位数。
            extra_hash (Optional[int]): 影响块的额外因素（如适配器）的哈希值。
        """
        # Currently the block table only supports
        # appending tokens to GPU blocks.
        device = Device.GPU # 设备
        assert self._is_allocated # 断言块已分配

        if self._num_empty_slots >= num_empty_slots:
            return # 如果当前空槽位数足够,则返回

        slots_to_allocate = num_empty_slots - self._num_empty_slots # 需要分配的槽位数
        blocks_to_allocate = cdiv(slots_to_allocate, self._block_size) # 需要分配的块数
        # 分配额外块
        for _ in range(blocks_to_allocate):
            assert len(self._blocks) > 0 # 断言块列表非空
            self._blocks.append(
                self._allocator.allocate_mutable_block(
                    prev_block=self._blocks[-1],
                    device=device,
                    extra_hash=extra_hash))

    def fork(self) -> "BlockTable":
        """Creates a new BlockTable instance with a copy of the blocks from the
        current instance.

        This method creates a new BlockTable instance with the same block size,
        block allocator, and a copy of the blocks from the current instance. The
        new BlockTable has its own independent set of blocks, but shares the
        same underlying memory allocation with the original BlockTable.

        Returns:
            BlockTable: A new BlockTable instance with a copy of the blocks from
                the current instance.
        创建一个新BlockTable实例,包含当前实例的块副本。

        该方法创建一个新BlockTable实例,具有与当前实例相同的块大小、块分配器和块副本。
        新BlockTable有自己的独立块集,但与原始BlockTable共享相同的底层内存分配。

        Returns:
            BlockTable: 包含当前实例块副本的新BlockTable实例。
        """
        assert self._is_allocated
        assert len(self._blocks) > 0
        forked_blocks = self._allocator.fork(self._blocks[-1]) # 复制最后一个块
        return BlockTable(
            block_size=self._block_size,
            block_allocator=self._allocator,
            _blocks=forked_blocks,
            max_block_sliding_window=self._max_block_sliding_window,
        )

    def free(self) -> None:
        """Frees the memory occupied by the blocks in the BlockTable.

        This method iterates over all the blocks in the `_blocks` list and calls
        the `free` method of the `_allocator` object to release the memory
        occupied by each block. After freeing all the blocks, the `_blocks` list
        is set to `None`.
        释放BlockTable占用的内存。

        遍历所有块并调用块分配器的free方法释放内存。
        释放后,块列表被重置为空。
        """
        for block in self.blocks: # 遍历所有块
            self._allocator.free(block) # 释放块
        self._blocks.reset() # 重置块列表

    @property
    def physical_block_ids(self) -> List[int]:
        """Returns a list of physical block indices for the blocks in the
        BlockTable.

        This property returns a list of integers, where each integer represents
        the physical block index of a corresponding block in the `_blocks` list.
        The physical block index is a unique identifier for the memory location
        occupied by the block.

        Returns:
            List[int]: A list of physical block indices for the blocks in the
                BlockTable.
        返回BlockTable中所有块的物理块索引列表。

        该属性返回一个整数列表,每个整数代表`_blocks`列表中对应块的物理块索引。
        物理块索引是块所占用的内存位置的唯一标识。

        Returns:
            List[int]: BlockTable中所有块的物理块索引列表。
        """
        return self._blocks.ids()

    def get_unseen_token_ids(self, sequence_token_ids: List[int]) -> List[int]:
        """Get the number of "unseen" tokens in the sequence.

        Unseen tokens are tokens in the sequence corresponding to this block
        table, but are not yet appended to this block table.

        Args:
            sequence_token_ids (List[int]): The list of token ids in the
                sequence.

        Returns:
            List[int]: The postfix of sequence_token_ids that has not yet been
                appended to the block table.
        获取未追加到BlockTable的token ID序列的后缀。

        由于BlockTable是追加操作的,未追加的token ID是追加后的token ID序列的后缀。

        Args:
            sequence_token_ids (List[int]): 序列中的token ID列表。

        Returns:
            List[int]: 未追加到BlockTable的token ID序列的后缀。
        """

        # Since the block table is append-only, the unseen token ids are the
        # ones after the appended ones.
        return sequence_token_ids[self.num_full_slots:]

    def _allocate_blocks_for_token_ids(
            self,
            prev_block: Optional[Block],
            token_ids: List[int],
            device: Device,
            extra_hash: Optional[int] = None) -> List[Block]:
        """为token ID序列分配块。

        Args:
            prev_block (Optional[Block]): 前一个块（用于链接）。
            token_ids (List[int]): 要存储的token ID序列。
            device (Device): 分配块的设备。
            extra_hash (Optional[int]): 影响块的额外因素（如适配器）的哈希值。

        Returns:
            List[Block]: 分配的块列表。
        """
        blocks: List[Block] = [] # 分配的块列表

        block_token_ids = [] # 完整块的token ID列表
        tail_token_ids = [] # 最后一个块的token ID列表
        for cur_token_ids in chunk_list(token_ids, self._block_size):
            if len(cur_token_ids) == self._block_size: # 如果当前块的token ID数量等于块大小
                block_token_ids.append(cur_token_ids) # 添加到完整块的token ID列表
            else: # 如果当前块的token ID数量小于块大小
                tail_token_ids.append(cur_token_ids) # 添加到最后一个块的token ID列表

        if block_token_ids: # 如果完整块的token ID列表非空
            blocks.extend(
                self._allocator.allocate_immutable_blocks(
                    prev_block,
                    block_token_ids=block_token_ids,
                    device=device,
                    extra_hash=extra_hash))
            prev_block = blocks[-1] # 更新前一个块

        if tail_token_ids: # 如果最后一个块的token ID列表非空
            assert len(tail_token_ids) == 1
            cur_token_ids = tail_token_ids[0] # 获取最后一个块的token ID

            block = self._allocator.allocate_mutable_block( # 分配可变块
                prev_block=prev_block, device=device, extra_hash=extra_hash)
            block.append_token_ids(cur_token_ids) # 追加token ID

            blocks.append(block) # 添加到块列表

        return blocks

    def _get_all_token_ids(self) -> List[int]:
        # NOTE: This function is O(seq_len); use sparingly.
        token_ids: List[int] = []

        if not self._is_allocated:
            return token_ids

        for block in self.blocks:
            token_ids.extend(block.token_ids)

        return token_ids

    def _get_num_token_ids(self) -> int:
        res = 0
        for block in self.blocks:
            res += len(block.token_ids)

        return res

    @property
    def _is_allocated(self) -> bool:
        return len(self._blocks) > 0

    @property
    def blocks(self) -> List[Block]:
        return self._blocks.list()

    @property
    def _num_empty_slots(self) -> int:
        assert self._is_allocated
        return len(self._blocks) * self._block_size - self._num_full_slots

    @property
    def num_full_slots(self) -> int:
        """Returns the total number of tokens currently stored in the
        BlockTable.

        Returns:
            int: The total number of tokens currently stored in the BlockTable.
        """
        return self._num_full_slots

    def get_num_blocks_touched_by_append_slots(
            self, token_ids: List[int], num_lookahead_slots: int) -> int:
        """Determine how many blocks will be "touched" by appending the token
        ids.

        This is required for the scheduler to determine whether a sequence can
        continue generation, or if it must be preempted.
        确定追加token_ids会"触及"的块数。

        调度器用此决定序列是继续生成还是被抢占。

        Args:
            token_ids (List[int]): 要追加的token ID序列。
            num_lookahead_slots (int): 序列可能需要的look-ahead slots数量。

        Returns:
            int: 追加token_ids会"触及"的块数。
        """
        # Math below is equivalent to:
        # all_token_ids = token_ids + [-1] * num_lookahead_slots
        # token_blocks = self._chunk_token_blocks_for_append(all_token_ids)
        # return len(token_blocks)

        num_token_ids = len(token_ids) + num_lookahead_slots
        first_chunk_size = self._block_size - (self._num_full_slots %
                                               self._block_size)
        num_token_blocks = (1 + math.ceil(
            (num_token_ids - first_chunk_size) / self._block_size))
        return num_token_blocks

    def _chunk_token_blocks_for_append(
            self, token_ids: List[int]) -> List[List[int]]:
        """Split the token ids into block-sized chunks so they can be easily
        appended to blocks. The first such "token block" may have less token ids
        than the block size, since the last allocated block may be partially
        full.

        If no token ids are provided, then no chunks are returned.
        将token_ids分成块大小的块以便追加到块中。

        第一个"token块"可能小于块大小（因为最后一个分配块可能部分满）。
        如果没有token_ids,则不返回任何块。
        """

        if not token_ids:
            return []

        first_chunk_size = self._block_size - (self._num_full_slots %
                                               self._block_size)
        token_blocks = [token_ids[:first_chunk_size]]
        token_blocks.extend(
            chunk_list(token_ids[first_chunk_size:], self._block_size))
        return token_blocks
