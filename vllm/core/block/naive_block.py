# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from typing import Deque, FrozenSet, Iterable, List, Optional, Tuple, Union

from vllm.core.block.common import (BlockPool, CopyOnWriteTracker, RefCounter,
                                    get_all_blocks_recursively)
from vllm.core.block.interfaces import Block, BlockAllocator, BlockId, Device

Refcount = int


class NaiveBlockAllocator(BlockAllocator):
    """A simple block allocator that manages blocks of memory without prefix
    caching.

    Args:
        create_block (Block.Factory): A factory function for creating new
            blocks. This is used when a NaiveBlockAllocator is composed within
            a prefix caching allocator -- the naive block allocator must
            construct prefix caching blocks (but shouldn't know anything else
            about them).
        num_blocks (int): The total number of blocks to manage.
        block_size (int): The size of each block in tokens.
        block_ids (Optional[Iterable[int]], optional): An optional iterable of
            block IDs. If not provided, block IDs will be assigned sequentially
            from 0 to num_blocks - 1.
    这是一个基础的块分配器实现，负责分配和管理内存块，但不支持前缀缓存优化。

    Args:
        create_block (Block.Factory): 用于创建新块的工厂函数。
        num_blocks (int): 要管理的块总数。
        block_size (int): 每个块的token数量大小。
        block_ids (Optional[Iterable[int]], optional): 可选的块ID迭代器。如果未提供,
            块ID将从0到num_blocks-1顺序分配。
        block_pool (Optional[BlockPool], optional): 可选的块池对象。如果未提供，
            将创建一个新的块池。
    """

    def __init__(
        self,
        create_block: Block.Factory,
        num_blocks: int,
        block_size: int,
        block_ids: Optional[Iterable[int]] = None,
        block_pool: Optional[BlockPool] = None,
    ):
        # 初始化空闲块索引队列, 如果block_ids未提供, 则从0到num_blocks-1顺序分配
        if block_ids is None:
            block_ids = range(num_blocks)
        # _free_block_indices 队列存储的是可分配的物理块 ID，
        # 当需要分配新块时，从队列中取出一个 ID；释放块时，将 ID 放回队列。
        self._free_block_indices: Deque[BlockId] = deque(block_ids)
        # 将所有块 ID 转换为不可变集合，确保不会重复
        self._all_block_indices = frozenset(block_ids)
        # 断言所有块 ID 的数量与 num_blocks 一致
        assert len(self._all_block_indices) == num_blocks
        # 初始化引用计数器
        self._refcounter = RefCounter(
            all_block_indices=self._free_block_indices)
        # 初始化块大小
        self._block_size = block_size
        # 初始化写时复制跟踪器
        self._cow_tracker = CopyOnWriteTracker(
            refcounter=self._refcounter.as_readonly())

        if block_pool is None:
            # 如果块池未提供，则创建一个新的块池
            extra_factor = 4
            # Pre-allocate "num_blocks * extra_factor" block objects.
            # The "* extra_factor" is a buffer to allow more block objects
            # than physical blocks
            # 预分配"num_blocks * extra_factor"个块对象
            # "* extra_factor"是缓冲区，允许比物理块更多的块对象
            self._block_pool = BlockPool(self._block_size, create_block, self,
                                         num_blocks * extra_factor)
        else:
            # In this case, the block pool is provided by the caller,
            # which means that there is most likely a need to share
            # a block pool between allocators
            # 如果调用者提供了块池，则使用提供的块池
            # 这通常意味着需要在分配器之间共享块池
            self._block_pool = block_pool

    def allocate_immutable_block(self,
                                 prev_block: Optional[Block],
                                 token_ids: List[int],
                                 extra_hash: Optional[int] = None,
                                 device: Optional[Device] = None) -> Block:
        """Allocates a new immutable block with the given token IDs, linked to
        the previous block.

        Args:
            prev_block (Optional[Block]): The previous block in the sequence. If
                None, then the block to be allocated is the first block in the
                sequence.
            token_ids (List[int]): The token IDs to be stored in the new block.

        Returns:
            Block: The newly allocated immutable block.
        分配一个新的不可变块,包含给定的token IDs,并链接到前一个块。

        Args:
            prev_block (Optional[Block]): 序列中的前一个块。如果为None,
                则要分配的块是序列中的第一个块。
            token_ids (List[int]): 要存储在新块中的token IDs。
            extra_hash (Optional[int], optional): 额外的哈希值，用于块标识。
            device (Optional[Device], optional): 设备标识，未使用。

        Returns:
            Block: 新分配的不可变块。
        """
        assert device is None
        # 分配一个可变块
        block = self.allocate_mutable_block(prev_block=prev_block)
        # 将token IDs添加到块中
        block.append_token_ids(token_ids)
        return block

    def allocate_immutable_blocks(
            self,
            prev_block: Optional[Block],
            block_token_ids: List[List[int]],
            extra_hash: Optional[int] = None,
            device: Optional[Device] = None) -> List[Block]:
        """批量分配不可变块。

        Args:
            prev_block (Optional[Block]): 前一个块。
            block_token_ids (List[List[int]]): 每个块要包含的token IDs列表。
            extra_hash (Optional[int], optional): 额外的哈希值。
            device (Optional[Device], optional): 设备标识，未使用。

        Returns:
            List[Block]: 新分配的不可变块列表。
        """
        assert device is None
        # 计算要分配的块数量
        num_blocks = len(block_token_ids)
        # 分配块ID
        block_ids = []
        for i in range(num_blocks):
            block_ids.append(self._allocate_block_id())
        # 创建块列表
        blocks = []
        # 初始化块
        for i in range(num_blocks):
            # 初始化块
            prev_block = self._block_pool.init_block(
                prev_block=prev_block,
                token_ids=block_token_ids[i],
                block_size=self._block_size,
                physical_block_id=block_ids[i])
            # 将块添加到列表中
            blocks.append(prev_block)
        # 返回块列表
        return blocks

    def allocate_mutable_block(self,
                               prev_block: Optional[Block],
                               extra_hash: Optional[int] = None,
                               device: Optional[Device] = None) -> Block:
        """Allocates a new mutable block, linked to the previous block.

        Args:
            prev_block (Optional[Block]): The previous block in the sequence. If
                None, then the block to be allocated is the first block in the
                sequence.

        Returns:
            Block: The newly allocated mutable block.
        分配一个新的可变块，链接到前一个块。

        Args:
            prev_block (Optional[Block]): 序列中的前一个块。如果为None,
                则要分配的块是序列中的第一个块。
            extra_hash (Optional[int], optional): 额外的哈希值，未使用。
            device (Optional[Device], optional): 设备标识，未使用。

        Returns:
            Block: 新分配的可变块。
        """
        assert device is None
        # 分配一个块ID
        block_id = self._allocate_block_id()
        # 初始化块
        block = self._block_pool.init_block(prev_block=prev_block,
                                            token_ids=[],
                                            block_size=self._block_size,
                                            physical_block_id=block_id)
        return block

    def _allocate_block_id(self) -> BlockId:
        """分配一个新的块ID。

        Returns:
            BlockId: 新分配的块ID。

        Raises:
            BlockAllocator.NoFreeBlocksError: 如果没有空闲块可用时抛出。
        """
        # 如果空闲块索引队列为空，则抛出错误
        if not self._free_block_indices:
            raise BlockAllocator.NoFreeBlocksError()

        # 从空闲块索引队列中取出第一个块ID
        block_id = self._free_block_indices.popleft()
        # 增加引用计数
        self._refcounter.incr(block_id)
        return block_id

    def _free_block_id(self, block: Union[Block, BlockId]) -> None:
        """释放一个块ID。

        Args:
            block (Union[Block, BlockId]): 要释放的块或块ID。
        """
        # 如果block是Block对象，则获取其块ID
        if isinstance(block, Block):
            block_id = block.block_id
            block.block_id = None
        else:
            block_id = block
        assert block_id is not None

        # 减少引用计数
        refcount = self._refcounter.decr(block_id)
        # 如果引用计数为0，则将块ID放回空闲块索引队列
        if refcount == 0:
            self._free_block_indices.appendleft(block_id)

    def free(self, block: Block, keep_block_object: bool = False) -> None:
        """释放一个块。

        Args:
            block (Block): 要释放的块。
            keep_block_object (bool, optional): 是否保留块对象。
        """
        # 释放物理块ID
        self._free_block_id(block)

        # 释放块对象
        if not keep_block_object:
            self._block_pool.free_block(block)

    def free_block_id(self, block_id: BlockId) -> None:
        """释放一个块ID。

        Args:
            block_id (BlockId): 要释放的块ID。
        """
        self._free_block_id(block_id)

    def fork(self, last_block: Block) -> List[Block]:
        """Creates a new sequence of blocks that shares the same underlying
        memory as the original sequence.

        Args:
            last_block (Block): The last block in the original sequence.

        Returns:
            List[Block]: The new sequence of blocks that shares the same memory
                as the original sequence.
        1.避免立即复制数据，节省内存
        新创建的 forked_blocks 与原始 source_blocks 共享同一个物理内存块
        （通过 physical_block_id 绑定），且复用原始块的 token_ids 数据（未实际复制）。
        这意味着在 fork 操作时，不会产生额外的内存开销，仅通过引用计数标记共享关系。
        2.通过引用计数跟踪共享状态
        每次 fork 时，通过 self._refcounter.incr(block.block_id) 增加原始物理块的引用计数。
        当引用计数 > 1 时，说明块被多个序列共享，此时任何序列要修改块数据，
        都会触发写时复制（由 CopyOnWriteTracker 检测并执行实际复制）。
        3.维护独立的逻辑序列结构
        虽然共享物理内存，但 forked_blocks 会创建独立的逻辑块链条
        （通过 prev_block 维护前后关系）。
        这使得新序列可以独立地追加、修改（触发复制后），不影响原始序列。
        """
        # 获取原始序列的所有块
        source_blocks = get_all_blocks_recursively(last_block)
        # 创建新的块列表
        forked_blocks: List[Block] = []
        prev_block = None
        for block in source_blocks:
            # 增加引用计数
            # Increment refcount for each block.
            assert block.block_id is not None
            refcount = self._refcounter.incr(block.block_id)
            assert refcount != 1, "can't fork free'd block"
            # 初始化新块
            forked_block = self._block_pool.init_block(
                prev_block=prev_block,
                token_ids=block.token_ids,
                block_size=self._block_size,
                physical_block_id=block.block_id)
            # 将新块添加到列表中
            forked_blocks.append(forked_block)
            # 更新前一个块
            prev_block = forked_blocks[-1]
        # 返回新块列表
        return forked_blocks

    def get_num_free_blocks(self) -> int:
        return len(self._free_block_indices)

    def get_num_total_blocks(self) -> int:
        return len(self._all_block_indices)

    def get_physical_block_id(self, absolute_id: int) -> int:
        """Returns the zero-offset block id on certain block allocator
        given the absolute block id.

        Args:
            absolute_id (int): The absolute block id for the block 
            in whole allocator.

        Returns:
            int: The zero-offset block id on certain device.
        """
        return sorted(self._all_block_indices).index(absolute_id)

    @property
    def refcounter(self):
        return self._refcounter

    @property
    def all_block_ids(self) -> FrozenSet[int]:
        return self._all_block_indices

    def cow_block_if_not_appendable(self, block: Block) -> BlockId:
        """Performs a copy-on-write operation on the given block if it is not
        appendable.

        Args:
            block (Block): The block to check for copy-on-write.

        Returns:
            BlockId: The block index of the new block if a copy-on-write 
                operation was performed, or the original block index if
                no copy-on-write was necessary.
        如果块不可追加，则执行写时复制操作。

        Args:
            block (Block): 要检查的块。

        Returns:
            BlockId: 如果执行了copy-on-write操作,则返回新块的块ID;
                否则返回原始块的块ID。
        """
        src_block_id = block.block_id
        assert src_block_id is not None

        if self._cow_tracker.is_appendable(block):
            return src_block_id

        self._free_block_id(block)
        trg_block_id = self._allocate_block_id()

        self._cow_tracker.record_cow(src_block_id, trg_block_id)

        return trg_block_id

    def clear_copy_on_writes(self) -> List[Tuple[BlockId, BlockId]]:
        """Returns the copy-on-write source->destination mapping and clears it.

        Returns:
            List[Tuple[BlockId, BlockId]]: A list mapping source
                block indices to destination block indices.
        返回copy-on-write操作的源块ID到目标块ID的映射,并清除记录。

        Returns:
            List[Tuple[BlockId, BlockId]]: 源块ID到目标块ID的映射列表。
        """
        return self._cow_tracker.clear_cows()

    def mark_blocks_as_accessed(self, block_ids: List[int],
                                now: float) -> None:
        """Mark blocks as accessed, used in prefix caching.

        Since the naive allocator does not implement prefix caching, we do
        nothing.
        标记块为已访问,用于前缀缓存。
        由于朴素分配器不实现前缀缓存，此方法为空操作。
        """
        pass

    def mark_blocks_as_computed(self, block_ids: List[int]) -> None:
        """Mark blocks as computed, used in prefix caching.

        Since the naive allocator does not implement prefix caching, we do
        nothing.
        标记块为已计算,用于前缀缓存。
        由于朴素分配器不实现前缀缓存，此方法为空操作。
        """
        pass

    def get_common_computed_block_ids(
            self, computed_seq_block_ids: List[List[int]]) -> List[int]:
        """Determine blocks that can be skipped in prefill.

        Since the naive allocator does not support prefix caching, always return
        an empty list.
        确定可以跳过预填的块。
        由于朴素分配器不支持前缀缓存，总是返回空列表。
        """
        return []

    def promote_to_immutable_block(self, block: Block) -> BlockId:
        """将可变块提升为不可变块。

        Since the naive allocator does not support promotion, raise an error.
        由于朴素分配器不支持提升，抛出错误。
        """
        raise NotImplementedError("There is no promotion for naive blocks")

    def get_num_full_blocks_touched(self, blocks: List[Block]) -> int:
        """Returns the number of full blocks that will be touched by
        swapping in/out.

        Args:
            blocks: List of blocks to be swapped.
        Returns:
            int: the number of full blocks that will be touched by
                swapping in/out the given blocks. Non full blocks are ignored
                when deciding the number of blocks to touch.
        """
        # NOTE: for naive block, we use set to eliminate common blocks among
        # seqs, also we compare the empty slots in the mutable blocks with
        # lookahead slots to get the number of unique new block that are
        # needed.
        old_block_set = set()
        for block in blocks:
            if block.is_full:
                old_block_set.add(block)
        return len(old_block_set)

    def swap_out(self, blocks: List[Block]) -> None:
        for block in blocks:
            self._free_block_id(block)

    def swap_in(self, blocks: List[Block]) -> None:
        for block in blocks:
            # Here we allocate either immutable or mutable block and then
            # extract its block_id. Note that the block object is released
            # and the block_id is assigned to "block" to allow reusing the
            # existing "block" object
            if block.is_full:
                tmp_block = self.allocate_immutable_block(
                    prev_block=block.prev_block, token_ids=block.token_ids)
            else:
                tmp_block = self.allocate_mutable_block(
                    prev_block=block.prev_block)
                tmp_block.append_token_ids(block.token_ids)

            block_id = tmp_block.block_id
            tmp_block.block_id = None
            self._block_pool.free_block(tmp_block)

            block.block_id = block_id  # Assign block_id

    def get_prefix_cache_hit_rate(self) -> float:
        return -1

    def reset_prefix_cache(self) -> bool:
        """No prefix cache for naive block allocator."""
        return True

    def find_cached_blocks_prefix(self, block_hashes: List[int]) -> List[int]:
        # Not applicable for naive block allocator.
        return []


class NaiveBlock(Block):
    """An implementation of the Block class that does not support prefix
    caching.

    The NaiveBlock class represents a block of token IDs with a fixed size. It
    provides methods for appending token IDs to the block and manages copy-on
    -write operations when necessary.

    Args:
        prev_block (Block): The previous block in the sequence.
        token_ids (List[int]): The initial token IDs to be stored in the block.
        block_size (int): The maximum number of token IDs that can be stored in
            the block.
        allocator (BlockAllocator): The block allocator associated with this
            block.
        block_id (Optional[int], optional): The physical block index
            of this block. Defaults to None, which means no allocation has been
            made.
        _cow_target (Optional[Block], optional): The copy-on-write target block.
            If not provided, it defaults to self.
    Block类的实现,不支持前缀缓存。
    NaiveBlock类表示具有固定大小的token ID块。它提供了将token ID追加到块中的方法,
    并在必要时管理copy-on-write操作。

    Args:
        prev_block (Block): 序列中的前一个块。
        token_ids (List[int]): 要存储在块中的初始token IDs。
        block_size (int): 块中可以存储的最大token ID数量。
        allocator (BlockAllocator): 与此块关联的块分配器。
        block_id (Optional[int], optional): 此块的物理块索引。如果为None,
            则表示尚未分配。默认为None。
        _cow_target (Optional[Block], optional): 写时复制的目标块。
            如果未提供,默认为self。
        extra_hash (Optional[int], optional): 额外的哈希值，未使用。
    """

    def __init__(self,
                 prev_block: Optional[Block],
                 token_ids: List[int],
                 block_size: int,
                 allocator: BlockAllocator,
                 block_id: Optional[int] = None,
                 _cow_target: Optional[Block] = None,
                 extra_hash: Optional[int] = None):
        self._token_ids: List[int] = [] # 存储token IDs的列表
        self._block_size = block_size # 块大小
        self._prev_block = prev_block # 前一个块
        self._block_id = block_id # 物理块索引
        self._allocator = allocator # 块分配器
        self._cow_target = _cow_target if _cow_target is not None else self # 写时复制目标块

        self._append_token_ids_no_cow(token_ids) # 追加token IDs

    def append_token_ids(self, token_ids: List[int]) -> None:
        """Appends the given token IDs to the block and performs a 
        copy-on-write if necessary.

        Args:
            token_ids (Optional[List[int]]): The token IDs to be appended 
                to the block.
        将给定的token IDs追加到块中,并在必要时执行写时复制。

        Args:
            token_ids (List[int]): 要追加到块中的token IDs。
        """
        # 追加token IDs
        self._append_token_ids_no_cow(token_ids)

        # 如果块ID不为空，则执行写时复制
        if self._block_id is not None:
            self._block_id = (self._allocator.cow_block_if_not_appendable(
                self._cow_target))

    def _append_token_ids_no_cow(self, token_ids: List[int]) -> None:
        """Appends the given token IDs to the block

        Args:
            token_ids (List[int]): The token IDs to be appended to the block.
        将给定的token IDs追加到块中,不触发写时复制。
        """
        if len(token_ids) == 0: # 如果token IDs为空，则返回
            return
        # 断言token IDs的长度小于等于块的空闲槽位数
        assert len(token_ids) <= self.num_empty_slots

        # 将token IDs添加到块中
        self._token_ids.extend(token_ids)

    @property
    def computed(self) -> bool:
        raise NotImplementedError

    @computed.setter
    def computed(self, value) -> None:
        raise NotImplementedError

    @property
    def last_accessed(self) -> float:
        raise NotImplementedError

    @last_accessed.setter
    def last_accessed(self, last_accessed_ts: float):
        raise NotImplementedError

    @property
    def block_id(self) -> Optional[int]:
        return self._block_id

    @block_id.setter
    def block_id(self, value: Optional[int]) -> None:
        self._block_id = value

    @property
    def is_full(self) -> bool:
        return self.num_empty_slots == 0

    @property
    def num_empty_slots(self) -> int:
        return self._block_size - len(self.token_ids)

    @property
    def token_ids(self) -> List[int]:
        return self._token_ids

    @property
    def num_tokens_total(self) -> int:
        raise NotImplementedError(
            "num_tokens_total is not used for naive block")

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def prev_block(self) -> Optional["Block"]:
        return self._prev_block

    @property
    def extra_hash(self):
        return None

    @property
    def content_hash(self) -> Optional[int]:
        return None
