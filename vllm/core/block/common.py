# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Protocol, Tuple

from vllm.core.block.interfaces import Block, BlockAllocator

BlockId = int
RefCount = int


class RefCounterProtocol(Protocol):

    def incr(self, block_id: BlockId) -> RefCount:
        raise NotImplementedError

    def decr(self, block_id: BlockId) -> RefCount:
        raise NotImplementedError

    def get(self, block_id: BlockId) -> RefCount:
        raise NotImplementedError


class RefCounter(RefCounterProtocol):
    """A class for managing reference counts for a set of block indices.

    The RefCounter class maintains a dictionary that maps block indices to their
    corresponding reference counts. It provides methods to increment, decrement,
    and retrieve the reference count for a given block index.

    Args:
        all_block_indices (Iterable[BlockId]): An iterable of block indices
            to initialize the reference counter with.
    用于管理一组块索引引用计数的类。

    RefCounter类维护一个字典,将块索引映射到其对应的引用计数。
    它提供了增加、减少和查询给定块索引引用计数的方法。

    参数:
        all_block_indices (Iterable[BlockId]): 用于初始化引用计数器的块索引可迭代对象
    """

    def __init__(self, all_block_indices: Iterable[BlockId]):
        deduped = set(all_block_indices) # 去重
        # 初始化引用计数字典,将每个块索引的引用计数初始化为0
        self._refcounts: Dict[BlockId, RefCount] = {
            index: 0
            for index in deduped
        }

    def incr(self, block_id: BlockId) -> RefCount:
        """增加指定块的引用计数

        参数:
            block_id: 要增加引用计数的块ID

        返回:
            增加后的引用计数值

        前置条件:
            - 块ID必须存在于引用计数器中
            - 增加前的引用计数必须非负
        """
        # 断言块ID存在于引用计数器中
        assert block_id in self._refcounts
        # 获取增加前的引用计数
        pre_incr_refcount = self._refcounts[block_id]
        # 断言增加前的引用计数非负
        assert pre_incr_refcount >= 0

        # 计算增加后的引用计数
        post_incr_refcount = pre_incr_refcount + 1
        # 更新引用计数器
        self._refcounts[block_id] = post_incr_refcount
        return post_incr_refcount

    def decr(self, block_id: BlockId) -> RefCount:
        """减少指定块的引用计数

        参数:
            block_id: 要减少引用计数的块ID

        返回:
            减少后的引用计数值

        前置条件:
            - 块ID必须存在于引用计数器中
            - 当前引用计数必须大于0(防止负值)
        """
        # 断言块ID存在于引用计数器中
        assert block_id in self._refcounts
        # 获取减少前的引用计数
        refcount = self._refcounts[block_id]
        # 断言减少前的引用计数大于0
        assert refcount > 0
        # 计算减少后的引用计数
        refcount -= 1
        # 更新引用计数器
        self._refcounts[block_id] = refcount
        # 返回减少后的引用计数
        return refcount

    def get(self, block_id: BlockId) -> RefCount:
        """获取指定块的引用计数

        参数:
            block_id: 要获取引用计数的块ID

        返回:
            指定块的引用计数值
        """
        assert block_id in self._refcounts
        return self._refcounts[block_id]

    def as_readonly(self) -> "ReadOnlyRefCounter":
        return ReadOnlyRefCounter(self)


class ReadOnlyRefCounter(RefCounterProtocol):
    """A read-only view of the RefCounter class.

    The ReadOnlyRefCounter class provides a read-only interface to access the
    reference counts maintained by a RefCounter instance. It does not allow
    modifications to the reference counts.

    Args:
        refcounter (RefCounter): The RefCounter instance to create a read-only
            view for.
    """

    def __init__(self, refcounter: RefCounter):
        self._refcounter = refcounter

    def incr(self, block_id: BlockId) -> RefCount:
        raise ValueError("Incr not allowed")

    def decr(self, block_id: BlockId) -> RefCount:
        raise ValueError("Decr not allowed")

    def get(self, block_id: BlockId) -> RefCount:
        return self._refcounter.get(block_id)


class CopyOnWriteTracker:
    """A class for tracking and managing copy-on-write operations for blocks.

    The CopyOnWriteTracker class maintains a mapping of source block indices to
        their corresponding copy-on-write destination block indices. It works in
        conjunction with a RefCounter.

    Args:
        refcounter (RefCounter): The reference counter used to track block
            reference counts.
    用于跟踪和管理块的写时复制(Copy-On-Write)操作的类。

    CopyOnWriteTracker类维护一个从源块索引到其对应写时复制目标块索引的映射。
    它与引用计数器(RefCounter)协同工作，实现高效的内存管理。

    参数:
        refcounter (RefCounter): 用于跟踪块引用计数的引用计数器
    """

    def __init__(self, refcounter: RefCounterProtocol):
        # 存储写时复制操作记录的列表，格式为[(源块ID, 目标块ID), ...]
        self._copy_on_writes: List[Tuple[BlockId, BlockId]] = []
        # 引用计数器，用于跟踪块的引用计数
        self._refcounter = refcounter

    def is_appendable(self, block: Block) -> bool:
        """Checks if the block is shared or not. If shared, then it cannot
        be appended and needs to be duplicated via copy-on-write
        检查块是否可直接追加内容。

        如果块被多个对象共享(引用计数>1)，则不能直接追加，需要通过写时复制创建副本。

        参数:
            block (Block): 要检查的块

        返回:
            bool: 如果块未被共享或引用计数为1,返回True,否则返回False
        """
        # 获取块的ID
        block_id = block.block_id
        # 如果块ID为空，则返回True
        if block_id is None:
            return True
        # 获取块的引用计数
        refcount = self._refcounter.get(block_id)
        # 如果引用计数小于等于1，则返回True
        return refcount <= 1

    def record_cow(self, src_block_id: Optional[BlockId],
                   trg_block_id: Optional[BlockId]) -> None:
        """Records a copy-on-write operation from source to target block id
        Args:
            src_block_id (BlockId): The source block id from which to copy 
                the data
            trg_block_id (BlockId): The target block id to which the data
                is copied
        记录一次写时复制操作。

        当需要修改一个共享块时，会创建一个新块并将原块内容复制到新块，
        此方法记录这种源块到目标块的映射关系。

        参数:
            src_block_id (BlockId): 源块ID,数据的来源
            trg_block_id (BlockId): 目标块ID,数据的副本
        """
        # 断言源块ID不为空
        assert src_block_id is not None
        # 断言目标块ID不为空
        assert trg_block_id is not None
        # 将写时复制操作记录添加到列表中
        self._copy_on_writes.append((src_block_id, trg_block_id))

    def clear_cows(self) -> List[Tuple[BlockId, BlockId]]:
        """Clears the copy-on-write tracking information and returns the current
        state.

        This method returns a list mapping source block indices to
         destination block indices for the current copy-on-write operations.
        It then clears the internal tracking information.

        Returns:
            List[Tuple[BlockId, BlockId]]: A list mapping source
                block indices to destination block indices for the
                current copy-on-write operations.
        清除写时复制跟踪信息并返回当前状态。

        此方法返回当前所有写时复制操作的映射关系列表，
        然后清空内部跟踪信息。通常在处理完一批写时复制操作后调用。

        返回:
            List[Tuple[BlockId, BlockId]]: 当前写时复制操作的映射关系列表
        """
        cows = self._copy_on_writes
        self._copy_on_writes = []
        return cows


class BlockPool:
    """Used to pre-allocate block objects, in order to avoid excessive python
    object allocations/deallocations.
    The pool starts from "pool_size" objects and will increase to more objects
    if necessary

    Note that multiple block objects may point to the same physical block id,
    which is why this pool is needed, so that it will be easier to support
    prefix caching and more complicated sharing of physical blocks.
    用于预分配块对象,以避免过多的Python对象分配/释放操作。
    池初始时包含"pool_size"个对象,必要时会自动扩容以容纳更多对象。

    注意:多个块对象可能指向同一个物理块ID,这正是需要此池的原因——
    它能更方便地支持前缀缓存(prefix caching)和更复杂的物理块共享机制。
    """

    def __init__(self, block_size: int, create_block: Block.Factory,
                 allocator: BlockAllocator, pool_size: int):
        self._block_size = block_size # 块大小
        self._create_block = create_block # 创建块的工厂函数
        self._allocator = allocator # 块分配器
        self._pool_size = pool_size # 池大小
        assert self._pool_size >= 0 # 断言池大小非负

        self._free_ids: Deque[int] = deque(range(self._pool_size)) # 空闲块ID队列
        self._pool = [] # 块池
        for i in range(self._pool_size):
            # 创建块
            self._pool.append(
                self._create_block(prev_block=None,
                                   token_ids=[],
                                   block_size=self._block_size,
                                   allocator=self._allocator,
                                   block_id=None,
                                   extra_hash=None))

    def increase_pool(self):
        """Doubles the internal pool size
        """
        cur_pool_size = self._pool_size
        new_pool_size = cur_pool_size * 2
        self._pool_size = new_pool_size

        self._free_ids += deque(range(cur_pool_size, new_pool_size))

        for i in range(cur_pool_size, new_pool_size):
            self._pool.append(
                self._create_block(prev_block=None,
                                   token_ids=[],
                                   block_size=self._block_size,
                                   allocator=self._allocator,
                                   block_id=None,
                                   extra_hash=None))

    def init_block(self,
                   prev_block: Optional[Block],
                   token_ids: List[int],
                   block_size: int,
                   physical_block_id: Optional[int],
                   extra_hash: Optional[int] = None) -> Block:
        # 如果空闲块ID队列为空，则扩容
        if len(self._free_ids) == 0:
            self.increase_pool()
            # 断言空闲块ID队列非空
            assert len(self._free_ids) > 0

        # 从空闲块ID队列中取出第一个块ID
        pool_id = self._free_ids.popleft()

        # 获取块
        block = self._pool[pool_id]
        # 初始化块
        block.__init__(  # type: ignore[misc]
            prev_block=prev_block,
            token_ids=token_ids,
            block_size=block_size,
            allocator=block._allocator,  # type: ignore[attr-defined] 
            block_id=physical_block_id,
            extra_hash=extra_hash)
        # 设置块的池ID
        block.pool_id = pool_id  # type: ignore[attr-defined]
        # 返回初始化后的块
        return block

    def free_block(self, block: Block) -> None:
        """释放一个块

        参数:
            block (Block): 要释放的块
        """
        # 将块的池ID添加到空闲块ID队列的左侧
        self._free_ids.appendleft(block.pool_id)  # type: ignore[attr-defined]


class BlockList:
    """This class is an optimization to allow fast-access to physical 
    block ids. It maintains a block id list that is updated with the 
    block list and this avoids the need to reconstruct the block id 
    list on every iteration of the block manager
    用于快速访问物理块ID的优化类。
    它维护一个块ID列表,当块列表更新时,该列表也会更新,从而避免了在块管理器每次迭代时重新构建块ID列表的需求。

    Args:
        blocks (List[Block]): 初始化的块列表。

    Attributes:
        _blocks (List[Block]): 当前块列表。
        _block_ids (List[int]): 当前块ID列表。

    Methods:
        append_token_ids(block_index: int, token_ids: List[int]) -> None:
            追加token IDs到指定块。
    """

    def __init__(self, blocks: List[Block]):
        self._blocks: List[Block] = []
        self._block_ids: List[int] = []

        self.update(blocks)

    def _add_block_id(self, block_id: Optional[BlockId]) -> None:
        assert block_id is not None
        self._block_ids.append(block_id)

    def _update_block_id(self, block_index: int,
                         new_block_id: Optional[BlockId]) -> None:
        assert new_block_id is not None
        self._block_ids[block_index] = new_block_id

    def update(self, blocks: List[Block]):
        self._blocks = blocks

        # Cache block ids for fast query
        self._block_ids = []
        for block in self._blocks:
            self._add_block_id(block.block_id)

    def append_token_ids(self, block_index: int, token_ids: List[int]) -> None:
        block = self._blocks[block_index]
        prev_block_id = block.block_id

        block.append_token_ids(token_ids)

        # CoW or promotion may update the internal block_id
        if prev_block_id != block.block_id:
            self._update_block_id(block_index, block.block_id)

    def append(self, new_block: Block):
        self._blocks.append(new_block)
        self._add_block_id(new_block.block_id)

    def __len__(self) -> int:
        return len(self._blocks)

    def __getitem__(self, block_index: int) -> Block:
        return self._blocks[block_index]

    def __setitem__(self, block_index: int, new_block: Block) -> None:
        self._blocks[block_index] = new_block
        self._update_block_id(block_index, new_block.block_id)

    def reset(self):
        self._blocks = []
        self._block_ids = []

    def list(self) -> List[Block]:
        return self._blocks

    def ids(self) -> List[int]:
        return self._block_ids


@dataclass
class CacheMetricData:
    """A utility dataclass to maintain cache metric.
    To avoid overflow, we maintain the hit rate in block granularity, so that
    we can maintain a single hit rate for n_completed_block x block_size,
    and calculate the real time hit rate by the following:
    BS = The number of queries per block.
    nB = The number of completed blocks.
    HR = hit rate of (nB x BS) queries.
    Q = current number of queries (< BS).
    H = current number of hits (< BS).
    hit rate = ((HR x nB) + (H / Q) x (Q / BS)) / (nB + Q / BS)
    """
    num_completed_blocks: int = 0
    completed_block_cache_hit_rate: float = 0.0
    num_incompleted_block_queries: int = 0
    num_incompleted_block_hit: int = 0
    block_size: int = 1000

    def query(self, hit: bool):
        self.num_incompleted_block_queries += 1
        self.num_incompleted_block_hit += 1 if hit else 0

        # When a block is completed, update the cache hit rate
        # and reset the incomplete numbers.
        if self.num_incompleted_block_queries == self.block_size:
            hit_rate = (self.num_incompleted_block_hit /
                        self.num_incompleted_block_queries)
            self.completed_block_cache_hit_rate = (
                self.completed_block_cache_hit_rate * self.num_completed_blocks
                + hit_rate) / (self.num_completed_blocks + 1)
            self.num_incompleted_block_queries = 0
            self.num_incompleted_block_hit = 0
            self.num_completed_blocks += 1

    def get_hit_rate(self):
        incomplete_ratio = self.num_incompleted_block_queries / self.block_size
        total_blocks = self.num_completed_blocks + incomplete_ratio
        if total_blocks == 0:
            return 0.0

        completed_block_hit, incompleted_block_hit = 0.0, 0.0
        if self.num_completed_blocks > 0:
            completed_block_hit = (self.completed_block_cache_hit_rate *
                                   self.num_completed_blocks)
        if self.num_incompleted_block_queries > 0:
            incompleted_hit_rate = (self.num_incompleted_block_hit /
                                    self.num_incompleted_block_queries)
            incompleted_block_hit = (incompleted_hit_rate * incomplete_ratio)
        return (completed_block_hit + incompleted_block_hit) / total_blocks


def get_all_blocks_recursively(last_block: Block) -> List[Block]:
    """Retrieves all the blocks in a sequence starting from the last block.

    This function recursively traverses the sequence of blocks in reverse order,
    starting from the given last block, and returns a list of all the blocks in
    the sequence.

    Args:
        last_block (Block): The last block in the sequence.

    Returns:
        List[Block]: A list of all the blocks in the sequence, in the order they
            appear.
    """

    def recurse(block: Block, lst: List[Block]) -> None:
        if block.prev_block is not None:
            recurse(block.prev_block, lst)
        lst.append(block)

    all_blocks: List[Block] = []
    recurse(last_block, all_blocks)
    return all_blocks
