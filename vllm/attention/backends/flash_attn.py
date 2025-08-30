# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention layer with FlashAttention."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type

import torch

from vllm import _custom_ops as ops
# yapf conflicts with isort for this block
# yapf: disable
from vllm.attention.backends.abstract import (AttentionBackend, AttentionImpl,
                                              AttentionLayer,
                                              AttentionMetadata,
                                              AttentionMetadataBuilder,
                                              AttentionType,
                                              is_quantized_kv_cache)
# yapf: enable
from vllm.attention.backends.utils import (
    PAD_SLOT_ID, CommonAttentionState, compute_slot_mapping,
    compute_slot_mapping_start_idx, get_num_prefill_decode_query_kv_tokens,
    get_seq_len_block_table_args, is_all_cross_attn_metadata_set,
    is_all_encoder_attn_metadata_set, is_block_tables_empty)
from vllm.attention.utils.fa_utils import (flash_attn_supports_fp8,
                                           get_flash_attn_version)
from vllm.logger import init_logger
from vllm.multimodal import MultiModalPlaceholderMap
from vllm.utils import async_tensor_h2d, make_tensor_with_pad
from vllm.vllm_flash_attn import (flash_attn_varlen_func,
                                  flash_attn_with_kvcache)

# add_snapkv: 在FlashAttentionBackend中集成SnapKV
from vllm.attention.ops.snapkv import SnapKVOperator, SnapKVCache
from vllm.config import SnapKVConfig

if TYPE_CHECKING:
    from vllm.worker.model_runner import (ModelInputForGPUBuilder,
                                          ModelInputForGPUWithSamplingMetadata)

logger = init_logger(__name__)


class FlashAttentionBackend(AttentionBackend):
    """
    FlashAttention后端实现类
    提供FlashAttention的核心功能和配置
    """
    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> List[int]:
        """获取FlashAttention支持的头大小列表"""
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_name() -> str:
        """获取FlashAttention后端的名称"""
        return "FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> Type["FlashAttentionImpl"]:
        """获取FlashAttention实现类"""
        return FlashAttentionImpl

    @staticmethod
    def get_metadata_cls() -> Type["AttentionMetadata"]:
        """获取FlashAttention元数据类"""
        return FlashAttentionMetadata

    @staticmethod
    def get_builder_cls() -> Type["FlashAttentionMetadataBuilder"]:
        """获取FlashAttention元数据构建器类"""
        return FlashAttentionMetadataBuilder

    @staticmethod
    def get_state_cls() -> Type["CommonAttentionState"]:
        """获取FlashAttention状态类"""
        return CommonAttentionState

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> Tuple[int, ...]:
        """
        获取KV缓存的形状
        Args:
            num_blocks: 块数量
            block_size: 块大小(必须是16的倍数)
            num_kv_heads: KV头数量
            head_size: 头大小
        Returns:
            KV缓存形状: (2, num_blocks, block_size, num_kv_heads, head_size)
            其中2表示key和value两个tensor
        """
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor, # 形状: (2, num_blocks, block_size, num_kv_heads, head_size)
        dst_kv_cache: torch.Tensor, # 形状: (2, num_blocks, block_size, num_kv_heads, head_size)
        src_to_dst: torch.Tensor,  # 形状: (num_swaps, 2) - 源到目标的映射
    ) -> None:
        """
        交换KV缓存中的块
        Args:
            src_kv_cache: 源KV缓存
            dst_kv_cache: 目标KV缓存
            src_to_dst: 源到目标的映射关系
        """
        src_key_cache = src_kv_cache[0] # 形状: (num_blocks, block_size, num_kv_heads, head_size)
        dst_key_cache = dst_kv_cache[0] # 形状: (num_blocks, block_size, num_kv_heads, head_size)
        ops.swap_blocks(src_key_cache, dst_key_cache, src_to_dst)
        src_value_cache = src_kv_cache[1] # 形状: (num_blocks, block_size, num_kv_heads, head_size)
        dst_value_cache = dst_kv_cache[1] # 形状: (num_blocks, block_size, num_kv_heads, head_size)
        ops.swap_blocks(src_value_cache, dst_value_cache, src_to_dst)

    @staticmethod
    def copy_blocks(
        kv_caches: List[torch.Tensor], # 形状: (2, num_blocks, block_size, num_kv_heads, head_size)
        src_to_dists: torch.Tensor, # 形状: (num_copies, 3) - 源到多个目标的映射
    ) -> None:
        """
        复制KV缓存中的块
        Args:
            kv_caches: KV缓存列表
            src_to_dists: 源到多个目标的映射关系
        """
        key_caches = [kv_cache[0] for kv_cache in kv_caches] # 提取所有key缓存
        value_caches = [kv_cache[1] for kv_cache in kv_caches] # 提取所有value缓存

        ops.copy_blocks(key_caches, value_caches, src_to_dists)


@dataclass
class FlashAttentionMetadata(AttentionMetadata):
    """Metadata for FlashAttentionBackend.

    NOTE: Any python object stored here is not updated when it is
    cuda-graph replayed. If you have values that need to be changed
    dynamically, it should be stored in tensor. The tensor has to be
    updated from `CUDAGraphRunner.forward` API.
    FlashAttention的元数据类

    注意:这里存储的任何Python对象在CUDA图重放时不会被更新。
    如果需要动态更改的值,应该存储在tensor中。tensor必须从
    CUDAGraphRunner.forward API更新。
    """
    # (batch_size,). The sequence length per sequence. Sequence length means
    # the computed tokens + new tokens None if it is a decoding.
    # (batch_size,). 每个序列的序列长度。序列长度表示已计算的token + 新token
    # 如果是解码阶段则为None

    seq_lens: Optional[List[int]]
    ori_seq_lens: Optional[List[int]]
    # seq_lens stored as a tensor.
    # 存储为tensor的序列长度
    seq_lens_tensor: Optional[torch.Tensor]  # 形状: (batch_size,)

    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|
    # 注意(sang): context_len, query_len, 和 seq_len 的定义
    # |---------- N-1 迭代 -------------|
    # |---------------- N 迭代 --------------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    # Maximum sequence length among prefill batch. 0 if there are decoding
    # requests only.
    # 预填充批次中的最大序列长度。如果只有解码请求则为0
    new_num_prefill_tokens: int
    max_prefill_seq_len: int
    # Maximum sequence length among decode batch. 0 if there are prefill
    # requests only.
    # 解码批次中的最大序列长度。如果只有预填充请求则为0
    max_decode_seq_len: int
    # (batch_size,) A tensor of context lengths (tokens that are computed
    # so far).
    # (batch_size,) 上下文长度tensor（到目前为止已计算的token）
    context_lens_tensor: Optional[torch.Tensor] # 形状: (batch_size,)

    # (batch_size, max_blocks_per_seq).
    # Block addresses per sequence. (Seq id -> list of physical block)
    # E.g., [0, 1, 2] means tokens are stored in 0th, 1st, and 2nd blocks
    # in the kv cache. Each block can contain up to block_size tokens.
    # 2nd dimensions are padded up to max_blocks_per_seq if it is cuda-graph
    # captured.
    # (batch_size, max_blocks_per_seq)
    # 每个序列的块地址。(序列id -> 物理块列表)
    # 例如，[0, 1, 2]表示token存储在KV缓存的第0、1、2块中
    # 每个块最多可以包含block_size个token
    # 如果是CUDA图捕获，第2维会填充到max_blocks_per_seq
    block_tables: Optional[torch.Tensor] # 形状: (batch_size, max_blocks_per_seq)

    # Whether or not if cuda graph is enabled.
    # Cuda-graph is currently enabled for decoding only.
    # TODO(woosuk): Move `use_cuda_graph` out since it's unrelated to attention.
    # 是否启用CUDA图
    # CUDA图目前仅对解码启用
    # TODO(woosuk): 将use_cuda_graph移出，因为它与attention无关
    use_cuda_graph: bool

    # Maximum query length in the batch.
    # 批次中的最大查询长度
    max_query_len: Optional[int] = None

    # Max number of query tokens among request in the batch.
    # 批次中请求的最大查询token数
    max_decode_query_len: Optional[int] = None

    # (batch_size + 1,). The cumulative subquery lengths of the sequences in
    # the batch, used to index into subquery. E.g., if the subquery length
    # is [4, 6], it is [0, 4, 10].
    # (batch_size + 1,). 批次中序列的累积子查询长度，用于索引子查询
    # 例如，如果子查询长度是[4, 6]，则为[0, 4, 10]
    query_start_loc: Optional[torch.Tensor] = None # 形状: (batch_size + 1,)
    # (batch_size + 1,). The cumulative sequence lengths of the sequences in
    # the batch, used to index into sequence. E.g., if the sequence length is
    # [4, 6], it is [0, 4, 10].
    # (batch_size + 1,). 批次中序列的累积序列长度，用于索引序列
    # 例如，如果序列长度是[4, 6]，则为[0, 4, 10]
    seq_start_loc: Optional[torch.Tensor] = None # 形状: (batch_size + 1,)

    _cached_prefill_metadata: Optional["FlashAttentionMetadata"] = None
    _cached_decode_metadata: Optional["FlashAttentionMetadata"] = None

    # Begin encoder attn & enc/dec cross-attn fields...
    # 开始编码器注意力 & 编码/解码交叉注意力字段...

    # Encoder sequence lengths representation
    # 编码器序列长度表示
    encoder_seq_lens: Optional[List[int]] = None  
    encoder_seq_lens_tensor: Optional[torch.Tensor] = None # 形状: (batch_size,)
    # (batch_size + 1,). The cumulative sequence lengths of the sequences in
    # the batch, used to index into sequence. E.g., if the sequence length is
    # [4, 6], it is [0, 4, 10].
    # (batch_size + 1,). 批次中序列的累积序列长度，用于索引序列
    # 例如，如果序列长度是[4, 6]，则为[0, 4, 10]
    encoder_seq_start_loc: Optional[torch.Tensor] = None # 形状: (batch_size + 1,)
    # Maximum sequence length among encoder sequences
    # 编码器序列中的最大序列长度
    max_encoder_seq_len: Optional[int] = None
    # Number of tokens input to encoder
    # 输入到编码器的token数量
    num_encoder_tokens: Optional[int] = None

    # Cross-attention memory-mapping data structures: slot mapping
    # and block tables
    # 交叉注意力内存映射数据结构：槽映射和块表
    cross_slot_mapping: Optional[torch.Tensor] = None # 形状: (num_tokens,)
    cross_block_tables: Optional[torch.Tensor] = None # 形状: (batch_size, max_blocks_per_seq)

    # add_snapkv: 添加SnapKV相关字段
    snapkv_enabled: bool = False
    snapkv_compression_info: Optional[Dict[int, Dict]] = None

    @property
    def is_all_encoder_attn_metadata_set(self):
        '''
        All attention metadata required for encoder attention is set.
        所有编码器注意力所需的元数据都已设置
        '''
        return is_all_encoder_attn_metadata_set(self)

    @property
    def is_all_cross_attn_metadata_set(self):
        '''
        All attention metadata required for enc/dec cross-attention is set.

        Superset of encoder attention required metadata.
        所有编码/解码交叉注意力所需的元数据都已设置

        编码器注意力所需元数据的超集
        '''
        return is_all_cross_attn_metadata_set(self)

    @property
    def prefill_metadata(self) -> Optional["FlashAttentionMetadata"]:
        """
        获取预填充元数据
        如果预填充数量为0则返回None
        """
        if self.num_prefills == 0:
            return None

        if self._cached_prefill_metadata is not None:
            return self._cached_prefill_metadata

        assert ((self.seq_lens is not None)
                or (self.encoder_seq_lens is not None))
        assert ((self.seq_lens_tensor is not None)
                or (self.encoder_seq_lens_tensor is not None))

        # Compute some attn_metadata fields which default to None
        # 计算一些默认值为None的attn_metadata字段
        query_start_loc = (None if self.query_start_loc is None else
                           self.query_start_loc[:self.num_prefills + 1])
        slot_mapping = (None if self.slot_mapping is None else
                        self.slot_mapping[:self.new_num_prefill_tokens])
        # print(self.new_num_prefill_tokens,self.num_prefill_tokens)
        # print(slot_mapping)
        seq_lens = (None if self.seq_lens is None else
                    self.seq_lens[:self.num_prefills])
        seq_lens_tensor = (None if self.seq_lens_tensor is None else
                           self.seq_lens_tensor[:self.num_prefills])
        seq_start_loc = (None if self.seq_start_loc is None else
                         self.seq_start_loc[:self.num_prefills + 1])
        context_lens_tensor = (None if self.context_lens_tensor is None else
                               self.context_lens_tensor[:self.num_prefills])
        block_tables = (None if self.block_tables is None else
                        self.block_tables[:self.num_prefills])

        self._cached_prefill_metadata = FlashAttentionMetadata(
            num_prefills=self.num_prefills,
            num_prefill_tokens=self.num_prefill_tokens,
            new_num_prefill_tokens=self.new_num_prefill_tokens,
            num_decode_tokens=0,
            slot_mapping=slot_mapping,
            multi_modal_placeholder_index_maps=self.
            multi_modal_placeholder_index_maps,
            enable_kv_scales_calculation=self.enable_kv_scales_calculation,
            seq_lens=seq_lens,
            ori_seq_lens=self.ori_seq_lens,
            seq_lens_tensor=seq_lens_tensor,
            max_query_len=self.max_query_len,
            max_prefill_seq_len=self.max_prefill_seq_len,
            max_decode_query_len=0,
            max_decode_seq_len=0,
            query_start_loc=query_start_loc,
            seq_start_loc=seq_start_loc,
            context_lens_tensor=context_lens_tensor,
            block_tables=block_tables,
            use_cuda_graph=False,
            # Begin encoder & cross attn fields below...
            encoder_seq_lens=self.encoder_seq_lens,
            encoder_seq_lens_tensor=self.encoder_seq_lens_tensor,
            encoder_seq_start_loc=self.encoder_seq_start_loc,
            max_encoder_seq_len=self.max_encoder_seq_len,
            cross_slot_mapping=self.cross_slot_mapping,
            cross_block_tables=self.cross_block_tables)
        return self._cached_prefill_metadata

    @property
    def decode_metadata(self) -> Optional["FlashAttentionMetadata"]:
        """
        获取解码元数据
        如果解码token数量为0则返回None
        """
        if self.num_decode_tokens == 0:
            return None

        if self._cached_decode_metadata is not None:
            return self._cached_decode_metadata
        assert ((self.seq_lens_tensor is not None)
                or (self.encoder_seq_lens_tensor is not None))

        # Compute some attn_metadata fields which default to None
        # 计算一些默认值为None的attn_metadata字段
        slot_mapping = (None if self.slot_mapping is None else
                        self.slot_mapping[self.num_prefill_tokens:])
        seq_lens_tensor = (None if self.seq_lens_tensor is None else
                           self.seq_lens_tensor[self.num_prefills:])
        block_tables = (None if self.block_tables is None else
                        self.block_tables[self.num_prefills:])

        self._cached_decode_metadata = FlashAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            new_num_prefill_tokens=0,
            num_decode_tokens=self.num_decode_tokens,
            slot_mapping=slot_mapping,
            multi_modal_placeholder_index_maps=None,
            enable_kv_scales_calculation=True,
            seq_lens=None,
            ori_seq_lens=None,
            seq_lens_tensor=seq_lens_tensor,
            max_decode_query_len=self.max_decode_query_len,
            max_query_len=self.max_query_len,
            max_prefill_seq_len=0,
            max_decode_seq_len=self.max_decode_seq_len,
            # Batch may be composed of prefill|decodes, adjust query start
            # indices to refer to the start of decodes. E.g.
            # in tokens:[3 prefills|6 decodes], query_start_loc=[3,9] => [0,6].
            # 批次可能由预填充|解码组成，调整查询开始索引以引用解码开始
            # 例如，在tokens:[3预填充|6解码]中，query_start_loc=[3,9] => [0,6]
            query_start_loc=(self.query_start_loc[self.num_prefills:] -
                             self.query_start_loc[self.num_prefills])
            if self.query_start_loc is not None else None,
            seq_start_loc=self.seq_start_loc[self.num_prefills:]
            if self.seq_start_loc is not None else None,
            context_lens_tensor=None,
            block_tables=block_tables,
            use_cuda_graph=self.use_cuda_graph,
            # Begin encoder & cross attn fields below...
            encoder_seq_lens=self.encoder_seq_lens,
            encoder_seq_lens_tensor=self.encoder_seq_lens_tensor,
            encoder_seq_start_loc=self.encoder_seq_start_loc,
            max_encoder_seq_len=self.max_encoder_seq_len,
            cross_slot_mapping=self.cross_slot_mapping,
            cross_block_tables=self.cross_block_tables)
        return self._cached_decode_metadata

    def advance_step(self,
                     model_input: "ModelInputForGPUWithSamplingMetadata",
                     sampled_token_ids: Optional[torch.Tensor],
                     block_size: int,
                     num_seqs: int,
                     num_queries: int,
                     turn_prefills_into_decodes: bool = False):
        """
        Update metadata in-place to advance one decode step.
        原地更新元数据以推进一个解码步骤

        Args:
            model_input: GPU模型输入
            sampled_token_ids: 采样的token ID
            block_size: 块大小
            num_seqs: 序列数量
            num_queries: 查询数量
            turn_prefills_into_decodes: 是否将预填充转换为解码
        """
        # When using cudagraph, the num_seqs is padded to the next captured
        # batch sized, but num_queries tracks the actual number of requests in
        # the batch. For --enforce-eager mode, num_seqs == num_queries
        # 当使用cudagraph时，num_seqs被填充到下一个捕获的批次大小，
        # 但num_queries跟踪批次中实际请求的数量
        # 对于--enforce-eager模式，num_seqs == num_queries
        if num_seqs != num_queries:
            assert num_seqs > num_queries
            assert self.use_cuda_graph

        if turn_prefills_into_decodes:
            # When Multi-Step is enabled with Chunked-Prefill, prefills and
            # decodes are scheduled together. In the first step, all the
            # prefills turn into decodes. This update reflects that
            # conversion.
            # 当启用多步时，预填充和解码一起调度
            # 在第一步中，所有预填充都转换为解码
            # 此更新反映了该转换
            assert self.num_decode_tokens + self.num_prefills == num_seqs
            self.num_decode_tokens += self.num_prefills
            self.num_prefills = 0
            self.num_prefill_tokens = 0
            self.max_prefill_seq_len = 0
            self.max_query_len = 1

            self.slot_mapping = self.slot_mapping[:num_seqs]
        else:
            assert self.seq_lens is not None
            assert self.max_decode_seq_len == max(self.seq_lens)

        assert self.num_prefills == 0
        assert self.num_prefill_tokens == 0
        assert self.num_decode_tokens == num_seqs
        assert self.slot_mapping.shape == (num_seqs, )

        assert self.seq_lens is not None
        assert len(self.seq_lens) == num_seqs
        assert self.seq_lens_tensor is not None
        assert self.seq_lens_tensor.shape == (num_seqs, )
        assert self.max_query_len == 1
        assert self.max_prefill_seq_len == 0

        assert self.query_start_loc is not None
        assert self.query_start_loc.shape == (num_queries + 1, )
        assert self.seq_start_loc is not None
        assert self.seq_start_loc.shape == (num_seqs + 1, )

        assert self.context_lens_tensor is not None
        assert self.context_lens_tensor.shape == (num_queries, )

        assert self.block_tables is not None
        assert self.block_tables.shape[0] == num_seqs

        # Update query lengths. Note that we update only queries and not seqs,
        # since tensors may be padded due to captured cuda graph batch size
        # 更新查询长度。注意我们只更新查询而不更新序列，
        for i in range(num_queries):
            self.seq_lens[i] += 1
        self.max_decode_seq_len = max(self.seq_lens)
        # 调用CUDA操作来推进步骤
        ops.advance_step_flashattn(num_seqs=num_seqs,
                                   num_queries=num_queries,
                                   block_size=block_size,
                                   input_tokens=model_input.input_tokens,  # 形状: (num_seqs,)
                                   sampled_token_ids=sampled_token_ids,  # 形状: (num_seqs,)
                                   input_positions=model_input.input_positions,  # 形状: (num_seqs,)
                                   seq_lens=self.seq_lens_tensor,  # 形状: (num_seqs,)
                                   slot_mapping=self.slot_mapping,  # 形状: (num_seqs,)
                                   block_tables=self.block_tables)  # 形状: (num_seqs, max_blocks_per_seq)


class FlashAttentionMetadataBuilder(
        AttentionMetadataBuilder[FlashAttentionMetadata]):
    """
    FlashAttention元数据构建器
    负责构建FlashAttention所需的元数据
    """
    def __init__(self, input_builder: "ModelInputForGPUBuilder"):
        """
        初始化FlashAttention元数据构建器
        Args:
            input_builder: 模型输入构建器
        """
        self.input_builder = input_builder
        self.runner = input_builder.runner
        self.sliding_window = input_builder.sliding_window  # 形状: (num_seqs,)
        self.block_size = input_builder.block_size

        # add_snapkv: 初始化SnapKV相关状态
        self.snapkv_enabled = False
        self.snapkv_compression_info = {}

    def prepare(self):
        """准备构建器状态"""
        self.slot_mapping: List[int] = [] # 槽映射列表
        self.prefill_seq_lens: List[int] = [] # 预填充序列长度列表
        self.context_lens: List[int] = [] # 上下文长度列表
        self.block_tables: List[List[int]] = [] # 块表列表
        self.curr_seq_lens: List[int] = [] # 当前序列长度列表
        # 多模态占位符映射
        self.multimodal_placeholder_maps: Dict[
            str,
            MultiModalPlaceholderMap] = defaultdict(MultiModalPlaceholderMap)
        self.num_prefills = 0 # 预填充数量
        self.num_prefill_tokens = 0 # 预填充token数量
        self.new_num_prefill_tokens = 0 # 预填充token数量
        self.num_decode_tokens = 0 # 解码token数量
        self.has_prefix_cache_hit = False # 是否命中前缀缓存

    def _add_seq_group(
            self, inter_data: "ModelInputForGPUBuilder.InterDataForSeqGroup",
            chunked_prefill_enabled: bool, prefix_cache_hit: bool):
        """Add a sequence group to the metadata. Specifically update/append
        1. context length.
        2. block table.
        3. slot mapping.
        向元数据添加序列组。具体更新/追加：
        1. 上下文长度
        2. 块表
        3. 槽映射

        Args:
            inter_data: 序列组的中间数据
            chunked_prefill_enabled: 是否启用分块预填充
            prefix_cache_hit: 是否有前缀缓存命中
        """
        is_prompt = inter_data.is_prompt # 是否为提示
        block_tables = inter_data.block_tables # 块表

        # 遍历序列组中的每个序列
        for (seq_id, token_len,new_token_len, seq_len, curr_seq_len, query_len, context_len,
             curr_sliding_window_block) in zip(
                 inter_data.seq_ids, [len(t) for t in inter_data.new_input_tokens],[len(t) for t in inter_data.input_tokens],
                 inter_data.orig_seq_lens, inter_data.seq_lens,
                 inter_data.query_lens, inter_data.context_lens,
                 inter_data.curr_sliding_window_blocks):
            self.context_lens.append(context_len)
            # print(seq_id, token_len,new_token_len, seq_len, curr_seq_len, query_len, context_len,
            #  curr_sliding_window_block)

            if is_prompt:
                mm_maps = inter_data.multi_modal_placeholder_maps
                if mm_maps:
                    for modality, placeholders in mm_maps.items():
                        self.multimodal_placeholder_maps[modality].extend(
                            placeholders)

                self.num_prefills += 1
                self.num_prefill_tokens += token_len
                self.new_num_prefill_tokens += new_token_len
                self.prefill_seq_lens.append(seq_len)
            else:
                self.num_decode_tokens += query_len
                self.curr_seq_lens.append(curr_seq_len)

            # Compute block table.
            # TODO(sang): Combine chunked prefill and prefix caching by
            # only allowing multiple of block_size chunk size.
            # NOTE: This only works for oooooooxxx style attention.
            # 计算块表
            # TODO(sang): 通过只允许block_size的倍数块大小来合并分块预填充和前缀缓存
            # 注意：这只适用于ooooooxxx样式的注意力
            block_table = []
            if prefix_cache_hit:
                # NOTE(woosuk): For flash-attn, the block table should
                # include the entries for the incoming prefill tokens.
                # 注意(woosuk): 对于flash-attn，块表应该包含传入预填充token的条目
                block_table = block_tables[seq_id]
            elif ((chunked_prefill_enabled or not is_prompt)
                  and block_tables is not None):
                if curr_sliding_window_block == 0:
                    block_table = block_tables[seq_id]
                else:
                    block_table = block_tables[seq_id][
                        -curr_sliding_window_block:]
            self.block_tables.append(block_table)

            # Compute slot mapping.
            # 计算槽映射
            is_profile_run = is_block_tables_empty(block_tables)
            start_idx = compute_slot_mapping_start_idx(is_prompt, query_len,
                                                       context_len,
                                                       self.sliding_window)
            # print(self.slot_mapping)
            compute_slot_mapping(is_profile_run, self.slot_mapping, seq_id,
                                 seq_len, context_len, start_idx,
                                 self.block_size, inter_data.block_tables)

    def _get_graph_runner_block_tables(
            self, num_seqs: int,
            block_tables: List[List[int]]) -> torch.Tensor:
        """
        获取图运行器的块表

        Args:
            num_seqs: 序列数量
            block_tables: 块表列表

        Returns:
            图块表tensor,形状: (num_seqs, max_blocks)
        """
        # The shape of graph_block_tables is
        # [max batch size, max context len // block size].
        # graph_block_tables的形状是[max batch size, max context len // block size]
        max_batch_size, max_blocks = self.runner.graph_block_tables.shape
        assert max_batch_size >= num_seqs

        graph_block_tables = self.runner.graph_block_tables[:num_seqs]
        for i, block_table in enumerate(block_tables):
            if block_table:
                num_blocks = len(block_table)
                if num_blocks <= max_blocks:
                    graph_block_tables[i, :num_blocks] = block_table
                else:
                    # It may be possible to have more blocks allocated due
                    # to lookahead slots of multi-step, however, they are
                    # not used anyway, so can be safely ignored.
                    # 由于多步的前瞻槽，可能分配了更多块，
                    # 但是它们不会被使用，所以可以安全地忽略
                    graph_block_tables[
                        i, :max_blocks] = block_table[:max_blocks]

        return torch.from_numpy(graph_block_tables).to(
            device=self.runner.device, non_blocking=True)

    def build(self, seq_lens: List[int], query_lens: List[int],
              cuda_graph_pad_size: int, batch_size: int,ori_seq_lens: List[int]):
        """Build attention metadata with on-device tensors.

        Args:
            seq_lens: The maybe padded sequence lengths of the input sequences.
            query_lens: The query lengths of the input sequences.
            cuda_graph_pad_size: The padding size for cuda graph.
                                 -1 if cuda graph is not used.
            batch_size: The maybe padded batch size.
        构建带有设备tensor的注意力元数据

        Args:
            seq_lens: 输入序列的可能填充序列长度
            query_lens: 输入序列的查询长度
            cuda_graph_pad_size: CUDA图的填充大小。-1表示不使用CUDA图
            batch_size: 可能填充的批次大小

        Returns:
            FlashAttentionMetadata: 构建的元数据对象
        """
        # 检查是否命中前缀缓存
        prefix_cache_hit = any([
            inter_data.prefix_cache_hit
            for inter_data in self.input_builder.inter_data_list
        ])
        # 遍历序列组
        for inter_data in self.input_builder.inter_data_list:
            self._add_seq_group(inter_data,
                                self.input_builder.chunked_prefill_enabled,
                                prefix_cache_hit)

        device = self.runner.device # 设备
        use_captured_graph = cuda_graph_pad_size != -1 # 是否使用捕获的图

        # 计算最大查询长度和解码查询长度
        max_query_len = max(query_lens)
        decode_query_lens = query_lens[self.num_prefills:] # 解码查询长度
        if len(decode_query_lens) > 0:
            max_decode_query_len = max(decode_query_lens) # 最大解码查询长度
        else:
            max_decode_query_len = 1 # 最大解码查询长度
        max_prefill_seq_len = max(self.prefill_seq_lens, default=0) # 最大预填充序列长度
        max_decode_seq_len = max(self.curr_seq_lens, default=0) # 最大解码序列长度
        num_decode_tokens = self.num_decode_tokens # 解码token数量
        query_start_loc = list(accumulate(query_lens, initial=0)) # 查询开始位置
        seq_start_loc = list(accumulate(seq_lens, initial=0)) # 序列开始位置

        num_seqs = len(seq_lens) # 序列数量
        if use_captured_graph:
            self.slot_mapping.extend([PAD_SLOT_ID] * cuda_graph_pad_size) # 槽映射
            self.block_tables.extend([] * cuda_graph_pad_size) # 块表
            num_decode_tokens = batch_size - self.num_prefill_tokens # 解码token数量
            block_tables = self._get_graph_runner_block_tables(
                num_seqs, self.block_tables) # 块表
        else:
            block_tables = make_tensor_with_pad(
                self.block_tables,
                pad=0,
                dtype=torch.int,
                device=device,
            )
        assert max_query_len > 0, ("query_lens: {}".format(query_lens))

        assert device is not None
        # 将列表转换为设备tensor
        # 上下文长度tensor,(batch_size,)
        context_lens_tensor = async_tensor_h2d(self.context_lens, torch.int,
                                               device, self.runner.pin_memory)
        # 序列长度tensor,(batch_size,)
        seq_lens_tensor = async_tensor_h2d(seq_lens, torch.int, device,
                                           self.runner.pin_memory)
        # 槽映射tensor,(num_tokens,)
        slot_mapping_tensor = async_tensor_h2d(self.slot_mapping, torch.long,
                                               device, self.runner.pin_memory)
        # 查询开始位置tensor,(batch_size + 1,)
        query_start_loc_tensor = async_tensor_h2d(query_start_loc, torch.int32,
                                                  device,
                                                  self.runner.pin_memory)
        # 序列开始位置tensor,(batch_size + 1,)
        seq_start_loc_tensor = async_tensor_h2d(seq_start_loc, torch.int32,
                                                device, self.runner.pin_memory)
        # 多模态占位符索引映射
        placeholder_index_maps = {
            modality: placeholder_map.index_map()
            for modality, placeholder_map in
            self.multimodal_placeholder_maps.items()
        }

        return FlashAttentionMetadata(
            num_prefills=self.num_prefills,
            slot_mapping=slot_mapping_tensor,
            num_prefill_tokens=self.num_prefill_tokens,
            new_num_prefill_tokens=self.new_num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            seq_lens=seq_lens,
            ori_seq_lens=ori_seq_lens,
            multi_modal_placeholder_index_maps=placeholder_index_maps,
            enable_kv_scales_calculation=True,
            seq_lens_tensor=seq_lens_tensor,
            max_query_len=max_query_len,
            max_decode_query_len=max_decode_query_len,
            max_prefill_seq_len=max_prefill_seq_len,
            max_decode_seq_len=max_decode_seq_len,
            query_start_loc=query_start_loc_tensor,
            seq_start_loc=seq_start_loc_tensor,
            context_lens_tensor=context_lens_tensor,
            block_tables=block_tables,
            use_cuda_graph=use_captured_graph,
        )


class FlashAttentionImpl(AttentionImpl):
    """
    If the input tensors contain prompt tokens, the layout is as follows:
    |<--------------- num_prefill_tokens ----------------->|	
    |<--prefill_0-->|<--prefill_1-->|...|<--prefill_N-1--->|

    Otherwise, the layout is as follows:	
    |<----------------- num_decode_tokens ------------------>|	
    |<--decode_0-->|..........|<--decode_M-1-->|<--padding-->|

    Generation tokens can contain padding when cuda-graph is used.
    Currently, prompt tokens don't contain any padding.

    The prompts might have different lengths, while the generation tokens
    always have length 1.

    If chunked prefill is enabled, prefill tokens and decode tokens can be
    batched together in a flattened 1D query.

    |<----- num_prefill_tokens ---->|<------- num_decode_tokens --------->|
    |<-prefill_0->|...|<-prefill_N-1->|<--decode_0-->|...|<--decode_M-1-->|

    Currently, cuda graph is disabled for chunked prefill, meaning there's no
    padding between prefill and decode tokens.
    FlashAttention实现类

    如果输入tensor包含提示token,布局如下:
    |<--------------- num_prefill_tokens ----------------->|
    |<--prefill_0-->|<--prefill_1-->|...|<--prefill_N-1--->|

    否则,布局如下:
    |<----------------- num_decode_tokens ------------------>|
    |<--decode_0-->|..........|<--decode_M-1-->|<--padding-->|

    生成token在使用cuda-graph时可能包含填充.
    目前,提示token不包含任何填充.

    提示可能有不同的长度,而生成token总是长度为1.

    如果启用分块预填充,预填充token和解码token可以在一个扁平的1D查询中一起批处理.

    |<----- num_prefill_tokens ---->|<------- num_decode_tokens --------->|
    |<-prefill_0->|...|<-prefill_N-1->|<--decode_0-->|...|<--decode_M-1-->|

    目前,分块预填充禁用cuda图,这意味着预填充和解码token之间没有填充.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: Optional[List[float]],
        sliding_window: Optional[int],
        kv_cache_dtype: str,
        blocksparse_params: Optional[Dict[str, Any]] = None,
        logits_soft_cap: Optional[float] = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: Optional[str] = None,
        use_irope: bool = False,
    ) -> None:
        """
        初始化FlashAttention实现

        Args:
            num_heads: 注意力头数量
            head_size: 头大小
            scale: 缩放因子
            num_kv_heads: KV头数量
            alibi_slopes: ALiBi斜率
            sliding_window: 滑动窗口大小
            kv_cache_dtype: KV缓存数据类型
            blocksparse_params: 块稀疏参数
            logits_soft_cap: logits软上限
            attn_type: 注意力类型
            kv_sharing_target_layer_name: KV共享目标层名称
            use_irope: 是否使用iRoPE
        """
        # 检查是否支持KV共享
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("KV sharing is not supported in V0.")
        # 检查是否支持块稀疏注意力
        if blocksparse_params is not None:
            raise ValueError(
                "FlashAttention does not support block-sparse attention.")
        # 检查是否使用iRoPE
        if use_irope:
            logger.warning(
                "Using irope in V0 is not supported yet, it will fall back "
                "to global attention for long context.")
        # 设置注意力头数量
        self.num_heads = num_heads
        # 设置头大小
        self.head_size = head_size
        # 设置缩放因子
        self.scale = float(scale)
        # 设置KV头数量
        self.num_kv_heads = num_kv_heads
        # 设置ALiBi斜率
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        self.sliding_window = ((sliding_window - 1,
                                0) if sliding_window is not None else (-1, -1))
        self.kv_cache_dtype = kv_cache_dtype
        self.vllm_flash_attn_version = get_flash_attn_version(
            requires_alibi=self.alibi_slopes is not None)
        if is_quantized_kv_cache(self.kv_cache_dtype) and (
                not self.kv_cache_dtype.startswith("fp8")
                or not flash_attn_supports_fp8()):
            raise NotImplementedError(
                f"FlashAttention does not support {self.kv_cache_dtype} "
                "kv-cache on this device "
                f"(FA supports fp8 = {flash_attn_supports_fp8()}).")
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        support_head_sizes = FlashAttentionBackend.get_supported_head_sizes()
        if head_size not in support_head_sizes:
            raise ValueError(
                f"Head size {head_size} is not supported by FlashAttention. "
                f"Supported head sizes are: {support_head_sizes}.")
        self.attn_type = attn_type

        # add_snapkv: 初始化SnapKV
        self.snapkv_operator = None
        self.snapkv_cache = SnapKVCache()

    # add_snapkv: 设置SnapKV配置
    def set_snapkv_config(self, snapkv_config: Optional[SnapKVConfig]):
        """设置SnapKV配置"""
        if snapkv_config and snapkv_config.enable:
            self.snapkv_operator = SnapKVOperator(
                window_size=snapkv_config.window_size,
                max_capacity_prompt=snapkv_config.max_capacity_prompt,
                kernel_size=snapkv_config.kernel_size,
                pooling_method=snapkv_config.pooling_method
            )
            logger.info(f"FlashAttention SnapKV enabled: {snapkv_config}")

    # add_snapkv: SnapKV压缩实现
    def _apply_snapkv_compression(
        self,
        query: torch.Tensor,  # 形状: [num_tokens, num_heads, head_size] - 查询张量
        key: torch.Tensor,    # 形状: [num_tokens, num_kv_heads, head_size] - 键张量
        value: torch.Tensor,  # 形状: [num_tokens, num_kv_heads, head_size] - 值张量
        attn_metadata: FlashAttentionMetadata  # 注意力元数据对象
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, FlashAttentionMetadata]:
        """应用SnapKV压缩并更新attention metadata
        
        Args:
            query: 查询张量，包含所有序列的查询向量
            key: 键张量，包含所有序列的键向量
            value: 值张量，包含所有序列的值向量
            attn_metadata: 注意力元数据，包含序列长度等信息
            
        Returns:
            Tuple[压缩后的query, 压缩后的key, 压缩后的value, 更新后的metadata]
        """
        
        # 获取prefill metadata（预填充阶段的元数据）
        prefill_meta = attn_metadata.prefill_metadata
        if prefill_meta is None or prefill_meta.seq_lens is None:
            # 如果没有预填充元数据或序列长度信息，直接返回原始数据
            return query, key, value, attn_metadata
        
        # 准备压缩 - 初始化存储压缩结果的列表
        compressed_queries = []  # 存储压缩后的查询张量列表
        compressed_keys = []     # 存储压缩后的键张量列表
        compressed_values = []   # 存储压缩后的值张量列表
        compression_info = {}    # 存储压缩信息的字典，key为序列索引，value为压缩详情
        
        # 计算每个序列的起始位置
        # seq_start_positions[i] 表示第i个序列在扁平化tensor中的起始位置
        seq_start_positions = [0]  # 第一个序列从位置0开始
        for seq_len in prefill_meta.ori_seq_lens:
            # 每个序列的起始位置 = 前一个序列的起始位置 + 前一个序列的长度
            seq_start_positions.append(seq_start_positions[-1] + seq_len)
        
        # 对每个序列进行压缩处理
        # print('*')
        # print(prefill_meta.seq_lens)
        for i, seq_len in enumerate(prefill_meta.ori_seq_lens):
            # 计算当前序列在扁平化tensor中的位置范围
            start_pos = seq_start_positions[i]  # 当前序列的起始位置
            end_pos = seq_start_positions[i + 1]  # 当前序列的结束位置
            
            if self.snapkv_operator.should_compress(seq_len):
                # 如果序列长度满足压缩条件，执行压缩
                
                # 提取当前序列的QKV张量
                # seq_q 形状: [seq_len, num_heads, head_size] - 当前序列的查询向量
                seq_q = query[start_pos:end_pos]
                # seq_k 形状: [seq_len, num_kv_heads, head_size] - 当前序列的键向量
                seq_k = key[start_pos:end_pos]
                # seq_v 形状: [seq_len, num_kv_heads, head_size] - 当前序列的值向量
                seq_v = value[start_pos:end_pos]
                
                # reshape为SnapKV期望的格式进行压缩
                # batch_q 形状: [1, num_heads, seq_len, head_size] - 添加batch维度并调整维度顺序
                batch_q = seq_q.unsqueeze(0).transpose(1, 2)
                # batch_k 形状: [1, num_kv_heads, seq_len, head_size] - 添加batch维度并调整维度顺序
                batch_k = seq_k.unsqueeze(0).transpose(1, 2)
                # batch_v 形状: [1, num_kv_heads, seq_len, head_size] - 添加batch维度并调整维度顺序
                batch_v = seq_v.unsqueeze(0).transpose(1, 2)
                
                # 处理分组查询注意力：如果需要，扩展KV heads以匹配query heads
                if self.num_kv_heads < self.num_heads:
                    # 计算重复因子：需要将KV heads重复多少次才能匹配query heads
                    repeat_factor = self.num_heads // self.num_kv_heads
                    # 扩展batch_k：形状从[1, num_kv_heads, seq_len, head_size]变为[1, num_heads, seq_len, head_size]
                    batch_k = batch_k.repeat(1, repeat_factor, 1, 1)
                    # 扩展batch_v：形状从[1, num_kv_heads, seq_len, head_size]变为[1, num_heads, seq_len, head_size]
                    batch_v = batch_v.repeat(1, repeat_factor, 1, 1)
                
                # 执行SnapKV压缩
                # comp_k 形状: [1, num_heads, compressed_len, head_size] - 压缩后的键张量
                # comp_v 形状: [1, num_heads, compressed_len, head_size] - 压缩后的值张量
                # indices 形状: [1, num_heads, compressed_len] - 选择的token索引
                comp_k, comp_v, indices = self.snapkv_operator.compress_kv(
                    batch_q, batch_k, batch_v, seq_len
                )
                
                # 恢复KV heads：如果之前扩展了KV heads，现在需要恢复到原始数量
                if self.num_kv_heads < self.num_heads:
                    # 只保留每repeat_factor个head中的第一个，恢复到原始KV heads数量
                    # comp_k 形状: [1, num_kv_heads, compressed_len, head_size]
                    comp_k = comp_k[:, ::repeat_factor, :, :]
                    # comp_v 形状: [1, num_kv_heads, compressed_len, head_size]
                    comp_v = comp_v[:, ::repeat_factor, :, :]
                
                # 转回vLLM期望的格式
                compressed_len = comp_k.shape[2]  # 压缩后的序列长度
                #压缩之后，q保持不变，k,v的维度不变，但是长度变短了
                # comp_q 形状: [seq_len, num_heads, head_size] - 移除batch维度并调整维度顺序
                comp_q = batch_q.squeeze(0).transpose(0, 1)
                # comp_k 形状: [compressed_len, num_kv_heads, head_size] - 移除batch维度并调整维度顺序
                comp_k = comp_k.squeeze(0).transpose(0, 1)
                # comp_v 形状: [compressed_len, num_kv_heads, head_size] - 移除batch维度并调整维度顺序
                comp_v = comp_v.squeeze(0).transpose(0, 1)
                
                # 将压缩后的张量添加到结果列表中
                compressed_queries.append(comp_q)
                compressed_keys.append(comp_k)
                compressed_values.append(comp_v)
                
                # 记录压缩信息，用于后续更新metadata
                compression_info[i] = {
                    'original_len': seq_len,      # 原始序列长度
                    'compressed_len': compressed_len,  # 压缩后的序列长度
                    'indices': indices            # 选择的token索引
                }
            else:
                # 如果序列长度不满足压缩条件，保持原始数据不变
                compressed_queries.append(query[start_pos:end_pos])
                compressed_keys.append(key[start_pos:end_pos])
                compressed_values.append(value[start_pos:end_pos])
        
        if not compression_info:
            # 如果没有发生任何压缩，直接返回原始数据
            return query, key, value, attn_metadata
        
        # 合并所有压缩后的tensors
        # new_query 形状: [total_compressed_tokens, num_heads, head_size] - 所有压缩后的查询向量
        new_query = torch.cat(compressed_queries, dim=0)
        # new_key 形状: [total_compressed_tokens, num_kv_heads, head_size] - 所有压缩后的键向量
        new_key = torch.cat(compressed_keys, dim=0)
        # new_value 形状: [total_compressed_tokens, num_kv_heads, head_size] - 所有压缩后的值向量
        new_value = torch.cat(compressed_values, dim=0)

        return new_query, new_key, new_value
    
    # add_snapkv: 创建压缩后的metadata
    # add_snapkv: 创建压缩后的metadata
    def _create_compressed_metadata(
        self,
        orig_metadata: FlashAttentionMetadata,
        compression_info: Dict[int, Dict],
        orig_seq_lens: List[int]
    ) -> FlashAttentionMetadata:
        """创建压缩后的新metadata
        
        Args:
            orig_metadata: 原始注意力元数据
            compression_info: 压缩信息字典，key为序列索引，value为压缩详情
            orig_seq_lens: 原始序列长度列表
            
        Returns:
            压缩后的新metadata对象
        """
        
        # 计算新的序列长度
        new_seq_lens = []
        for i, orig_len in enumerate(orig_seq_lens):
            if i in compression_info:
                new_seq_lens.append(compression_info[i]['compressed_len'])
            else:
                new_seq_lens.append(orig_len)
        
        # 计算新的累积位置
        new_seq_start_loc = [0]
        for seq_len in new_seq_lens:
            new_seq_start_loc.append(new_seq_start_loc[-1] + seq_len)
        
        # 计算新的总token数
        new_num_prefill_tokens = sum(new_seq_lens)
        
        # 创建新的slot mapping - 这是关键部分
        # 创建新的slot mapping - 保持物理分配的一致性
        new_slot_mapping = []
        current_token_idx = 0
        
        for i, (orig_len, new_len) in enumerate(zip(orig_seq_lens, new_seq_lens)):
            if i in compression_info:
                # 对于压缩的序列，使用原始slot mapping中的前new_len个
                start = sum(orig_seq_lens[:i])
                end = start + new_len  # 只取压缩后的长度
                if orig_metadata.slot_mapping is not None:
                    new_slot_mapping.extend(orig_metadata.slot_mapping[start:end].tolist())
                else:
                    # 如果没有原始slot mapping，创建连续的slot
                    seq_slots = list(range(current_token_idx, current_token_idx + new_len))
                    new_slot_mapping.extend(seq_slots)
            else:
                # 对于未压缩的序列，保持原有的slot mapping
                start = sum(orig_seq_lens[:i])
                end = start + orig_len
                if orig_metadata.slot_mapping is not None:
                    new_slot_mapping.extend(orig_metadata.slot_mapping[start:end].tolist())
                else:
                    seq_slots = list(range(current_token_idx, current_token_idx + orig_len))
                    new_slot_mapping.extend(seq_slots)
            
            current_token_idx += new_len
        
        # 确保slot mapping长度与新的token数量匹配
        assert len(new_slot_mapping) == new_num_prefill_tokens, (
            f"Slot mapping length {len(new_slot_mapping)} != "
            f"new token count {new_num_prefill_tokens}"
        )
        
        # 计算新的query_start_loc（与seq_start_loc相同，因为都是prefill）
        new_query_start_loc = new_seq_start_loc.copy()
        
        # 计算新的context_lens_tensor（预填充阶段通常为0）
        new_context_lens = [0] * len(new_seq_lens)
        
        # 创建新的metadata
        new_metadata = FlashAttentionMetadata(
            # 基本计数信息
            num_prefills=orig_metadata.num_prefills,
            num_prefill_tokens=new_num_prefill_tokens,
            num_decode_tokens=orig_metadata.num_decode_tokens,
            
            # Slot mapping - 重新计算的slot映射
            slot_mapping=torch.tensor(new_slot_mapping, 
                                    device=orig_metadata.slot_mapping.device,
                                    dtype=orig_metadata.slot_mapping.dtype) if orig_metadata.slot_mapping is not None else None,
            
            # 多模态相关（保持不变）
            multi_modal_placeholder_index_maps=orig_metadata.multi_modal_placeholder_index_maps,
            enable_kv_scales_calculation=orig_metadata.enable_kv_scales_calculation,
            
            # 序列长度信息
            seq_lens=new_seq_lens,
            seq_lens_tensor=torch.tensor(new_seq_lens, 
                                    dtype=torch.int32, 
                                    device=orig_metadata.seq_lens_tensor.device),
            
            # 最大长度信息
            max_prefill_seq_len=max(new_seq_lens) if new_seq_lens else 0,
            max_decode_seq_len=orig_metadata.max_decode_seq_len,
            max_query_len=max(new_seq_lens) if new_seq_lens else None,
            max_decode_query_len=orig_metadata.max_decode_query_len,
            
            # 累积位置信息
            query_start_loc=torch.tensor(new_query_start_loc, 
                                    dtype=torch.int32, 
                                    device=orig_metadata.query_start_loc.device) if orig_metadata.query_start_loc is not None else None,
            seq_start_loc=torch.tensor(new_seq_start_loc, 
                                    dtype=torch.int32, 
                                    device=orig_metadata.seq_start_loc.device) if orig_metadata.seq_start_loc is not None else None,
            
            # 上下文长度信息
            context_lens_tensor=torch.tensor(new_context_lens, 
                                        dtype=torch.int32, 
                                        device=orig_metadata.context_lens_tensor.device) if orig_metadata.context_lens_tensor is not None else None,
            
            # 块表信息（暂时保持不变，后续由block manager更新）
            block_tables=orig_metadata.block_tables,
            use_cuda_graph=orig_metadata.use_cuda_graph,
            
            # 编码器相关字段（保持不变）
            encoder_seq_lens=orig_metadata.encoder_seq_lens,
            encoder_seq_lens_tensor=orig_metadata.encoder_seq_lens_tensor,
            encoder_seq_start_loc=orig_metadata.encoder_seq_start_loc,
            max_encoder_seq_len=orig_metadata.max_encoder_seq_len,
            num_encoder_tokens=orig_metadata.num_encoder_tokens,
            cross_slot_mapping=orig_metadata.cross_slot_mapping,
            cross_block_tables=orig_metadata.cross_block_tables,
            
            # SnapKV相关字段
            snapkv_enabled=True,
            snapkv_compression_info=compression_info,
        )
        
        return new_metadata

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with FlashAttention.

        Args:
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            output: shape = [num_tokens, num_heads, head_size]
            kv_cache = [2, num_blocks, block_size, num_kv_heads, head_size]
                NOTE: kv_cache will be an empty tensor with shape [0]
                for profiling run.
            attn_metadata: Metadata for attention.
        NOTE: It in-place updates the output tensor.
        NOTE: FP8 quantization, flash-attn expect the size of
              {q,k,v}_descale to be (num_sequences, num_kv_heads).
              We use torch's .expand() to avoid duplicating values
        FlashAttention的前向传播

        Args:
            query: 查询tensor,形状: [num_tokens, num_heads, head_size]
            key: 键tensor,形状: [num_tokens, num_kv_heads, head_size]
            value: 值tensor,形状: [num_tokens, num_kv_heads, head_size]
            kv_cache: KV缓存,形状: [2, num_blocks, block_size, num_kv_heads, head_size]
                     注意:对于分析运行,kv_cache将是形状为[0]的空tensor
            attn_metadata: 注意力元数据
            output: 输出tensor,形状: [num_tokens, num_heads, head_size]
            output_scale: 输出缩放因子

        Returns:
            输出tensor,形状: [num_tokens, num_heads, head_size]

        注意:它原地更新输出tensor
        注意:FP8量化时,flash-attn期望{q,k,v}_descale的大小为(num_sequences, num_kv_heads)
             我们使用torch的.expand()来避免重复值
        """
        
        # add_snapkv: 在prefill阶段检查并应用压缩
        ori_attn_metadata = None
        if (self.snapkv_operator and 
            attn_metadata.num_prefills > 0 and
            kv_cache.numel() > 0):  # 添加这个条件，profile_run时kv_cache为空
      
            # 执行压缩并更新metadata
            ori_attn_metadata = attn_metadata
            _, key, value = self._apply_snapkv_compression(
                query, key, value, attn_metadata
            )
        # print(query.shape,key.shape,value.shape)
        assert output is not None, "Output tensor must be provided."
        # print(attn_metadata.prefill_metadata.seq_lens)
        if output_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not yet supported"
                " for FlashAttentionImpl")

        # NOTE(woosuk): FlashAttention2 does not support FP8 KV cache.
        if not flash_attn_supports_fp8() or output.dtype != torch.bfloat16:
            assert (
                layer._k_scale_float == 1.0 and layer._v_scale_float == 1.0), (
                    "key/v_scale is only supported in FlashAttention 3 with "
                    "base dtype bfloat16")

        attn_type = self.attn_type
        if (attn_type == AttentionType.ENCODER
                and (not attn_metadata.is_all_encoder_attn_metadata_set)):
            raise AttributeError("Encoder attention requires setting "
                                 "encoder metadata attributes.")
        elif (attn_type == AttentionType.ENCODER_DECODER
              and (not attn_metadata.is_all_cross_attn_metadata_set)):
            raise AttributeError("Encoder/decoder cross-attention "
                                 "requires setting cross-attention "
                                 "metadata attributes.")

        kv_cache_dtype: str = self.kv_cache_dtype
        softmax_scale: float = self.scale
        window_size = self.sliding_window
        alibi_slopes: Optional[torch.Tensor] = self.alibi_slopes
        logits_soft_cap: Optional[float] = self.logits_soft_cap
        fp8_attention = kv_cache_dtype.startswith("fp8")

        if fp8_attention and not flash_attn_supports_fp8():
            raise NotImplementedError(
                "FlashAttention does not support FP8 kv-cache on this device.")

        if kv_cache.numel() > 0:
            key_cache = kv_cache[0] # 形状: [num_blocks, block_size, num_kv_heads, head_size]
            value_cache = kv_cache[1] # 形状: [num_blocks, block_size, num_kv_heads, head_size]
            # We skip updating the KV cache under two conditions:
            #  a. When the Attention Type is ENCODER. In this phase, we compute
            #     only the encoder attention without updating the cache.
            #  b. When both Key and Value are None. This occurs during
            #     cross-attention computation in the decoding phase, where the
            #     KV cache is already populated with the cross-attention
            #     tensor. Thus, we skip cache updates during this time.
             # 在两种条件下我们跳过更新KV缓存：
            #  a. 当注意力类型是ENCODER时。在此阶段，我们只计算编码器注意力而不更新缓存
            #  b. 当Key和Value都为None时。这发生在解码阶段的交叉注意力计算期间，
            #     此时KV缓存已经用交叉注意力tensor填充。因此，我们在此期间跳过缓存更新
            if (attn_type != AttentionType.ENCODER) and (key is not None) and (
                    value is not None):
                if attn_type == AttentionType.ENCODER_DECODER:
                    # Update cross-attention KV cache (prefill-only)
                    # 更新交叉注意力KV缓存（仅预填充）
                    updated_slot_mapping = attn_metadata.cross_slot_mapping
                else:
                    # Update self-attention KV cache (prefill/decode)
                    # 更新自注意力KV缓存（预填充/解码）
                    updated_slot_mapping = attn_metadata.slot_mapping

                # Reshape the input keys and values and store them in the cache.
                # If kv_cache is not provided, the new key and value tensors are
                # not cached. This happens during the initial memory
                # profiling run.
                # 重塑输入键和值并将它们存储在缓存中
                # 如果没有提供kv_cache，新的key和value tensor不会被缓存
                # 这发生在初始内存分析运行期间
                torch.ops._C_cache_ops.reshape_and_cache_flash(
                    key,
                    value,
                    kv_cache[0],
                    kv_cache[1],
                    updated_slot_mapping.flatten(),  # type: ignore[union-attr]
                    kv_cache_dtype,
                    layer._k_scale,
                    layer._v_scale,
                )

                if fp8_attention:
                    kv_cache = kv_cache.view(torch.float8_e4m3fn)
                    key_cache = key_cache.view(torch.float8_e4m3fn)
                    value_cache = value_cache.view(torch.float8_e4m3fn)

        if fp8_attention:
            num_tokens, num_heads, head_size = query.shape
            query, _ = ops.scaled_fp8_quant(
                query.reshape(
                    (num_tokens, num_heads * head_size)).contiguous(),
                layer._q_scale)
            query = query.reshape((num_tokens, num_heads, head_size))

        # 获取预填充和解码的查询和KV token数量
        # 预填充查询token数量,预填充KV token数量,解码查询token数量
        if ori_attn_metadata is not None:

            (num_prefill_query_tokens, num_prefill_kv_tokens,
            num_decode_query_tokens) = \
                get_num_prefill_decode_query_kv_tokens(ori_attn_metadata,attn_metadata, attn_type)
        # 分离解码查询和输出
        else:
            (num_prefill_query_tokens, num_prefill_kv_tokens,
            num_decode_query_tokens) = \
                get_num_prefill_decode_query_kv_tokens(attn_metadata,attn_metadata, attn_type)

        # torch.Size([26, 32, 64]) torch.Size([16, 8, 64]) torch.Size([16, 8, 64])
        # or:  torch.Size([26, 32, 64]) torch.Size([26, 8, 64]) torch.Size([26, 8, 64])
        decode_query = query[num_prefill_query_tokens:] # 形状: [num_decode_query_tokens, num_heads, head_size]
        decode_output = output[num_prefill_query_tokens:] # 形状: [num_decode_query_tokens, num_heads, head_size]
        # QKV for prefill.
        # print(num_prefill_query_tokens,num_prefill_kv_tokens,num_decode_query_tokens,decode_query.shape)
        query = query[:num_prefill_query_tokens] # 形状: [num_prefill_query_tokens, num_heads, head_size]
        prefill_output = output[:num_prefill_query_tokens] # 形状: [num_prefill_query_tokens, num_heads, head_size]
        # print(decode_query.shape[0],attn_metadata)
        assert query.shape[0] == num_prefill_query_tokens
        assert decode_query.shape[0] == num_decode_query_tokens

        if prefill_meta := attn_metadata.prefill_metadata:
            # Prompt run.
            if (kv_cache.numel() == 0 or prefill_meta.block_tables is None
                    or prefill_meta.block_tables.numel() == 0):
                # normal attention
                # When block_tables are not filled, it means q and k are the
                # prompt, and they have the same length.
                # 普通注意力
                # 当block_tables未填充时，意味着q和k是提示，它们具有相同的长度
                q_seq_start_loc, q_seq_len, k_seq_start_loc, k_seq_len = \
                    _get_query_key_seq_metadata(prefill_meta, True, attn_type)

                key = key[:num_prefill_kv_tokens] # 形状: [num_prefill_kv_tokens, num_kv_heads, head_size]
                value = value[:num_prefill_kv_tokens] # 形状: [num_prefill_kv_tokens, num_kv_heads, head_size]

                # 量化
                if fp8_attention:
                    num_kv_tokens, num_kv_heads, head_size = key.shape

                    key, _ = ops.scaled_fp8_quant(
                        key.reshape((num_kv_tokens,
                                     num_kv_heads * head_size)).contiguous(),
                        layer._k_scale)
                    key = key.reshape((num_kv_tokens, num_kv_heads, head_size))

                    value, _ = ops.scaled_fp8_quant(
                        value.reshape((num_kv_tokens,
                                       num_kv_heads * head_size)).contiguous(),
                        layer._v_scale)
                    value = value.reshape(
                        (num_kv_tokens, num_kv_heads, head_size))
                # 计算反缩放形状，用于FP8量化
                descale_shape = (q_seq_start_loc.shape[0] - 1, key.shape[1])
                # 调用flash_attn_varlen_func函数,计算注意力
                flash_attn_varlen_func(
                    q=query,
                    k=key,
                    v=value,
                    cu_seqlens_q=q_seq_start_loc,
                    cu_seqlens_k=k_seq_start_loc,
                    max_seqlen_q=q_seq_len,
                    max_seqlen_k=k_seq_len,
                    softmax_scale=softmax_scale,
                    causal=_get_causal_option(attn_type),
                    window_size=window_size,
                    alibi_slopes=alibi_slopes,
                    softcap=logits_soft_cap,
                    out=prefill_output,
                    fa_version=self.vllm_flash_attn_version,
                    q_descale=layer._q_scale.expand(descale_shape),
                    k_descale=layer._k_scale.expand(descale_shape),
                    v_descale=layer._v_scale.expand(descale_shape),
                )
            else:
                # prefix-enabled attention
                assert attn_type == AttentionType.DECODER, (
                    "Only decoder-only models support prefix caching")
                assert prefill_meta.seq_lens is not None
                assert prefill_meta.query_start_loc is not None
                max_seq_len = max(prefill_meta.seq_lens)
                descale_shape = (prefill_meta.query_start_loc.shape[0] - 1,
                                 key.shape[1])
                # 使用KV缓存进行前缀注意力计算
                flash_attn_varlen_func(  # noqa
                    q=query,
                    k=key_cache,
                    v=value_cache,
                    cu_seqlens_q=prefill_meta.query_start_loc,
                    max_seqlen_q=prefill_meta.max_query_len,
                    seqused_k=prefill_meta.seq_lens_tensor,
                    max_seqlen_k=max_seq_len,
                    softmax_scale=softmax_scale,
                    causal=True,
                    window_size=window_size,
                    alibi_slopes=alibi_slopes,
                    block_table=prefill_meta.block_tables,
                    softcap=logits_soft_cap,
                    out=prefill_output,
                    fa_version=self.vllm_flash_attn_version,
                    q_descale=layer._q_scale.expand(descale_shape),
                    k_descale=layer._k_scale.expand(descale_shape),
                    v_descale=layer._v_scale.expand(descale_shape),
                )

        if decode_meta := attn_metadata.decode_metadata:
            # Decoding run.
            # Use flash_attn_varlen_func kernel for speculative decoding
            # because different queries might have different lengths.

            assert decode_meta.max_decode_query_len is not None
            # use only for actual varlen decoding
            if decode_meta.max_decode_query_len > 1:
                assert attn_type == AttentionType.DECODER, (
                    "Only decoder-only models support max_decode_query_len > 1"
                )
                assert decode_meta.query_start_loc is not None
                descale_shape = (decode_meta.query_start_loc.shape[0] - 1,
                                 key.shape[1])
                flash_attn_varlen_func(
                    q=decode_query,
                    k=key_cache,
                    v=value_cache,
                    cu_seqlens_q=decode_meta.query_start_loc,
                    max_seqlen_q=decode_meta.max_decode_query_len,
                    seqused_k=decode_meta.seq_lens_tensor,
                    max_seqlen_k=decode_meta.max_decode_seq_len,
                    softmax_scale=softmax_scale,
                    causal=True,
                    window_size=window_size,
                    alibi_slopes=alibi_slopes,
                    softcap=logits_soft_cap,
                    block_table=decode_meta.block_tables,
                    out=decode_output,
                    fa_version=self.vllm_flash_attn_version,
                    q_descale=layer._q_scale.expand(descale_shape),
                    k_descale=layer._k_scale.expand(descale_shape),
                    v_descale=layer._v_scale.expand(descale_shape),
                )
            else:
                # Use flash_attn_with_kvcache for normal decoding.
                (
                    seq_lens_arg,
                    _,
                    block_tables_arg,
                ) = get_seq_len_block_table_args(decode_meta, False, attn_type)
                descale_shape = (seq_lens_arg.shape[0], key_cache.shape[-2])
                flash_attn_with_kvcache(
                    q=decode_query.unsqueeze(1),
                    k_cache=key_cache,
                    v_cache=value_cache,
                    block_table=block_tables_arg,
                    cache_seqlens=seq_lens_arg,
                    softmax_scale=softmax_scale,
                    causal=True,
                    window_size=window_size,
                    alibi_slopes=alibi_slopes,
                    softcap=logits_soft_cap,
                    out=decode_output.unsqueeze(1),
                    fa_version=self.vllm_flash_attn_version,
                    q_descale=layer._q_scale.expand(descale_shape),
                    k_descale=layer._k_scale.expand(descale_shape),
                    v_descale=layer._v_scale.expand(descale_shape),
                )
        return output


def _get_query_key_seq_metadata(
    attn_metadata,
    is_prompt: bool,
    attn_type: str,
) -> tuple:
    """
    Returns sequence metadata for key and query based on the specified 
    attention type and whether input is a prompt.

    This function computes the starting locations and maximum sequence lengths 
    for key and query sequences for different attention types.

    Args:
        attn_metadata: The attention metadata object
        is_prompt (bool): A flag indicating if the input is a prompt
        attn_type (AttentionType): The type of attention being used.

    Returns:
        tuple: A tuple containing four integers:
            - Starting location for the query sequence.
            - Maximum sequence length for the query sequence.
            - Starting location for the key sequence.
            - Maximum sequence length for the key sequence.

    Raises:
        AttributeError: If an invalid attention type is provided.
    根据指定的注意力类型和输入是否为提示返回键和查询的序列元数据

    此函数计算不同注意力类型的键和查询序列的起始位置和最大序列长度

    Args:
        attn_metadata: 注意力元数据对象
        is_prompt (bool): 指示输入是否为提示的标志
        attn_type (AttentionType): 使用的注意力类型

    Returns:
        tuple: 包含四个整数的元组：
            - 查询序列的起始位置
            - 查询序列的最大序列长度
            - 键序列的起始位置
            - 键序列的最大序列长度

    Raises:
        AttributeError: 如果提供了无效的注意力类型
    """
    if attn_type == AttentionType.DECODER:
        # Decoder self-attention
        # Choose max_seq_len based on whether we are in prompt_run
        if is_prompt:
            max_seq_len = attn_metadata.max_prefill_seq_len
        else:
            max_seq_len = attn_metadata.max_decode_seq_len
        return (attn_metadata.seq_start_loc, max_seq_len,
                attn_metadata.seq_start_loc, max_seq_len)

    elif attn_type == AttentionType.ENCODER_DECODER:
        # This is cross attention between the where the key
        # is the precomputed encoder attention and query
        # is the input sequence.
        # Choose query max length based on whether it is prompt
        # or not.
        if is_prompt:
            max_seq_len = attn_metadata.max_prefill_seq_len
        else:
            max_seq_len = attn_metadata.max_decode_seq_len
        return (attn_metadata.seq_start_loc, max_seq_len,
                attn_metadata.encoder_seq_start_loc,
                attn_metadata.max_encoder_seq_len)
    elif attn_type == AttentionType.ENCODER:
        # For encoder attention both the query and the key are same i.e the
        # encoder sequence.
        return (attn_metadata.encoder_seq_start_loc,
                attn_metadata.max_encoder_seq_len,
                attn_metadata.encoder_seq_start_loc,
                attn_metadata.max_encoder_seq_len)
    elif attn_type == AttentionType.ENCODER_ONLY:
        assert is_prompt, "Should not have decode for encoder only model."
        return (attn_metadata.seq_start_loc, attn_metadata.max_prefill_seq_len,
                attn_metadata.seq_start_loc, attn_metadata.max_prefill_seq_len)
    else:
        raise AttributeError(f"Invalid attention type {str(attn_type)}")


def _get_causal_option(attn_type: str) -> bool:
    """
    Determine whether the given attention type is suitable for causal 
    attention mechanisms.

    Args:
        attn_type (AttentionType): The type of attention being evaluated

    Returns:
        bool: Returns `True` if the attention type is suitable for causal 
        attention (i.e., not encoder, encoder-only, or encoder-decoder), 
        otherwise returns `False`.
    """
    return not (attn_type == AttentionType.ENCODER
                or attn_type == AttentionType.ENCODER_ONLY
                or attn_type == AttentionType.ENCODER_DECODER)
