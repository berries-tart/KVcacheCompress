# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CacheEngine class for managing the KV cache."""
from typing import List

import torch

from vllm.attention import get_attn_backend
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig
from vllm.logger import init_logger
from vllm.utils import (STR_DTYPE_TO_TORCH_DTYPE, LayerBlockType,
                        get_dtype_size, is_pin_memory_available)

logger = init_logger(__name__)


class CacheEngine:
    """Manages the KV cache.

    This class is responsible for initializing and managing the GPU and CPU KV
    caches. It also provides methods for performing KV cache operations, such
    as swapping and copying.
    管理KV缓存,初始化GPU和CPU KV缓存,并提供KV缓存操作,如交换和复制。
    """

    def __init__(
        self,
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        device_config: DeviceConfig,
    ) -> None:
        self.cache_config = cache_config    # 缓存配置
        self.model_config = model_config    # 模型配置
        self.parallel_config = parallel_config # 并行配置
        self.device_config = device_config    # 设备配置

        self.head_size = model_config.get_head_size() # 获取头大小
        # Models like Jamba, have mixed typed layers, E.g Mamba
        # 获取注意力层数
        self.num_attention_layers = model_config.get_num_layers_by_block_type(
            parallel_config, LayerBlockType.attention)
        self.num_kv_heads = model_config.get_num_kv_heads(parallel_config) # 获取kv头数

        self.block_size = cache_config.block_size # 获取块大小
        self.num_gpu_blocks = cache_config.num_gpu_blocks # 获取gpu块数
        if self.num_gpu_blocks:
            self.num_gpu_blocks //= parallel_config.pipeline_parallel_size
        self.num_cpu_blocks = cache_config.num_cpu_blocks # 获取cpu块数
        if self.num_cpu_blocks:
            self.num_cpu_blocks //= parallel_config.pipeline_parallel_size

        if cache_config.cache_dtype == "auto":
            self.dtype = model_config.dtype # 获取数据类型
        else:
            self.dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype] # 获取数据类型

        # Get attention backend.
        # 获取注意力后端
        self.attn_backend = get_attn_backend(self.head_size,
                                             model_config.dtype,
                                             cache_config.cache_dtype,
                                             self.block_size,
                                             model_config.is_attention_free, # 是否是注意力自由模型
                                             use_mla=model_config.use_mla) # 是否使用mla

        # Initialize the cache.
        # 初始化kvcache
        self.gpu_cache = self._allocate_kv_cache(
            self.num_gpu_blocks, self.device_config.device_type) # 分配gpu缓存
        self.cpu_cache = self._allocate_kv_cache(self.num_cpu_blocks, "cpu") # 分配cpu缓存

    def _allocate_kv_cache(
        self,
        num_blocks: int,    # 块数
        device: str,  # 目标设备("cuda"或"cpu")
    ) -> List[torch.Tensor]:
        """Allocates KV cache on the specified device.
        在指定设备上分配KV缓存。
        """
        # 获取kvcache形状
        kv_cache_generic_shape = self.attn_backend.get_kv_cache_shape(
            num_blocks, self.block_size, self.num_kv_heads, self.head_size)
        # 如果是CPU设备且支持pin memory，则使用
        pin_memory = is_pin_memory_available() if device == "cpu" else False
        kv_cache: List[torch.Tensor] = []
        try:
            kv_cache_stride_order = self.attn_backend.get_kv_cache_stride_order(
            )
        except (AttributeError, NotImplementedError):
            kv_cache_stride_order = tuple(range(len(kv_cache_generic_shape)))

        # The allocation respects the backend-defined stride order to ensure
        # the semantic remains consistent for each backend. We first obtain the
        # generic kv cache shape and then permute it according to the stride
        # order which could result in a non-contiguous tensor.
        # 根据步幅顺序调整分配形状(可能导致非连续张量)
        kv_cache_allocation_shape = tuple(kv_cache_generic_shape[i]
                                          for i in kv_cache_stride_order)
        # 为每个注意力层分配缓存
        for _ in range(self.num_attention_layers):
            # null block in CpuGpuBlockAllocator requires at least that
            # block to be zeroed-out.
            # We zero-out everything for simplicity.
            # CpuGpuBlockAllocator中的null block要求至少该块被清零
            # 为简单起见，我们清零整个缓存
            layer_kv_cache = torch.zeros(
                kv_cache_allocation_shape,
                dtype=self.dtype,
                pin_memory=pin_memory,
                device=device).permute(*kv_cache_stride_order)

            # view back to (TOTAL_PAGES, PAGE_SIZE, entry_shape...) for cases
            # when entry_shape is higher than 1D
            # 将视图转回(TOTAL_PAGES, PAGE_SIZE, entry_shape...)格式，
            # 用于entry_shape高于1D的情况
            kv_cache.append(layer_kv_cache)
        return kv_cache

    def swap_in(self, src_to_dst: torch.Tensor) -> None:
        """将块从CPU缓存交换到GPU缓存。

        Args:
            src_to_dst: 形状为(N, 2)的张量，每行是(src_block, dst_block)对
        """
        for i in range(self.num_attention_layers):
            self.attn_backend.swap_blocks(self.cpu_cache[i], self.gpu_cache[i],
                                          src_to_dst)

    def swap_out(self, src_to_dst: torch.Tensor) -> None:
        """将块从GPU缓存交换到CPU缓存。

        Args:
            src_to_dst: 形状为(N, 2)的张量，每行是(src_block, dst_block)对
        """
        for i in range(self.num_attention_layers):
            self.attn_backend.swap_blocks(self.gpu_cache[i], self.cpu_cache[i],
                                          src_to_dst)

    def copy(self, src_to_dsts: torch.Tensor) -> None:
        """在GPU缓存内复制块。

        Args:
            src_to_dsts: 形状为(N, 2)的张量，每行是(src_block, dst_block)对
        """
        self.attn_backend.copy_blocks(self.gpu_cache, src_to_dsts)

    @staticmethod
    def get_cache_block_size(
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
    ) -> int:
        """计算KV缓存块大小。

        Args:
            cache_config: 缓存配置
            model_config: 模型配置
            parallel_config: 并行配置

        Returns:
            int: 单个KV缓存块大小(字节)
        """
        # 获取头大小
        head_size = model_config.get_head_size()
        # 获取kv头数
        num_heads = model_config.get_num_kv_heads(parallel_config)
        # 获取注意力层数
        num_attention_layers = model_config.get_num_layers_by_block_type(
            parallel_config, LayerBlockType.attention)

        if cache_config.cache_dtype == "auto":
            dtype = model_config.dtype
        else:
            dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        # 计算key缓存条目大小
        key_cache_entry = num_heads * head_size
        # 如果使用mla，则value缓存条目大小为key缓存条目大小
        # 否则为0
        # For MLA there is no value cache, since the latent vector
        # is joint keys and values.
        value_cache_entry = key_cache_entry if not model_config.use_mla else 0
        # 计算总缓存大小
        total = num_attention_layers * cache_config.block_size * \
            (key_cache_entry + value_cache_entry)

        # 计算数据类型大小
        dtype_size = get_dtype_size(dtype)
        # 返回总缓存大小
        return dtype_size * total
