# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""注意力层实现。

本模块包含vLLM的核心注意力层实现，支持KV缓存、多种注意力后端和分布式计算。
"""
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm.envs as envs
from vllm.attention import AttentionType
from vllm.attention.selector import backend_name_to_enum, get_attn_backend
from vllm.config import CacheConfig, get_current_vllm_config
from vllm.distributed.kv_transfer import (get_kv_transfer_group,
                                          has_kv_transfer_group,
                                          is_v1_kv_transfer_group)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig)
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.platforms import _Backend, current_platform
from vllm.utils import direct_register_custom_op
from vllm.v1.attention.backends.utils import validate_kv_sharing_target


class Attention(nn.Module):
    """注意力层实现。

    这个类接收查询(query)、键(key)和值(value)张量作为输入。
    输入张量可以包含提示token或生成token。
    该类执行以下操作：

    1. 将输入的键和值张量存储在KV缓存中。
    2. 执行(多头/多查询/分组查询)注意力计算。
    3. 返回输出张量。
    """

    def __init__(
        self,
        num_heads: int,  # 注意力头数量
        head_size: int,  # 每个头的维度大小
        scale: float,  # 注意力缩放因子，通常为 1/sqrt(head_size)
        num_kv_heads: Optional[int] = None,  # KV头数量(用于GQA/MQA)
        alibi_slopes: Optional[List[float]] = None,  # ALiBi位置编码斜率
        cache_config: Optional[CacheConfig] = None,  # KV缓存配置
        quant_config: Optional[QuantizationConfig] = None,  # 量化配置
        blocksparse_params: Optional[Dict[str, Any]] = None,  # 块稀疏参数
        logits_soft_cap: Optional[float] = None,  # logits软上限
        per_layer_sliding_window: Optional[int] = None,  # 每层滑动窗口大小
        use_mla: bool = False,  # 是否使用MLA(多级注意力)
        prefix: str = "",  # 层名前缀
        attn_type: str = AttentionType.DECODER,  # 注意力类型
        kv_sharing_target_layer_name: Optional[str] = None,  # KV共享目标层名
        **extra_impl_args,  # 额外实现参数
    ) -> None:
        """
        KV缓存存储在此类内部，通过 `self.kv_cache` 访问。
        
        Args:
            num_heads: 注意力头数量
            head_size: 每个头的维度大小
            scale: 注意力缩放因子
            num_kv_heads: KV头数量，默认为num_heads
            alibi_slopes: ALiBi位置编码斜率列表
            cache_config: KV缓存配置对象
            quant_config: 量化配置对象
            blocksparse_params: 块稀疏注意力参数
            logits_soft_cap: logits软上限值
            per_layer_sliding_window: 每层滑动窗口大小
            use_mla: 是否使用多级注意力
            prefix: 层名前缀
            attn_type: 注意力类型(DECODER/ENCODER_ONLY等)
            kv_sharing_target_layer_name: KV共享目标层名称
        """
        super().__init__()
        
        # 确定滑动窗口大小
        if per_layer_sliding_window is not None:
            # 每层滑动窗口
            sliding_window = per_layer_sliding_window
        elif cache_config is not None:
            # 模型级滑动窗口
            sliding_window = cache_config.sliding_window
        else:
            sliding_window = None

        # 从缓存配置中获取参数
        if cache_config is not None:
            kv_cache_dtype = cache_config.cache_dtype  # KV缓存数据类型
            block_size = cache_config.block_size  # 块大小
            is_attention_free = cache_config.is_attention_free  # 是否无注意力
            calculate_kv_scales = cache_config.calculate_kv_scales  # 是否计算KV缩放
        else:
            kv_cache_dtype = "auto"
            block_size = 16
            is_attention_free = False
            calculate_kv_scales = False
            
        if num_kv_heads is None:
            num_kv_heads = num_heads
        assert num_heads % num_kv_heads == 0, \
            f"num_heads ({num_heads}) is not " \
            f"divisible by num_kv_heads ({num_kv_heads})"

        # 设置默认的k/v缩放因子为1.0
        # 当KV缓存不是fp8时会被忽略，应该与fp8_e5m2的KV缓存一起使用
        # 对于fp8_e4m3的KV缓存，我们期望预量化的k/v_scale与模型权重一起加载
        self.kv_cache_dtype = kv_cache_dtype
        self.calculate_kv_scales = calculate_kv_scales
        self._k_scale = torch.tensor(1.0, dtype=torch.float32)  # K缩放因子
        self._v_scale = torch.tensor(1.0, dtype=torch.float32)  # V缩放因子
        # FlashAttn不支持仅量化KV缓存，需要同时量化q
        self._q_scale = torch.tensor(1.0, dtype=torch.float32)  # Q缩放因子
        self._prob_scale = torch.tensor(1.0, dtype=torch.float32)  # 概率缩放因子

        # 我们也保留k/v_scale的float32版本，用于不支持张量的注意力后端(Flashinfer)
        self._k_scale_float = 1.0
        self._v_scale_float = 1.0

        self.use_mla = use_mla
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.sliding_window = sliding_window

        # 获取量化方法
        quant_method = quant_config.get_quant_method(
            self, prefix=prefix) if quant_config else None
        if quant_method is not None and not isinstance(
                quant_method, UnquantizedLinearMethod):
            assert isinstance(quant_method, BaseKVCacheMethod)
            # TODO (mgoin): kv cache dtype应该在FP8检查点配置中指定并成为"auto"行为
            if self.kv_cache_dtype == "fp8_e5m2":
                raise ValueError("fp8_e5m2 kv-cache is not supported with "
                                 "fp8 checkpoints.")
            # 如果启用量化，我们将"k_scale"和"v_scale"作为参数，
            # 以便可以从模型检查点加载。k/v_scale将在权重加载后转换回原生float32值
            self.quant_method = quant_method
            self.quant_method.create_weights(self)

        # 在模型初始化期间，默认dtype设置为模型权重和激活dtype
        dtype = torch.get_default_dtype()
        
        # 获取注意力后端
        attn_backend = get_attn_backend(head_size,
                                        dtype,
                                        kv_cache_dtype,
                                        block_size,
                                        is_attention_free,
                                        blocksparse_params is not None,
                                        use_mla=use_mla)
        impl_cls = attn_backend.get_impl_cls()
        
        # 创建注意力实现
        self.impl = impl_cls(num_heads, head_size, scale, num_kv_heads,
                             alibi_slopes, sliding_window, kv_cache_dtype,
                             blocksparse_params, logits_soft_cap, attn_type,
                             kv_sharing_target_layer_name, **extra_impl_args)
        self.backend = backend_name_to_enum(attn_backend.get_name())
        self.dtype = dtype

        # 对于cuda类平台(CUDA和ROCM)和cpu平台，我们通过将注意力注册为一个巨大的
        # 不透明自定义操作来控制torch.compile的工作方式。对于其他平台，我们直接调用它们
        # 并让torch.compile处理它们
        self.use_direct_call = not current_platform.is_cuda_alike(
        ) and not current_platform.is_cpu()

        self.use_output = attn_backend.accept_output_buffer
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.layer_name = prefix
        self.attn_type = attn_type

        if kv_sharing_target_layer_name is not None:
            if not envs.VLLM_USE_V1:
                raise NotImplementedError(
                    "Cross-layer KV sharing is not supported in V0.")

            validate_kv_sharing_target(
                prefix,
                kv_sharing_target_layer_name,
                compilation_config.static_forward_context,
            )
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        # 在初始化期间使用占位符KV缓存张量，稍后会被bind_kv_cache替换
        # 如果use_direct_call为True，则不会访问此变量
        self.kv_cache = [
            torch.tensor([]) for _ in range(get_current_vllm_config(
            ).parallel_config.pipeline_parallel_size)
        ]

        # 设置缩放范围常量
        self.q_range = torch.tensor(envs.Q_SCALE_CONSTANT, dtype=torch.float32)
        self.k_range = torch.tensor(envs.K_SCALE_CONSTANT, dtype=torch.float32)
        self.v_range = torch.tensor(envs.V_SCALE_CONSTANT, dtype=torch.float32)

        # add_snapkv: 初始化SnapKV
        self.enable_snapkv = False
        self.max_capacity_prompt = 0

        # add_snapkv: 设置SnapKV配置的方法
    def set_snapkv_config(self, snapkv_config):
        """传递SnapKV配置到底层实现"""
        self.enable_snapkv = True
        self.max_capacity_prompt = snapkv_config.max_capacity_prompt
        if hasattr(self.impl, 'set_snapkv_config'):
            self.impl.set_snapkv_config(snapkv_config)
            
    def forward(
        self,
        query: torch.Tensor,  # 查询张量，形状为 [eq_len, num_heads * head_size]
        key: torch.Tensor,  # 键张量，形状为 [seq_len, num_kv_heads * head_size]
        value: torch.Tensor,  # 值张量，形状为 [seq_len, num_kv_heads * head_size]
        # 对于一些替代注意力后端如MLA，注意力输出形状与查询形状不匹配，
        # 所以我们可选地让模型定义指定输出张量形状
        output_shape: Optional[torch.Size] = None,  # 可选的输出形状
    ) -> torch.Tensor:
        """
        KV缓存存储在此类内部，通过 `self.kv_cache` 访问。

        注意力元数据(`attn_metadata`)使用上下文管理器在模型运行器的`execute_model`方法中设置。
        它通过前向上下文使用`vllm.forward_context.get_forward_context().attn_metadata`访问。
        
        Args:
            query: 查询张量，形状为 [batch_size, seq_len, num_heads * head_size]
            key: 键张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
            value: 值张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
            output_shape: 可选的输出形状，用于某些特殊后端
            
        Returns:
            注意力输出张量，形状为 [batch_size, seq_len, num_heads * head_size]
        """
        # 计算KV缩放因子(如果需要)
        if self.calculate_kv_scales:
            attn_metadata = get_forward_context().attn_metadata
            if attn_metadata.enable_kv_scales_calculation:
                self.calc_kv_scales(query, key, value)
                
        if self.use_output:
            output_shape = (output_shape
                            if output_shape is not None else query.shape)
                
            output = torch.zeros(output_shape,
                                 dtype=query.dtype,
                                 device=query.device)   
                

            hidden_size = output_shape[-1]
            # 对于MLA后端，我们跳过重塑查询、键和值张量，
            # 因为这些张量具有不同的语义并且处理方式不同
            if not self.use_mla:
                # 重塑查询、键和值张量
                # 注意(woosuk): 我们在自定义操作之外执行此操作以最小化非CUDA图区域的CPU开销
                query = query.view(-1, self.num_heads, self.head_size)  # 形状: [batch_size * seq_len, num_heads, head_size]
                output = output.view(-1, self.num_heads, self.head_size)  # 形状: [batch_size * seq_len, num_heads, head_size]
                if key is not None:
                    key = key.view(-1, self.num_kv_heads, self.head_size)  # 形状: [batch_size * seq_len, num_kv_heads, head_size]
                if value is not None:
                    value = value.view(-1, self.num_kv_heads, self.head_size)  # 形状: [batch_size * seq_len, num_kv_heads, head_size]
                    
            if self.use_direct_call:
                forward_context: ForwardContext = get_forward_context()
                attn_metadata = forward_context.attn_metadata
                if isinstance(attn_metadata, dict):
                    attn_metadata = attn_metadata[self.layer_name]
                self_kv_cache = self.kv_cache[forward_context.virtual_engine]
                self.impl.forward(self,
                                  query,
                                  key,
                                  value,
                                  self_kv_cache,
                                  attn_metadata,
                                  output=output)
            else:
                torch.ops.vllm.unified_attention_with_output(
                    query, key, value, output, self.layer_name)
            return output.view(-1, hidden_size)  # 形状: [batch_size * seq_len, hidden_size]
        else:
            if self.use_direct_call:
                forward_context = get_forward_context()
                attn_metadata = forward_context.attn_metadata
                if isinstance(attn_metadata, dict):
                    attn_metadata = attn_metadata[self.layer_name]
                self_kv_cache = self.kv_cache[forward_context.virtual_engine]
                return self.impl.forward(self, query, key, value,
                                         self_kv_cache, attn_metadata)  # 形状: [batch_size * seq_len, num_heads * head_size]
            else:
                return torch.ops.vllm.unified_attention(
                    query, key, value, self.layer_name)  # 形状: [batch_size * seq_len, num_heads * head_size]

    def calc_kv_scales(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
        """计算KV缩放因子
        
        Args:
            query: 查询张量，形状为 [batch_size, seq_len, num_heads * head_size]
            key: 键张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
            value: 值张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
        """
        self._q_scale.copy_(torch.abs(query).max() / self.q_range)
        self._k_scale.copy_(torch.abs(key).max() / self.k_range)
        self._v_scale.copy_(torch.abs(value).max() / self.v_range)
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()
        # 我们只计算一次缩放因子
        self.calculate_kv_scales = False

    def extra_repr(self) -> str:
        """返回额外的字符串表示"""
        s = f"head_size={self.impl.head_size}"  # type: ignore
        s += f", num_heads={self.impl.num_heads}"  # type: ignore
        s += f", num_kv_heads={self.impl.num_kv_heads}"  # type: ignore
        s += f", scale={self.impl.scale}"  # type: ignore
        s += f", backend={self.impl.__class__.__name__}"
        return s

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        """权重加载后的处理
        
        Args:
            act_dtype: 激活数据类型
        """
        if hasattr(self.impl, "process_weights_after_loading"):
            self.impl.process_weights_after_loading(act_dtype)


class MultiHeadAttention(nn.Module):
    """多头注意力，不包含任何缓存，用于ViT等模型。

    这是一个简化的注意力实现，不包含KV缓存机制，主要用于视觉transformer等场景。
    """

    def __init__(
        self,
        num_heads: int,  # 注意力头数量
        head_size: int,  # 每个头的维度大小
        scale: float,  # 注意力缩放因子
        num_kv_heads: Optional[int] = None,  # KV头数量(用于GQA/MQA)
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads

        assert self.num_heads % self.num_kv_heads == 0, \
            f"num_heads ({self.num_heads}) is not " \
            f"divisible by num_kv_heads ({self.num_kv_heads})"
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        dtype = torch.get_default_dtype()
        attn_backend = get_attn_backend(head_size,
                                        dtype,
                                        kv_cache_dtype=None,
                                        block_size=16,
                                        is_attention_free=False)
        backend = backend_name_to_enum(attn_backend.get_name())
        if current_platform.is_rocm():
            # 目前，rocm上只支持torch_sdpa
            self.attn_backend = _Backend.TORCH_SDPA
        else:
            if backend in (_Backend.FLASH_ATTN, _Backend.FLASH_ATTN_VLLM_V1,
                           _Backend.FLEX_ATTENTION):
                backend = _Backend.XFORMERS

            self.attn_backend = backend if backend in {
                _Backend.TORCH_SDPA, _Backend.XFORMERS, _Backend.PALLAS_VLLM_V1
            } else _Backend.TORCH_SDPA

    def forward(
        self,
        query: torch.Tensor,  # 查询张量，形状为 [batch_size, seq_len, hidden_size]
        key: torch.Tensor,  # 键张量，形状为 [batch_size, seq_len, hidden_size]
        value: torch.Tensor,  # 值张量，形状为 [batch_size, seq_len, hidden_size]
    ) -> torch.Tensor:
        """前向传播
        
        Args:
            query: 查询张量，形状为 [batch_size, seq_len, hidden_size]
            key: 键张量，形状为 [batch_size, seq_len, hidden_size]
            value: 值张量，形状为 [batch_size, seq_len, hidden_size]
            
        Returns:
            注意力输出张量，形状为 [batch_size, seq_len, hidden_size]
        """
        # TODO(Isotr0py): 使用现有的后端实现并支持FA3
        bsz, q_len, _ = query.size()
        kv_len = key.size(1)

        # 重塑张量以进行多头注意力计算
        query = query.view(bsz, q_len, self.num_heads, self.head_size)  # 形状: [batch_size, seq_len, num_heads, head_size]
        key = key.view(bsz, kv_len, self.num_kv_heads, self.head_size)  # 形状: [batch_size, kv_len, num_kv_heads, head_size]
        value = value.view(bsz, kv_len, self.num_kv_heads, self.head_size)  # 形状: [batch_size, kv_len, num_kv_heads, head_size]

        if (num_repeat := self.num_queries_per_kv) > 1:
            # 处理MQA和GQA
            key = torch.repeat_interleave(key, num_repeat, dim=2)  # 形状: [batch_size, kv_len, num_heads, head_size]
            value = torch.repeat_interleave(value, num_repeat, dim=2)  # 形状: [batch_size, kv_len, num_heads, head_size]

        # 根据后端选择不同的注意力实现
        if self.attn_backend == _Backend.XFORMERS:
            from xformers import ops as xops

            out = xops.memory_efficient_attention_forward(query,
                                                          key,
                                                          value,
                                                          scale=self.scale)  # 形状: [batch_size, q_len, num_heads, head_size]
        elif self.attn_backend == _Backend.TORCH_SDPA:
            query, key, value = (x.transpose(1, 2)
                                 for x in (query, key, value))  # 形状: [batch_size, num_heads, seq_len, head_size]
            out = F.scaled_dot_product_attention(query,
                                                 key,
                                                 value,
                                                 scale=self.scale)  # 形状: [batch_size, num_heads, q_len, head_size]
            out = out.transpose(1, 2)  # 形状: [batch_size, q_len, num_heads, head_size]
        elif self.attn_backend == _Backend.PALLAS_VLLM_V1:
            query, key, value = (x.transpose(1, 2)
                                 for x in (query, key, value))  # 形状: [batch_size, num_heads, seq_len, head_size]
            from torch_xla.experimental.custom_kernel import flash_attention
            out = flash_attention(query, key, value, sm_scale=self.scale)  # 形状: [batch_size, num_heads, q_len, head_size]
            out = out.transpose(1, 2)  # 形状: [batch_size, q_len, num_heads, head_size]

        return out.reshape(bsz, q_len, -1)  # 形状: [batch_size, seq_len, hidden_size]


def wait_for_kv_layer_from_connector(layer_name: str):
    """等待从连接器加载KV层
    
    在分布式KV传输设置中，等待从其他节点接收指定层的KV缓存。
    
    Args:
        layer_name: 层名称
    """
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None:
        return
    assert isinstance(attn_metadata, dict)
    connector.wait_for_layer_load(layer_name)


def maybe_save_kv_layer_to_connector(
    layer_name: str,  # 层名称
    kv_cache_layer: List[torch.Tensor],  # KV缓存层，包含key和value张量
):
    """可能将KV层保存到连接器
    
    在分布式KV传输设置中，将当前层的KV缓存发送到其他节点。
    
    Args:
        layer_name: 层名称
        kv_cache_layer: KV缓存层列表，每个元素形状为 [2, num_blocks, block_size, num_kv_heads, head_size]
                       其中第一个维度0是key缓存，1是value缓存
    """
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return

    connector = get_kv_transfer_group()

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None:
        return
    assert isinstance(attn_metadata, dict)
    connector.save_kv_layer(layer_name, kv_cache_layer,
                            attn_metadata[layer_name])


def unified_attention(
    query: torch.Tensor,  # 查询张量，形状为 [batch_size, seq_len, num_heads * head_size]
    key: torch.Tensor,  # 键张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
    value: torch.Tensor,  # 值张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
    layer_name: str,  # 层名称
) -> torch.Tensor:
    """统一注意力操作
    
    这是一个自定义的torch操作，用于执行注意力计算并处理分布式KV传输。
    
    Args:
        query: 查询张量，形状为 [batch_size, seq_len, num_heads * head_size]
        key: 键张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
        value: 值张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
        layer_name: 层名称
        
    Returns:
        注意力输出张量，形状为 [batch_size, seq_len, num_heads * head_size]
    """
    wait_for_kv_layer_from_connector(layer_name)

    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict):
        attn_metadata = attn_metadata[layer_name]
    self = forward_context.no_compile_layers[layer_name]
    kv_cache = self.kv_cache[forward_context.virtual_engine]
    output = self.impl.forward(self, query, key, value, kv_cache,
                               attn_metadata)  # 形状: [batch_size, seq_len, num_heads * head_size]

    maybe_save_kv_layer_to_connector(layer_name, kv_cache)
    return output


def unified_attention_fake(
    query: torch.Tensor,  # 查询张量
    key: torch.Tensor,  # 键张量
    value: torch.Tensor,  # 值张量
    layer_name: str,  # 层名称
) -> torch.Tensor:
    """统一注意力的假实现
    
    用于torch.compile的假实现，返回与输入相同形状的空张量。
    
    Args:
        query: 查询张量
        key: 键张量
        value: 值张量
        layer_name: 层名称
        
    Returns:
        空张量，形状与query相同
    """
    return torch.empty_like(query).contiguous()


# 注册自定义操作
direct_register_custom_op(
    op_name="unified_attention",
    op_func=unified_attention,
    mutates_args=[],
    fake_impl=unified_attention_fake,
    dispatch_key=current_platform.dispatch_key,
)


def unified_attention_with_output(
    query: torch.Tensor,  # 查询张量，形状为 [batch_size, seq_len, num_heads * head_size]
    key: torch.Tensor,  # 键张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
    value: torch.Tensor,  # 值张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
    output: torch.Tensor,  # 输出张量，形状为 [batch_size, seq_len, num_heads * head_size]
    layer_name: str,  # 层名称
    output_scale: Optional[torch.Tensor] = None,  # 可选的输出缩放因子
) -> None:
    """带输出缓冲区的统一注意力操作
    
    这个版本接受预分配的输出缓冲区，避免内存分配开销。
    
    Args:
        query: 查询张量，形状为 [batch_size, seq_len, num_heads * head_size]
        key: 键张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
        value: 值张量，形状为 [batch_size, seq_len, num_kv_heads * head_size]
        output: 预分配的输出缓冲区，形状为 [batch_size, seq_len, num_heads * head_size]
        layer_name: 层名称
        output_scale: 可选的输出缩放因子
    """
    wait_for_kv_layer_from_connector(layer_name)
    forward_context: ForwardContext = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if isinstance(attn_metadata, dict):
        attn_metadata = attn_metadata[layer_name]
    self = forward_context.no_compile_layers[layer_name]
    kv_cache = self.kv_cache[forward_context.virtual_engine]
    self.impl.forward(self,
                      query,
                      key,
                      value,
                      kv_cache,
                      attn_metadata,
                      output=output,
                      output_scale=output_scale)

    maybe_save_kv_layer_to_connector(layer_name, kv_cache)


def unified_attention_with_output_fake(
    query: torch.Tensor,  # 查询张量
    key: torch.Tensor,  # 键张量
    value: torch.Tensor,  # 值张量
    output: torch.Tensor,  # 输出张量
    layer_name: str,  # 层名称
    output_scale: Optional[torch.Tensor] = None,  # 可选的输出缩放因子
) -> None:
    """带输出缓冲区的统一注意力的假实现
    
    用于torch.compile的假实现。
    
    Args:
        query: 查询张量
        key: 键张量
        value: 值张量
        output: 输出张量
        layer_name: 层名称
        output_scale: 可选的输出缩放因子
    """
    return


# 注册带输出缓冲区的自定义操作
direct_register_custom_op(
    op_name="unified_attention_with_output",
    op_func=unified_attention_with_output,
    mutates_args=["output"],
    fake_impl=unified_attention_with_output_fake,
    dispatch_key=current_platform.dispatch_key,
)
