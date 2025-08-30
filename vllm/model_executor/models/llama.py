# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only LLaMA model compatible with HuggingFace weights."""
from collections.abc import Iterable
from typing import Any, Optional, Union

import torch
from torch import nn
from transformers import LlamaConfig

from vllm.attention import Attention, AttentionType
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (MergedColumnParallelLinear,
                                               QKVParallelLinear,
                                               RowParallelLinear)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE, ParallelLMHead, VocabParallelEmbedding)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader, maybe_remap_kv_scale_name)
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.sequence import IntermediateTensors

from .interfaces import SupportsLoRA, SupportsPP
from .utils import (AutoWeightsLoader, PPMissingLayer, extract_layer_index,
                    is_pp_missing_parameter,
                    make_empty_intermediate_tensors_factory, make_layers,
                    maybe_prefix)


class LlamaMLP(nn.Module):
    """LLaMA模型的MLP层实现
    
    包含门控线性层(gate_proj)、上投影层(up_proj)和下投影层(down_proj)，
    使用SiLU激活函数和门控机制。
    """

    def __init__(
        self,
        hidden_size: int,  # 隐藏层维度，通常为4096或8192
        intermediate_size: int,  # 中间层维度，通常为11008或28672
        hidden_act: str,  # 激活函数类型，目前只支持"silu"
        quant_config: Optional[QuantizationConfig] = None,  # 量化配置
        bias: bool = False,  # 是否使用偏置
        prefix: str = "",  # 参数名前缀
        reduce_results: bool = True,  # 是否在张量并行时进行结果归约
    ) -> None:
        super().__init__()
        # 合并的门控和上投影层，输出维度为[intermediate_size, intermediate_size]
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,  # 两个输出：gate和up
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        # 下投影层，将中间维度映射回隐藏维度
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=bias,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. "
                             "Only silu is supported for now.")
        self.act_fn = SiluAndMul()  # SiLU激活函数

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """MLP前向传播
        
        Args:
            x: 输入张量，形状为 [batch_size, seq_len, hidden_size]
            
        Returns:
            输出张量，形状为 [batch_size, seq_len, hidden_size]
        """
        x, _ = self.gate_up_proj(x)  # 输出形状: [batch_size, seq_len, intermediate_size*2]
        x = self.act_fn(x)  # 应用SiLU激活，形状保持不变
        x, _ = self.down_proj(x)  # 输出形状: [batch_size, seq_len, hidden_size]
        return x


class LlamaAttention(nn.Module):
    """LLaMA模型的注意力层实现
    
    包含QKV投影、旋转位置编码(RoPE)、多头注意力和输出投影。
    支持分组查询注意力(GQA)和滑动窗口注意力。
    """

    def __init__(
        self,
        config: LlamaConfig,  # LLaMA配置对象
        hidden_size: int,  # 隐藏层维度
        num_heads: int,  # 注意力头数量
        num_kv_heads: int,  # KV头数量(用于GQA)
        rope_theta: float = 10000,  # RoPE的theta参数
        rope_scaling: Optional[dict[str, Any]] = None,  # RoPE缩放配置
        max_position_embeddings: int = 8192,  # 最大位置编码长度
        quant_config: Optional[QuantizationConfig] = None,  # 量化配置
        bias: bool = False,  # 是否使用偏置
        bias_o_proj: bool = False,  # 输出投影是否使用偏置
        cache_config: Optional[CacheConfig] = None,  # KV缓存配置
        prefix: str = "",  # 参数名前缀
        attn_type: str = AttentionType.DECODER,  # 注意力类型
    ) -> None:
        super().__init__()
        layer_idx = extract_layer_index(prefix)
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()  # 张量并行大小
        
        # 计算每个GPU上的头数量
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        
        # 计算每个GPU上的KV头数量
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # KV头数量大于TP大小，在多个GPU上分区
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # KV头数量小于TP大小，在多个GPU上复制
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        
        # 计算头维度
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = self.hidden_size // self.total_num_heads
        self.head_dim = head_dim
        
        # 部分旋转因子(用于Phi模型)
        self.partial_rotary_factor = getattr(config, "partial_rotary_factor", 1)
        
        # 计算Q和KV的维度
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5  # 注意力缩放因子
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        # QKV并行线性层
        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        # 输出投影层
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=hidden_size,
            bias=bias_o_proj,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # 初始化旋转位置编码
        self._init_rotary_emb(config,
                              rope_scaling=rope_scaling,
                              quant_config=quant_config)

        # 处理交错滑动窗口配置
        if hasattr(config, "interleaved_sliding_window"):
            interleaved_sliding_window = config.interleaved_sliding_window
            if isinstance(interleaved_sliding_window, int):
                sliding_window = interleaved_sliding_window
            elif isinstance(interleaved_sliding_window, list):
                sw_idx = layer_idx % len(interleaved_sliding_window)
                sliding_window = interleaved_sliding_window[sw_idx]
            else:
                raise ValueError(
                    f"{type(interleaved_sliding_window)} is not supported.")
        else:
            sliding_window = None

        # 注意力计算层
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            attn_type=attn_type,
            prefix=f"{prefix}.attn",
        )

    # add_snapkv: 添加设置SnapKV配置的方法
    def set_snapkv_config(self, snapkv_config):
        """传递SnapKV配置到attention层"""
        self.attn.set_snapkv_config(snapkv_config)
        
    def forward(
        self,
        positions: torch.Tensor,  # 位置编码，形状为 [batch_size, seq_len]
        hidden_states: torch.Tensor,  # 隐藏状态，形状为 [batch_size, seq_len, hidden_size]
    ) -> torch.Tensor:
        """注意力层前向传播
        
        Args:
            positions: 位置编码张量，形状为 [batch_size, seq_len]
            hidden_states: 输入隐藏状态，形状为 [batch_size, seq_len, hidden_size]
            
        Returns:
            注意力输出，形状为 [batch_size, seq_len, hidden_size]
        """
        qkv, _ = self.qkv_proj(hidden_states)  # 输出形状: [batch_size, seq_len, (num_heads + 2*num_kv_heads) * head_dim]
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # q形状: [batch_size, seq_len, num_heads * head_dim]
        # k,v形状: [batch_size, seq_len, num_kv_heads * head_dim]
        
        q, k = self.rotary_emb(positions, q, k)  # 应用旋转位置编码
        # print(q.shape,k.shape,v.shape)
        attn_output = self.attn(q, k, v)  # 注意力计算，形状: [seq_len, num_heads * head_dim]
        output, _ = self.o_proj(attn_output)  # 输出投影，形状: [seq_len, hidden_size]
        return output

    def _init_rotary_emb(self, config: LlamaConfig,
                         rope_scaling: Optional[dict[str, Any]],
                         quant_config: Optional[QuantizationConfig]) -> None:
        """初始化旋转位置编码"""
        is_neox_style = True
        is_gguf = quant_config and quant_config.get_name() == "gguf"
        if is_gguf and config.model_type == "llama":
            is_neox_style = False

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=self.max_position_embeddings,
            base=self.rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=is_neox_style,
            partial_rotary_factor=self.partial_rotary_factor,
        )


class LlamaDecoderLayer(nn.Module):
    """LLaMA解码器层实现
    
    包含自注意力层、MLP层和两个RMSNorm层，使用残差连接。
    """

    def __init__(
        self,
        config: LlamaConfig,  # LLaMA配置对象
        cache_config: Optional[CacheConfig] = None,  # KV缓存配置
        quant_config: Optional[QuantizationConfig] = None,  # 量化配置
        prefix: str = "",  # 参数名前缀
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        
        # 获取RoPE配置
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling is not None and getattr(
                config, "original_max_position_embeddings", None):
            rope_scaling["original_max_position_embeddings"] = (
                config.original_max_position_embeddings)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        
        # 处理注意力偏置配置
        attention_bias = getattr(config, "attention_bias", False) or getattr(
            config, "bias", False)
        bias_o_proj = attention_bias
        # support internlm/internlm3-8b with qkv_bias
        if hasattr(config, 'qkv_bias'):
            attention_bias = config.qkv_bias

        # By default, Llama uses causal attention as it is a decoder-only model.
        # You can override the HF config with `is_causal=False` to enable
        # bidirectional attention, which is used in some embedding models
        # (e.g. parasail-ai/GritLM-7B-vllm)
        if getattr(config, "is_causal", True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY

        # 自注意力层
        self.self_attn = LlamaAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(config, "num_key_value_heads",
                                 config.num_attention_heads),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            bias=attention_bias,
            bias_o_proj=bias_o_proj,
            cache_config=cache_config,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
        )
        
        # MLP层
        self.mlp = LlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            bias=getattr(config, "mlp_bias", False),
            prefix=f"{prefix}.mlp",
        )
        
        # 两个RMSNorm层
        self.input_layernorm = RMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)

    # add_snapkv: 添加设置SnapKV配置的方法
    def set_snapkv_config(self, snapkv_config):
        """传递SnapKV配置到attention层"""
        self.self_attn.set_snapkv_config(snapkv_config)

    def forward(
        self,
        positions: torch.Tensor,  # 位置编码，形状为 [batch_size, seq_len]
        hidden_states: torch.Tensor,  # 隐藏状态，形状为 [batch_size, seq_len, hidden_size]
        residual: Optional[torch.Tensor],  # 残差连接，形状为 [batch_size, seq_len, hidden_size] 或 None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """解码器层前向传播
        
        Args:
            positions: 位置编码张量，形状为 [batch_size, seq_len]
            hidden_states: 输入隐藏状态，形状为 [batch_size, seq_len, hidden_size]
            residual: 残差连接张量，形状为 [batch_size, seq_len, hidden_size] 或 None
            
        Returns:
            tuple: (输出隐藏状态, 残差连接)
                - 输出隐藏状态: 形状为 [batch_size, seq_len, hidden_size]
                - 残差连接: 形状为 [batch_size, seq_len, hidden_size]
        """
        # 自注意力部分
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        hidden_states = self.self_attn(positions=positions,
                                       hidden_states=hidden_states)

        # # add_snapkv: 第一层压缩后，检查并调整residual形状
        # if residual is not None and residual.shape[0] != hidden_states.shape[0]:
        #     # residual形状与hidden_states不匹配，说明发生了压缩
        #     from vllm.forward_context import get_forward_context
        #     forward_context = get_forward_context()
        #     attn_metadata = forward_context.attn_metadata
        #     if (hasattr(attn_metadata, 'snapkv_compression_info') and 
        #         attn_metadata.snapkv_compression_info is not None):
        #         # 根据压缩信息调整residual
        #         compression_info = attn_metadata.snapkv_compression_info
        #         compressed_residuals = []
        #         seq_start = 0
                
        #         for i, compression_data in compression_info.items():
        #             original_len = compression_data['original_len']
        #             compressed_len = compression_data['compressed_len']
        #             indices = compression_data['indices']  # 形状: [1, num_heads, compressed_len]
                    
        #             # 取第一个head的indices作为选择索引
        #             seq_indices = indices[0, 0, :]  # 形状: [compressed_len]
                    
        #             # 从residual中选择对应的部分
        #             seq_residual = residual[seq_start:seq_start + original_len]
        #             compressed_seq_residual = seq_residual[seq_indices]
        #             compressed_residuals.append(compressed_seq_residual)
                    
        #             seq_start += original_len
                
        #         # 合并所有压缩后的residual
        #         if compressed_residuals:
        #             residual = torch.cat(compressed_residuals, dim=0)
            
        # 全连接层部分
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile
class LlamaModel(nn.Module):
    """LLaMA模型主体实现
    
    包含词嵌入层、多个解码器层和最终的RMSNorm层。
    支持流水线并行和张量并行。
    """

    def __init__(self,
                 *,
                 vllm_config: VllmConfig,  # vLLM配置对象
                 prefix: str = "",  # 参数名前缀
                 layer_type: type[nn.Module] = LlamaDecoderLayer):  # 层类型
        super().__init__()

        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config

        self.config = config
        self.quant_config = quant_config
        
        # 计算词汇表大小(包含LoRA额外词汇)
        lora_vocab = (lora_config.lora_extra_vocab_size *
                      (lora_config.max_loras or 1)) if lora_config else 0
        self.vocab_size = config.vocab_size + lora_vocab
        self.org_vocab_size = config.vocab_size
        
        # 词嵌入层(仅在第一个rank或最后一个rank上)
        if get_pp_group().is_first_rank or (config.tie_word_embeddings
                                            and get_pp_group().is_last_rank):
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                quant_config=quant_config,
            )
        else:
            self.embed_tokens = PPMissingLayer()
            
        # 创建解码器层
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: layer_type(config=config,
                                      cache_config=cache_config,
                                      quant_config=quant_config,
                                      prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        
        # add_snapkv: 如果启用SnapKV，配置所有层
        if vllm_config.snapkv_config and vllm_config.snapkv_config.enable:
            for layer in self.layers[self.start_layer:self.end_layer]:
                layer.set_snapkv_config(vllm_config.snapkv_config)

        # 最终的RMSNorm层(仅在最后一个rank上)
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        # 辅助隐藏状态层(用于特定任务)
        self.aux_hidden_state_layers: tuple[int] = tuple()

        # 创建空的中间张量工厂
        self.make_empty_intermediate_tensors = (
            make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"], config.hidden_size))

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """获取输入嵌入
        
        Args:
            input_ids: 输入token ID，形状为 [batch_size, seq_len]
            
        Returns:
            词嵌入，形状为 [batch_size, seq_len, hidden_size]
        """
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: Optional[torch.Tensor],  # 输入token ID，形状为 [batch_size, seq_len] 或 None
        positions: torch.Tensor,  # 位置编码，形状为 [batch_size, seq_len]
        intermediate_tensors: Optional[IntermediateTensors],  # 中间张量(用于流水线并行)
        inputs_embeds: Optional[torch.Tensor] = None,  # 预计算的嵌入，形状为 [batch_size, seq_len, hidden_size] 或 None
    ) -> Union[torch.Tensor, IntermediateTensors, tuple[torch.Tensor,
                                                        list[torch.Tensor]]]:
        """LLaMA模型的前向传播实现
        
        支持以下特性:
        1. 流水线并行(Pipeline Parallelism)
        2. 中间结果捕获(用于调试/特定任务)
        3. 可选直接输入embeddings(避免重复计算)
        
        注意：注意力元数据(如mask、KV cache位置)通过线程局部上下文获取，
             而非显式参数传递。
             
        Args:
            input_ids: 输入token ID，形状为 [batch_size, seq_len] 或 None
            positions: 位置编码张量，形状为 [batch_size, seq_len]
            intermediate_tensors: 中间张量(流水线并行)，包含 "hidden_states" 和 "residual"
            inputs_embeds: 预计算的嵌入，形状为 [batch_size, seq_len, hidden_size] 或 None
            
        Returns:
            根据流水线并行配置返回不同结果:
            - 非最后一个rank: IntermediateTensors 对象
            - 最后一个rank: 
                - 如果无辅助层: torch.Tensor，形状为 [batch_size, seq_len, hidden_size]
                - 如果有辅助层: tuple(torch.Tensor, list[torch.Tensor])
        """
        # --- 第一阶段：输入嵌入 ---
        if get_pp_group().is_first_rank: # 如果当前是第一个rank
            if inputs_embeds is not None:
                # 使用预计算的embeddings（跳过查找表）
                hidden_states = inputs_embeds  # 形状: [eq_len, hidden_size]
            else:
                # 否则从词汇表中查找token embeddings
                hidden_states = self.get_input_embeddings(input_ids)  # 形状: [seq_len, hidden_size]
            # 初始化残差（用于后续层）
            residual = None
        else:  # 如果当前不是第一个rank
            # 从上游rank接收中间张量
            assert intermediate_tensors is not None
            # 获取隐藏状态
            hidden_states = intermediate_tensors["hidden_states"]  # 形状: [seq_len, hidden_size]
            # 获取残差
            residual = intermediate_tensors["residual"]  # 形状: [seq_len, hidden_size]

        # --- 第二阶段：前向传播 ---
        # 初始化辅助隐藏状态列表
        # add_snapkv: 修改hidden_states和residual的形状
        aux_hidden_states = []  # 用于保存指定层的隐藏状态（如用于辅助任务）
        for idx, layer in enumerate(
                self.layers[self.start_layer:self.end_layer]):
            if idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(hidden_states + residual)
            # 核心层计算：注意positions用于RoPE位置编码
            # 注意：layer内部会从线程局部上下文获取attn_metadata
            hidden_states, residual = layer(positions, hidden_states, residual)
            # hidden_states和residual形状: [seq_len, hidden_size]
            
            # # add_snapkv: 如果是第一层且启用了SnapKV，更新positions和tensor形状
            # if idx == 0:  # 只对第一层进行压缩
            #     from vllm.forward_context import get_forward_context
            #     forward_context = get_forward_context()
            #     attn_metadata = forward_context.attn_metadata
                
            #     # 检查是否有SnapKV压缩信息
            #     if (attn_metadata and 
            #         hasattr(attn_metadata, 'snapkv_compression_info') and 
            #         attn_metadata.snapkv_compression_info):
                    
            #         # 根据压缩信息更新positions
            #         compression_info = attn_metadata.snapkv_compression_info
            #         new_positions = []
            #         seq_start = 0
                    
            #         for i, compression_data in compression_info.items():
            #             original_len = compression_data['original_len']
            #             indices = compression_data['indices']  # 形状: [1, num_heads, compressed_len]
                        
            #             # 取第一个head的indices作为positions
            #             seq_indices = indices[0, 0, :]  # 形状: [compressed_len]
                        
            #             # 将indices转换为绝对位置
            #             seq_positions = positions[seq_start:seq_start + original_len][seq_indices]
            #             new_positions.append(seq_positions)
                        
            #             seq_start += original_len
                    
            #         # 更新positions
            #         if new_positions:
            #             positions = torch.cat(new_positions)
            #             # 更新forward_context中的positions
            #             forward_context.input_positions = positions

        # --- 第三阶段：输出处理 ---
        if not get_pp_group().is_last_rank:
            # 非最后一个stage时，返回中间结果供下一stage使用
            return IntermediateTensors({
                "hidden_states": hidden_states,  # 形状: [seq_len, hidden_size]
                "residual": residual  # 形状: [seq_len, hidden_size]
            })
        # 最后一个stage的处理：应用LayerNorm
        hidden_states, _ = self.norm(hidden_states, residual)  # 形状: [ seq_len, hidden_size]
        # 返回最终结果（根据配置可能包含辅助隐藏状态）
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str,
                                                   torch.Tensor]]) -> set[str]:
        """加载模型权重
        
        Args:
            weights: 权重迭代器，每个元素为 (参数名, 权重张量)
            
        Returns:
            已加载的参数名集合
        """
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if ("rotary_emb.cos_cached" in name
                    or "rotary_emb.sin_cached" in name):
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            if (self.quant_config is not None and
                (scale_name := self.quant_config.get_cache_scale(name))):
                # Loading kv cache quantization scales
                param = params_dict[scale_name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                loaded_weight = (loaded_weight if loaded_weight.dim() == 0 else
                                 loaded_weight[0])
                weight_loader(param, loaded_weight)
                loaded_params.add(scale_name)
                continue
            if "scale" in name:
                # Remapping the name of FP8 kv-scale.
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if is_pp_missing_parameter(name, self):
                    continue

                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if is_pp_missing_parameter(name, self):
                    continue

                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class LlamaForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
    """LLaMA因果语言模型实现
    
    包含完整的LLaMA模型和语言模型头，用于文本生成任务。
    支持LoRA微调和流水线并行。
    """
    
    # 打包模块映射(用于权重加载)
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"]
    }

    # LoRA特定属性
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings"
    }
    embedding_padding_modules = ["lm_head"]

    # Mistral/Llama模型也可以从consolidated.safetensors检查点加载
    mistral_mapping = {
        "layers": "model.layers",
        "attention": "self_attn",
        "qscale_act": "input_scale",
        "qscale_weight": "weight_scale",
        "kv_fake_quantizer.qscale_act": "kv_scale",
        "wq": "q_proj",
        "wk": "k_proj",
        "wv": "v_proj",
        "wo": "o_proj",
        "attention_norm": "input_layernorm",
        "feed_forward": "mlp",
        "w1": "gate_proj",
        "w2": "down_proj",
        "w3": "up_proj",
        "ffn_norm": "post_attention_layernorm",
        "tok_embeddings": "model.embed_tokens",
        "output": "lm_head",
        "norm": "model.norm",
    }

    def __init__(self,
                 *,
                 vllm_config: VllmConfig,  # vLLM配置对象
                 prefix: str = "",  # 参数名前缀
                 layer_type: type[nn.Module] = LlamaDecoderLayer):  # 层类型
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config
        self.config = config
        self.lora_config = lora_config

        # 初始化模型主体
        self.model = self._init_model(vllm_config=vllm_config,
                                      prefix=maybe_prefix(prefix, "model"),
                                      layer_type=layer_type)

        # 语言模型头(仅在最后一个rank上)
        if get_pp_group().is_last_rank:
            self.unpadded_vocab_size = config.vocab_size
            if lora_config:
                self.unpadded_vocab_size += lora_config.lora_extra_vocab_size
            self.lm_head = ParallelLMHead(
                self.unpadded_vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                padding_size=(
                    DEFAULT_VOCAB_PADDING_SIZE
                    # We need bigger padding if using lora for kernel
                    # compatibility
                    if not lora_config else
                    lora_config.lora_vocab_padding_size),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                # 权重绑定：将语言模型头的权重与词嵌入层绑定
                if isinstance(self.model.embed_tokens, VocabParallelEmbedding):
                    self.lm_head = self.lm_head.tie_weights(
                        self.model.embed_tokens)

            logit_scale = getattr(config, "logit_scale", 1.0)
            self.logits_processor = LogitsProcessor(self.unpadded_vocab_size,
                                                    config.vocab_size,
                                                    logit_scale)
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)

    def set_aux_hidden_state_layers(self, layers: tuple[int]) -> None:
        """设置辅助隐藏状态层
        
        Args:
            layers: 需要保存隐藏状态的层索引元组
        """
        self.model.aux_hidden_state_layers = layers

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        """获取Eagle3模型的辅助隐藏状态层
        
        Returns:
            包含层索引的元组，用于Eagle3模型的特定任务
        """
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    def _init_model(self,
                    vllm_config: VllmConfig,
                    prefix: str = "",
                    layer_type: type[nn.Module] = LlamaDecoderLayer):
        """初始化模型主体
        
        Args:
            vllm_config: vLLM配置对象
            prefix: 参数名前缀
            layer_type: 层类型
            
        Returns:
            LlamaModel实例
        """
        return LlamaModel(vllm_config=vllm_config,
                          prefix=prefix,
                          layer_type=layer_type)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """获取输入嵌入
        
        Args:
            input_ids: 输入token ID，形状为 [batch_size, seq_len]
            
        Returns:
            词嵌入，形状为 [batch_size, seq_len, hidden_size]
        """
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,  # 输入token ID，形状为 [batch_size, seq_len]
        positions: torch.Tensor,  # 位置编码，形状为 [batch_size, seq_len]
        intermediate_tensors: Optional[IntermediateTensors] = None,  # 中间张量
        inputs_embeds: Optional[torch.Tensor] = None,  # 预计算的嵌入，形状为 [batch_size, seq_len, hidden_size] 或 None
    ) -> Union[torch.Tensor, IntermediateTensors]:
        """模型前向传播
        
        Args:
            input_ids: 输入token ID,形状为 [batch_size, seq_len]
            positions: 位置编码张量，形状为 [batch_size, seq_len]
            intermediate_tensors: 中间张量(流水线并行)
            inputs_embeds: 预计算的嵌入，形状为 [batch_size, seq_len, hidden_size] 或 None
            
        Returns:
            根据流水线并行配置返回不同结果:
            - 非最后一个rank: IntermediateTensors 对象
            - 最后一个rank: torch.Tensor,形状为 [batch_size, seq_len, hidden_size]
        """
        model_output = self.model(input_ids, positions, intermediate_tensors,
                                  inputs_embeds)
        return model_output

    def compute_logits(
        self,
        hidden_states: torch.Tensor,  # 隐藏状态，形状为 [batch_size, seq_len, hidden_size]
        sampling_metadata: SamplingMetadata,  # 采样元数据
    ) -> Optional[torch.Tensor]:
        """计算logits用于文本生成
        
        Args:
            hidden_states: 隐藏状态，形状为 [batch_size, seq_len, hidden_size]
            sampling_metadata: 采样元数据
            
        Returns:
            logits张量,形状为 [batch_size, seq_len, vocab_size] 或 None
        """
        logits = self.logits_processor(self.lm_head, hidden_states,
                                       sampling_metadata)
        return logits

    def load_weights(self, weights: Iterable[tuple[str,
                                                   torch.Tensor]]) -> set[str]:
        """加载模型权重
        
        Args:
            weights: 权重迭代器，每个元素为 (参数名, 权重张量)
            
        Returns:
            已加载的参数名集合
        """
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=(["lm_head."]
                           if self.config.tie_word_embeddings else None),
        )
        return loader.load_weights(
            self.maybe_remap_mistral(name, loaded_weight)
            for name, loaded_weight in weights)

    def maybe_remap_mistral(
        self,
        name: str,  # 参数名
        loaded_weight: torch.Tensor,  # 权重张量
    ) -> tuple[str, torch.Tensor]:
        """重新映射Mistral格式的权重名称
        
        用于从Mistral和Llama <=2的consolidated.safetensors检查点加载权重。
        
        Args:
            name: 原始参数名
            loaded_weight: 权重张量
            
        Returns:
            tuple: (映射后的参数名, 处理后的权重张量)
        """

        def permute(w: torch.Tensor, n_heads: int):
            """重排权重张量以适应不同的注意力头格式"""
            attn_in = self.config.head_dim * n_heads
            attn_out = self.config.hidden_size

            return w.view(n_heads, attn_in // n_heads // 2, 2,
                          attn_out).transpose(1, 2).reshape(attn_in, attn_out)

        mapping = self.mistral_mapping
        modules = name.split(".")

        # 处理旋转嵌入的切片
        if "wk" in modules and modules[-1] == "weight":
            loaded_weight = permute(loaded_weight,
                                    self.config.num_key_value_heads)
        elif "wq" in modules and modules[-1] == "weight":
            loaded_weight = permute(loaded_weight,
                                    self.config.num_attention_heads)

        num_modules = len(modules)
        for i in range(num_modules):
            item = modules[i]
            next_item = modules[i + 1] if i < num_modules - 1 else None

            combined_item = (f"{item}.{next_item}"
                             if next_item is not None else None)

            if combined_item in mapping:
                name = name.replace(combined_item, mapping[combined_item])
            elif item in mapping and mapping[item] not in name:
                name = name.replace(item, mapping[item])

        return name, loaded_weight
