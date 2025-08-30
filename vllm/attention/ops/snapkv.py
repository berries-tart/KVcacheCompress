import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional, Dict
from dataclasses import dataclass

class SnapKVCache:
    """管理SnapKV压缩信息的缓存"""
    
    def __init__(self):
        self.compression_info: Dict[int, Dict] = {}
        
    def add_compression(self, seq_id: int, original_len: int, 
                       compressed_len: int, indices: Optional[torch.Tensor]):
        """记录压缩信息"""
        self.compression_info[seq_id] = {
            'original_len': original_len,
            'compressed_len': compressed_len,
            'indices': indices,
            'compressed': True
        }
        
    def get_info(self, seq_id: int) -> Optional[Dict]:
        """获取压缩信息"""
        return self.compression_info.get(seq_id)
    
    def is_compressed(self, seq_id: int) -> bool:
        """检查序列是否已压缩"""
        return seq_id in self.compression_info
    
    def clear(self, seq_id: int):
        """清除压缩信息"""
        self.compression_info.pop(seq_id, None)

class SnapKVOperator:
    """SnapKV算法的核心实现类
    
    功能:
        - 实现SnapKV压缩算法
        - 管理KV Cache的压缩和查询
    """
    
    def __init__(self, window_size: int, max_capacity_prompt: int, 
                 kernel_size: int, pooling_method: str):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        self.kernel_size = kernel_size
        self.pooling_method = pooling_method
        
    def should_compress(self, seq_len: int) -> bool:
        """判断是否需要进行KV压缩
        
        参数:
            seq_len: 当前序列长度
        返回:
            bool: 如果序列长度超过阈值则返回True
        """
        return seq_len > self.max_capacity_prompt

    def compress_kv(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        执行SnapKV压缩
        返回: (compressed_keys, compressed_values, selected_indices)
        """
        if not self.should_compress(seq_len):
            return key_states, value_states, None
        
        bsz, num_heads, _, head_dim = query_states.shape
        
        # 1. 计算重要性分数
        window_query = query_states[..., -self.window_size:, :]
        attn_weights = torch.matmul(
            window_query, key_states.transpose(2, 3)
        ) / math.sqrt(head_dim)
        
        # 应用因果掩码和softmax
        mask = self._create_causal_mask(seq_len, query_states.device)
        attn_weights = attn_weights + mask[None, None, :, :]
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
        
        # 2. 累加attention权重得到重要性分数
        prefix_len = seq_len - self.window_size
        importance_scores = attn_weights[..., :prefix_len].sum(dim=2)
        
        # 3. 应用池化
        importance_scores = self._apply_pooling(importance_scores)
        
        # 4. 选择Top-K个重要位置（保持原始顺序）
        keep_size = self.max_capacity_prompt - self.window_size
        topk_values, topk_indices = importance_scores.topk(
            keep_size, dim=-1, sorted=False    # 不排序
        )
        
        # 5. 构建完整的索引（prefix中的top-k + 完整的window）
        window_indices = torch.arange(
            prefix_len, seq_len, device=query_states.device
        ).unsqueeze(0).unsqueeze(0).expand(bsz, num_heads, -1)
        
        # 6.合并索引
        all_indices = torch.cat([topk_indices, window_indices], dim=-1)
        
        # 6. 根据索引提取压缩的KV
        compressed_keys = self._gather_by_indices(
            key_states, all_indices, head_dim
        )
        compressed_values = self._gather_by_indices(
            value_states, all_indices, head_dim
        )
        
        return compressed_keys, compressed_values, all_indices

    def _gather_by_indices(
        self,
        tensor: torch.Tensor,
        indices: torch.Tensor,
        head_dim: int
    ) -> torch.Tensor:
        """根据索引收集tensor"""
        bsz, num_heads, seq_len, _ = tensor.shape
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        return tensor.gather(dim=2, index=indices_expanded)
    
    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """创建因果注意力掩码
        
        参数:
            seq_len: 序列总长度
            device: 计算设备
            
        返回:
            mask: [window_size, seq_len]的掩码张量
        """
        window_size = self.window_size
        # 初始化为极小值(softmax后接近0)
        mask = torch.full(
            (window_size, seq_len),
            torch.finfo(torch.float32).min,
            device=device
        )
        
        # 设置因果掩码(只能看到当前位置及之前的token)
        for i in range(window_size):
            current_pos = seq_len - window_size + i
            mask[i, :current_pos + 1] = 0  # 可关注的位置设为0
            
        return mask
    
    def _apply_pooling(self, scores: torch.Tensor) -> torch.Tensor:
        """应用池化操作平滑重要性分数
        
        参数:
            scores: 原始重要性分数 [bsz, num_heads, prefix_len]
            
        返回:
            平滑后的重要性分数
        """
        if self.pooling_method == 'avgpool':
            return F.avg_pool1d(
                scores,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,  # 保持长度不变
                stride=1
            )
        else:  # maxpool
            return F.max_pool1d(
                scores,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                stride=1
            )
    
    def _gather_kv_by_indices(
        self,
        keys: torch.Tensor,      # [bsz, num_heads, seq_len, head_dim]
        values: torch.Tensor,    # [bsz, num_heads, seq_len, head_dim]
        indices: torch.Tensor,    # [bsz, num_heads, keep_size]
        head_dim: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """根据索引收集KV
        
        参数:
            keys: 原始Key张量
            values: 原始Value张量
            indices: 选择的位置索引
            head_dim: 头的维度
            
        返回:
            (压缩后的Key, 压缩后的Value)
        """
        # 扩展索引维度以匹配KV的维度
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        # 根据索引收集对应的KV
        compressed_keys = keys.gather(dim=2, index=indices_expanded)
        compressed_values = values.gather(dim=2, index=indices_expanded)
        return compressed_keys, compressed_values