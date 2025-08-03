# 文件路径: models/attention.py

import torch
import torch.nn as nn
import math

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask=None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    计算缩放点积注意力。这个函数是 MultiHeadAttention 类的核心计算部分。
    它不作为模块，因为它没有可学习的参数。

    Args:
        q (torch.Tensor): 查询张量, shape: (batch_size, num_heads, seq_len_q, d_k)
        k (torch.Tensor): 键张量, shape: (batch_size, num_heads, seq_len_k, d_k)
        v (torch.Tensor): 值张量, shape: (batch_size, num_heads, seq_len_v, d_v)
                          在自注意力中, seq_len_k == seq_len_v。d_k == d_v。
        mask (torch.Tensor, optional): 掩码张量。它的形状必须能广播到 (batch_size, num_heads, seq_len_q, seq_len_k)。
                                       例如，对于decoder的look-ahead mask，其shape是(seq_len_q, seq_len_k)。
                                       Defaults to None.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            - 第一个元素是注意力机制的输出, shape: (batch_size, num_heads, seq_len_q, d_v)
            - 第二个元素是注意力权重, shape: (batch_size, num_heads, seq_len_q, seq_len_k)
    """
    # 1. 获取d_k, 即K的最后一个维度的大小
    d_k = k.size(-1)

    # 2. 计算Q和K的点积 (Attention Scores)
    # (..., seq_len_q, d_k) @ (..., d_k, seq_len_k) -> (..., seq_len_q, seq_len_k)
    # 使用 @ 符号是 torch.matmul 的简写
    scores = q @ k.transpose(-2, -1)

    # 3. 缩放
    scores = scores / math.sqrt(d_k)

    # 4. (可选) 应用掩码
    # mask通常是一个布尔张量(True/False)或0/1张量。我们希望将mask中为0(或False)的位置设置为一个极小的负数。
    if mask is not None:
        # masked_fill_会原地修改张量，这里使用masked_fill更安全
        scores = scores.masked_fill(mask == 0, -1e9)

    # 5. 在最后一个维度上应用Softmax, 得到注意力权重
    # attn_weights shape: (..., seq_len_q, seq_len_k)
    attn_weights = nn.functional.softmax(scores, dim=-1)

    # 6. 将权重与V相乘
    # (..., seq_len_q, seq_len_k) @ (..., seq_len_v, d_v) -> (..., seq_len_q, d_v)
    # 注意: seq_len_k 必须等于 seq_len_v
    output = attn_weights @ v

    return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    多头注意力模块。它将输入通过线性层投影，然后并行计算多个头的注意力，
    最后将结果拼接并再次通过线性层。
    """
    def __init__(self, d_model: int, h: int):
        """
        初始化多头注意力模块。

        Args:
            d_model (int): 模型的总维度 (embedding dim)，必须能被 h 整除。
            h (int): 注意力头的数量。
        """
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h"

        self.d_model = d_model
        self.h = h
        # d_k: 每个头的维度
        self.d_k = d_model // h

        # 定义Q, K, V的线性变换层
        self.fc_q = nn.Linear(d_model, d_model)
        self.fc_k = nn.Linear(d_model, d_model)
        self.fc_v = nn.Linear(d_model, d_model)

        # 定义最后的输出线性层
        self.fc_o = nn.Linear(d_model, d_model)

        # 用于存储注意力权重，方便可视化
        self.attn_weights = None

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask=None) -> torch.Tensor:
        """
        前向传播。

        Args:
            query (torch.Tensor): shape: (batch_size, seq_len_q, d_model)
            key (torch.Tensor): shape: (batch_size, seq_len_k, d_model)
            value (torch.Tensor): shape: (batch_size, seq_len_v, d_model)
            mask (torch.Tensor, optional): 掩码。Defaults to None.

        Returns:
            torch.Tensor: shape: (batch_size, seq_len_q, d_model)
        """
        batch_size = query.size(0)

        # 1. 线性变换
        # (batch, seq_len, d_model) -> (batch, seq_len, d_model)
        q = self.fc_q(query)
        k = self.fc_k(key)
        v = self.fc_v(value)

        # 2. 分割成h个头
        # (batch, seq_len, d_model) -> (batch, seq_len, h, d_k) -> (batch, h, seq_len, d_k)
        q = q.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        k = k.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        v = v.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)

        # 3. 计算缩放点积注意力
        # context shape: (batch, h, seq_len_q, d_k)
        # self.attn_weights shape: (batch, h, seq_len_q, seq_len_k)
        context, self.attn_weights = scaled_dot_product_attention(q, k, v, mask)

        # 4. 拼接多头输出
        # (batch, h, seq_len_q, d_k) -> (batch, seq_len_q, h, d_k)
        context = context.transpose(1, 2).contiguous()
        # .contiguous() 是为了保证在调用 .view() 之前, 张量在内存中是连续的

        # (batch, seq_len_q, h, d_k) -> (batch, seq_len_q, d_model)
        context = context.view(batch_size, -1, self.d_model)

        # 5. 通过最后的线性层
        output = self.fc_o(context)

        return output