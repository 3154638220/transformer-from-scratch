# 文件路径: tests/test_attention.py

import torch
# 确保你的项目根目录在Python路径中，这样才能导入models
# 如果在VSCode等IDE中，通常会自动处理
# 如果在命令行中运行，可能需要设置PYTHONPATH=.
from models.attention import MultiHeadAttention

def test_multi_head_attention_shape():
    """
    测试MultiHeadAttention模块的输入输出形状是否正确。
    """
    print("Running test for MultiHeadAttention shape...")

    # --- 参数定义 ---
    batch_size = 4
    seq_len = 10   # 序列长度
    d_model = 512  # 模型维度
    h = 8          # 头数

    # --- 创建模型 ---
    try:
        mha = MultiHeadAttention(d_model, h)
        print("Model created successfully.")
    except Exception as e:
        print(f"Failed to create model: {e}")
        assert False, "Model creation failed."

    # --- 创建假的输入张量 ---
    # 在自注意力中, q, k, v 是相同的
    # 假设输入是一个 embedding 后的张量
    x = torch.randn(batch_size, seq_len, d_model)
    print(f"Input tensor shape (x): {x.shape}")

    # --- 前向传播 ---
    try:
        output = mha(query=x, key=x, value=x, mask=None)
        print(f"Output tensor shape: {output.shape}")
    except Exception as e:
        print(f"Forward pass failed: {e}")
        assert False, "Forward pass failed."

    # --- 检查输出形状 ---
    expected_shape = (batch_size, seq_len, d_model)
    assert output.shape == expected_shape, f"Shape mismatch! Expected {expected_shape}, got {output.shape}"

    print("Test passed! Output shape is correct.")
    print("-" * 30)

def test_multi_head_attention_masking():
    """
    测试MultiHeadAttention模块的masking功能是否正常工作。
    """
    print("Running test for MultiHeadAttention masking...")

    # --- 参数定义 ---
    batch_size = 1
    seq_len = 5
    d_model = 8
    h = 2

    mha = MultiHeadAttention(d_model, h)
    
    # 创建一个假的输入
    x = torch.randn(batch_size, seq_len, d_model)

    # 创建一个掩码，只允许第一个query关注第一个key
    # mask shape: (batch_size, 1, seq_len, seq_len)
    mask = torch.zeros(batch_size, 1, seq_len, seq_len)
    mask[:, :, 0, 0] = 1 # 第0个query只能看到第0个key
    mask[:, :, 1, :2] = 1 # 第1个query能看到第0,1个key
    # ...以此类推，这是一个下三角矩阵的例子(look-ahead mask)
    
    _ = mha(query=x, key=x, value=x, mask=mask)
    
    # 取出内部的注意力权重进行检查
    attn_weights = mha.attn_weights # shape: (batch, h, seq_len, seq_len)
    
    # 检查第0个query的注意力权重
    # 它只能关注第0个key，所以它的注意力权重在第0个key上应为1，其余为0
    first_query_attn = attn_weights[0, :, 0, :]
    assert torch.allclose(first_query_attn.sum(dim=-1), torch.tensor([1.0, 1.0])), \
        f"Attention for first query should sum to 1, but got {first_query_attn.sum(dim=-1)}"
    assert first_query_attn[0, 0] > 0.99, f"First query should only attend to first key, but got weights {first_query_attn[0]}"
    assert torch.all(first_query_attn[0, 1:] < 1e-6), f"First query should not attend to other keys, but got weights {first_query_attn[0]}"
    
    print("Masking test passed! Attention weights are correctly masked.")
    print("-" * 30)


if __name__ == '__main__':
    test_multi_head_attention_shape()
    test_multi_head_attention_masking()