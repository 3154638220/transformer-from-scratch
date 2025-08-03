# 项目二：从零到一，复现Transformer模型 ("Attention Is All You Need")

*   **最终目标**: 深入理解Attention机制，亲手实现一个完整的Transformer模型，并用它来解决一个简单的机器翻译任务。
*   **核心产出**:
    1.  一个模块化的Transformer模型代码库。
    2.  在一个公开的小型翻译数据集上（如Multi30k）的完整训练、评估流程。
    3.  一份高质量的`README.md`，包含对Attention、Positional Encoding、Multi-Head Attention等核心概念的图文解释。
    4.  （强烈推荐）一篇详细讲解你如何从零实现Transformer的博客，这将是你保研材料中的一大亮点。
*   **预计周期**: 3-4周。

---

## 第一阶段：核心武器的锻造 (Week 1)

**目标**: 攻克Transformer的心脏——Attention机制。

**任务：独立实现Scaled Dot-Product Attention和Multi-Head Attention模块。**

1.  **精读论文**:
    *   **反复阅读**《Attention Is All You Need》论文的第3节（Model Architecture），特别是3.2节 (Attention)。
    *   **不要只看文字**，把那张著名的Multi-Head Attention结构图放在旁边，对照着看。你的目标是能**看着白板，把这张图画出来，并解释Q, K, V的含义和数据流**。
    *   **思考**: 为什么要除以`sqrt(d_k)`？(Scale的意义)

2.  **代码实现 (在`models/attention.py`中)**:
    *   **先实现Scaled Dot-Product Attention**:
        *   写一个函数或类，输入是`query`, `key`, `value`和可选的`mask`。
        *   严格按照公式 `softmax(Q * K^T / sqrt(d_k)) * V` 来实现。
        *   **关键**: 注意PyTorch中矩阵乘法 `torch.matmul` 的使用，以及维度的变化。
    *   **再封装成Multi-Head Attention**:
        *   创建一个`MultiHeadAttention`类，继承自`nn.Module`。
        *   在`__init__`中定义需要的`nn.Linear`层，用于将输入的Q, K, V线性变换并分割成多个“头”。
        *   在`forward`方法中，调用你刚才实现的Scaled Dot-Product Attention。
        *   最后，将多个头的输出拼接(concat)起来，再通过一个线性层。

3.  **单元测试**:
    *   这是体现你工程素养的地方！新建一个`test_attention.py`文件。
    *   在里面创建一些假的Q, K, V张量（比如`torch.randn(...)`），然后调用你的Multi-Head Attention模块，检查输出的形状是否符合预期。这能确保你的核心模块在你把它集成到大模型之前就是正确的。

**第一阶段产出**: 一个经过测试、功能正确的Multi-Head Attention模块。这是整个项目最难、也最有价值的部分。攻克它，后面就一马平川了。

---

## 第二阶段：构建模型的躯干 (Week 2)

**目标**: 搭建Transformer的Encoder和Decoder层。

**任务：实现EncoderLayer, DecoderLayer, 以及完整的Encoder和Decoder。**

1.  **实现EncoderLayer (在`models/layers.py`中)**:
    *   一个EncoderLayer包含两个子层：一个是你刚实现的**Multi-Head Attention**，另一个是一个简单的**Position-wise Feed-Forward Network** (本质上就是两个线性层中间夹一个ReLU)。
    *   **关键**: 每个子层后面都跟着一个**Dropout**和**Add & Norm** (残差连接 + Layer Normalization)。你需要实现这个`SublayerConnection`的逻辑。

2.  **实现DecoderLayer**:
    *   一个DecoderLayer比EncoderLayer复杂一点，它有**三个**子层：
        1.  **Masked Multi-Head Attention**: 对Decoder自身的输入进行自注意力计算。这里的“Masked”至关重要，它能防止在预测当前词时“偷看”到未来的词。你需要学会如何创建和应用这个look-ahead mask。
        2.  **Encoder-Decoder Attention**: 它的Q来自上一个Masked MHA的输出，但K和V**来自Encoder的最终输出**。这是连接编码器和解码器的桥梁。
        3.  Position-wise Feed-Forward Network (和Encoder里的一样)。
    *   同样，每个子层后面都有Add & Norm。

3.  **堆叠成完整的Encoder和Decoder (在`models/transformer.py`中)**:
    *   实现一个`Encoder`类，它内部就是一个`nn.ModuleList`，装着N个（比如6个）我们刚才实现的`EncoderLayer`。
    *   同样实现一个`Decoder`类。
    *   不要忘了给输入加上**Positional Encoding**！你需要理解并实现这个基于sin/cos函数的位置编码公式。

**第二阶段产出**: 完整的Encoder和Decoder模块。你的Transformer模型已经初具雏形。

---

## 第三阶段：组装与实战 (Week 3-4)

**目标**: 将所有部件组装成一个端到端的模型，并进行训练和评估。

**任务：在一个机器翻译任务上训练并测试你的Transformer。**

1.  **数据预处理 (在`data.py`中)**:
    *   **选择数据集**: 推荐使用`Multi30k`，它是一个德语-英语的小型翻译数据集，`torchtext`库里有现成的加载方法。
    *   **构建词典 (Vocabulary)**: 你需要为源语言（德语）和目标语言（英语）分别构建词典，将每个词映射到一个唯一的ID。需要处理特殊字符，如`<unk>` (未知词), `<pad>` (填充符), `<bos>` (句子开头), `<eos>` (句子结尾)。
    *   **数据加载**: 编写数据加载逻辑，将文本句子转换成ID序列，并进行填充(padding)使同一批次内的句子长度相同。

2.  **组装最终模型 (在`models/transformer.py`中)**:
    *   创建一个`Transformer`主类。
    *   它内部包含你的Encoder, Decoder，以及源语言和目标语言的Embedding层，和一个最后的线性层（用于将Decoder的输出映射到整个目标词典的概率分布上）。

3.  **训练与评估**:
    *   **损失函数**: 使用`nn.CrossEntropyLoss`，但要注意忽略掉`<pad>`位置的损失。
    *   **优化器**: 论文中推荐使用Adam，并配合一个特殊的学习率调度器(Learning Rate Scheduler)。你可以先用固定的学习率跑通，再挑战实现这个调度器。
    *   **训练循环**: 编写训练循环。
    *   **评估/推理 (Inference)**: 编写一个翻译函数。这个过程叫做“Greedy Search”或“Beam Search”。输入一个德语句子，你的模型需要一个词一个词地生成英语翻译，直到遇到`<eos>`标志。

4.  **文档与总结**:
    *   在你项目的`README.md`中，详细解释你的实现思路。
    *   把你画的Attention图、Positional Encoding的解释都放上去。
    *   展示一些翻译结果的例子，包括好的例子和坏的例子，并尝试分析为什么会出错。