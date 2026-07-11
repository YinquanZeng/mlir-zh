# 'vector' 方言（Dialect）

**在向该方言中添加任何操作之前，请先在[论坛](https://llvm.discourse.group/c/mlir/31)上发布 RFC 征求意见。**

[TOC]

MLIR 支持多维 `vector` 类型以及作用于这些类型的自定义操作。通用、可重定向的高阶 `vector` 类型（`n` 维，`n > 1`）是一种结构化类型，携带有益于程序变换的语义信息。本文介绍了 MLIR 中现有的可重定向抽象机制——它们作用于 `vector` 类型的 SSA 值，同时还阐述了可面向具体硬件生成目标指令的模式重写（pattern rewrite）与降级（lowering）方案。这些抽象用于分离 `memref`（即缓冲区）操作与 `vector` 值操作的关注点。本文并非全新提案，而是对现有 MLIR 组件及其设计原理的文字说明。

## 在代码生成基础设施中的定位

下图是近期随 [StructuredOps 抽象](https://drive.google.com/corp/drive/u/0/folders/1sRAsgsd8Bvpm_IxREmZf2agsGU2KvrK-)一同发布的内容，展示了 MLIR 中现有各类降级路径下的代码生成流程。


下图旨在将 `vector` 方言从复杂的代码生成路径中剥离出来，聚焦于作用于标准类型与 `vector` 类型的计算承载操作（payload-carrying op）。该图并非一成不变的既定事实，也不代表当前的完整实现，而是用于阐释 MLIR 中的抽象分层思想。



这种设计分离了两类关注点：
1.  定义 `vector` 类型上的高效操作；
2.  针对 `memref`、循环以及其他结构化操作（`HLO`、`LHLO`、`Linalg` 等）的程序分析与变换。

展望未来，我们可以明确一个方向：我们构建的 `vector` 级原语层级越高，并且代码生成（或用户/语言层面）能够直接面向这些原语，开发任务就越简单，能表达的模式就越复杂，最终性能也会越好。

## 通用可重定向 Vector 级方言的组成

MLIR 中现有的 `vector` 级方言，与以下自底向上的抽象层级相关：

1.  **LLVM 层级**：通过数据结构、指令和 intrinsic 在 `LLVMIR` 中表示。
2.  **硬件向量层级（Hardware Vector level, HWV）**：与硬件指令集（HW ISA）几乎一一对应的机器特定操作与类型集合。例如：
    - 面向 `CUDA` 的 `NVVM` 方言，包含 tensor core 相关操作；
    - 面向专用加速器的内部方言；
    - 未来可能新增 `CPU` 方言，以更紧密地对接 `LLVM` intrinsic，以及其他面向特定硬件的方言。
    理想情况下，该层级应尽可能从 `LLVM` 层级自动生成。
3.  **虚拟向量层级（Virtual Vector level, VV）**：虚拟的、与硬件无关的操作集合，其设计参考了 HWV 层级的开销模型。更高层的抽象（代码生成、自动向量化、潜在的向量语言等）都面向这一层级。

现有的通用可重定向 `vector` 级方言，与以下自顶向下的重写与转换流程相关：

1.  由 MLIR `PatternRewrite` 基础设施执行的重写模式，用于逐步降级到越来越贴近 HWV 的实现。部分模式是方言内的 `VV -> VV` 变换，部分是 `VV -> HWV` 的转换。
2.  `虚拟向量 -> 硬件向量` 的降级目前通过一组手动编写的 MLIR 降级模式定义。
3.  `硬件向量 -> LLVM` 的降级目前是手动实现的机械化流程，未来应当自动化，尽可能贴合 `LLVM -> 硬件向量` 的操作生成逻辑。

## 现有基础设施简介

### LLVM 层级

在 CPU 上，`n` 维 `vector` 类型目前会降级为 `!llvm<array<vector>>` 形式。具体来说：
- 定长向量 `vector<4x8x128xf32>` 会降级为 `!llvm<[4 x [ 8 x < 128 x float >]]>`；
- 可伸缩向量 `vector<4x8x[128]xf32>` 会降级为 `!llvm<[4 x [ 8 x < vscale x 128 x float >]]>`。

在子向量访问方式，以及 `llvm.extractelement`、`llvm.insertelement` 和 `llvm.shufflevector` 的使用上，存在多种设计权衡。[LLVM 降级权衡](#llvm-lowering-tradeoffs) 一节将深入探讨当前的设计选择与取舍。

注意：尽管 LLVM 支持可伸缩向量的数组，但要求必须是由一维可伸缩向量组成的定长数组。这意味着可伸缩维度不在末尾的向量类型（例如 `vector<4x[8]x128xf32>`）无法转换为 LLVM 类型。

最后，MLIR 对可伸缩向量的定义与 LLVM 一致（参见 [VectorType](https://llvm.org/docs/LangRef.html#vector-type)）：
> 对于可伸缩向量，元素总数是指定元素数的常数倍（该倍数称为 vscale）；vscale 是编译期未知的正整数，在运行时对所有可伸缩向量是同一个与硬件相关的常量。因此，特定可伸缩向量类型的大小在 IR 中是恒定的，尽管其确切字节大小要到运行时才能确定。

### 硬件向量操作（Hardware Vector Ops）

硬件向量操作按目标平台分别实现为独立方言。对于内部硬件，我们会自动生成对应的硬件方言。对于 `GPU`，`NVVM` 方言提供了 `mma.sync`、`shfl` 等操作及相关测试。

对于 `CPU`，相关设计仍在演进中，因为该层级的抽象与 `LLVMIR` 非常接近。是否需要一个通用的 `CPU` 方言目前尚无定论，但为所有目标平台保持一致的抽象层级，并且即使面向 `LLVM` 也在 MLIR 中基于开销模型做出降级决策，看起来是合理的。未来可以扩展专用 `CPU` 方言，用于承载那些 LLVM 窥孔优化无法很好支持、同时 MLIR 核心类型也支持的特性（例如可伸缩向量）。

### 虚拟向量操作（Virtual Vector Ops）

目前 `n` 维 `vector` 类型上已有的 Arith 与 Vector 方言操作包括：

```mlir
// 生成 vector<3x7x8xf32>
%a = arith.addf %0, %1 : vector<3x7x8xf32>
// 生成 vector<3x7x8xf32>
%b = arith.mulf %0, %1 : vector<3x7x8xf32>
// 生成 vector<3x7x8xf32>
%c = vector.broadcast %1 : f32 to vector<3x7x8xf32>

%d = vector.extract %0[1]: vector<7x8xf32> from vector<3x7x8xf32>
%e = vector.extract %0[1, 5]: vector<8xf32> from vector<3x7x8xf32>
%f = vector.outerproduct %0, %1: vector<4xf32>, vector<8xf32>      // 结果为 vector<4x8xf32>
%g = vector.outerproduct %0, %1, %2: vector<4xf32>, vector<8xf32>  // 加入 %2 时为融合乘加 fma

// 返回类型为 vector<2x2x16xf32> 的切片
%h = vector.strided_slice %0
    {offsets = [2, 2], sizes = [2, 2], strides = [1, 1]}:
  vector<4x8x16xf32>

%i = vector.transfer_read %A[%0, %1]
    {permutation_map = (d0, d1) -> (d0)}:
  memref<7x?xf32>, vector<4xf32>

vector.transfer_write %f1, %A[%i0, %i1, %i2, %i3]
    {permutation_map = (d0, d1, d2, d3) -> (d3, d1, d0)} :
  vector<5x4x3xf32>, memref<?x?x?x?xf32>
```

Vector 操作的列表仍在不断演进，最佳跟踪方式是关注 [VectorOps.td](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td) ODS 文件的更新（构建时会在本地自动生成 Markdown 文档，填充到 [Vector 文档](https://github.com/llvm/llvm-project/blob/main/mlir/docs/Dialects/Vector.md) 中）。

近期的扩展都由具体的实际用例驱动。其中一个代表性用例是 `vector.contract` 操作，它将 StructuredOps 抽象的设计原则应用到了 `vector` 类型上。

### 虚拟向量重写模式

目前在 `VV->VV` 层级存在以下重写模式：

1.  现已停用的 `MaterializeVector` Pass 曾通过展开（unroll）将粗粒度虚拟 `vector` 上的操作合法化为细粒度虚拟 `vector` 上的操作。该逻辑已被重写为可重定向的、针对 `vector` 操作与类型的 unroll-and-jam 模式。
2.  `vector_transfer` 操作的降级会将向量加载/存储操作，合法化为带置换的标量加载/存储循环。随着 VV 层级的 `vector` 操作逐步完善，这一逻辑应演进为向量加载/存储 + `mask` 操作的循环形式。

整体方向是增加更多虚拟向量层级的操作，并实现更多实用的 `VV -> VV` 重写，作为可组合的模式供 PatternRewrite 基础设施迭代应用。

### 虚拟向量到硬件向量的降级

目前 `VV -> HWV` 的降级逻辑通过 C++ 实现（例如参见 [VectorOuterProductOp 降级实现](https://github.com/tensorflow/mlir/commit/957b1ca9680b4aacabb3a480fbc4ebd2506334b8)）。

从虚拟向量层级出发、面向 `LLVM` 目标的简单转换测试可参考 [vector-to-llvm.mlir](https://github.com/llvm/llvm-project/blob/main/mlir/test/Conversion/VectorToLLVM/vector-to-llvm.mlir)。

## 设计原理（Rationale）

### 硬件是具备最小粒度的「向量」机器

高维 `vector` 在现代高性能计算（HPC）硬件中无处不在。理解通用可重定向 `vector` 级方言的一种视角是：它操作的 `vector` 类型都是「最优向量大小」的倍数，这样硬件就可以高效地实现一组高阶原语（例如当硬件向量大小为 `vector<4x8xf32>` 时，软件层面使用 `vector<8x8x8x16xf32>`）。

一些典型的向量大小包括：
1.  **CPU**：`vector<硬件向量大小 * k>`、`vector<核心数 * k’ x 硬件向量大小 * k>`，以及 `vector<插槽数 x 核心数 * k’ x 硬件向量大小 * k>`
2.  **GPU**：`vector<warp 大小 * k>`、`vector<warp 大小 * k x float4>`，以及适配 tensor_core 大小的 `vector<warp 大小 * k x 4 x 4 x 4>`
3.  **其他加速器**：n 维 `vector` 是硬件中的一等公民。

根据目标平台的不同，大小不是硬件向量倍数的操作可能生成性能较差的代码（例如经过 `LLVM` 合法化流程），也可能完全无法合法化（例如某些不支持的加速器，在特定操作与类型组合下）。

### 规避的变换问题

`vector<16x32x64xf32>` 这样的虚拟向量是一种粗粒度类型，可以被「展开」为硬件特定的大小。多维展开因子由 IR 中的 `vector` 类型承载。展开之后，就可以执行传统的指令级调度。

通过基于 `vector` SSA 值的抽象，以下关键变换（以及配套的分析与结构约束）被完全规避：
1.  循环展开与 unroll-and-jam。
2.  为寄存器复用而进行的循环与访存重排。
3.  加载到存储的转发以及 Mem2reg。
4.  从细粒度 `vector` 形式向上粗化（提升）。

注意：`vector` 语境下的「展开」对应部分循环 unroll-and-jam，而非完全展开。因此它可以在适用场景下与软件流水线（SW pipelining）结合，并且不会导致指令缓存膨胀。

### 不在讨论范围内的核心话题：自动向量化

本文不讨论一个重要话题：自动向量化（即自动从标量提升到 n 维 `vector` 操作与类型）。简而言之：当第一个「超级向量化」原型实现时，MLIR 还远不如今天成熟。随着我们在 `VV -> HWV` 方向上构建更多抽象，现在有机会重新审视 MLIR 中的向量化问题。

由于该话题涉及代码生成抽象，严格来说不在本文综述的范围内，但结合结构化操作的类型表示，以及向量化变换如何跨方言复用，仍有很多值得讨论的内容。特别是，MLIR 允许定义任意粒度的方言，天然适合渐进式降级。

可以认为：基于「循环+操作」抽象的自动向量化，本质上是恢复已经丢失的结构信息。反之，只要 IR 处于合适的形式，向量化就可以通过简单的模式重写来实现。例如，对语义等价于矩阵乘的 `linalg.generic` 操作进行向量化，[用一个模式就能轻松实现](https://github.com/tensorflow/mlir/commit/bff722d6b59ab99b998f0c2b9fccd0267d9f93b5)。

事实上，当面向 `vector.contract` 操作时，这个模式可以轻松推广到任意类型的收缩（contraction），以及任意运算域（`+/*`、`min/+`、`max/+`、`or/and`、`logsumexp/+` 等）。换句话说，相比仿射循环，基于更高层级的通用抽象进行开发，能让复杂的变换变得显著更简单，并且可以在更细的粒度上组合。

无论是否存在自动向量化器，开发者都可以基于 VectorOps 方言构建一套概念性的向量语言，通过在 IR 中直接表达 `vector` 并配合简单的模式重写来搭建端到端模型。[EDSC](https://github.com/llvm/llvm-project/blob/main/mlir/docs/EDSC.md) 提供了一种直接在 C++ 中使用这种概念语言的简便方式。

## 命名讨论

对于将 n 维抽象层级命名为 `vector`，存在不同意见：因为大多数人会将 `vector` 与一维向量关联起来。但另一方面，`vector` 在 MLIR 中本身就是一等的 n 维值。

有人提议使用 Tile 作为替代名称，它更能体现高维含义，但这个词在编译器与硬件领域被过度使用了。目前我们统一使用 `n` 维 `vector` 的命名，同时欢迎更好的命名建议。

## 0 维向量

MLIR 允许使用 0 维向量（也写作 0-D 向量 / 0D 向量）。例如，包含单个标量的 f32 向量可以表示为 `vector<f32>`。这类似于 TensorFlow 中的 `tensor<f32>` 类型，以及 MLIR 中的 `memref<f32>` 类型。

通常，0 维 `vector` 可以当作标量看待。0 维 `vector`、`tensor` 和 `memref` 的好处是，能简化来自 TensorFlow 等各类前端的代码降级，也更容易处理一些边界场景，例如将循环从 1 维展开到 0 维的情况。

## LLVM 降级的权衡

本节介绍将 MLIR n 维向量类型及其操作降级到 LLVM-IR 时涉及的权衡。暂且搁置 [LLVM Matrix](http://lists.llvm.org/pipermail/llvm-dev/2018-October/126871.html) 提案，此处假设 LLVM 仅内建支持一维向量。与 LLVM Matrix 提案的关系将在本文末尾讨论。

LLVM 指令带有 `llvm.` 方言前缀（例如 `llvm.insertvalue`），根据 [LLVM 语言参考](https://llvm.org/docs/LangRef.html)，这类操作仅作用于一维向量与聚合类型。MLIR 操作带有 `vector.` 方言前缀（例如 `vector.insert`），这类操作仅作用于 MLIR 的 n 维 `vector` 类型。

### 将 n 维向量类型降级到 LLVM 的可选方案

考虑一个秩为 n、静态大小为 `{s_0, ... s_{n-1}}` 的向量（即 MLIR 类型 `vector<s_0x...s_{n-1}xf32>`）。将这种 n 维 MLIR 向量类型降级为 LLVM 表示，有以下几种方式：

1.  **一维向量的嵌套聚合类型**：在 MLIR LLVM 方言中表示为 `!llvm."[s_0x[s_1x[...<s_{n-1}xf32>]]]">`（MLIR 当前的降级方式）。
2.  **展平为一维向量**：在 MLIR LLVM 方言中表示为 `!llvm<"(s_0*...*s_{n-1})xfloat">`。
3.  **两者的混合**。

我们将讨论选择不同方案时的多重权衡。需要注意的是，「两者混合」本质上等价于「一维向量的嵌套聚合类型」加上一个 `vector.cast` 操作——通过 `vector.cast %0: vector<4x8x16x32xf32> to vector<4x4096xf32>` 这样的操作，可以展平最内侧的 k 个维度。

### 来自 LLVM 的约束（参见 LangRef）

第一个约束已经提过：LLVM 原生仅支持一维 `vector` 类型。其他约束与 LLVM 中向量和[聚合类型](https://llvm.org/docs/LangRef.html#aggregate-types)的区别相关：
> 聚合类型是派生类型的子集，可以包含多个成员类型。数组和结构体属于聚合类型。向量不属于聚合类型。

这种区别也体现在部分操作中。对于一维向量，可以使用 `llvm.extractelement`、`llvm.insertelement` 和 `llvm.shufflevector`，它们直接支持动态索引。对于 n>1 的 n 维向量（在 LLVM 层面属于聚合类型），只能使用限制更严格的 `llvm.extractvalue` 和 `llvm.insertvalue`，它们仅接受静态索引。聚合类型没有直接的 shuffle 支持。

接下来的表述（参见语言参考 [结构体类型](https://llvm.org/docs/LangRef.html#structure-type)）阐释了一个在 MLIR 中也同样存在的经典权衡：「值类型」（受 SSA use-def 链约束）与「内存类型」（受别名与副作用约束）的权衡：
> 内存中的结构体通过 `load` 和 `store` 访问，需先用 `llvm.getelementptr` 指令获取指向字段的指针。寄存器中的结构体通过 `llvm.extractvalue` 和 `llvm.insertvalue` 指令访问。

对应到 MLIR 中，`llvm.getelementptr` 作用于内存中 n 维向量的指针。对于位于寄存器中的 n 维向量值，我们可以使用 `vector.extract` 和 `vector.insert`，它们不接受动态索引。注意，这与下文讨论的硬件考量是一致的。

另一种方案是使用 LLVM 一维 `vector` 类型，这样就可以使用 `llvm.extractelement`、`llvm.insertelement` 和 `llvm.shufflevector`，这些操作支持动态索引。这意味着需要将 MLIR n 维向量展平降级为 LLVM 一维向量。

这其中涉及多重权衡，会影响编程模型、实际硬件执行效果，以及代码生成可见与隐藏的内容。以下各节将展开讨论。

### 嵌套聚合方案

**优点**：
1.  编码自然：n 维向量对应一维向量之上的 (n-1) 维聚合。
2.  无需在各处插入线性化/反线性化逻辑。
3.  对 (n-k) 维聚合使用 `llvm.insertvalue` / `llvm.extractvalue` 非常自然。
4.  对一维向量使用 `llvm.insertelement` / `llvm.extractelement` / `llvm.shufflevector` 非常自然。

**缺点**：
1.  `llvm.insertvalue` / `llvm.extractvalue` 仅接受静态索引，不支持动态索引。
2.  对非最内侧维度进行动态索引需要往返内存。
3.  LLVM 中的特殊 intrinsic 与原生指令都作用于一维向量。不过得益于可以展平最内侧维度的 `vector.cast` 操作（例如 `vector.cast %0: vector<4x8x16x32xf32> to vector<4x4096xf32>`），这在实际中并不会构成限制（详见代码生成影响部分的宏观分析）。

### 展平为一维向量方案

**优点**：
1.  整个降级后的 n 维向量都可以使用带动态索引的 `insertelement` / `extractelement` / `shufflevector`。
2.  可以直接支持各类特殊 intrinsic 与原生指令。

**缺点**：
1.  各处都需要线性化/反线性化逻辑，转换复杂。
2.  用动态索引掩盖了真实的硬件结构：归根结底，硬件向量大小通常是固定的，大于硬件大小的向量需要拆分为多个硬件向量来存放。
3.  难以通过窥孔优化生成优质代码：任意的动态访问，尤其是跨硬件向量边界的访问，很难形成规整的访问模式。

### 讨论

#### 硬件向量及其对软件与编程模型的影响

时至今日，LLVM 模型仅支持一维向量类型。这并不意外，因为历史上绝大多数硬件都只支持一维向量寄存器。我们注意到，多家硬件厂商正在逐步演进到更高维度的物理向量。

在下面的讨论中，我们假设硬件向量大小是一维的，软件向量大小是 n 维（n >= 1）。如果硬件是二维向量、软件是 n>=2 维，讨论逻辑也完全一致。

在这种设定下，大多数硬件都有一个向量寄存器堆，其中的向量数量是固定的。根据软件向量抽象的秩与大小，以及硬件向量的大小和寄存器数量，一个 n 维软件向量类型在程序的特定位置，可能需要由多个一维硬件向量寄存器 + 内存位置组合来承载。

物理硬件约束对编程模型的影响是：无法跨硬件寄存器进行动态索引——寄存器堆通常不能被动态索引。这是因为寄存器编号是固定的，要么显式展开以得到固定的寄存器编号，要么走内存。CUDA 程序员对这个约束很熟悉：声明 `private float a[4]` 之后，如果用动态值去索引，就会导致所谓的「本地内存」使用（即往返内存）。

#### 对代码生成的影响

MLIR n 维向量类型降级到 LLVM 时，目前表示为一维向量组成的 (n-1) 维数组。这带来了前文讨论的静态/动态索引差异：MLIR 中 n 维向量上的 `extractelement`、`insertelement` 和 `shufflevector` 仅支持静态索引；动态索引只在最内侧的一维向量上有效，外侧的 (n-1) 维不支持。其他情况都需要显式的加载/存储操作。

这对代码生成的影响如下：
1.  围绕 `vector` 值的循环属于向量值的间接寻址，必须基于 n 维向量类型的显式加载/存储操作来实现。
2.  一旦 n 维 `vector` 类型被加载为 SSA 值（最终降级后，它可能存放在 n 个寄存器中，也可能发生溢出），就可以将其展开为更小的 k 维 `vector` 类型与对应硬件的操作。MLIR 的这一层代码生成，与 LLVM 流水线后期才进行的寄存器分配和溢出相关。
3.  硬件可能支持大于一维的向量，并提供在这些向量内进行间接寻址的 intrinsic。通过显式的 `vector_cast` 操作，可以将 MLIR k 维向量类型与操作转换为 LLVM 一维向量 + intrinsic，从而对接这些硬件能力。

反之，我们认为直接降级为线性化的抽象，会给人一种「可以跨寄存器进行神奇动态索引」的错觉，从而掩盖了与内存访问相关的代码生成复杂度。我们更倾向于在 MLIR 中将这些问题显式化，让代码生成可以去探索各种权衡。不同的硬件在上述三个步骤的大小选择上，会有不同的权衡策略。

在 MLIR 层级做出的决策，会影响到 LLVM 流水线很靠后的阶段（寄存器分配之后）。我们不打算将寄存器分配与溢出的建模问题显式暴露到 MLIR 中。相反，每个目标平台会提供一组「最优」的目标操作与 n 维向量类型，并附带开销模型，供 MLIR 层的 PatternRewriter 选择使用。MLIR 层的开销是抽象的，仅用于排序，而非精确的性能建模。未来这些开销将可以通过学习得到。

#### 对加速器降级的影响

要面向原生支持高维向量的加速器，我们可以从 MLIR 的一维或 n 维向量出发，使用 `vector.cast` 将最内侧的维度展平为 `vector<Kxf32>` 形式的一维向量（K 为合适的常量）。这样现有的 LLVM-IR 降级流程就可以直接复用，再加上加速器专属 intrinsic 的扩展即可。

降级 `vector.cast` 是加速器专属向量方言的职责（参见前文的代码生成流程图）。加速器到 LLVM 的降级，会包含一系列「加速器 -> 加速器」的重写来完成类型转换，再配合「加速器 -> LLVM」的转换，以及作用于一维 `vector<Kxf32>` 的 intrinsic。

其中部分重写可能需要额外处理，尤其是涉及规约（reduction）时。例如，当 `K != K1 * … * Kn` 时的 `vector.cast %0: vector<K1x...xKnxf32> to vector<Kxf32>`，以及 `vector.cast %0: vector<4x4x17xf32> to vector<Kxf32>` 这类任意的不规则转换，可能需要引入掩码和向量内 shuffle，性价比很低甚至不可行，即开销无穷大。

但如果 `K = K1 * … * Kn`，那么 `vector.cast %0: vector<K1x...xKnxf32> to vector<Kxf32>` 几乎就是空操作。

随着我们逐步构建加速器专属的抽象，我们希望实现可重定向的代码生成：CPU、GPU 和加速器都使用同一套基础设施，仅需补充额外的 MLIR 模式与开销模型。

#### 对调用外部向量函数的影响

在调用外部函数时，我们可能（大概率）还需要额外做线性化处理。

### 与 LLVM 矩阵类型提案的关系

LLVM 矩阵提案提出于一年前，此前一度停滞，直到近期才有进展。就当前形式而言，它仅支持二维矩阵类型，且操作通过 LLVM intrinsic 实现。

相比之下，MLIR 处于更高的抽象层级，支持将通用 n 维向量类型上的通用操作，降级为一维 LLVM 向量的聚合。未来，即便 MLIR 仍需要更高层的抽象，面向 CPU 时降级到 LLVM 矩阵抽象也可能是合理的。

另一方面需要注意的是，随着 MLIR 向 LLVM 靠拢，本文描述的内容可能成为统一的抽象目标——大家都面向它来做一维向量的开发，而 LLVM 矩阵提案可以看作这项工作的一个子集。

### 结论

LLVM 矩阵提案中的展平一维向量设计，在有专用 intrinsic 的硬件特定场景下是优秀的。对于寄存器层级的寄存器分配、指令级并行，以及软件流水线/模调度优化来说，这是很好的抽象。

但 MLIR 代码生成工作在更高的抽象层级，我们希望面向比硬件粒度更粗的向量操作，在其上应用 unroll-and-jam，并匹配跨多个硬件向量的模式。这使得「一维向量的嵌套聚合类型」成为 MLIR 降级的理想抽象，原因如下：
1.  它没有掩盖缓冲区与值语义、内存子系统相关的复杂度；
2.  它不依赖 LLVM 从过低的抽象层级「神奇地」搞定所有事情。

通过显式的 `vector.cast` 操作，我们依然可以在一维 LLVM 世界中使用各类专用 intrinsic。

## 操作

[include "Dialects/VectorOps.md"]