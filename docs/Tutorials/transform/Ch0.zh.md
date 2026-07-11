# 第 0 章：「结构化」Linalg 运算入门

在开始 Transform 方言教程之前，我们先简要了解**结构化操作（Structured Operations）** 的概念及其在 Linalg 方言中的实现。注意：Transform 方言并不依赖结构化操作，反之亦然。二者在 Transform 方言发展初期共同演进，因此针对结构化操作的变换子集目前最成熟，也最适合作为教程示例。如果你已经熟悉这一概念，可以直接跳到第 1 章。

结构化代码生成的核心思想是：尽可能长久地保留计算结构，以支撑各类变换的执行；甚至可以专门设计能够支持特定变换的 IR 抽象。

## 统一逐元素扩展

考虑 MLIR 中一个简单的标量算术加法操作，在支持浮点运算的大多数架构上，它可以直接映射为一条机器指令：

```mlir
%2 = arith.addf %0, %1 : f32
```

这一操作可以很自然地扩展为对一维向量的所有元素统一执行，向量机通常也提供对应的指令支持：

```mlir
%2 = arith.addf %0, %1 : vector<8xf32>
```

只有少数现代指令集支持二维及更高维的向量指令。但在 MLIR 中，我们可以透明地将统一逐元素操作扩展到任意秩的向量：

```mlir
%2 = arith.addf %0, %1 : vector<8x4xf32>
%5 = arith.addf %3, %4 : vector<2x2x2x2x2x2x2xf32>
```

可以看到，MLIR 的向量算术运算保留了「统一逐元素执行」的结构。编译器可以利用这一结构进行优化，例如拆分为目标平台支持的低秩操作，或是在硬件支持融合指令时将乘法与加法融合——如果换成一百个乘法后跟一百个加法的平铺形式，做这类融合会复杂得多。

## 归约（Reduction）

有时我们需要将向量的所有元素相加得到一个标量。部分平台提供了专用的归约指令，另一些平台则可以通过相邻元素加法、元素重排等指令组合实现相同效果。

MLIR 的 Vector 方言定义了专门的操作，用于显式表示向量内归约：

```mlir
%1 = vector.reduction <add>, %0 : vector<8xf32> into f32
```

当硬件不支持时，这类操作可以转换为循环形式：

```mlir
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c8 = arith.constant 8 : index
%init = arith.constant 0.0 : f32
%result = scf.for %i = %c0 to %c8 step %c1 iter_args(%partial = %init) -> (f32) {
  %element = vector.extract %0[%i] : f32 into vector<8xf32>
  %updated = arith.addf %partial, %element : f32
  scf.yield %updated : f32
}
```

即便硬件提供了专用指令，根据指令延迟和寄存器压力的不同，有时使用循环（配合展开）反而更优。将操作保留为单条归约的高层结构，可以让编译器明确知道这是一次向量内归约，从而灵活选择实现方式。

## 收缩（Contraction）

收缩是归约的泛化形式：先将两个向量的对应元素相乘，再对结果做加法归约。简单的加法归约可以看作其中一个向量全为乘法单位元 `1.0` 的特殊收缩。收缩为编译器提供了更大的优化空间，MLIR 中也有专门的操作来表示它：

```mlir
// 加法的单位初始值
%init  = arith.constant 0.0 : f32
// 乘法的单位元
%ones = arith.constant dense<1.0> : vector<8xf32>
// 实际收缩操作
%result = vector.contract {
  indexing_maps = [affine_map<(i) -> (i)>,
                   affine_map<(i) -> (i)>,
                   affine_map<(i) -> ()>],
  iterator_types = ["reduction"]
} %0, %ones, %init : vector<8xf32>, vector<8xf32> into f32
```

注意其中的 `affine_map` 表达式，它描述了向量元素的索引方式。我们可以用等价的伪代码循环来直观理解其含义：

```
for i in 0 to 8:
  init += p0[i] * ones[i]
```

`%0` 和 `%ones` 都使用循环归纳变量 `i` 进行索引，对应仿射映射右侧的 `(i) -> (i)`；而 `%init` 不随循环变量变化，对应仿射映射 `(i) -> ()`。

和统一逐元素扩展类似，MLIR 的向量收缩并不局限于一维。在二维及更高维的场景中，可以额外指定哪些维度参与归约、哪些维度被保留。这通过 `iterator_types` 属性实现：对每个维度标注为归约（`"reduction"`）或并行（`"parallel"`）。

以下是一个三维收缩的例子，它等价于矩阵乘法：

```mlir
%result = vector.contract {
  indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                   affine_map<(i, j, k) -> (k, j)>,
                   affine_map<(i, j, k) -> (i, j)>],
  iterator_types = ["parallel", "parallel", "reduction"]
} %lhs, %rhs, %init: vector<8x10xf32>, vector<10x16xf32> into vector<8x16xf32>
```

对照索引映射，很容易写出对应的循环形式：

```
for i in 0 to 8:
  for j in 0 to 16:
    for k in 0 to 10:
      init[i, j] += lhs[i, k] * rhs[k, j]
```

保留收缩这种高层结构，可以让编译器更容易识别矩阵乘法、点积等典型运算，也能更自由地生成低层操作，以利用高级指令甚至预生成的微内核。

## 内存上的通用操作

到目前为止我们讨论的都是寄存器中向量上的操作。类似的收缩抽象也可以定义在内存之上：

```mlir
linalg.generic {
  indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                   affine_map<(i, j, k) -> (k, j)>,
                   affine_map<(i, j, k) -> (i, j)>],
  iterator_types = ["parallel", "parallel", "reduction"]
} ins(%lhs, %rhs : memref<8x10xf32>, memref<10x16xf32>)
  outs(%init : memref<8x16xf32>) {
^bb0(%lhs_one: f32, %rhs_one: f32, %init_one: f32):
  %0 = arith.mulf %lhs_one, %rhs_one : f32
  %1 = arith.addf %init_one, %0 : f32
  linalg.yield %1 : f32
}
```

这段代码看起来更复杂，我们逐层拆解：
- `indexing_maps` 和 `iterator_types` 与前面向量收缩的**完全一致**。
- 操作数被分为两类：
  - `in` 操作数：仅被操作读取的缓冲区；
  - `out` 操作数：会被读取并更新的缓冲区。

在向量上不需要这种区分，因为 MLIR 中向量是只读的（SSA / 函数式形式），「修改向量」的操作实际是生成了一个新向量。

此外，该操作包含一个**区域（region）**，显式写出了收缩中原本隐式的乘法和加法运算。区域的基本块参数对应从缓冲区读取的单个元素：前两个对应 `in` 操作数，最后一个对应 `out` 操作数。区域 yield 出的值会被「写回」`out` 操作数，并作为下一次区域执行的最后一个块参数。

注意：区域针对不同元素元组的执行顺序没有规定；对 `out` 缓冲区的整体写入会在操作结束时一次性完成。

## 「循环」融合

由于 `linalg.generic` 的区域可以包含任意数量的操作，我们可以通过在区域内串联更多运算，实现隐式循环的「融合」。

以机器学习中常见的 ReLU 激活层为例，定义为 `relu(x) = max(0, x)`。我们可以用单个 `linalg.generic` 操作通过「比较-选择」的方式实现，不需要为比较结果分配临时缓冲区，也不需要重复外层循环：

```mlir
linalg.generic {
  indexing_maps [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
  iterator_types = ["parallel"]
} ins(%in : memref<?xf32>) outs(%out : memref<?xf32>) {
^bb0(%in_one : f32, %out_one : f32):
  %c0 = arith.constant 0.0 : f32
  %0 = arith.cmpf ogt %in_one, %c0 : f32
  %1 = arith.select %0, %in_one, %c0 : f32
  linalg.yield %1 : f32
}
```

这类操作既可以转换为循环，也可以拆分为多个操作后降级为向量形式——每个操作对应一个 Vector 方言原语。这种建模方式同样为编译器提供了更多代码生成策略的选择空间。

## 张量上的通用操作

我们再往抽象层级上走一步。MLIR 提供了**张量（Tensor）**抽象，让编译器可以方便地对多维且规则的数据进行分析，而无需处理多维缓冲区上的别名分析、依赖满足等复杂问题。

张量抽象和向量抽象非常相似（主要区别在于：张量支持无秩张量、张量布局；向量可以作为张量的元素类型，但反过来不行）。张量是只读的，更新张量的操作会生成一个新张量。

前面的 `linalg.generic` 操作可以提升到张量之上，替代缓冲区版本：

```mlir
%result = linalg.generic {
  indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                   affine_map<(i, j, k) -> (k, j)>,
                   affine_map<(i, j, k) -> (i, j)>],
  iterator_types = ["parallel", "parallel", "reduction"]
} ins(%lhs, %rhs : tensor<8x10xf32>,tensor<10x16xf32>)
  outs(%init :tensor<8x16xf32>) {
^bb0(%lhs_one: f32, %rhs_one: f32, %init_one: f32):
  %0 = arith.mulf %lhs_one, %rhs_one : f32
  %1 = arith.addf %init_one, %0 : f32
  linalg.yield %1 : f32
} -> tensor<8x16xf32>
```

可以看到，该操作的大部分组成部分和缓冲区版本完全相同——这是刻意设计的。除了操作数类型之外，主要区别在于：操作现在会生成一个新结果，而不是更新 `out` 缓冲区；`out` 操作数仅作为初始化值使用。

如果 `linalg.generic` 有向量版本，它也会拥有完全相同的结构。

## 分块与循环具象化

在这一抽象层级上，编译器可以很方便地执行高性能代码生成所需的高级变换，例如[分块（Tiling）](https://en.wikipedia.org/wiki/Loop_nest_optimization)。
广义上讲，分块就是将迭代空间划分为更小的部分（即「块」），让每一块所需的数据能放入某一级缓存。分块的执行顺序必须保持原始的数据依赖。

对于 `linalg.generic` 操作，迭代空间是隐式的，由操作数的形状定义。因此，分块可以理解为：在原始数据的一个子集（切片）上执行**完全相同**的操作。由于 `linalg.generic` 的计算体针对不同输入元素元组的执行顺序没有规定，分块可以按任意顺序执行，无需做依赖分析。

为了控制不同分块的执行顺序，分块的实现会生成显式循环。因此，对 `linalg.generic` 做分块，也可以看作是将原本隐式的循环**具象化**了。

例如，将前面的矩阵乘法按分块大小 `(2, 8)` 做分块，我们会得到一个循环嵌套，包裹着一个在 `2x8` 张量上执行相同运算的 `linalg.generic`：

```mlir
// 支持张量插入语义的特殊多重循环，替代隐式更新。
// 最终的 8x16 张量由该循环产出。
// 循环迭代次数 = 原始张量尺寸 / 分块尺寸，即 8x16 / 2x8 = 4x2。
// 当张量尺寸是动态的时，次数计算会生成为 IR，在运行时计算。
%0 = scf.forall (%i, %j) in (4, 2)
     shared_outs(%shared = %init) -> (tensor<8x16xf32>) {

  // 将循环归纳变量按分块大小缩放
  %3 = affine.apply affine_map<(d0) -> (d0 * 2)>(%i)
  %4 = affine.apply affine_map<(d0) -> (d0 * 8)>(%j)

  // 对输入和输出取切片，仅对 i、j 维度做分块
  %lhs_slice = tensor.extract_slice %lhs[%3, 0] [2, 10] [1, 1]
             : tensor<8x10xf32> to tensor<2x10xf32>
  %rhs_slice = tensor.extract_slice %rhs[0, %4] [10, 8] [1, 1]
             : tensor<10x16xf32> to tensor<10x8xf32>
  %result_slice = tensor.extract_slice %shared[%3, %4] [2, 8] [1, 1]
                : tensor<8x16xf32> to tensor<2x8xf32>

  // 和之前完全相同的运算，只是作用在更小的数据切片上
  %partial =  linalg.generic {
  indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                   affine_map<(i, j, k) -> (k, j)>,
                   affine_map<(i, j, k) -> (i, j)>],
  iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%lhs_slice, %rhs_slice : tensor<2x10xf32>, tensor<10x8xf32>)
    outs(%result_slice : tensor<2x8xf32>) -> tensor<2x8xf32> {
  ^bb0(%lhs_one: f32, %rhs_one: f32, %init_one: f32):
    %0 = arith.mulf %lhs_one, %rhs_one : f32
    %1 = arith.addf %init_one, %0 : f32
    linalg.yield %1 : f32
  } : tensor<2x8xf32>

  // 带张量插入语义的循环终止符，将切片写回更大的张量，支持并行执行
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %partial into %shared[%3, %4] [2, 8] [1, 1]
        : tensor<2x8xf32> into tensor<8x16xf32>
  }
}
```

## 生产者-消费者融合与重计算

通过分块将循环具象化之后，另一个关键的代码生成变换——**融合**——也变得简单。
和传统循环融合不同，结构化操作的方法即使在操作的（隐式）迭代空间不匹配时，也能实现生产者-消费者融合。

对于张量上的高层结构化操作（例如 `linalg.generic`），我们可以沿着使用-定义链识别两点：
1. 当前分块所使用的操作数子集（切片）；
2. 生成整个被切片张量的张量级结构化操作。

通过反转 `indexing_map`，并将其应用到切片访问的元素集合上，我们可以计算出：完整张量的定义操作中，生成分块结果所需的那一部分迭代空间。
因此，融合的本质就是：把 `tensor.extract_slice` 操作，替换为生成原操作数的 `linalg.generic` 的分块版本。

假设矩阵乘法之后紧跟一个逐元素自乘操作。后面这个逐元素操作的迭代空间是二维的，而矩阵乘法是三维的。尽管如此，我们仍然可以对逐元素操作做分块，然后将它的操作数生产者（矩阵乘法）融合到分块生成的循环中——未被分块的维度则完整参与计算。

```mlir
// 和之前相同的循环
%0 = scf.forall (%i, %j) in (4, 2)
     shared_outs(%shared = %init)
     -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  // 将循环归纳变量按分块大小缩放
  %1 = affine.apply affine_map<(d0) -> (d0 * 2)>(%i)
  %2 = affine.apply affine_map<(d0) -> (d0 * 8)>(%j)

  // 对输入和输出取切片，仅对 i、j 维度做分块
  %lhs_slice = tensor.extract_slice %lhs[%1, 0] [2, 10] [1, 1]
             : tensor<8x10xf32> to tensor<2x10xf32>
  %rhs_slice = tensor.extract_slice %rhs[0, %2] [10, 8] [1, 1]
             : tensor<10x16xf32> to tensor<10x8xf32>
  %result_slice = tensor.extract_slice %result[%1, %2] [2, 8] [1, 1]
                : tensor<8x16xf32> to tensor<2x8xf32>

  // 和之前完全相同的矩阵乘法分块，它替代了下游操作的切片读取
  %partial = linalg.generic {
    indexing_maps = [affine_map<(i, j, k) -> (i, k)>,
                     affine_map<(i, j, k) -> (k, j)>,
                     affine_map<(i, j, k) -> (i, j)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%lhs_slice, %rhs_slice : tensor<2x10xf32>, tensor<10x8xf32>)
   outs(%result_slice : tensor<2x8xf32>) {
  ^bb0(%lhs_one: f32, %rhs_one: f32, %init_one: f32):
    %5 = arith.mulf %lhs_one, %rhs_one : f32
    %6 = arith.addf %init_one, %5 : f32
    linalg.yield %6 : f32
  } -> tensor<2x8xf32>

  // 对最终结果取切片。注意我们不需要再对操作数取切片，
  // 因为上面的矩阵乘法已经直接算出了分块结果
  %shared_slice = tensor.extract_slice %shared[%1, %2] [2, 8] [1, 1]
                : tensor<8x16xf32> to tensor<2x8xf32>

  // 我们做了分块的逐元素操作
  %elemwise = linalg.generic {
    indexing_maps = [affine_map<(i, j) -> (i, j)>,
                     affine_map<(i, j) -> (i, j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%partial : tensor<2x8xf32>)
   outs(%shared_slice : tensor<2x8xf32>) {
  ^bb0(%in: f32, %out: f32):
    %5 = arith.mulf %in, %in : f32
    linalg.yield %5 : f32
  } -> tensor<2x8xf32>

  // 带张量插入语义的循环终止符，将切片写回更大的张量，支持并行执行
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %elemwise into %shared[%1, %2] [2, 8] [1, 1]
        : tensor<2x8xf32> into tensor<8x16xf32>
  }
}
```

这个过程可能导致操作数张量中的部分元素在循环的每次迭代中都被重复计算，这也称为**重计算（Rematerialization）**。它体现了「执行冗余计算」与「将结果存入慢速内存」之间的经典权衡。

## Linalg 操作的简写「命名」形式

Linalg 为矩阵乘法、点积、卷积等常见场景提供了一组预定义操作。这些操作与 `generic` 形式语义等价，但不需要手动写出完整的访问模式和计算体。

例如，矩阵乘法可以简写为：

```mlir
%matmul = linalg.matmul ins(%lhs, %rhs: tensor<8x10xf32>, tensor<10x16xf32>)
                        outs(%init: tensor<8x10xf32xf32>) -> tensor<8x16xf32>
```