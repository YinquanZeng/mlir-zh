# Bufferization（缓存化）

[TOC]

## 概述

MLIR 中的 **Bufferization** 是将具备 `tensor` 语义的操作（op）转换为具备 `memref` 语义的操作的过程。MLIR 提供了多个与 bufferization 相关的 Pass（编译通道）。这些 Pass 通常在编译流水线的末尾阶段执行，紧接在 `memref` 操作 lowering（降级）到 LLVM 之前。这是因为很多变换在张量域（tensor land）中更容易实现，甚至仅在张量域支持；例如先[tensor 上的分块/融合等变换](https://llvm.discourse.group/t/rfc-linalg-on-tensors-update-and-comprehensive-bufferization-rfc/3373)，再对剩余 IR 执行 bufferization。

![bufferization passes](/includes/img/bufferization_passes.svg)

最重要的 bufferization Pass 是 **One-Shot Bufferize**：该 Pass 将 `tensor` IR 重写为 `memref` IR。除此之外还有一系列辅助 Pass，用于对 IR 做预处理（例如让 IR 能更高效地完成 bufferization）、执行缓冲区层面的优化（如分配提升 allocation hoisting），以及[插入缓冲区释放操作](OwnershipBasedBufferDeallocation.md)，确保最终生成的 `memref` IR 不存在内存泄漏。

## 已废弃的 Pass

旧的 `buffer deallocation` Pass 已被废弃，取而代之的是基于所有权的 buffer 释放流水线（ownership-based buffer deallocation pipeline）。旧 Pass 存在一些局限，可能导致生成的 IR 出现内存泄漏。

## 什么是 One-Shot Bufferize？

One-Shot Bufferize 是面向[目的传递风格（destination-passing style）](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/dps-fhpc17.pdf) IR 设计的 tensor bufferization Pass，支持激进的就地（in-place）bufferization。

One-Shot Bufferize 的核心特性：

*   **单体式**：整个流程由单个 MLIR Pass 完成。
*   **可扩展**：通过操作接口实现扩展，所有实现了 `BufferizableOpInterface` 的操作都可以被 bufferize。
*   **逐函数整体分析**：通过分析张量上的 SSA 用例-定义链（use-def chain）来做出就地 bufferization 决策。操作接口的实现不仅提供了从 tensor 操作到 memref 操作的重写逻辑，还提供了辅助方法，供 One-Shot Bufferize 的分析阶段查询操作的 bufferization 与内存语义信息。
*   **两阶段执行**：Bufferization 在内部拆分为两个步骤：首先对整段 IR 做分析，确定 bufferization 决策；然后对 IR 执行 bufferize（重写）。分析阶段可以获取精确的 SSA 用例-定义信息，会增量构建别名集与等价集，不依赖基于预分配内存的事后别名分析。
*   **贪心策略**：操作会被逐个分析，当场决定某个 tensor 操作数（OpOperand）是否需要拷贝。分析的顺序由启发式规则决定。
*   **模块化设计**：当前的 One-Shot 分析可以替换为其他分析实现。Bufferization 阶段通过 `AnalysisState`（尤其是 `AnalysisState::isInPlace`）查询分析结果。任何 `AnalysisState` 的派生类，只要实现少量虚函数，就可以作为自定义分析使用。甚至可以不带任何分析运行 One-Shot Bufferize（使用 `AlwaysCopyAnalysisState`），此时 One-Shot Bufferize 会在每次写入缓冲区前都执行一次拷贝。

注意，One-Shot Bufferize 不会释放缓冲区，缓冲区释放由[基于所有权的 Buffer 释放 Pass](OwnershipBasedBufferDeallocation.md) 完成。

## Bufferization 的目标

所有 bufferization 技术的高层目标都是：
1.  尽可能减少内存占用。
2.  尽可能减少内存拷贝。

这意味着需要尽可能复用已分配的缓冲区，这使得 bufferization 成为一个算法复杂度很高的问题，与寄存器分配有相似之处。

根据具体使用场景的不同，还可能有额外的 bufferization 要求。如果缓冲区内容的计算成本很高，就需要在**重新计算**和**计算一次后拷贝**之间做权衡。反过来，在某些架构上甚至可能无法在运行时分配新的缓冲区。

## 目的传递风格（Destination-Passing Style）

Bufferization 是一个算法复杂度很高的问题。对于一个带有 tensor 结果的操作，bufferization 需要选择一块 memref 缓冲区来存储结果。分配一块全新的缓冲区永远是安全的，但这种策略对于高性能代码生成来说是不可接受的。而选择复用已有的缓冲区时，必须确保不会意外覆盖程序后续还需要用到的数据。

为了简化这个问题，One-Shot Bufferize 在设计上利用了**目的传递风格（DPS, Destination-Passing Style）**。在 MLIR 中，符合 DPS 的操作应当实现 [`DestinationStyleOpInterface` 接口](https://github.com/llvm/llvm-project/blob/792d437b56adfb3416daf8105942d4899fb82763/mlir/include/mlir/Interfaces/DestinationStyleOpInterface.td)。

DPS 本身是独立于 bufferization 的概念，与 SSA 语义紧密相关：很多操作都是在“更新”其输入 SSA 变量的一部分。例如 LLVM 的 [`insertelement` 指令](https://llvm.org/docs/LangRef.html#insertelement-instruction)就是在向量中插入一个元素。由于 SSA 值是不可变的，该操作会返回输入向量的一份拷贝，并在拷贝中完成元素插入。

MLIR 中的另一个例子是 tensor 上的 `linalg.generic`，它的每个结果都对应一个额外的 `outs` 操作数，用于提供待更新的初始值（例如操作执行归约时）。

下文将 `outs` 操作数称为“目的（destination）”——加引号是因为该操作数并不会被就地修改，而是会被拷贝。在 bufferization 场景中，它可以作为 bufferization 算法的“锚点”。用户可以通过精心选择作为“目的”的 SSA 值，调整输入 IR 的形式，从而获得接近最优的 bufferization 结果。

对于每一个 tensor 结果，DPS 操作都有一个对应的 tensor 操作数。如果该 tensor 没有其他冲突的使用，bufferization 就可以让结果与它共享同一块缓冲区，复用为这个“目的”输入分配的缓冲区，实现“就地”执行操作。

举个例子，考虑如下操作：
`%r = tensor.insert %f into %t[%idx] : tensor<5xf32>`

![tensor.insert example](/includes/img/bufferization_tensor_insert_dst.svg)

本例中 `%t` 就是“目的”。在为结果 `%r` 选择缓冲区（记为 `buffer(%r)`）时，One-Shot Bufferize 仅考虑两种方案：

1.  `buffer(%r) = buffer(%t)`：将结果存入已有的 `buffer(%t)`。注意这并非总是可行的——例如 `buffer(%t)` 的旧内容后续还会被用到。One-Shot Bufferize 的核心任务就是识别这类场景，并在必要时回退到第二种方案。
2.  为 `buffer(%r)` 分配一块全新的缓冲区。

同一个函数中可能还有其他缓冲区可以用作 `buffer(%r)`，但 One-Shot Bufferize 不会考虑这些，以保证 bufferization 逻辑的简洁性。未来可以扩展 One-Shot Bufferize，支持复用这类缓冲区，以获得更好的 bufferization 效果。

不符合目的传递风格的 tensor 操作，在 bufferize 时始终会分配新的内存。例如：

```mlir
%0 = tensor.generate %sz {
^bb0(%i : index):
  %cst = arith.constant 0.0 : f32
  tensor.yield %cst : f32
} : tensor<?xf32>
```

`tensor.generate` 的结果没有对应的“目的”操作数，因此 bufferization 会分配新缓冲区。如果改用 `linalg.generic` 这类操作就可以避免分配——该操作可以通过输出（`outs`）指定“目的”操作数，表达完全相同的计算逻辑：

```mlir
#map = affine_map<(i) -> (i)>
%0 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]}
                    outs(%t : tensor<?xf32>) {
  ^bb0(%arg0 : f32):
    %cst = arith.constant 0.0 : f32
    linalg.yield %cst : f32
} -> tensor<?xf32>
```

乍一看上面的 `linalg.generic` 似乎没什么意义，因为输出 tensor `%t` 会被完全覆盖，那为什么还要把 `%t` 作为操作数传入呢？举个例子，这种写法在覆盖 tensor 的一个切片时非常有用：

```mlir
%t = tensor.extract_slice %s [%idx] [%sz] [1] : tensor<?xf32> to tensor<?xf32>
%0 = linalg.generic ... outs(%t) { ... } -> tensor<?xf32>
%1 = tensor.insert_slice %0 into %s [%idx] [%sz] [1]
    : tensor<?xf32> into tensor<?xf32>
```

在切片 `%t` 没有其他使用者的前提下，上面的例子 bufferize 后会变成一条 `memref.subview`，紧随一条在 memref 上执行的 `linalg.generic`，直接覆盖子视图的内存。而 `tensor.insert_slice` 在 bufferize 后会成为空操作（前提是不存在写后读（RaW）冲突，比如后续没有对 `%s` 的读取）。

RaW 冲突通过 SSA 用例-定义链分析来检测（后文详述）。当 IR 中存在单条 SSA 用例-定义链，即前一个 tensor 操作的结果是下一个 tensor 操作的操作数时，One-Shot Bufferize 的效果最好。例如：

```mlir
%0 = "my_dialect.some_op"(%t) : (tensor<?xf32>) -> (tensor<?xf32>)
%1 = "my_dialect.another_op"(%0) : (tensor<?xf32>) -> (tensor<?xf32>)
%2 = "my_dialect.yet_another_op"(%1) : (tensor<?xf32>) -> (tensor<?xf32>)
```

如果 SSA 用例-定义链在某处发生分叉，就很可能会插入缓冲区拷贝。例如：

```mlir
%0 = "my_dialect.some_op"(%t) : (tensor<?xf32>) -> (tensor<?xf32>)
%1 = "my_dialect.another_op"(%0) : (tensor<?xf32>) -> (tensor<?xf32>)

// "yet_another_op" likely needs to read the data of %0, so "another_op" cannot
// in-place write to buffer(%0).
%2 = "my_dialect.yet_another_op"(%0) : (tensor<?xf32>) -> (tensor<?xf32>)
```

## Tensor 与 Buffer 的边界

Bufferization 方言提供了几个辅助操作，用于衔接待 bufferize 的 tensor IR 与已有的缓冲区（这些缓冲区可能由其他运行时、库等分配或提供）。

- `bufferization.to_buffer %t`：返回一个 tensor SSA 值对应的未来缓冲区。
- `bufferization.to_tensor %m`：为给定的 MemRef 缓冲区返回一个 tensor SSA 值。
- `bufferization.materialize_in_destination`：指定某个 tensor 值应当物化到指定的缓冲区中。

看下面的例子，一个 TOSA 矩阵乘的结果需要物化到已有的缓冲区 `%C` 中：

```mlir
// Batched TOSA matrix multiplication. %A and %B are the
// inputs, %C is the output.
func.func @test_matmul(%A: memref<1x17x19xf32>,
                       %B: memref<1x19x29xf32>,
                       %C: memref<1x17x29xf32>) {

  %A_tensor = bufferization.to_tensor %A restrict : memref<1x17x19xf32> to tensor<1x17x19xf32>
  %B_tensor = bufferization.to_tensor %B restrict : memref<1x19x29xf32> to tensor<1x19x29xf32>

  %0 = tosa.matmul %A_tensor, %B_tensor
      : (tensor<1x17x19xf32>, tensor<1x19x29xf32>) ->
         tensor<1x17x29xf32>

  bufferization.materialize_in_destination
    %0 in restrict writable %C
      : (tensor<1x17x29xf32>, memref<1x17x29xf32>) -> ()

  return
}
```

注意本例中所有 bufferization 操作都设置了 `restrict` 单元属性。该属性与 C 语言的 `restrict` 关键字类似，表明不存在其他操作相同或别名 MemRef 操作数的 `to_tensor` 或 `materialize_in_destination` 操作。只有带 `restrict` 的 `to_tensor`/`materialize_in_destination` 操作是受支持的。`restrict` 属性为 bufferization 分析提供了强别名保证，让分析只需要关注程序中的 tensor IR 即可（One-Shot Bufferize 会忽略不操作 tensor 的操作）。

另外注意 `tosa.matmul` 本身不能直接被 bufferize：该操作没有对应的 `BufferizableOpInterface` 实现。但可以将该操作降级为 `tensor.empty` 与 `linalg.matmul` 的组合，后者支持 bufferize。

## One-Shot Bufferize 的使用方式

MLIR 提供了 [`-one-shot-bufferize` Pass](https://mlir.llvm.org/docs/Passes/#-one-shot-bufferize-one-shot-bufferize)，它会执行分析，并 bufferize 所有实现了 `BufferizableOpInterface`、带有 tensor 语义的操作。

出于模块化考虑，这些操作接口的实现通常是外部模型（external model），存放在对应方言的“Transforms”编译单元中。（外部模型是一种在不同编译单元中实现操作接口的机制。）用户需要在运行 One-Shot Bufferize 前，确保所有需要的外部模型都已注册。

默认情况下，当 One-Shot Bufferize 遇到带有 tensor 语义（即有 tensor 结果或 tensor 操作数）但不可 bufferize（即未实现 `BufferizableOpInterface`）的操作时，会报错失败。可以通过 `allow-unknown-ops` 选项避免失败。开启该选项后，One-Shot Bufferize 会在 bufferization 边界处插入 `to_buffer`/`to_tensor` 操作。

通过 `dialect-filter` 选项，可以配置 One-Shot Bufferize 只对指定方言集合内的操作执行 bufferize。

也可以通过编程方式调用 One-Shot Bufferize，使用 [`bufferization::runOneShotBufferize` 接口](https://github.com/llvm/llvm-project/blob/ae2764e835a26bad9774803eca0a6530df2a3e2d/mlir/include/mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h#L167)。另外，[`bufferization::bufferizeOp` 接口](https://github.com/llvm/llvm-project/blob/ae2764e835a26bad9774803eca0a6530df2a3e2d/mlir/include/mlir/Dialect/Bufferization/Transforms/Bufferize.h#L78) 会跳过分析阶段，在每次缓冲区写入前都插入一次拷贝。

默认情况下，函数边界不会被 bufferize。这是因为当前函数图的 bufferization 存在局限：不支持递归调用。只要不存在递归调用，就可以通过 `bufferize-function-boundaries` 选项开启函数边界 bufferization。开启后，函数的每个 tensor 入参和 tensor 返回值都会被转换为 memref。memref 类型的布局映射（layout map）可以通过 `function-boundary-type-conversion` 选项控制。

## 内存布局

One-Shot Bufferize 按从上到下的顺序对操作执行 bufferize。当所有操作都可 bufferize 时，这种方式运行良好。但当开启 `allow-unknown-ops` 并遇到不可 bufferize 的 tensor 时，One-Shot Bufferize 必须在 bufferization 边界插入 `to_buffer` 操作，并确定对应的 memref 类型。默认情况下，One-Shot Bufferize 会选择布局映射最动态的 memref 类型。例如：

```mlir
%0 = "my_dialect.unbufferizable_op(%t) : (tensor<?x?xf32>) -> (tensor<?x?xf32>)
%1 = tensor.extract %0[%idx1, %idx2] : tensor<?xf32>
```

对上面的 IR 执行 bufferize 时，One-Shot Bufferize 会插入一条带动态偏移和步长的 `to_buffer` 操作：

```mlir
%0 = "my_dialect.unbufferizable_op(%t) : (tensor<?x?xf32>) -> (tensor<?x?xf32>)
%0_m = bufferization.to_buffer %0 : memref<?x?xf32, strided<[?, ?], offset: ?>>
%1 = memref.load %0_m[%idx1, %idx2] : memref<?x?xf32, strided<[?, ?], offset: ?>>
```

`%0` 的所有使用者都会使用完全动态的布局映射。这保证了 bufferize 后的 IR 能与后续对 `unbufferizable_op` 的 bufferization 良好兼容（可能由其他 Pass 完成），无论后续 bufferization 生成的具体 memref 类型是什么。如果该操作最终 bufferize 为更简单的 memref 类型（例如恒等布局映射），我们期望规范化模式（canonicalization pattern）能清理掉不必要的动态布局映射。（目前部分规范化模式可能尚未实现。）

One-Shot Bufferize 在 bufferize 操作时，会尽可能推导最精确的 memref 类型。如果整段 IR 都可 bufferize，就不需要保守地使用完全动态的布局映射，也不需要依赖规范化模式来清理 bufferize 后的 IR。

注意：有些可 bufferize 的操作无法推导出精确的布局映射。例如，从 `tensor<*xf32>` 到 `tensor<?x?xf32>` 的 `tensor.cast`，bufferize 后必须对应带有完全动态布局映射的 `memref.cast`。

One-Shot Bufferize 提供了 `unknown-type-conversion` 选项，用于在无法推导精确布局时控制布局映射的生成方式：

*   `fully-dynamic-layout-map`：使用完全动态的布局映射，是默认行为。该模式在 IR 被部分 bufferize 时兼容性更好。
*   `identity-layout-map`：使用静态恒等布局映射。该选项适用于无法处理带布局映射的 memref 类型的遗留代码。注意，当折叠一对 `to_tensor`/`to_buffer` 时，如果对应的 memref 类型不支持类型转换兼容，该设置可能会引入额外的缓冲区拷贝。

注意：`unknown-type-conversion` 选项不会影响函数签名的布局映射。函数参数与返回值的布局映射由单独的 `function-signature-type-conversion` 选项控制。

## 扩展 One-Shot Bufferize

自定义操作只要实现 `BufferizableOpInterface` 就可以被 bufferize。用户至少需要实现以下接口方法：

*   `bufferizesToMemoryRead`：如果给定 tensor 操作数的缓冲区会被读取，返回 `true`。
*   `bufferizesToMemoryWrite`：如果就地 bufferize 时，给定 tensor 操作数的缓冲区会被写入，返回 `true`。
*   `getAliasingOpResult`：返回可能与给定操作数共享同一缓冲区的操作结果。该接口方法描述了目的传递风格下，操作数到操作结果的映射关系。
*   `bufferRelation`：如果就地 bufferize 后，给定的操作结果与对应别名操作数是完全相同的 memref，返回 `BufferRelation::Equivalent`。否则（例如两者内存重叠但不一定是完全相同的 memref），应当返回 `BufferRelation::Unknown`。未来会新增更多缓冲区关系类型，但 `BufferRelation::Unknown` 始终是安全的选项。
*   `bufferize`：使用给定的重写器重写该操作。应当通过 `bufferization::replaceOpWithBufferizedValues` 来替换原操作。

为了更好地理解这些接口方法，建议用户参考 MLIR 中已有的实现，例如 `tensor.insert` 或 `tensor.extract` 的接口实现。

对于 DPS 操作（实现了 `DestinationStyleOpInterface` 的操作），其接口实现可以继承自 `DstBufferizableOpInterfaceExternalModel`，该基类提供了除 `bufferize` 外所有必需方法的默认实现。

## 调试缓冲区拷贝问题

如果想要了解 One-Shot Bufferize 为什么插入了缓冲区拷贝，用户可以在运行 Pass 时加上 `test-analysis-only print-conflicts` 参数。此时每个 tensor 操作都会被标注一个属性，每个 tensor 操作数对应一个布尔值：`true` 表示该操作数会就地 bufferize；`false` 表示该操作数会异地 bufferize，会插入缓冲区拷贝。

插入缓冲区拷贝的原因有两种：
1.  存在写后读（RaW）冲突，就地 bufferize 不安全——即被覆盖的数据后续仍然需要使用。
2.  缓冲区不可写。例如由 `arith.constant` 操作生成的 `memref.global` 缓冲区是不可修改的。

对于第一种情况，`print-conflicts` 会以（“读取”、“冲突写入”、“最后一次写入”）三元组的形式展示冲突。

一个 RaW 冲突包含三个部分，按操作的支配关系顺序排列：
1.  **定义（Definition）**：一个 tensor `%t` 被定义。
2.  **冲突写入（Conflicting Write）**：某个操作会写入 `buffer(%t)`。
3.  **读取（Read）**：某个操作会读取 `%t`。

当分析阶段检测到这类 RaW 冲突时，One-Shot Bufferize 会为冲突的写入操作插入一次缓冲区拷贝。

**示例**

```mlir
// RUN: mlir-opt %s -one-shot-bufferize="bufferize-function-boundaries test-analysis-only print-conflicts"
func.func @test(%arg0: f32, %arg1: f32, %arg2: index, %arg3: index) -> (f32, tensor<3xf32>) {
  // Create a new tensor with [%arg0, %arg0, %arg0].
  %0 = tensor.from_elements %arg0, %arg0, %arg0 : tensor<3xf32>

  // Insert something into the new tensor.
  %1 = tensor.insert %arg1 into %0[%arg2] : tensor<3xf32>

  // Read from the old tensor.
  %r = tensor.extract %0[%arg3] : tensor<3xf32>

  // Return the extracted value and the result of the insertion.
  func.return %r, %1 : f32, tensor<3xf32>
}
```

输出的 IR 如下：

```mlir
func.func @test(%arg0: f32, %arg1: f32, %arg2: index, %arg3: index) -> (f32, tensor<3xf32>) {
  %from_elements = tensor.from_elements %arg0, %arg0, %arg0 {"C_0[DEF: result 0]"} : tensor<3xf32>
  %inserted = tensor.insert %arg1 into %from_elements[%arg2] {"C_0[CONFL-WRITE: 1]", __inplace_operands_attr__ = ["none", "false", "none"]} : tensor<3xf32>
  %extracted = tensor.extract %from_elements[%arg3] {"C_0[READ: 0]", __inplace_operands_attr__ = ["true", "none"]} : tensor<3xf32>
  return {__inplace_operands_attr__ = ["none", "true"]} %extracted, %inserted : f32, tensor<3xf32>
}
```

注意，这份 IR 并没有被 bufferize，只是被标注了 bufferization 分析的结果。每个带 tensor 语义的操作都带有 `__inplace_operands_attr__` 属性，每个操作数对应一个值：如果操作数不是 tensor，对应值为 `none`；如果判定为就地 bufferize，值为 `true`；值为 `false` 则表示会插入缓冲区拷贝。

在上面的例子中，`tensor.insert` 会插入缓冲区拷贝，以避免覆盖 `buffer(%from_elements)`——因为 `tensor.extract` 还需要读取这块缓冲区的数据。

对于每一个 RaW 冲突（本例中只有一个），会添加三个 `C_i` 格式的属性：
* `C_0[DEF: result 0]`：定义了一个 tensor：`tensor.from_elements` 的第 0 个结果。
* `C_0[CONFL-WRITE: 1]`：一个操作（若就地 bufferize）会写入该定义 tensor 的对应缓冲区：`tensor.insert` 的第 1 个操作数。
* `C_0[READ: 0]`：一个操作会读取该定义 tensor：`tensor.extract` 的第 0 个操作数。

完成完整 bufferize 后（插入了缓冲区拷贝）的 IR 如下：

```mlir
func.func @test(%arg0: f32, %arg1: f32, %arg2: index, %arg3: index) -> (f32, memref<3xf32>) {
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<3xf32>
  memref.store %arg0, %alloc[%c0] : memref<3xf32>
  memref.store %arg0, %alloc[%c1] : memref<3xf32>
  memref.store %arg0, %alloc[%c2] : memref<3xf32>
  %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<3xf32>
  memref.copy %alloc, %alloc_0 : memref<3xf32> to memref<3xf32>
  memref.store %arg1, %alloc_0[%arg2] : memref<3xf32>
  %0 = memref.load %alloc[%arg3] : memref<3xf32>
  return %0, %alloc_0 : f32, memref<3xf32>
}
```

如果想深入了解 SSA 用例-定义链分析与 RaW 冲突检测算法，可以参考：
* [原始设计文档](https://discourse.llvm.org/uploads/short-url/5kckJ3DftYwQokG252teFgw3sYa.pdf)
* [ODM 技术分享](https://youtu.be/TXEo59CYS9A)（[幻灯片](https://mlir.llvm.org/OpenMeetings/2022-01-13-One-Shot-Bufferization.pdf)）
* [2023 LLVM 开发者大会教程幻灯片](https://m-sp.org/downloads/llvm_dev_2023.pdf)