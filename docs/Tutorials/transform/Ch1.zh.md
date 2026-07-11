# 第1章：组合现有变换

## 引言
Transform 方言支持精准定位 IR 中的特定操作并将变换串联执行——即将前一步变换输出的操作作为后续变换的输入。为实现这一能力，变换本身也被表达为 IR 中的一类操作。我们将承载变换操作的 IR 称为 **变换 IR（transform IR）**，将被变换处理的 IR 称为 **负载 IR（payload IR）**。

变换 IR 的操作所处理的值，可以关联到负载 IR 的操作、值或属性。其中前两类值分别称为**操作句柄（operation handle）** 和**值句柄（value handle）**，最后一类值称为**参数（parameter）**。

变换 IR 的执行始终从一个顶层操作开始。在 C++ API 中，该操作会被传入 `applyTransforms` 函数。顶层操作定义了后续变换的执行逻辑与执行方式。最常用的顶层操作 `transform.named_sequence` 仅按顺序执行其主体内的其他变换操作，作用类似于函数或宏。

我们以一个经典的“全连接 + 偏置 + ReLU”机器学习层为例进行说明：该层先执行矩阵乘法，再做逐元素矩阵加法，最后对每个元素取与 0 的最大值。对应的 IR 写法如下：

```mlir
func.func @fc_relu(%lhs: tensor<512x512xf32>, %rhs: tensor<512x512xf32>,
                   %bias: tensor<512x512xf32>, %output: tensor<512x512xf32>)
                   -> tensor<512x512xf32> {
  // 矩阵乘法
  %matmul = linalg.matmul ins(%lhs, %rhs: tensor<512x512xf32>, tensor<512x512xf32>)
                          outs(%output: tensor<512x512xf32>) -> tensor<512x512xf32>

  // 逐元素加法
  %biased = linalg.elementwise kind=#linalg.elementwise_kind<add>
    ins(%matmul, %bias : tensor<512x512xf32>, tensor<512x512xf32>)
    outs(%output : tensor<512x512xf32>) -> tensor<512x512xf32>

  // 逐元素与 0 取最大值（ReLU）
  %c0f = arith.constant 0.0 : f32
  %relued = linalg.elementwise kind=#linalg.elementwise_kind<max_signed>
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>]
    ins(%biased, %c0f : tensor<512x512xf32>, f32)
    outs(%output : tensor<512x512xf32>) -> tensor<512x512xf32>
  func.return %relued : tensor<512x512xf32>
}
```

## 顶层序列操作
为了提升性能，我们需要对这些操作做**分块（tile）** 与**融合（fuse）** 以利用缓存局部性。这是一组需要依次执行的变换，因此我们自然地从对应的顶层变换操作开始编写。

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg0: !transform.any_op,
      %arg1: !transform.op<"linalg.matmul">,
      %arg2: !transform.op<"linalg.elementwise">):
    transform.yield
  }
}
```

这个操作有几个值得注意的要点：

1.  特殊名称 `@__transform_main` 与第一个参数是解释器 Pass 的约定要求，类似于 C 程序的入口必须叫 `main`、签名为 `int (int argc, char** argv)`。该参数会绑定到负载 IR 的顶层操作——通常就是 Pass 所作用的操作。注意：如果通过 `applyTransforms` 或 `applyNamedSequence` 以编程方式执行变换，则没有此约束。
2.  入口块的其余参数是可选的，可以绑定到负载 IR 中有用的属性、操作或值，同样在调用 `applyTransforms` 时指定。在本例中，我们需要处理矩阵乘法和逐元素操作，对它们做分块与融合。
3.  所有句柄值都属于 Transform 方言的类型，这些类型定义了对应负载 IR 实体的性质。例如 `transform.any_op` 表示句柄可以绑定任意负载操作；而 `transform.op<"X">` 表示句柄**只能**绑定类型为 `X` 的负载操作。这些约束会在句柄与负载实体绑定时被校验；对于顶层变换的入口块参数，校验发生在 `applyTransforms` 执行初期。如果约束不满足，变换执行会失败并向用户输出诊断信息。
4.  整个操作被包裹在带有 `transform.with_named_sequence` 属性的模块中，当存在多个命名序列时，该属性会触发所有必要的校验。

## 失败传播
Transform 方言的基础设施拥有一套支持可恢复错误的诊断机制。通过序列操作的失败传播属性可以最直观地理解这一机制，它有两种可选模式：

*   **propagate（传播）**：只要嵌套的任意变换失败，整个序列变换就宣告失败；
*   **suppress（抑制）**：即使嵌套的某个变换失败，序列仍会成功返回，但不会执行失败变换之后的后续操作。

第二种模式允许变换脚本在序列内部出现可恢复错误时继续执行。由于我们正在搭建变换脚本，优先选择传播模式，以便及时发现未生效的变换。

可以通过打印变换 IR 值关联的实体来检查或调试变换序列。例如，我们可以打印与句柄关联的操作：

```mlir
transform.sequence failures(propagate) {
^bb0(%arg0: !transform.any_op,
     %arg1: !transform.op<"linalg.matmul">,
     %arg2: !transform.op<"linalg.elementwise">):
  transform.debug.emit_remark_at %arg1, "matmul"
      : !transform.op<"linalg.matmul">
  transform.debug.emit_remark_at %arg2, "elemwise_binaries"
      : !transform.op<"linalg.elementwise">
  transform.yield
}
```

## Transform 方言解释器
我们不需要每次修改变换都重新编译编译器，而是可以通过 Transform 方言解释器 Pass 将变换序列应用到负载 IR 上。下一章会介绍如何定义自定义 Pass，或将变换解释器集成到更大的 Pass 流水线中；现在我们先使用现成的测试 Pass：

```sh
$ mlir-opt sequence.mlir --pass-pipeline="
    builtin.module(transform-interpreter{
        debug-bind-trailing-args=linalg.matmul,linalg.elementwise})"
```

`sequence.mlir` 文件中**同时包含**负载 IR 函数和变换 IR 序列，二者嵌套在同一个模块内。变换解释器 Pass 会将 `@__transform_main` 命名序列应用到 Pass 的锚点操作上。在本例中，我们还通过 Pass 选项，让解释器将顶层序列的两个额外参数分别绑定到所有 `linalg.matmul` 和 `linalg.elementwise` 负载操作。

执行该 Pass 后会输出预期的备注信息：

```sh
sequence.mlir:5:13: remark: matmul
  %matmul = linalg.matmul ins(%lhs, %rhs: tensor<512x512xf32>, tensor<512x512xf32>)
            ^
sequence.mlir:5:13: note: see current operation: %0 = linalg.matmul ins(%arg0, %arg1 : tensor<512x512xf32>, tensor<512x512xf32>) outs(%arg3 : tensor<512x512xf32>) -> tensor<512x512xf32>
sequence.mlir:9:13: remark: elemwise_binaries
  %biased = linalg.elementwise kind=#linalg.elementwise_kind<add>
            ^
sequence.mlir:9:13: note: see current operation: %1 = linalg.elementwise kind=#linalg.elementwise_kind<add> ins(%0, %arg2 : tensor<512x512xf32>, tensor<512x512xf32>) outs(%arg3 : tensor<512x512xf32>) -> tensor<512x512xf32>
sequence.mlir:15:13: remark: elemwise_binaries
  %relued = linalg.elementwise kind=#linalg.elementwise_kind<max_signed>
            ^
sequence.mlir:15:13: note: see current operation: %2 = linalg.elementwise kind=#linalg.elementwise_kind<max_signed> indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>] ins(%1, %cst : tensor<512x512xf32>, f32) outs(%arg3 : tensor<512x512xf32>) -> tensor<512x512xf32>
```

注意 `%arg2` 同时绑定了两个逐元素负载操作。任何句柄都对应一个实体列表，不同变换对列表内元素的顺序有不同的要求。

## 指定变换
有了待变换操作的句柄之后，就可以开始应用变换了。我们先尝试对矩阵乘法做分块。

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
       %arg0: !transform.any_op,
       %arg1: !transform.op<"linalg.matmul">,
       %arg2: !transform.op<"linalg.elementwise">) {
    // 实际的分块变换以属性形式接收分块尺寸
    %loop, %tiled = transform.structured.tile_using_forall %arg1
                    tile_sizes [4, 32]
      : (!transform.op<"linalg.matmul">)
     -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

如[官方文档](https://mlir.llvm.org/docs/Dialects/Transform/#transformstructuredtile_using_forall-transformtileusingforallop)所述，该变换返回两个句柄：

*   一个句柄指向在原始数据子集上运算的 `linalg.generic` 操作；
*   一个句柄指向包裹张量运算的 `scf.forall` 多重循环。

用之前的命令执行该变换，就会生成分块后的代码：

```mlir
#map = affine_map<(d0) -> (d0 * 4)>
#map1 = affine_map<(d0) -> (d0 * 32)>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
#map3 = affine_map<(d0, d1) -> ()>

func.func @fc_relu(%arg0: tensor<512x512xf32>,
                   %arg1: tensor<512x512xf32>,
                   %arg2: tensor<512x512xf32>,
                   %arg3: tensor<512x512xf32>) -> tensor<512x512xf32> {
  %0 = scf.forall (%arg4, %arg5) in (128, 16) shared_outs(%arg6 = %arg3) -> (tensor<512x512xf32>) {
    %3 = affine.apply #map(%arg4)
    %4 = affine.apply #map1(%arg5)
    %extracted_slice = tensor.extract_slice %arg0[%3, 0] [4, 512] [1, 1]
                     : tensor<512x512xf32> to tensor<4x512xf32>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, %4] [512, 32] [1, 1]
                     : tensor<512x512xf32> to tensor<512x32xf32>
    %extracted_slice_1 = tensor.extract_slice %arg6[%3, %4] [4, 32] [1, 1]
                     : tensor<512x512xf32> to tensor<4x32xf32>
    %5 = linalg.matmul
         ins(%extracted_slice, %extracted_slice_0
            : tensor<4x512xf32>, tensor<512x32xf32>)
         outs(%extracted_slice_1 : tensor<4x32xf32>) -> tensor<4x32xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %5 into %arg6[%3, %4] [4, 32] [1, 1]
           : tensor<4x32xf32> into tensor<512x512xf32>
    }
  }
  %1 = linalg.elementwise kind=#linalg.elementwise_kind<add>
     ins(%0, %arg2 : tensor<512x512xf32>, tensor<512x512xf32>)
     outs(%arg3 : tensor<512x512xf32>) -> tensor<512x512xf32>
  %cst = arith.constant 0.000000e+00 : f32
  %2 = linalg.elementwise kind=#linalg.elementwise_kind<max_signed>
    indexing_maps = [#map2, #map3, #map2]
    ins(%1, %cst : tensor<512x512xf32>, f32)
    outs(%arg3 : tensor<512x512xf32>) -> tensor<512x512xf32>
  return %2 : tensor<512x512xf32>
}
```

分块变换除了产生新句柄之外，还会**消耗（consume）** 输入句柄——也就是说，输入句柄在此操作后会**失效**，不允许继续使用。

变换操作必须将所有操作数标记为“消耗”或“只读”。通常，如果关联的负载操作会被删除或重建（即删除后以相似结构重新创建），变换就会消耗对应的操作数。由于句柄本质是对负载操作的引用，负载操作消失后，引用就会悬空。

## 句柄失效与昂贵检查模式
未定义行为很难排查，因此 Transform 方言解释器默认会执行一组额外的、可能开销较大的检查，以捕获变换 IR 中绝大多数未定义行为。例如，如果我们尝试在 `%arg1` 被消耗后继续使用它，就会触发未定义行为——调试构建下会触发断言，发布构建下大概率出现段错误。

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
       %arg0: !transform.any_op,
       %arg1: !transform.op<"linalg.matmul">,
       %arg2: !transform.op<"linalg.elementwise">) {
    // 实际的分块变换以属性形式接收分块尺寸
    %loop, %tiled = transform.structured.tile_using_forall %arg1 tile_sizes [4, 32]
        : (!transform.op<"linalg.matmul">) -> (!transform.any_op, !transform.any_op)

    // 此处尝试使用已失效的句柄，会导致未定义行为
    transform.debug.emit_remark_at %arg1, "remark" : !transform.op<"linalg.matmul">
    transform.yield
  }
}
```

但在解释器的昂贵检查模式下，会输出清晰的诊断信息：

```sh
sequence.mlir:28:3: error: op uses a handle invalidated by a previously executed transform op
  transform.debug.emit_remark_at %mm, "elemwise_binaries" : !transform.any_op
  ^
sequence.mlir:26:9: note: handle to invalidated ops
  %mm = transform.cast %matmul : !transform.op<"linalg.matmul"> to !transform.any_op
        ^
sequence.mlir:27:19: note: invalidated by this transform op that consumes its operand #0 and invalidates all handles to payload IR entities associated with this operand and entities nested in them
  %loop, %tiled = transform.structured.tile_using_forall %mm tile_sizes [4, 32]
```

当编译性能成为瓶颈，且变换序列足够稳定时，可以通过向 Pass 传入 `disable-expensive-checks` 选项，或在 `applyTransforms` 的 `TransformOptions` 中设置对应标志，关闭昂贵检查以提升性能。

你可能会注意到，`transform.cast` 这类操作不会消耗操作数（因为它们不会删除对应的负载操作）。那么如果我们使用 cast 后的操作数会怎样？

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
       %arg0: !transform.any_op,
       %arg1: !transform.op<"linalg.matmul">,
       %arg2: !transform.op<"linalg.elementwise">) {
    // 只要操作兼容两种类型，就可以进行类型转换
    // 这会创建“别名”句柄
    %casted = transform.cast %arg1 : !transform.op<"linalg.matmul">
        to !transform.any_op

    // 实际的分块变换以属性形式接收分块尺寸
    %loop, %tiled = transform.structured.tile_using_forall %arg1
                    tile_sizes [4, 32]
      : (!transform.op<"linalg.matmul">)
     -> (!transform.any_op, !transform.any_op)

    // 消耗一个操作数会使该句柄失效，同时所有关联到相同负载操作、
    // 或嵌套在该负载操作内的实体的句柄都会失效
    transform.debug.emit_remark_at %casted, "remark"
      : !transform.any_op
    transform.yield
  }
}
```

`%arg1` 和 `%casted` 指向同一个负载操作，用引用的类比来说，这两个引用互为别名。显然，当负载操作被删除后，所有指向它的引用都会悬空，句柄也是如此。

实际上，消耗一个操作数不仅会使该操作数的句柄失效，所有关联到相同负载操作的其他句柄也会一起失效。这种影响是递归的：如果一个句柄关联的负载操作**嵌套在**被删除的操作内部，它也会失效——因为删除外层操作会同时删除其内部所有区域和操作。昂贵检查模式同样能检测到这种情况。

```sh
sequence.mlir:28:3: error: op uses a handle invalidated by a previously executed transform op
  transform.debug.emit_remark_at %matmul, "elemwise_binaries" : !transform.op<"linalg.matmul">
  ^
sequence.mlir:21:29: note: handle to invalidated ops
^bb0(%root: !transform.any_op, %matmul: !transform.op<"linalg.matmul">, %elemwise: !transform.op<"linalg.elementwise">):
                            ^
sequence.mlir:27:19: note: invalidated by this transform op that consumes its operand #0 and invalidates all handles to payload IR entities associated with this operand and entities nested in them
  %loop, %tiled = transform.structured.tile_using_forall %mm tile_sizes [4, 32]
```

## 用句柄串联变换
回到变换序列：我们已经对矩阵乘法做了分块，但还需要对逐元素操作做分块与融合。在结构化运算的优化范式中，典型做法是对数据流图中最后一个操作做分块，然后逐步将生成其操作数的生产者操作融合进循环中。这样就无需显式对所有操作做分块——融合会自动适配它们的尺寸，并在必要时引入重计算。

因此我们不对矩阵乘法做分块，而是对链路中最后一个操作做分块，再将前面的操作融合到分块产生的循环中。

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
       %arg0: !transform.any_op,
       %arg1: !transform.op<"linalg.matmul">,
       %arg2: !transform.op<"linalg.elementwise">) {
    // 由于 %arg2 同时绑定两个逐元素操作，
    // 需要先拆分成两个句柄，才能只针对第二个逐元素操作做分块
    %add, %max = transform.split_handle %arg2
        : (!transform.op<"linalg.elementwise">)
        -> (!transform.any_op, !transform.any_op)

    // 实际的分块变换以属性形式接收分块尺寸，
    // 并返回指向分块后生成的循环的句柄
    %tiled_max, %loop =
        transform.structured.tile_using_forall %max tile_sizes [8, 32]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 现在可以将其他操作融合进循环中。这里逐个进行融合，
    // 被融合的操作必须定义循环内部使用的值，因此融合顺序很重要。
    // 也可以用 transform.merge_handles 得到包含所有操作的单个句柄，
    // 再传给 fuse_into_containing_op，它会自动处理顺序
    %add_fused, %loop_0 =
        transform.structured.fuse_into_containing_op %add into %loop
          : (!transform.any_op, !transform.any_op)
            -> (!transform.any_op, !transform.any_op)
    %matmul_fused, %loop_1 =
        transform.structured.fuse_into_containing_op %arg1 into %loop_0
          : (!transform.op<"linalg.matmul">, !transform.any_op)
            -> (!transform.any_op, !transform.any_op)

    transform.yield
  }
}
```

这样就实现了预期的分块与融合效果。

## 更多句柄失效场景
最后，假设存在一个高效的 4x4 矩阵乘法微内核，或是以硬件内禀形式提供的指令。为此我们需要将融合后的操作进一步分块到目标尺寸，再将其**外提（outline）** 为独立函数。后续就可以将生成的函数调用替换为微内核调用。

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
       %arg0: !transform.any_op,
       %arg1: !transform.op<"linalg.matmul">,
       %arg2: !transform.op<"linalg.elementwise">) {
    // 由于 %arg2 同时绑定两个逐元素操作，
    // 需要先拆分成两个句柄，才能只针对第二个逐元素操作做分块
    %add, %max = transform.split_handle %arg2
        : (!transform.op<"linalg.elementwise">)
          -> (!transform.any_op, !transform.any_op)

    // 实际的分块变换以属性形式接收分块尺寸，
    // 并返回指向分块后生成的循环的句柄
    %tiled, %loop = transform.structured.tile_using_forall %max
                    tile_sizes [8, 32]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 现在可以将其他操作融合进循环中。这里逐个进行融合，
    // 被融合的操作必须定义循环内部使用的值，因此融合顺序很重要。
    // 也可以用 transform.merge_handles 得到包含所有操作的单个句柄，
    // 再传给 fuse_into_containing_op，它会自动处理顺序
    %add_fused, %loop_0 =
        transform.structured.fuse_into_containing_op %add into %loop
          : (!transform.any_op, !transform.any_op)
            -> (!transform.any_op, !transform.any_op)
    %matmul_fused, %loop_1 =
        transform.structured.fuse_into_containing_op %arg1 into %loop_0
          : (!transform.op<"linalg.matmul">, !transform.any_op)
            -> (!transform.any_op, !transform.any_op)

    // 再次分块到目标尺寸。注意这次分块的是“加法”操作，
    // 并将矩阵乘法融合进新循环，但不会影响“最大值”操作。
    // 这体现了 Transform 方言精准定位的能力——
    // 否则很难区分类型相同的“加法”和“最大值”操作
    %tiled_2, %loop_2 =
        transform.structured.tile_using_forall %add_fused tile_sizes [4, 4]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %matmul_fused_2, %loop_3 =
        transform.structured.fuse_into_containing_op %matmul_fused into %loop_2
          : (!transform.any_op, !transform.any_op)
            -> (!transform.any_op, !transform.any_op)

    // 由于外提目前仅支持带区域的操作（如循环），
    // 先做尺寸为 1 的分块，生成要外提的外层循环
    %_, %outline_target =
        transform.structured.tile_using_forall %tiled_2 tile_sizes [1]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.structured.fuse_into_containing_op %matmul_fused_2
        into %outline_target
          : (!transform.any_op, !transform.any_op)
            -> (!transform.any_op, !transform.any_op)
    %func, %call = transform.loop.outline %outline_target
                   {func_name = "outlined"}
        : (!transform.any_op) -> (!transform.any_op, !transform.op<"func.call">)

    transform.yield
  }
}
```

这个额外的变换也展示了嵌套操作的句柄失效机制。`transform.loop.outline` 会消耗循环的句柄，这会使循环句柄本身、以及所有指向循环内部任意操作的句柄全部失效。尝试使用这类句柄会触发未定义行为。
（注：严格来说这种外提实现只是移动了区域、并没有重建操作，不一定需要消耗操作数，但变换的设计者选择了让句柄失效。）

在外提之后尝试访问融合结果会报出如下错误：

```sh
test/Examples/transform/Ch1/invalidation-2.mlir:109:3: error: op uses a handle invalidated by a previously executed transform op
  transform.debug.emit_remark_at %outline_target, "outlined loop" : !transform.any_op
  ^
test/Examples/transform/Ch1/invalidation-2.mlir:102:25: note: handle to invalidated ops
  %outline_target, %_ = transform.structured.tile_using_forall %tiled_2 tile_sizes [1]
                        ^
test/Examples/transform/Ch1/invalidation-2.mlir:106:18: note: invalidated by this transform op that consumes its operand #0 and invalidates all handles to payload IR entities associated with this operand and entities nested in them
  %func, %call = transform.loop.outline %outline_target {func_name = "outlined"}
                 ^
test/Examples/transform/Ch1/invalidation-2.mlir:24:13: note: ancestor payload op
  %biased = linalg.elementwise kind=#linalg.elementwise_kind<add>
            ^
test/Examples/transform/Ch1/invalidation-2.mlir:24:13: note: nested payload op
  %matmul = linalg.matmul ins(%lhs, %rhs: tensor<512x512xf32>, tensor<512x512xf32>)
```

注意“加法”逐元素操作被标记为负载祖先，因为它是生成分块循环的源头，循环也继承了它的源码位置。

最后，我们希望将对提取出的函数的调用替换为对微内核的调用。但 Transform 方言没有提供这个变换（如果调用要重写为自定义的、非上游的操作，也不可能提供通用支持）。因此我们需要定义新的变换操作，后续章节会介绍具体方法。

## 跟踪 IR 修改
Transform 方言会自动跟踪变换操作带来的所有 IR 变化（变换的实现必须通过提供的重写器来修改 IR）。

*   如果负载操作被删除，它会自动从当前所有关联的句柄中移除；
*   如果负载操作被替换，变换方言会尝试找到替换后的操作，并相应地更新所有句柄。

如果一个多结果操作被替换为多个操作定义的值，或是被替换为不同类型的操作，系统会报出错误——因为无法确定替换后的结果是否仍然对应原操作的语义。这种行为可以通过自定义方式调整，更多细节可参考 `transform::TrackingListener` 的文档。