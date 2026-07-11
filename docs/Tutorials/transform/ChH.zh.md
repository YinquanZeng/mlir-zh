# 第H章：复现 Halide 调度
本章将演示如何借助面向结构化操作的 **Transform 方言（Transform dialect）**，实现 [Halide 领域特定语言(DSL)](http://halide-lang.org) 中的调度逻辑。

注意：下文的 IR 为简化伪代码，已移除类型以提升可读性，其语法可能与当前最新版本存在差异。请始终以 [mlir/examples/transform/ChH](https://github.com/llvm/llvm-project/tree/main/mlir/test/Examples/transform/ChH) 中的源代码作为权威参考。

## 通道卷积（Channeled Convolution）
Transform 方言为在 MLIR 中实现“变换指令型”领域特定语言（DSL）提供了底层支撑。这类 DSL（至少在调度层面）可以面向 Transform 方言中的操作定义调度指令，最终由编译器执行这些变换。我们可以新增多组变换操作，甚至基于统一的接口与基础设施构建全新的方言，来适配特定调度模型的专用 DSL。本章我们将重新探讨 Halide DSL——该语言最初面向图像处理程序，让“算法与调度分离”的设计理念重新流行起来。

将 Halide 映射到 Transform 方言有两种可行思路：
*   新建一个与 Halide DSL 计算部分对应的方言，同时定义一组封装为 Transform 方言操作的变换，对应 DSL 的调度部分。
*   将 Halide 的抽象直接映射到 MLIR 现有的抽象体系，同时覆盖 DSL 的计算与调度两部分。

我们将采用第二种方案：Halide DSL 的计算部分可以直接映射到 Linalg 方言中的结构化操作，这也让我们有机会对比 Linalg 结构化操作的变换与现有变换的异同。

我们将选取 Halide [应用示例](https://github.com/halide/Halide/tree/294f80c49bf3bb8582446613c25fcce03b82bcd8/apps/conv_layer) 中的二维通道卷积案例进行讲解。

```cpp
// Sizes of the problem.
const int N = 5, CI = 128, CO = 128, W = 100, H = 80;

// Sized inputs. Note that the order of dimensions is
// inverted in Halide with respect to C++, so the last dimension
// in the list (N for input, CI for filter) is the least
// frequently varying. The C++ equivalent is input[N][H+2][W+2][CI].
Buffer<float, 4> input({CI, W+2, H+2, N}, "input");
Buffer<float, 4> filter({CO, 3, 3, CI}, "filter");
Buffer<float, 1> bias(std::vector<int>{CO}, "bias");

// ... data initialization happens here ...

// Declarations of "mathematical functions" for convolution and relu.
Func conv("conv"), relu("relu");

// Iterators/subscripts.
Var x("x"), y("y"), c("c"), n("n");

// 3D reduction domain (channels and 2 window dimensions),
// dimensions are later referred to as r.x, r.y, r.z.
RDom r(0, CI, 0, 3, 0, 3);

// Core convolution with the result initialized to the bias value.
// Note that the order of iterators is inverted in Halide DSL,
// i.e. `n` corresponds to the lest frequently-varying (outermost) dimension
// here and below.
conv(c, x, y, n) = bias(c);
conv(c, x, y, n) += filter(c, r.y, r.z, r.x) * input(r.x, x + r.y, y + r.z, n);

// ReLU rectification, an elementwise operation.
relu(c, x, y, n) = max(0, conv(c, x, y, n));
```

上述代码几乎可以直接转换为基于张量（tensor）的 Linalg 方言表示——张量在概念上更贴近“数学函数”的抽象，同时也是绝大多数变换的作用载体。

```mlir
// Bias. Using a named Linalg operation for brevity.
%bias_init = tensor.empty() : !toutput
%biased = linalg.broadcast ins(%bias : !tbias)
                          outs(%bias_init : !toutput) dimensions = [0, 1, 2]

// Convolution proper. While Linalg has named operations for 2D convolutions,
// the one in the Halide example has an uncommon order of filter dimensions
// and is not supported. It also takes the filter as first argument. This
// code recreates it faithfully using the generic form.
%convolved = linalg.generic {
  iterator_types = ["parallel", "parallel", "parallel", "parallel",
                    "reduction", "reduction", "reduction"],
  indexing_maps = [
    affine_map<(n, y, x, c, rz, ry, rx) -> (rx, rz, ry, c)>,
    affine_map<(n, y, x, c, rz, ry, rx) -> (n, y+rz, x+ry, rx)>,
    affine_map<(n, y, x, c, rz, ry, rx) -> (n, y, x, c)>
  ]
} ins(%filter, %input: !tfilter, !tinput)
  outs(%biased : !toutput) {
^bb0(%in: f32, %f: f32, %b: f32):
  // Note the fastmath attributes that allow operations to be recombined into
  //   %0 = math.fma %in, %f, %b : f32
  // later on and to reorder reductions.
  %m1 = arith.mulf %in, %f  {fastmath = #arith.fastmath<fast>} : f32
  %0 = arith.addf %b, %m1  {fastmath = #arith.fastmath<fast>} : f32
  linalg.yield %0 : f32
} -> !toutput

// ReLU is just a max(0, x).
%c0 = arith.constant 0.0 : f32
%relued = linalg.generic {
  iterator_types = ["parallel", "parallel", "parallel", "parallel"],
  indexing_maps = [
    affine_map<(d0, d1, d2, d3) -> ()>,
    affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
    affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
  ]
} ins(%c0, %convolved : f32, !toutput)
  outs(%output : !toutput) {
^bb0(%cst: f32, %in: f32, %out: f32):
  %0 = llvm.intr.maxnum(%cst, %in) : (f32, f32) -> f32
  linalg.yield %0 : f32
} -> !toutput
```

在 Halide 中，`conv` 这类函数可分为两部分：“函数式”的初始化计算，以及用于归约的就地更新。这在嵌入式 DSL 中体现为两条 C++ 语句，但在内部会被表示为同一个对象。Linalg 不具备这种特性，因此初始化与更新会被表示为两个相互独立的 Linalg 操作。

此外，Halide DSL 中的 `x`、`y`、`c`、`n` 变量对应遍历对应对象的隐式循环，这意味着定义中共享这些变量的函数也会共享对应的循环。换句话说，Halide 定义对应的循环结构从一开始就是**完全融合（fully-fused）**的形式。而 Linalg 模型恰好相反：每个结构化操作对应独立的循环嵌套，因此初始形态是**完全分离（fully-distributed）**的。这一差异会影响后续调度的构建方式。

Halide 计算对应的循环结构如下（改编自开启 `HL_DEBUG_CODEGEN=1` 的调试输出）：

```python
for n
  for y
    for x
      for c
        conv[n, y, x, c] = bias[c]
        for rz
          for ry
            for rx
              conv[n, y, x, c] += filter[rx, rz, ry, c] * input[n, y+rz, x+ry, rx]
        relu[n, y, x, c] = max(0, conv[n, y, x, c])
```

Linalg 计算对应的循环结构如下（通过 `mlir-opt --linalg-generalize-named-ops --empty-tensor-to-alloc-tensor --one-shot-bufferize --convert-linalg-to-loops` 生成）：

```python
for n
  for y
    for x
      for c
        init[n, y, x, c] = bias[c]
for n
  for y
    for x
      for c
        for rz
          for ry
            for rx
              conv[n, y, x, c] += filter[rx, rz, ry, c] * input[n, y+rz, x+ry, rx]
for n
  for y
    for x
      for c
        relu[n, y, x, c] = max(0, conv[n, y, x, c])
```

## Halide 调度原语到 Linalg 结构化变换的映射
示例中完整的 Halide 调度代码如下：

```cpp
Var co, ci, xo, xi;
relu.split(c, co, ci, vec * tile_w)
  .split(x, xo, xi, tile_h)
  .reorder(ci, xi, xo, y, n, co)
  .vectorize(ci, vec)
  .unroll(ci)
  .unroll(xi)
  .parallel(y)
  .parallel(n)
  .parallel(co);

conv.compute_at(relu, xo)
  .vectorize(c, vec)
  .unroll(c)
  .unroll(x)
  .unroll(y)
  .update()
  .reorder(c, x, y, r.x, r.y, r.z, n)
  .vectorize(c, vec)
  .unroll(c)
  .unroll(x)
  .unroll(y)
  .unroll(r.x, 2);
```

我们将只考虑无并行化的场景，以避免 Halide 与 MLIR 运行时并行实现差异带来的干扰。该调度对应一系列循环操作、循环展开与向量化操作，其中包含的指令及其与 Linalg 变换的映射关系如下所述。

*   `split`：将一个循环维度拆分为两层紧邻的嵌套循环，内层循环的迭代次数不超过给定值。这可以理解为循环**分块（strip-mining）**，也可以看作单维度分块的退化情况，可通过任意 `linalg.tile_` 系列变换操作实现。我们将使用 `transform.structured.tile_using_forall`——这类循环在 **bufferization（缓冲化）**中支持最好，后续也可转换为并行循环。与 Halide 不同，该操作不会为原始操作新增维度，而是在其外层生成循环，并将原操作改写为仅处理原始数据的一个子集。
*   `reorder`：任意重排循环顺序。在 Linalg 表示中，循环是隐式的，并且为了适配微内核优化，应尽可能保持隐式状态。对于 `linalg.generic` 操作，可以通过 `transform.structured.interchange` 修改隐式循环的顺序，但该方法不适用于命名操作——命名操作需要先通过 `transform.structured.generalize`“泛化”为通用形式。不过，该方法只能重排隐式维度，无法重排由分块操作生成的显式循环（显式循环无法再“折叠”回原操作中）。我们可以换一种思路：通过“按大小 1 分块”的方式，直接按目标顺序生成显式循环。
*   `vectorize`：指定维度按给定因子进行向量化；若循环范围大于向量化因子，循环会被拆分为两部分，内层循环执行向量化。与之不同，结构化 Linalg 操作的向量化是通过 `transform.structured.vectorize_children_and_apply_patterns` 对函数作用域内所有符合条件的操作执行全局变换。它依托 MLIR 对多维向量的支持，直接映射多维张量，后续在 **lowering（降级）**过程中再拆解为硬件支持的小尺寸向量操作。
*   `unroll`：执行循环展开，可全展开或按指定因子展开，等价于 `transform.loop.unroll`。
*   `compute_at`：指定该函数的计算必须在另一个函数的指定循环内部完成；根据函数间循环的嵌套关系，这对应循环分布（loop distribution）或者生产者-消费者融合。由于 Linalg 表示初始为完全分离形态，因此可以通过一系列 `transform.structured.fuse_into_containing_op` 操作实现融合——该操作作用于预先通过分块生成的 `forall` 循环上。

## 重建循环结构
Halide 调度中针对 `relu` 的前三条变换指令，目标是生成如下循环结构。

```python
for co
  for n
    for y
      for xo
        for xi
          for ci
            relu[n, y, xo*tile_h + xi, co*tile_w*vec + ci] = ...
```

注意，`c` 维度的外层部分被提升到了所有外围循环之外。该操作的隐式循环顺序为 `n, y, x, c`，因此为了达到目标重排效果，需要先生成 `co` 循环。剩余维度可以通过一次变换生成为显式循环。

```mlir
    //                                                             [n  y  x  c]
    %co, %relu2 = transform.structured.tile_using_forall %relu
                                                        tile_sizes [0, 0, 0, 64]
    %n_y_xo, %relu3 = transform.structured.tile_using_forall %relu2
                                                        tile_sizes [1, 1, 5, 0]
```

这会在 IR 中生成如下循环结构，嵌套的逐元素操作通过隐式循环处理原始数据的更小分片：

```mlir
scf.forall (%co) in (2) {
  scf.forall (%n, %y, %xo) in (5, 80, 20) {
    tensor.extract_slice
    // Implicit dimensions [ni=0:1, y=0:1, xi=0:5, ci=0:64]
    %relued = linalg.elementwise kind=#linalg.elementwise_kind<max_signed> // ...
    scf.forall.in_parallel {
      tensor.parallel_insert_slice // ...
    }
  }
}
```

接下来的循环重构变换是针对 `conv` 函数的 `compute_at` 与 `reorder`，这些操作必须在循环被展开和向量化破坏之前完成。它们的目标是生成最终的目标循环结构：

```python
for co
  for n
    for y
      for xo
        for xi
          for ci
            conv[n, y, x*tile_h + xi, co*tile_w*vec + ci] = ...
        for rz
          for ry
            for rx
              for xi
                for ci
                  conv[n, y, x*tile_h + xi, co*tile_w*vec + ci] += ...
        for xi
          for ci
            relu[n, y, xo*tile_h + xi, co*tile_w*vec + ci] = ...
```

实际上，这等价于将卷积的初始化与更新融合到之前分块生成的 `co, n, y, xo` 循环中。结构化操作变换支持将值的生产者融合到其消费者中，因此融合分为两个阶段：
*   首先将主卷积更新融合到使用它的、已生成循环的 ReLU 中；
*   然后将偏置初始化融合到卷积+ReLU 的循环嵌套中。

每个阶段包含两步变换：先将计算操作融合到外层循环，再融合到内层循环。

```mlir
%conv2, %co2 = transform.structured.fuse_into_containing_op %conv into %co
%conv3, %n_y_xo2 = transform.structured.fuse_into_containing_op %conv2
  into %n_y_xo

%bias2, %co3 = transform.structured.fuse_into_containing_op %bias into %co2
%bias3, %n_y_xo3 = transform.structured.fuse_into_containing_op %bias2
  into %n_y_xo2
```

为了完成循环结构，我们需要将 `rz, ry, rx` 循环放到“分块”循环 `xi, ci` 之外。这可以通过从卷积操作中生成对应循环来实现。但这些是归约循环，不能生成本质并行的 `forall` 循环。因此我们使用专门的“归约分块”变换，生成顺序执行的 `scf.for` 循环。（`scf.forall` 循环也可以表示并行归约，但在编写本文时，对应的变换尚不支持沿多个维度进行归约。）

```mlir
%rz_ry_rx, %red_fill, %conv4, %comb
  = transform.structured.tile_reduction_using_for %conv3
//               n  y  x  c  rz ry rx
  by tile_sizes=[0, 0, 0, 0, 1, 1, 1]
```

该变换会在卷积操作外围生成目标循环。它的能力不止于生成（归约）循环：变换后的代码会执行 `tile_size` 大小的部分归约，共处理 `N / tile_size` 组元素——通过修改循环内结构化操作的维度类型，这一过程可以并行执行；随后生成一个新的“合并器”结构化操作，对这些部分结果执行最终归约。在本例中，所有维度的 `tile_size = 1`，因此归约完全由生成的循环完成。合并器结构化操作仍然会被生成，用于将归约结果与初始值相加。

这会改变浮点运算的执行顺序（非单位大小的归约分块同理），并且由于浮点运算不满足结合律，可能影响最终结果，但 `fastmath` 标志明确允许这种重排。Halide 生成的 LLVM IR 同样会开启完整的 `fastmath` 标志。

最后，我们需要生成仍为隐式的最内层循环 `xi` 和 `ci`。由于下一步是沿 `ci` 维度向量化，我们需要结合 MLIR 结构化操作的向量化机制来处理：MLIR 不会选择特定的向量宽度和指定循环/维度进行向量化，而是直接用多维向量类型替换张量类型，并对应更新操作。因此，我们的张量类型不能退化为大小为 1 的维度，而需要在目标轴 `ci` 上保留大小为 `vector_size` 的维度。这可以通过在该维度上以 `vector_size` 作为分块大小进行分块来实现：

```mlir
//                                                                  n  y  xi ci
%1, %c5 = transform.structured.tile_using_forall %conv4 tile_sizes [0, 0, 1, 16]
%2, %b4 = transform.structured.tile_using_forall %bias3 tile_sizes [0, 0, 1, 16]
%3, %r4 = transform.structured.tile_using_forall %relu3 tile_sizes [0, 0, 1, 16]
%4, %c2 = transform.structured.tile_using_forall %comb  tile_sizes [0, 0, 1, 16]
```

注意，归约分块生成的合并器操作也需要在此处分块。

## 显式循环展开
剩下未处理的循环变换是循环展开。具体来说，调度要求展开最内层循环，形成 4×5 的 16 元素向量运算分块，以确保生成连续的 `vfma` 指令，使用 20 个 512 位向量寄存器作为累加器。

调度中还请求了更多循环展开，即 `unroll(y)` 和 `unroll(r.x, 2)`，但**实际没有任何效果**。也就是说，移除这些指令后，Halide 生成的代码以及所有中间表示，与完整调度的结果**完全一致**。因此我们只展开对应 `xi` 和 `ci` 维度的循环——这也是 Halide 中实际会被展开的部分。

由于 Transform 方言中的分块操作会返回分块生成的循环的句柄，展开这些循环只需要链式调用对应的变换即可。注意必须先展开内层循环，因为展开外层循环会使内层循环的句柄失效。

```mlir
transform.loop.unroll %bias_ci {factor = 4}
transform.loop.unroll %bias_xi {factor = 5}
transform.loop.unroll %conv_ci {factor = 4}
transform.loop.unroll %conv_xi {factor = 5}
transform.loop.unroll %relu_ci {factor = 4}
transform.loop.unroll %relu_xi {factor = 5}
transform.loop.unroll %comb_ci {factor = 4}
transform.loop.unroll %comb_xi {factor = 5}
```

## 向量化
完成上述变换后，目标循环结构已经构建完毕，现在可以执行向量化了。在向量化之前，建议先对代码做简化：分块与融合可能生成大量计算张量子集与循环范围的操作，其中部分可能重复或过于复杂。

我们可以直接在 Transform 方言中执行各类简化：包括 canonicalization（规范化）、公共子表达式消除（CSE）、循环不变代码外提（LICM），以及各类重写模式。此外，我们可以在**单次遍历**中对指定作用域应用任意组合的重写模式——这是传统编译器 Pass 无法做到的，传统 Pass 只能逐个应用每组模式（至少需要为每组模式组合新建一个 Pass）。

```mlir
%f00 = transform.structured.match ops{["func.func"]} in %arg0
transform.apply_patterns to %f00 {
  transform.apply_patterns.canonicalization
  transform.apply_patterns.linalg.tiling_canonicalization
}
transform.apply_cse to %f00

%all_loops = transform.structured.match interface{LoopLikeInterface} in %arg0
transform.apply_licm to %all_loops
```

在向量化前，还需要最后一步简化以生成高质量的向量化代码。
通过“按大小 1 分块”生成循环的方式，会让结构化（`linalg`）操作处理高维类型，但其中只有一个维度是非单位大小的，例如 `tensor<1x1x1x16xf32>`（其中 16 是对应 AVX512 的向量宽度）。结构化分块不会修改操作的秩，以保留原始结构。尽管核心计算逻辑完全一致，但生成的代码可能会不必要地复杂，尤其是在将多维向量拆解为硬件支持的一维向量时。这类单位维度可以在向量化前，通过对应的模式集显式折叠消除。

```mlir
transform.apply_patterns to %f00 {
  transform.apply_patterns.linalg.fold_unit_extent_dims_via_reshapes
}

%fv = transform.structured.vectorize_children_and_apply_patterns %f00
```

这会生成目标代码：在 `vector<16xf32>` 类型上执行算术运算，后续编译器可以轻松将其降级为 AVX512 指令。

向量化可能会带来新的代码简化机会，尤其是张量子集操作与向量切片操作的合并。向量化后可以再执行一轮简化。

```mlir
transform.apply_patterns to %fv {
  transform.apply_patterns.canonicalization
  transform.apply_patterns.tensor.fold_tensor_subset_ops_into_vector_transfers
}
transform.apply_cse to %fv
transform.structured.hoist_redundant_vector_transfers %fv
```

## 降级到 LLVM 与缓冲化的难点
循环重构完成后，需要将程序转换为可执行形式。第一步是**缓冲化（bufferization）**——为负载 IR 中的每个张量关联对应的内存缓冲区。MLIR 的一次性缓冲化（one-shot bufferization）可直接作为变换操作使用。

```mlir
%arg1 = transform.bufferization.one_shot_bufferize %arg0 {
  bufferize_function_boundaries = true,
  function_boundary_type_conversion = 1 : i32 }
```

一次性缓冲化本身不会生成缓冲区释放操作，可能导致内存泄漏。因此我们需要运行缓冲区释放 Pass 流水线来避免泄漏。注意，Transform 方言可以无缝运行命名 Pass 与 Pass 流水线：如果需要，完全可以用操作替换复杂的 `--pass-pipeline` 表达式。我们将该流水线应用于函数而非整个模块，以避免对模块内的 Transform IR 执行该流水线。

```mlir
%f = transform.structured.match ops{["func.func"]} in %arg1
  : (!transform.any_op) -> !transform.any_op
transform.apply_registered_pass "buffer-deallocation-pipeline" to %f
  : (!transform.any_op) -> !transform.any_op
```

在本例中，变换后的 IR 可以直接执行缓冲化。但并非所有场景都如此——部分操作（尤其是 `tensor.empty`）可能无法被缓冲化。这类操作需要在运行缓冲化前移除，通常可以通过充分的融合实现（如本例），也可以运行专门的变换：`transform.bufferization.eliminate_empty_tensors` 用于移除仅用于定义计算尺寸的 `tensor.empty` 操作；`transform.bufferization.empty_tensor_to_alloc_tensor` 用于为空张量分配新的临时缓冲区，作为局部缓存使用。

```mlir
// Apply general canonicalization and CSE to each function after
// bufferization as new simplification opportunities may have appeared.
%fb = transform.structured.match ops{["func.func"]} in %arg1
transform.apply_patterns to %fb {
  transform.apply_patterns.canonicalization
}
transform.apply_cse to %fb

// Lower complex, multidimensional vector operations into simpler
// primitives. This particular selection of the pattern groups corresponds
// to vector dialect operations present in the payload IR at this stage.
// Many of these groups can be parameterized to use different strategies or
// lower-level primitives offering performance trade-offs. In this case, we
// are selecting the simplest strategies.
transform.apply_patterns to %fb {
  transform.apply_patterns.vector.lower_contraction
    lowering_strategy = parallelarith
  transform.apply_patterns.vector.lower_transfer
    max_transfer_rank = 1
  transform.apply_patterns.vector.lower_transpose
    lowering_strategy = eltwise
  transform.apply_patterns.vector.lower_shape_cast
}

// These patterns apply in a separate sweep to avoid transfer-to-scf
// patterns overlap with lower-transfer patterns as they apply to the same
// kind of operations. These patterns may produce local allocations to act
// as temporary caches deep inside loops, which could lead to catastrophic
// performance. Such allocations are moved onto the stack and hoisted from
// all the surrounding loops.
transform.apply_patterns to %fb {
  transform.apply_patterns.vector.transfer_to_scf
  transform.apply_patterns.memref.alloc_to_alloca
  }
transform.bufferization.buffer_loop_hoisting %fb

// A final round of cleanups additionally includes patterns to simplify
// buffer aliasing operations that may have been introduced during
// bufferization and could result in excessively complex address
// computation.
transform.apply_patterns to %fb {
  transform.apply_patterns.memref.fold_memref_alias_ops
  transform.apply_patterns.canonicalization
}
transform.apply_cse to %fb
```

由于一次性缓冲化是过程间的，会处理整个负载模块，因此会使所有之前创建的句柄失效。因此，它通常位于变换序列的后期阶段——此时不再需要精确定位变换目标。后续的变换通常是模块级或函数级的重写，且多为基于模式的降级。这部分序列可以看作直接在 Transform 方言中定义的 Pass 流水线，其中基于模式的降级 Pass 由命名模式组**动态**构建。

生成的 IR 可以进一步完全降级到 LLVM 方言，再转为 LLVM IR，最终由 LLVM 编译器处理生成可执行文件或即时编译（JIT）执行。

在主频 2.0GHz 的英特尔 Skylake 微架构处理器上，生成的代码运行耗时约 420 毫秒。该计算共执行约 $`5 \cdot 80 \cdot 100 \cdot 128 \cdot (2 \cdot 3 \cdot 3 \cdot 128 + 2) \approx 5.9 * 10^9`$ 次浮点运算，算力约为 14 GFlops。该处理器单核配备 1 个 FMA 单元，理论峰值为 64 GFlops（$`16 \cdot 2 \cdot 2 \cdot 10^9`$，其中 16 为向量宽度），因此仅达到了理论峰值的 22%。

而 Halide 生成的代码在同一处理器上运行耗时约 120 毫秒，性能提升 3.5 倍，达到峰值的 77%。我们来分析生成的汇编代码，找出性能差异的来源。

计算的主要开销集中在卷积中的浮点乘加运算。两种实现的汇编中都出现了 AVX512 的 `vfma231ps` 指令，操作 `%zmm` 系列 512 位向量寄存器。但在 MLIR 生成的代码中，乘加指令与内存访问交错排列：每次乘加前都需要加载两个操作数，导致延迟升高。

```asm
vmovups       -192(%r10), %zmm0
vbroadcastss  -1536(%rdi,%r9), %zmm1
vmovups       112(%rsp), %zmm2
vfmadd231ps   %zmm1, %zmm0, %zmm2     # zmm2 = (zmm0 * zmm1) + zmm2
vmovups       %ymm2, 112(%rsp)
vextractf64x4 $1, %zmm2, 144(%rsp)
// 19 more blocks of either
//  (a) vmovups,vbroadcast,vfma(z,z),vextract,
//  (b) vbroadcast,vfma(z,mem),vextract
```

而 Halide 生成的代码中，`vfma231ps` 指令块非常紧凑，`vbroadcastss` 仅加载其中一个操作数，另外两个操作数常驻寄存器，在乘加前完成加载。

```asm
vbroadcastss    -1536(%rsi,%rbx), %zmm25
vmovups         -192(%rdi), %zmm26
vmovups         -128(%rdi), %zmm27
vmovups         -64(%rdi), %zmm28
vmovups         (%rdi), %zmm29
vfmadd231ps     %zmm25, %zmm26, %zmm24  # zmm24 = (zmm26 * zmm25) + zmm24
vfmadd231ps     %zmm25, %zmm27, %zmm23  # zmm23 = (zmm27 * zmm25) + zmm23
vfmadd231ps     %zmm25, %zmm28, %zmm22  # zmm22 = (zmm28 * zmm25) + zmm22
vfmadd231ps     %zmm25, %zmm29, %zmm21  # zmm21 = (zmm29 * zmm25) + zmm21
vbroadcastss    -1024(%rsi,%rbx), %zmm25
vfmadd231ps     %zmm25, %zmm26, %zmm20  # zmm20 = (zmm26 * zmm25) + zmm20
vfmadd231ps     %zmm25, %zmm27, %zmm19  # zmm19 = (zmm27 * zmm25) + zmm19
vfmadd231ps     %zmm25, %zmm28, %zmm18  # zmm18 = (zmm28 * zmm25) + zmm18
vfmadd231ps     %zmm25, %zmm29, %zmm17  # zmm17 = (zmm29 * zmm25) + zmm17
vbroadcastss    -512(%rsi,%rbx), %zmm25

// 3 more blocks of 4 vfmadd231 followed by a vbroadcast
```

观察 MLIR 生成的各层中间表示可以发现，从调度应用开始，加载（transfer）与乘加就一直是交错排列的。反复的张量子集操作（后续会转为向量传输操作和向量内存加载），是由调度中显式要求的循环展开产生的！

问题根源在于张量（以及向量）的单赋值模型：这会导致访问与更新操作形成长而复杂的链式结构，链的长度达到一定程度后，底层变换与下游编译器就无法再对其进行简化。实际上，在变换序列早期执行循环展开，会引发各类编译器性能相关问题（包括代码量过大导致编译器无法执行某些优化）。

因此，更合理的做法是在更靠后的阶段执行循环展开——具体来说，是在缓冲化及相关简化之后。但缓冲化会使所有循环句柄失效，包括我们想要展开的循环。这个难点可以通过在缓冲化后重新匹配负载 IR 中的操作来生成新句柄，从而解决。

我们首先修改调度中生成的循环类型：将 `scf.for` 改为 `scf.forall`，以减少需要匹配的操作数——在分块大小为 `[0, 0, 1, 16]` 时，使用 `transform.structured.tile_using_forall` 替代 `transform.structured.tile`。然后在缓冲化之后，匹配负载 IR 中所有 `scf.forall` 操作，将它们转换为单迭代器的 `scf.for` 循环。

```mlir
%foralls = transform.structured.match ops{["scf.forall"]} in %arg1
%xi_bias, %ci_bias = transform.loop.forall_to_for %xi_ci_bias
%xi_conv, %ci_conv = transform.loop.forall_to_for %xi_ci_conv
%xi_relu, %ci_relu = transform.loop.forall_to_for %xi_ci_relu
%xi_comb, %ci_comb = transform.loop.forall_to_for %xi_ci_comb
```

这样我们就可以将循环展开变换后移到变换序列的合适位置。将新版本编译为汇编后，核心的 `vfmadd231ps` 计算部分与 Halide 版本完全一致，仅分配的寄存器略有差异。不出所料，该版本在同一机器上运行耗时也约为 120 毫秒。

## 多维向量的优势
上一节中我们最终生成了与 Halide 相近的代码，但这是通过在缓冲化后重新匹配循环实现的——这在一定程度上违背了使用句柄链式调用变换的初衷。

幸运的是，这一步其实并非必需，它只是作为构建目标循环结构的练习而存在。

基于向量的多维结构化操作，会通过展开与拆分降级为目标平台的向量指令。例如，对 `vector<5x64xf32>` 的逐元素算术运算，会被替换为 5 个 `vector<64xf32>` 的运算，再加上额外的向量值操作以在 MLIR 层面还原目标类型。每个运算在 LLVM 层面又会拆分为 4 个 `vector<16xf32>` 的运算——此时目标向量宽度的信息才会生效。

整体来看，这与先生成 5×4 的循环嵌套、再完全展开这些循环的效果完全一致。因此，我们可以从调度中移除最后阶段的分块、重新匹配与展开步骤。

最终生成的汇编中，所有 `vbroadcast` 都集中在 `vfmadd231` 之前，其余结构相近。这种集中排布是因为每个多维向量操作都是独立“展开”的。实际运行耗时约 110 毫秒，比前一版本和 Halide 版本均提升约 8%，算力达到约 53.7 GFlop/s，即单核峰值性能的 84%。

性能提升的主要原因是：大向量运算让中间表示更短、更简洁，从而支持了更激进的地址计算与加载排布优化。

最终的变换策略已提交至代码仓库，参见 [mlir/examples/transform/ChH/full.mlir](https://github.com/llvm/llvm-project/tree/main/mlir/test/Examples/transform/ChH/full.mlir)。