# 基于所有权的缓冲区释放（Ownership-based Buffer Deallocation）

[TOC]

One-Shot Bufferize 不会释放它所分配的任何缓冲区。运行 One-Shot Bufferize 之后，生成的 IR 中可能存在多个 `memref.alloc` 操作，但没有 `memref.dealloc` 操作。缓冲区释放的工作交由 `-ownership-based-buffer-deallocation` Pass 完成。

从高层来看，缓冲区由基本块“持有（own）”。所有权具体体现为一个 `i1` 类型的 SSA 值，可以理解为“释放缓冲区的责任”，概念上类似于 C++ 中的 `std::unique_ptr`。

还有几个配套的预处理和后处理 Pass，建议与基于所有权的缓冲区释放 Pass 搭配使用。推荐的编译流水线如下：

```
one-shot-bufferize
       |          建议最晚在此处完成所有 bufferization
       |       <- 在此之后插入的分配操作必须手动处理
       V
expand-realloc
       V
ownership-based-buffer-deallocation
       V
  canonicalize <- 主要用于简化 scf.if
       V
buffer-deallocation-simplification
       V       <- 从此处开始不允许出现 tensor 值
lower-deallocations
       V
      CSE
       V
  canonicalize
```

整套释放流水线（不含 `-one-shot-bufferize`）被封装为 `-buffer-deallocation-pipeline`。

基于所有权的缓冲区释放 Pass 逐个处理实现了 `FunctionOpInterface` 的操作，而不对调用图进行分析。这意味着必须制定[若干规则](#function-boundary-abi)，规范 MemRef 在函数间传递时的处理方式。Pass 的其余部分核心围绕 `bufferization.dealloc` 操作展开——该操作会被插入到每个基本块的末尾，并配置合适的操作数。后续应当通过缓冲区释放简化 Pass（`--buffer-deallocation-simplification`）和常规的规范化 Pass（`--canonicalize`）对其进行优化。不建议在未做优化的情况下，直接用 `--convert-bufferization-to-memref` 对 `-ownership-based-buffer-deallocation` 的输出做降级，因为这会生成效率极低的代码（`bufferization.dealloc` 的运行时开销为 `O(|memrefs|^2+|memref|*|retained|)`）。

## 函数边界 ABI（Function boundary ABI）

缓冲区释放 Pass 工作在实现了 `FunctionOpInterface` 的操作层级上。这类操作可以接收 MemRef 作为参数，也可以返回 MemRef。为了保证所有函数（包括外部函数）的兼容性，必须遵守以下规则：
*   当 MemRef 作为函数参数传入时，函数不会获得其所有权。释放这类 MemRef 始终是调用方的责任。
*   函数返回 MemRef 时，总会将所有权转移给调用方，也就是说，释放被调函数返回的 MemRef 同样是调用方的责任。
*   函数不得返回与某个入参共享同一块已分配基缓冲区的 MemRef（这种情况下必须创建副本）。注意：在此语境下，同一块缓冲区的两个不重叠子视图也被视为存在别名关系。

对于外部函数（例如用 C 语言编写的外部库函数），其外部实现必须遵守上述规则，缓冲区释放 Pass 会直接默认这些规则成立。对于 Pass 处理范围内、可访问其实现的函数，Pass 会修改其代码以保证符合 ABI（即在必要时插入缓冲区拷贝）。

## 插入 `bufferization.dealloc` 操作

`bufferization.dealloc` 与所有权指示器是基于所有权的缓冲区释放 Pass 中的核心抽象。当对应的所有权指示器为真，且保留列表中不存在别名缓冲区时，`bufferization.dealloc` 会释放所有给定的缓冲区。

![branch_example_pre_move](/includes/img/bufferization_dealloc_op.svg)

`bufferization.dealloc` 操作会被无条件插入到每个基本块的末尾（紧邻终结符之前）。Pass 的大部分工作都是为该操作确定正确的操作数。操作包含三个可变长操作数列表：第一个列表包含所有可能需要释放的 MemRef 值，第二个列表是对应的所有权值（`i1` 类型），第三个列表包含后续仍需使用、因此不能释放的 MemRef 值（例如被 yield 或被返回的缓冲区）。

`bufferization.dealloc` 能够处理各类别名情况：当静态信息不足以判断时，它会降级为运行时别名检查。当静态可获得足够的别名信息时，部分操作数甚至整个操作都可以被折叠消除。

### 所有权（Ownerships）

为此我们引入了 MemRef 所有权指示器的概念：每个 `memref` 类型的 SSA 值都对应一个 `i1` 值，用于标识生成该值的基本块是否拥有这个 MemRef 的所有权。理想情况下，它是常量 `true` 或 `false`，但也可能是非常量的 SSA 值。

为了追踪这些所有权值而不立即将其实例化（实例化可能需要插入 `bufferization.clone` 操作，或是在不需要显式值的位置插入运行时别名检查），我们使用了 `Ownership` 类。该类用三种状态表示所有权，构成一个偏序上的格（lattice）：
```
forall X in SSA values. uninitialized < unique(X) < unknown
forall X, Y in SSA values.
  unique(X) == unique(Y) iff X and Y always evaluate to the same value
  unique(X) != unique(Y) otherwise
```

直观来说，三种状态的含义如下：
*   未初始化（Uninitialized）：所有权尚未初始化，是默认状态；当一个操作处理完成后，其所有 MemRef 类型结果的所有权都不应再处于未初始化状态。
*   唯一（Unique）：存在一个确定的 SSA 值可直接查询所有权，无需插入额外的 IR。
*   未知（Unknown）：不插入额外 IR 就无法获得确定的 SSA 值；通常是因为两个“唯一”状态的所有权需要手动合并（例如 `arith.select` 的结果的所有权取决于条件值，可能来自 then 分支也可能来自 else 分支，此时可以为所有权再插入一个 `arith.select` 来合并，得到“唯一”状态的结果），但通用场景下只能标记为“未知”。

根据上述偏序关系，Pass 按下表规则合并两个所有权：

| 所有权 1       | 所有权 2       | 合并后所有权     |
|:--------------|:--------------|:-------------------|
| uninitialized | uninitialized | uninitialized      |
| unique(X)     | uninitialized | unique(X)          |
| unique(X)     | unique(X)     | unique(X)          |
| unique(X)     | unique(Y)     | unknown            |
| unknown       | unique        | unknown            |
| unknown       | uninitialized | unknown            |
| <td colspan=3> 以及对称情况                   |

### 收集待释放的 MemRef 列表

对于给定的基本块，块末尾可能需要释放的 MemRef 列表，是通过追踪该块可能承接所有权的所有值计算得到的。其中包括：作为基本块参数传入的 MemRef、`memref.alloc` 和 `func.call` 等操作的接口处理结果，以及多基本块区域中的活跃性分析信息。

更具体地说，计算方式为：取当前基本块 B 的活跃性“入口（in）”集合，加上块参数中的 MemRef，再加上 B 内部分配的 MemRef 集合（由接口处理器确定），最后减去 B 内部已释放的 MemRef 集合（同样由接口处理器确定）。

注意：我们不需要将活跃性入口集合与前驱块的出口集合取交集，因为入口集合中的值必然定义在支配所有直接前驱的祖先块中，因此当前块的入口集合是每个前驱块出口集合的子集。

```
memrefs = filter((liveIn(block) U
  allocated(block) U arguments(block)) \ deallocated(block), isMemRef)
```

`bufferization.dealloc` 第二个可变长操作数列表对应的条件列表，通过查询上述收集到的每个 MemRef 对应的存储所有权值得到。所有权状态会在处理基本块的过程中由接口处理器更新。

### 收集需保留的 MemRef 列表

对于给定的基本块 B，每个后继块 S 对应的需保留 MemRef 列表可能各不相同。对于基本块 B、后继块 S，以及通过块参数传递到目标块 S 的值，需保留的 MemRef 列表计算方式为：终结符的后继操作数中的 MemRef，加上 B 的活跃性“出口（out）”集合与目标块 S 的“入口（in）”集合的交集。

这份保留值列表保证了即便编译期没有任何别名信息，也不会出现释放后使用（use-after-free）的问题。

```
toRetain = filter(successorOperands + (liveOut(fromBlock) intersect
  liveIn(toBlock)), isMemRef)
```

## 支持的接口（Supported interfaces）

该 Pass 依赖活跃性分析和以下几个接口：
*   `FunctionOpInterface`
*   `CallOpInterface`
*   `MemoryEffectOpInterface`
*   `RegionBranchOpInterface`
*   `RegionBranchTerminatorOpInterface`

由于接口提供的信息不足，目前 Pass 还对 `cf.cond_br` 操作做了特殊处理，并对实现了 `RegionBranchOpInterface` 的操作做了一些假设；未来完善接口后可以消除这些依赖。

## 限制（Limitations）

缓冲区释放 Pass 对输入 IR 有一些要求和限制。Pass 启动时会检查这些条件，并在不满足时发出相应错误：
*   Pass 依赖的接口必须（正确）实现。例如，如果某个操作包含嵌套区域但未实现 `RegionBranchOpInterface`，Pass 会报错，因为它无法获知嵌套区域的语义（且不会做任何默认假设）。
*   不允许存在显式控制流循环。目前仅支持结构化控制流形式的循环。不过该限制未来可能会解除。
*   输入中不应已存在释放操作。Pass 实际上（在大多数场景下）已经能正确处理这类情况，但由于测试不充分，目前暂不正式支持。
*   终结符必须实现 `RegionBranchTerminatorOpInterface` 或 `BranchOpInterface` 二者之一，不能同时实现。拥有两个以上后继的终结符暂不支持（`cf.cond_br` 除外）。这并非本质上的限制，只是目前没有足够的使用场景支撑更复杂的实现。

## 示例（Example）

以下示例包含几个值得关注的场景：
*   非入口基本块的参数会被修改，附带传递所有权指示器；入口块则不做此处理，而是应用函数边界 ABI。
*   `arith.select` 的结果最初所有权为“未知（Unknown）”，但当 `bufferization.dealloc` 操作插入后，该值会被放入“保留”列表（因为它在后续基本块中有使用），因此“未知”的所有权可以替换为“唯一”所有权，取值自释放操作的对应结果。
*   `cf.cond_br` 操作拥有多个后继，因此需要插入两个 `bufferization.dealloc` 操作（每个后继对应一个）。二者的待释放 MemRef 列表相同（因为都是为同一个块执行释放），但需要考虑部分 MemRef 在某个分支中仍活跃、在另一个分支中不活跃的情况（因此需要对当前块的出口活跃值和目标块的入口活跃值取交集）。此外，`cf.cond_br` 支持为每个后继单独指定转发操作数。为了避免 MemRef 被重复释放（因为两个 `bufferization.dealloc` 操作的待释放列表相同），条件操作数会结合分支条件进行调整。这类终结符操作可以做通用降级，但针对特定操作的专用实现可以充分利用其语义，生成效率更高的降级代码。

```mlir
func.func @example(%memref: memref<?xi8>, %select_cond: i1, %br_cond: i1) {
  %alloc = memref.alloc() : memref<?xi8>
  %alloca = memref.alloca() : memref<?xi8>
  %select = arith.select %select_cond, %alloc, %alloca : memref<?xi8>
  cf.cond_br %br_cond, ^bb1(%alloc : memref<?xi8>), ^bb1(%memref : memref<?xi8>)
^bb1(%bbarg: memref<?xi8>):
  test.copy(%bbarg, %select) : (memref<?xi8>, memref<?xi8>)
  return
}
```

运行 `--ownership-based-buffer-deallocation` 后，代码如下：

```mlir
// 函数边界 ABI：函数永远不会获得 %memref 的所有权
func.func @example(%memref: memref<?xi8>, %select_cond: i1, %br_cond: i1) {
  %false = arith.constant false
  %true = arith.constant true

  // memref.alloc 定义的 MemRef，所有权始终为 true
  %alloc = memref.alloc() : memref<?xi8>

  // memref.alloca 定义的 MemRef，所有权始终为 false
  %alloca = memref.alloca() : memref<?xi8>

  // %select 的所有权是 %alloc 和 %alloca 所有权的合取，即 true 和 false 的合并
  // 由于 Pass 不了解 arith.select 的语义（除非实现自定义处理器），合并后所有权为 Unknown
  // 如果需要实例化 %select 的所有权指示器，要么创建一个所有权为 true 的克隆，
  // 要么使用将 %select 列入保留列表的 bufferization.dealloc 的结果
  %select = arith.select %select_cond, %alloc, %alloca : memref<?xi8>

  // 使用 memref.extract_strided_metadata 获取基 memref，
  // 因为不能将任意 memref 直接传给 memref.dealloc。bufferization.dealloc 本身已强制遵守该约束
  %base_buffer_memref, ... = memref.extract_strided_metadata %memref
    : memref<?xi8> -> memref<i8>, index, index, index
  %base_buffer_alloc, ... = memref.extract_strided_metadata %alloc
    : memref<?xi8> -> memref<i8>, index, index, index
  %base_buffer_alloca, ... = memref.extract_strided_metadata %alloca
    : memref<?xi8> -> memref<i8>, index, index, index

  // 释放条件需要结合分支条件进行调整。
  // 本例中仅需一次取反，复杂场景可能需要多个 arith.andi 操作
  %not_br_cond = arith.xori %true, %br_cond : i1

  // 该基本块中插入了两个 dealloc 操作，每个后继对应一个。
  // 二者的待释放 MemRef 列表相同，条件仅相差分支条件的合取项。
  // 但注意，二者的保留列表不同：本例中都包含 %select（因为两个后继都会用到它），
  // 但通过块参数传递的值不同（%alloc 与 %memref）
  %10:2 = bufferization.dealloc
           (%base_buffer_memref, %base_buffer_alloc, %base_buffer_alloca
             : memref<i8>, memref<i8>, memref<i8>)
        if (%false, %br_cond, %false)
    retain (%alloc, %select : memref<?xi8>, memref<?xi8>)

  %11:2 = bufferization.dealloc
           (%base_buffer_memref, %base_buffer_alloc, %base_buffer_alloca
             : memref<i8>, memref<i8>, memref<i8>)
        if (%false, %not_br_cond, %false)
    retain (%memref, %select : memref<?xi8>, memref<?xi8>)

  // 由于 %select 不通过块参数传递、直接在 ^bb1 中使用，
  // 我们需要在此处合并两个 dealloc 操作返回的所有权值，更新其所有权
  %new_ownership = arith.select %br_cond, %10#1, %11#1 : i1

  // 终结符被修改，每个 MemRef 值会附带传递对应的所有权指示器
  cf.cond_br %br_cond, ^bb1(%alloc, %10#0 : memref<?xi8>, i1),
                       ^bb1(%memref, %11#0 : memref<?xi8>, i1)

// 所有非入口基本块都会被修改：参数列表中，每个 MemRef 值都额外增加一个 i1 类型的所有权参数
^bb1(%13: memref<?xi8>, %14: i1):  // 2 个前驱：^bb0, ^bb0
  test.copy(%13, %select) : (memref<?xi8>, memref<?xi8>)

  %base_buffer_13, ... = memref.extract_strided_metadata %13
    : memref<?xi8> -> memref<i8>, index, index, index
  %base_buffer_select, ... = memref.extract_strided_metadata %select
    : memref<?xi8> -> memref<i8>, index, index, index

  // 此处没有保留列表，因为该块没有后继，且 return 没有返回值
  bufferization.dealloc (%base_buffer_13, %base_buffer_select
                          : memref<i8>, memref<i8>)
                     if (%14, %new_ownership)
  return
}
```

## 缓冲区释放简化 Pass（Buffer Deallocation Simplification Pass）

[`bufferization.dealloc` 操作的语义](#bufferizationdealloc-bufferizationdeallocop) 提供了大量优化空间，可以通过贪心模式重写器方便地拆分为多个优化模式。其中部分模式需要额外的分析支持，例如判断两个 MemRef 值是否必然、可能或绝不来自同一次缓冲区分配的分析。这些模式被收纳在缓冲区释放简化 Pass 中，而无需额外分析的模式则作为常规规范化 Pass 的一部分注册。该 Pass 最佳运行时机是在 `--ownership-based-buffer-deallocation` 之后、再运行 `--canonicalize` 之后。

该 Pass 应用的优化模式包括：
*   当可以保证某个值与待释放列表中所有值都不存在别名时，将其从保留列表中移除，避免多余的别名检查。
*   当待释放列表中某个值可以保证与列表中其他值都不存在别名时，将其拆分到一个新的 `bufferization.dealloc` 操作中，仅包含这一个待释放值。这至少可以消除一次运行时别名检查，并且新的释放操作可以采用更高效的降级方式。
*   当可以保证某个待释放值与保留列表中至少一个值存在别名、且不会与保留列表中其他值别名时，将其从待释放操作数列表中移除。

## 释放降级 Pass（Lower Deallocations Pass）

`-lower-deallocations` Pass 将所有 `bufferization.dealloc` 操作转换为 `memref.dealloc` 操作，同时可能插入 `scf`、`func` 和 `arith` 方言的操作，以实现条件释放，并在运行时检查两个 MemRef 是否来自同一次分配（当缓冲区释放简化 Pass 无法静态判定时）。

`bufferization.dealloc` 操作的这一降级逻辑同样包含在 `-convert-bufferization-to-memref` 转换 Pass 中，该 Pass 还会降级 bufferization 方言的所有其他操作。

为了实现更高效的整体降级，该 Pass 区分了多种场景。通用场景下会生成一个库函数，避免代码量二次膨胀（相对于释放操作的操作数数量而言）。专用降级路径则尽量避免使用库函数，因为库函数需要分配存放索引值的辅助 MemRef。

### 通用降级（Generic Lowering）

生成一个库函数以避免代码量膨胀。高层逻辑为：提取所有操作数的基 MemRef 并转为索引值，存入专门分配的 MemRef 中，再传入库函数；由库函数判断它们是否来自同一次原始分配。该信息用于避免重复释放问题，并正确处理保留列表中 MemRef 值的所有权。

#### 释放操作降级（Dealloc Operation Lowering）

该降级方式支持释放操作的所有特性。它计算每个 memref 的基指针（转为索引类型），存入一个新的 memref 辅助结构中，再传入 `buildDeallocationLibraryFunction` 生成的辅助函数。结果存储在两个（以 MemRef 表示的）布尔列表中，作为参数传出。第一个列表存储对应位置的缓冲区是否应当释放，第二个列表存储保留值的所有权，可用于替换 `bufferization.dealloc` 操作的结果值。

示例：
```mlir
%0:2 = bufferization.dealloc (%m0, %m1 : memref<2xf32>, memref<5xf32>)
                          if (%cond0, %cond1)
                      retain (%r0, %r1 : memref<1xf32>, memref<2xf32>)
```
降级后（简化形式）：
```mlir
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%dealloc_base_pointer_list = memref.alloc() : memref<2xindex>
%cond_list = memref.alloc() : memref<2xi1>
%retain_base_pointer_list = memref.alloc() : memref<2xindex>
%m0_base_pointer = memref.extract_aligned_pointer_as_index %m0
memref.store %m0_base_pointer, %dealloc_base_pointer_list[%c0]
%m1_base_pointer = memref.extract_aligned_pointer_as_index %m1
memref.store %m1_base_pointer, %dealloc_base_pointer_list[%c1]
memref.store %cond0, %cond_list[%c0]
memref.store %cond1, %cond_list[%c1]
%r0_base_pointer = memref.extract_aligned_pointer_as_index %r0
memref.store %r0_base_pointer, %retain_base_pointer_list[%c0]
%r1_base_pointer = memref.extract_aligned_pointer_as_index %r1
memref.store %r1_base_pointer, %retain_base_pointer_list[%c1]
%dyn_dealloc_base_pointer_list = memref.cast %dealloc_base_pointer_list :
   memref<2xindex> to memref<?xindex>
%dyn_cond_list = memref.cast %cond_list : memref<2xi1> to memref<?xi1>
%dyn_retain_base_pointer_list = memref.cast %retain_base_pointer_list :
   memref<2xindex> to memref<?xindex>
%dealloc_cond_out = memref.alloc() : memref<2xi1>
%ownership_out = memref.alloc() : memref<2xi1>
%dyn_dealloc_cond_out = memref.cast %dealloc_cond_out :
   memref<2xi1> to memref<?xi1>
%dyn_ownership_out = memref.cast %ownership_out :
   memref<2xi1> to memref<?xi1>
call @dealloc_helper(%dyn_dealloc_base_pointer_list,
                     %dyn_retain_base_pointer_list,
                     %dyn_cond_list,
                     %dyn_dealloc_cond_out,
                     %dyn_ownership_out) : (...)
%m0_dealloc_cond = memref.load %dyn_dealloc_cond_out[%c0] : memref<2xi1>
scf.if %m0_dealloc_cond {
  memref.dealloc %m0 : memref<2xf32>
}
%m1_dealloc_cond = memref.load %dyn_dealloc_cond_out[%c1] : memref<2xi1>
scf.if %m1_dealloc_cond {
  memref.dealloc %m1 : memref<5xf32>
}
%r0_ownership = memref.load %dyn_ownership_out[%c0] : memref<2xi1>
%r1_ownership = memref.load %dyn_ownership_out[%c1] : memref<2xi1>
memref.dealloc %dealloc_base_pointer_list : memref<2xindex>
memref.dealloc %retain_base_pointer_list : memref<2xindex>
memref.dealloc %cond_list : memref<2xi1>
memref.dealloc %dealloc_cond_out : memref<2xi1>
memref.dealloc %ownership_out : memref<2xi1>
// 将 %0#0 替换为 %r0_ownership
// 将 %0#1 替换为 %r1_ownership
```

#### 库函数（Library function）

每个编译单元会生成一个库函数，在各处 bufferization 释放点被调用，用于判断两个 MemRef 是否来自同一次分配，并计算新的所有权。

生成的函数接收两个索引类型的 MemRef 和三个布尔类型的 MemRef 作为参数：
  * 第一个参数 A：存放所有待释放 MemRef 执行 `extract_aligned_pointer_as_index` 后的结果
  * 第二个参数 B：存放所有待保留 MemRef 执行 `extract_aligned_pointer_as_index` 后的结果
  * 第三个参数 C：直接传入释放操作的条件值
  * 第四个参数 D：用于向调用方回传结果，表示 A 中对应位置的 MemRef 是否应当被释放
  * 第五个参数 E：用于向调用方回传结果，表示 B 中对应位置的 MemRef 对应的所有权值

该辅助函数会在每个 `bufferization.dealloc` 操作处被调用一次，用于判断是否需要释放以及保留值的新所有权指示器，但本身不执行释放操作。

生成的代码：
```mlir
func.func @dealloc_helper(
    %dyn_dealloc_base_pointer_list: memref<?xindex>,
    %dyn_retain_base_pointer_list: memref<?xindex>,
    %dyn_cond_list: memref<?xi1>,
    %dyn_dealloc_cond_out: memref<?xi1>,
    %dyn_ownership_out: memref<?xi1>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %true = arith.constant true
  %false = arith.constant false
  %num_dealloc_memrefs = memref.dim %dyn_dealloc_base_pointer_list, %c0
  %num_retain_memrefs = memref.dim %dyn_retain_base_pointer_list, %c0
  // 将结果缓冲区初始化为零
  scf.for %i = %c0 to %num_retain_memrefs step %c1 {
    memref.store %false, %dyn_ownership_out[%i] : memref<?xi1>
  }
  scf.for %i = %c0 to %num_dealloc_memrefs step %c1 {
    %dealloc_bp = memref.load %dyn_dealloc_base_pointer_list[%i]
    %cond = memref.load %dyn_cond_list[%i]
    // 检查与待保留 memref 的别名关系
    %does_not_alias_retained = scf.for %j = %c0 to %num_retain_memrefs
        step %c1 iter_args(%does_not_alias_aggregated = %true) -> (i1) {
      %retain_bp = memref.load %dyn_retain_base_pointer_list[%j]
      %does_alias = arith.cmpi eq, %retain_bp, %dealloc_bp : index
      scf.if %does_alias {
        %curr_ownership = memref.load %dyn_ownership_out[%j]
        %updated_ownership = arith.ori %curr_ownership, %cond : i1
        memref.store %updated_ownership, %dyn_ownership_out[%j]
      }
      %does_not_alias = arith.cmpi ne, %retain_bp, %dealloc_bp : index
      %updated_aggregate = arith.andi %does_not_alias_aggregated,
                                      %does_not_alias : i1
      scf.yield %updated_aggregate : i1
    }
    // 检查与待释放列表中当前位置之前元素的别名关系，即
    // 固定 i，对所有 j < i：检查别名(%dyn_dealloc_base_pointer[j], %dyn_dealloc_base_pointer[i])
    %does_not_alias_any = scf.for %j = %c0 to %i step %c1
       iter_args(%does_not_alias_agg = %does_not_alias_retained) -> (i1) {
      %prev_dealloc_bp = memref.load %dyn_dealloc_base_pointer_list[%j]
      %does_not_alias = arith.cmpi ne, %prev_dealloc_bp, %dealloc_bp
      %updated_alias_agg = arith.andi %does_not_alias_agg, %does_not_alias
      scf.yield %updated_alias_agg : i1
    }
    %dealloc_cond = arith.andi %does_not_alias_any, %cond : i1
    memref.store %dealloc_cond, %dyn_dealloc_cond_out[%i] : memref<?xi1>
  }
  return
}
```

### 专用降级（Specialized Lowerings）

目前针对两种常见场景提供了专用降级路径，以避免使用库函数，从而消除不必要的内存读写操作和函数调用开销：

#### 单 MemRef、无保留值（One memref, no retained）

降级没有任何保留值、且仅含单个 MemRef 的简单场景。理想情况下，静态分析能提供足够信息，让缓冲区释放简化 Pass 在运行本 Pass 前，尽可能将释放操作拆分为这种简单形式。

示例：
```mlir
bufferization.dealloc (%arg0 : memref<2xf32>) if (%arg1)
```
降级为：
```mlir
scf.if %arg1 {
  memref.dealloc %arg0 : memref<2xf32>
}
```

大多数情况下，分支条件是常量 `true` 或 `false`，因此可以被规范化 Pass 完全优化掉。

#### 单 MemRef、任意数量保留值（One memref, arbitrarily many retained）

针对仅含一个 MemRef、但保留值数量任意的释放操作的专用降级。该降级生成的代码量与保留值数量呈线性关系。

示例：
```mlir
%0:2 = bufferization.dealloc (%m : memref<2xf32>) if (%cond)
                      retain (%r0, %r1 : memref<1xf32>, memref<2xf32>)
return %0#0, %0#1 : i1, i1
```
降级为：
```mlir
%m_base_pointer = memref.extract_aligned_pointer_as_index %m
%r0_base_pointer = memref.extract_aligned_pointer_as_index %r0
%r0_does_not_alias = arith.cmpi ne, %m_base_pointer, %r0_base_pointer
%r1_base_pointer = memref.extract_aligned_pointer_as_index %r1
%r1_does_not_alias = arith.cmpi ne, %m_base_pointer, %r1_base_pointer
%not_retained = arith.andi %r0_does_not_alias, %r1_does_not_alias : i1
%should_dealloc = arith.andi %not_retained, %cond : i1
scf.if %should_dealloc {
  memref.dealloc %m : memref<2xf32>
}
%true = arith.constant true
%r0_does_alias = arith.xori %r0_does_not_alias, %true : i1
%r0_ownership = arith.andi %r0_does_alias, %cond : i1
%r1_does_alias = arith.xori %r1_does_not_alias, %true : i1
%r1_ownership = arith.andi %r1_does_alias, %cond : i1
return %r0_ownership, %r1_ownership : i1, i1
```
