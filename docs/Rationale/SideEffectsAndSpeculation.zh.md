### 说明
文档中引用的 [rematerialization 维基百科页面](https://en.wikipedia.org/wiki/Rematerialization) 与 [`SideEffectInterfaces.td` 第26行](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/SideEffectInterfaces.td#L26) 因访问/解析限制未能获取完整内容；以下翻译基于原文文本与可正常解析的代码片段完成，专业术语保留原文并标注中文释义，所有原始链接均完整保留。

---

# 副作用与推测执行（Side Effects & Speculation）

本文档阐述 MLIR 如何对副作用进行建模，以及推测执行机制在 MLIR 中的工作原理。

本说明仅适用于 [控制流图（CFG）区域](../LangRef.md/#control-flow-and-ssacfg-regions) 中的运算。[图区域](../LangRef.md/#graph-regions) 中的副作用建模仍待确定（TBD）。

[TOC]

## 概述（Overview）

许多 MLIR 运算除了消费和生成 SSA 值之外，不表现出任何额外行为。只要满足 SSA 支配性规则，这类运算可以与其他运算自由重排序，也可根据需要被消除，甚至重新引入（例如用于 [重计算（rematerialization）](https://en.wikipedia.org/wiki/Rematerialization)）。

但有一部分 MLIR 运算存在未体现在 SSA 数据流语义中的隐式行为。这类运算需要特殊处理，无法在不做额外分析的情况下被重排序、消除或引入。

本文档对这类运算进行分类，并说明其在 MLIR 中的建模方式。

## 分类（Categorization）

具备隐式行为的运算可大致分为以下几类：

1.  **具有内存效应的运算**。这类运算对可变系统资源（如堆、栈、硬件寄存器、控制台）执行读写操作，也可能以其他方式与堆交互，例如分配与释放内存。典型例子包括标准内存读写、`printf`（可建模为向控制台“写入”并从输入缓冲区“读取”）。
2.  **存在未定义行为的运算**。这类运算在特定输入或特定场景下的行为没有明确定义——我们不会规定传入非法输入时的具体表现，而是认为其行为未定义，并假设该情况不会发生。实际场景中，这类运算可能产生无效结果、导致程序崩溃或破坏内存。例如整数除法在除数为零时存在未定义行为，从已释放的指针加载数据也属于此类。
3.  **不会终止的运算**。例如条件恒为真的 `scf.while` 循环。
4.  **具有非局部控制流的运算**。这类运算可能弹出当前执行栈帧，直接返回到更早的栈帧。例如 `longjmp`、抛出异常的运算。

一个运算也可能同时兼具上述多种隐式行为。运算执行过程中，多种隐式行为可能存在先后顺序；我们使用**阶段（stage）**来标记运算执行时隐式行为的发生次序：阶段编号越小，对应的隐式行为越早发生。

## 建模（Modeling）

对这些行为建模需要把握平衡：既要支撑复杂 Pass 分析行为的细节，又不能给只需要粗粒度判断「该运算能否自由移动」的简单 Pass 增加过多负担。

MLIR 提供两个运算接口来表达这些隐式行为：

1.  [`MemoryEffectsOpInterface` 运算接口](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/SideEffectInterfaces.td#L26)：用于追踪内存效应。
2.  [`ConditionallySpeculatable` 运算接口](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/SideEffectInterfaces.td#L105)：用于追踪未定义行为与无限循环。

两者均为运算接口，意味着运算可以动态自检（例如检查输入类型或属性），从而推断自身的内存效应与可推测性。

目前尚未有完善的建模方式完整表达非局部控制流语义。

新增运算时，请依次确认：
1.  运算是否对堆或栈执行读写？若是，应实现 `MemoryEffectsOpInterface`。
2.  副作用是否存在执行顺序？若是，应设置副作用的阶段（stage），以提升分析精度。
3.  副作用是否作用于某资源的全部值？若是，应为效应标记 `FullEffect`（全量效应）。
4.  是否存在必须保留的副作用（如易失性存储、系统调用）？若是，应实现 `MemoryEffectsOpInterface`，并将该效应建模为对抽象 **资源（Resource）** 的读写。如果运算存在无法被 `MemoryEffectsOpInterface` 充分表达的新型副作用，请发起 RFC 讨论。
5.  运算在所有输入下均有明确定义，还是对输入存在运行时约束（例如指针必须指向有效内存）？若存在约束，应实现 `ConditionallySpeculatable`。
6.  运算在特定输入下是否可能无限循环？若是，应实现 `ConditionallySpeculatable`。
7.  是否存在非局部控制流（如 `longjmp`）？目前尚无完善建模，欢迎提交补丁。
8.  运算是否无任何副作用、可自由提升/引入/消除？若是，应标记为 `Pure`（纯运算）。（TODO：重新考量该命名，因其在 C++ 中存在多重含义。）

## 示例（Examples）

本节通过几个简单示例，说明如何正确定义副作用。

### SIMD 计算运算

假设某 SIMD 后端方言包含 `simd.abs` 运算：它从源内存引用（memref）读取所有值，计算绝对值后写入目标内存引用。

```mlir
  func.func @abs(%source : memref<10xf32>, %target : memref<10xf32>) {
    simd.abs(%source, %target) : memref<10xf32> to memref<10xf32>
    return
  }
```

该绝对值运算先读取源资源中的每个值，再写入目标资源中对应的位置。因此需要为源端声明读取副作用、为目标端声明写入副作用；且读取发生在写入之前，需将读取的阶段号设为小于写入的阶段号。同时需要指明副作用作用于资源中的每一个值。

典型实现方式如下：
``` mlir
  def AbsOp : SIMD_Op<"abs", [...] {
    ...

    let arguments = (ins Arg<AnyRankedOrUnrankedMemRef, "源内存引用",
                             [MemReadAt<0, FullEffect>]>:$source,
                         Arg<AnyRankedOrUnrankedMemRef, "目标内存引用",
                             [MemWriteAt<1, FullEffect>]>:$target);

    ...
  }
```

上例中，源端附带副作用 `[MemReadAt<0, FullEffect>]`，表示绝对值运算在**阶段 0** 读取源中的全部值；同理，目标端附带 `[MemWriteAt<1, FullEffect>]`，表示运算在**阶段 1**（读取完成后）写入目标中的全部值。

### 类加载运算

`memref.load` 是典型的类加载运算：
```mlir
  func.func @foo(%input : memref<10xf32>, %index : index) -> f32 {
    %result = memref.load  %input[index] : memref<10xf32>
    return %result : f32
  }
```

类加载运算仅从输入内存引用中读取单个值并返回。因此需要为输入内存引用声明**部分读取副作用**，表示并未使用全部值。

典型实现方式如下：
``` mlir
  def LoadOp : MemRef_Op<"load", [...] {
    ...

    let arguments = (ins Arg<AnyMemRef, "待加载的引用",
                             [MemReadAt<0, PartialEffect>]>:$memref,
                         Variadic<Index>:$indices,
                         DefaultValuedOptionalAttr<BoolAttr, "false">:$nontemporal);

    ...
  }
```

上例中，源端附带副作用 `[MemReadAt<0, PartialEffect>]`，表示加载运算在阶段 0 读取内存引用中的部分值。由于副作用默认位于阶段 0 且默认为部分效应，也可简写为 `[MemRead]`。
