# LLVM IR 目标后端

本文档介绍从 MLIR 生成 LLVM IR 的机制。整体流程分为两个阶段：

1.  **转换（Conversion）**：将 IR 转换为一组可翻译为 LLVM IR 的方言，例如 [LLVM 方言](Dialects/LLVM.md)，或是基于 LLVM IR 内置函数派生的硬件特定方言，如 [AMX](Dialects/AMX.md)、[X86Vector](Dialects/X86Vector.md)、[ArmNeon](Dialects/ArmNeon.md)；
2.  **翻译（Translation）**：将 MLIR 方言翻译为 LLVM IR。

这种流程使得复杂的变换可以在 MLIR 内部通过 MLIR API 完成，同时让 MLIR 与 LLVM IR 之间的翻译保持**简洁**，且具备双向转换的潜力。相应地，可翻译为 LLVM IR 的方言运算，在设计上都与对应的 LLVM IR 指令和内置函数高度对齐。这既减少了 MLIR 对 LLVM IR 库的依赖，也降低了 LLVM 版本变动带来的维护成本。

注意：许多不同的方言都可以降级到 LLVM，但它们以独立的模式集合提供，在 `mlir-opt` 中对应不同的 Pass。不过这种拆分主要用于测试与原型开发，**强烈建议将所有模式组合使用**。一个典型的例子是 ControlFlow 方言的分支运算：如果分支的目标块类型与父运算中的块类型不匹配，转换就会失败。

SPIR-V 到 LLVM 方言的转换有一份[专门的文档](SPIRVToLLVMDialectConversion.md)。

[TOC]

## 向 LLVM 方言转换

从其他方言转换到 LLVM 方言是生成 LLVM IR 的第一步。所有复杂的 IR 修改都应在这一阶段或更早完成。转换是**渐进式**的：绝大多数 Pass 只会将一种方言转换为 LLVM 方言，同时保留其他方言的运算不变。例如 `-finalize-memref-to-llvm` Pass 只会转换 `memref` 方言的运算，即便其他运算使用或产生 `memref` 类型的值，也不会被改动。

该过程基于[方言转换（Dialect Conversion）](DialectConversion.md) 基础设施，尤其是 `TypeConverter` 的[物化（Materialization）](DialectConversion.md/#type-conversion)钩子：通过在已转换与未转换的运算之间插入 `unrealized_conversion_cast` 运算，支持渐进式降级。在完成多次局部的 LLVM 方言转换后，可通过 `-reconcile-unrealized-casts` Pass 移除那些退化为空操作的强制转换运算。该 Pass 并非 LLVM 方言专属，可移除任意空操作的强制转换。

### 内置类型的转换

`LLVMTypeConverter` 类为内置类型提供了到 LLVM 方言类型的默认转换规则。面向 LLVM 方言的开发者可以复用并扩展该类型转换器，以支持更多自定义类型。若覆盖内置类型的转换规则，必须格外注意：所有转换逻辑必须使用同一个类型转换器，保证类型一致性。

#### 与 LLVM 方言兼容的类型

与 LLVM 方言[兼容](Dialects/LLVM.md/#built-in-type-compatibility)的类型会直接保留，不做转换。

#### 复数类型（Complex Type）

复数类型会被转换为包含两个元素的 LLVM 方言字面量结构体类型：
- 实部
- 虚部

元素类型会按照上述规则递归转换。

示例：
```mlir
  complex<f32>
  // ->
  !llvm.struct<(f32, f32)>
```

#### 索引类型（Index Type）

索引类型会被转换为 LLVM 方言的整数类型，位宽由最近模块的[数据布局（Data Layout）](DataLayout.md)决定。例如在 x86-64 CPU 上会转换为 `i64`。该行为可通过类型转换器的配置覆盖，通常会作为转换 Pass 的选项对外暴露。

示例：
```mlir
  index
  // -> 在 x86_64 上
  i64
```

#### 有秩 MemRef 类型（Ranked MemRef Types）

有秩 memref 类型会被转换为 LLVM 方言的字面量结构体类型，结构体中包含 memref 对象的动态信息，称为**描述符（Descriptor）**。默认描述符格式仅支持**[跨步形式（Strided Form）](Dialects/Builtin.md/#strided-memref)** 的 memref 转换为 LLVM 方言。布局更复杂的 memref 应先转换为跨步形式，例如将布局带来的非平凡地址重映射物化为 `affine.apply` 运算。

默认的 memref 描述符是一个结构体，包含以下字段：
1.  指向原始分配的数据缓冲区的指针，称为“分配指针（allocated pointer）”。仅在释放 memref 时使用。
2.  指向对齐后数据的指针，memref 的索引操作都基于该指针进行，称为“对齐指针（aligned pointer）”。
3.  降级后的 `index` 类型整数，表示（对齐后）缓冲区起始位置到 memref 第一个可访问元素之间的元素个数，称为“偏移量（offset）”。
4.  一个数组，长度等于 memref 的秩，每个元素为转换后的 `index` 类型整数，表示 memref 对应维度的元素个数。
5.  第二个数组，长度等于 memref 的秩，每个元素为转换后的 `index` 类型整数，表示“步长（stride）”——即从一个逻辑索引元素到下一个逻辑索引元素，需要在底层缓冲区中跳过的连续元素个数。

对于静态维度的 memref，对应的 size 字段为常量，运行时值与静态值一致。这种归一化是 memref 类型与外部链接函数交互的 ABI 规范。特别地，秩为 0 的 memref 会省略 size 和 stride 数组，最终结构体仅包含两个指针 + 偏移量。

示例：
```mlir
// 假设 index 转换为 i64。

memref<f32> -> !llvm.struct<(ptr , ptr, i64)>
memref<1 x f32> -> !llvm.struct<(ptr, ptr, i64,
                                 array<1 x i64>, array<1 x i64>)>
memref<? x f32> -> !llvm.struct<(ptr, ptr, i64
                                 array<1 x i64>, array<1 x i64>)>
memref<10x42x42x43x123 x f32> -> !llvm.struct<(ptr, ptr, i64
                                               array<5 x i64>, array<5 x i64>)>
memref<10x?x42x?x123 x f32> -> !llvm.struct<(ptr, ptr, i64
                                             array<5 x i64>, array<5 x i64>)>

// Memref 类型的元素类型可以是向量
memref<1x? x vector<4xf32>> -> !llvm.struct<(ptr, ptr, i64, array<2 x i64>,
                                             array<2 x i64>)>
```

#### 无秩 MemRef 类型（Unranked MemRef Types）

无秩 memref 类型会被转换为 LLVM 方言的字面量结构体类型，包含 memref 对象的动态信息，称为**无秩描述符（Unranked Descriptor）**。它包含：
1.  转换后的 `index` 类型整数，表示 memref 的动态秩；
2.  类型擦除指针（`!llvm.ptr`），指向前文所述的有秩 memref 描述符。

该描述符主要用于与秩多态的库函数交互。指向有秩 memref 描述符的指针指向一块已分配的内存，可能位于当前函数的栈上，也可能位于堆上。生成无秩 memref 的运算，其转换模式需要负责管理这块内存的分配。注意：这可能导致在循环中执行栈分配（`llvm.alloca`），且直到当前函数结束才回收。

#### 函数类型（Function Types）

函数类型按以下规则转换为 LLVM 方言函数类型：
- 函数的参数与结果类型按上述规则递归转换；
- 若函数类型有多个返回值，会被打包为一个 LLVM 方言字面量结构体类型，因为 LLVM 函数类型必须恰好有一个返回值；
- 若函数类型无返回值，对应的 LLVM 方言函数类型会有一个 `!llvm.void` 返回值，因为 LLVM 函数类型必须有返回值；
- 作为另一函数类型参数的函数类型，会被包裹为 LLVM 方言指针类型，以符合 LLVM IR 的规范；
- 作为函数参数的 `memref` 类型（包括有秩和无秩）对应的描述符会被拆包为独立的函数参数，以便为各个指针单独指定别名信息等元数据；
- `memref` 类型参数的转换受[调用约定](#calling-conventions)约束；
- 若函数类型带有布尔属性 `func.varargs`，转换后的 LLVM 函数为可变参数函数。

示例：
```mlir
// 无参数、无返回值的函数类型：
() -> ()
// 转换为无参数、返回 void 的函数。
!llvm.func<void ()>

// 单参数、单返回值的函数：
(i32) -> (i64)
// 参数与返回值类型转换后，生成 LLVM 方言函数类型。
!llvm.func<i64 (i32)>

// 双参数、单返回值的函数：
(i32, f32) -> (i64)
// 参数分别处理
!llvm.func<i64 (i32, f32)>

// 双参数、双返回值的函数：
(i32, f32) -> (i64, f64)
// 返回值聚合为结构体类型。
!llvm.func<struct<(i64, f64)> (i32, f32)>

// 高阶函数中的函数类型参数/返回值：
(() -> ()) -> (() -> ())
// 转换为不透明指针。
!llvm.func<ptr (ptr)>

// 作为函数参数的 memref 描述符：
(memref<f32>) -> ()
// 会被拆包为描述符的各个标量分量。
!llvm.func<void (ptr, ptr, i64)>

// 参数列表是线性展开的，memref 与其他类型可混合出现：
(memref<f32>, f32) -> ()
// 转换为扁平的参数列表。
!llvm.func<void (ptr, ptr, i64, f32)>

// 对于 n 维有秩 memref 描述符：
(memref<?x?xf32>) -> ()
// 转换后的签名会包含 2n+1 个 index 类型参数，
// 即每个 memref 参数对应 1 个偏移量、n 个尺寸和 n 个步长。
!llvm.func<void (ptr, ptr, i64, i64, i64, i64, i64)>

// 无秩描述符同理：
(memref<*xf32>) -> ()
// 转换为对应的分量。
!llvm.func<void (i64, ptr)>

// 但从函数返回 memref 不受此影响：
() -> (memref<?xf32>)
// 转换为返回描述符结构体的函数。
!llvm.func<struct<(ptr, ptr, i64, array<1xi64>, array<1xi64>)> ()>

// 若返回多个 memref 类型结果：
() -> (memref<f32>, memref<f64>)
// 它们的描述符结构体还会被打包进另一个结构体，
// 可能还会包含其他非 memref 类型的返回值。
!llvm.func<struct<(struct<(ptr, ptr, i64)>,
                   struct<(ptr, ptr, i64)>)> ()>

// 若设置了 "func.varargs" 属性：
(i32) -> () attributes { "func.varargs" = true }
// 对应的 LLVM 函数为可变参数：
!llvm.func<void (i32, ...)>
```

内置的函数运算与标准调用运算，均有对应的转换模式按上述规则完成转换。

#### 多维向量类型（Multi-dimensional Vector Types）

与 MLIR 不同，LLVM IR 仅支持**一维**向量，且两种 IR 都不允许向量类型嵌套。
对于一维向量，MLIR 向量会转换为相同大小的 LLVM IR 向量，元素类型按上述规则转换。
对于 n 维向量，MLIR 向量会转换为“(n-1) 维数组 + 一维向量”的形式。

示例：
```
vector<4x8 x f32>
// ->
!llvm.array<4 x vector<8 x f32>>

memref<2 x vector<4x8 x f32>
// ->
!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
```

#### 张量类型（Tensor Types）

张量类型无法直接转换为 LLVM 方言。张量上的运算必须先经过[缓冲区化（Bufferization）](Bufferization.md)，才能进行后续转换。

### 元素类型不兼容的 LLVM 容器类型转换

渐进式降级可能导致 LLVM 容器类型（如 LLVM 方言结构体）中包含不兼容的类型，例如 `!llvm.struct<(index)>`。这类类型会按照上述规则递归转换。

具名结构体（Identified structures）会被转换为**新的**结构体，其标识符前缀为 `_Converted.`——因为具名类型的主体一旦初始化就无法修改。这类名称属于**保留名**，禁止出现在输入代码中（实际上 C 语言保留了下划线加大写字母开头的名称，且 `.` 本身就无法出现在合法 C 类型中）。如果输入中出现了这类名称，且其主体与转换结果不一致，类型转换会终止。

### 调用约定（Calling Conventions）

调用约定提供了一种机制，可在不改变其他场景下类型处理方式的前提下，自定义函数与函数调用运算的转换行为。默认类型转换器和对应运算的转换模式会协同实现调用约定。

#### 函数结果打包（Function Result Packing）

对于多返回值函数，返回值会在返回前被插入到一个结构体类型的值中，在调用端再从结构体中提取出来。该变换是转换的一部分，对返回值的定义与使用完全透明。

示例：
```mlir
func.func @foo(%arg0: i32, %arg1: i64) -> (i32, i64) {
  return %arg0, %arg1 : i32, i64
}
func.func @bar() {
  %0 = arith.constant 42 : i32
  %1 = arith.constant 17 : i64
  %2:2 = call @foo(%0, %1) : (i32, i64) -> (i32, i64)
  "use_i32"(%2#0) : (i32) -> ()
  "use_i64"(%2#1) : (i64) -> ()
}

// 转换为

llvm.func @foo(%arg0: i32, %arg1: i64) -> !llvm.struct<(i32, i64)> {
  // 将值插入结构体
  %0 = llvm.mlir.undef : !llvm.struct<(i32, i64)>
  %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(i32, i64)>
  %2 = llvm.insertvalue %arg1, %1[1] : !llvm.struct<(i32, i64)>

  // 返回结构体值
  llvm.return %2 : !llvm.struct<(i32, i64)>
}
llvm.func @bar() {
  %0 = llvm.mlir.constant(42 : i32) : i32
  %1 = llvm.mlir.constant(17 : i64) : i64

  // 调用并从结构体中提取值
  %2 = llvm.call @foo(%0, %1)
     : (i32, i64) -> !llvm.struct<(i32, i64)>
  %3 = llvm.extractvalue %2[0] : !llvm.struct<(i32, i64)>
  %4 = llvm.extractvalue %2[1] : !llvm.struct<(i32, i64)>

  // 与原逻辑一致地使用
  "use_i32"(%3) : (i32) -> ()
  "use_i64"(%4) : (i64) -> ()
}
```

#### 有秩 MemRef 的默认调用约定

默认调用约定会先将 `memref` 类型的函数参数转换为[前文定义](#ranked-memref-types)的 LLVM 方言字面量结构体，再将其拆包为独立的标量参数。

该约定在 `func.func` 与 `func.call` 向 LLVM 方言的转换中实现：被调用方会将描述符拆包为独立值，调用方会将这些值重新打包为描述符，从而对其他运算透明。其他方言的转换也应遵循该约定。

采用这一特定约定，是因为需要为 memref 底层的原始指针指定对齐与别名属性。

示例：
```mlir
func.func @foo(%arg0: memref<?xf32>) -> () {
  "use"(%arg0) : (memref<?xf32>) -> ()
  return
}

// 转换为如下形式
// 为简洁使用类型别名：
!llvm.memref_1d = !llvm.struct<(ptr, ptr, i64, array<1xi64>, array<1xi64>)>

llvm.func @foo(%arg0: !llvm.ptr,       // 分配指针。
               %arg1: !llvm.ptr,       // 对齐指针。
               %arg2: i64,             // 偏移量。
               %arg3: i64,             // 第 0 维大小。
               %arg4: i64) {           // 第 0 维步长。
  // 组装 memref 描述符结构体。
  %0 = llvm.mlir.undef : !llvm.memref_1d
  %1 = llvm.insertvalue %arg0, %0[0] : !llvm.memref_1d
  %2 = llvm.insertvalue %arg1, %1[1] : !llvm.memref_1d
  %3 = llvm.insertvalue %arg2, %2[2] : !llvm.memref_1d
  %4 = llvm.insertvalue %arg3, %3[3, 0] : !llvm.memref_1d
  %5 = llvm.insertvalue %arg4, %4[4, 0] : !llvm.memref_1d

  // 描述符现在可作为单个值使用。
  "use"(%5) : (!llvm.memref_1d) -> ()
  llvm.return
}
```

```mlir
func.func @bar() {
  %0 = "get"() : () -> (memref<?xf32>)
  call @foo(%0) : (memref<?xf32>) -> ()
  return
}

// 转换为如下形式
// 为简洁使用类型别名：
!llvm.memref_1d = !llvm.struct<(ptr, ptr, i64, array<1xi64>, array<1xi64>)>

llvm.func @bar() {
  %0 = "get"() : () -> !llvm.memref_1d

  // 拆包 memref 描述符。
  %1 = llvm.extractvalue %0[0] : !llvm.memref_1d
  %2 = llvm.extractvalue %0[1] : !llvm.memref_1d
  %3 = llvm.extractvalue %0[2] : !llvm.memref_1d
  %4 = llvm.extractvalue %0[3, 0] : !llvm.memref_1d
  %5 = llvm.extractvalue %0[4, 0] : !llvm.memref_1d

  // 将各个值传递给被调用方。
  llvm.call @foo(%1, %2, %3, %4, %5) : (!llvm.memref_1d) -> ()
  llvm.return
}
```

#### 无秩 MemRef 的默认调用约定

对于无秩 memref，函数参数列表始终包含两个元素，与无秩 memref 描述符一致：一个表示秩的整数，以及一个指向有秩 memref 描述符的类型擦除指针（`!llvm.ptr`）。

注意：**调用约定**本身不要求内存分配，但**转换为**无秩 memref 则需要分配内存——因为无法直接取包含有秩 memref 的 SSA 值的地址，必须将其存入内存。调用方负责保证线程安全，并管理分配的内存（尤其是释放）。

示例：
```mlir
llvm.func @foo(%arg0: memref<*xf32>) -> () {
  "use"(%arg0) : (memref<*xf32>) -> ()
  return
}

// 转换为如下形式。

llvm.func @foo(%arg0: i64              // 秩。
               %arg1: !llvm.ptr) { // 指向描述符的类型擦除指针。
  // 组装无秩 memref 描述符。
  %0 = llvm.mlir.undef : !llvm.struct<(i64, ptr)>
  %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(i64, ptr)>
  %2 = llvm.insertvalue %arg1, %1[1] : !llvm.struct<(i64, ptr)>

  "use"(%2) : (!llvm.struct<(i64, ptr)>) -> ()
  llvm.return
}
```

```mlir
llvm.func @bar() {
  %0 = "get"() : () -> (memref<*xf32>)
  call @foo(%0): (memref<*xf32>) -> ()
  return
}

// 转换为如下形式。

llvm.func @bar() {
  %0 = "get"() : () -> (!llvm.struct<(i64, ptr)>)

  // 拆包 memref 描述符。
  %1 = llvm.extractvalue %0[0] : !llvm.struct<(i64, ptr)>
  %2 = llvm.extractvalue %0[1] : !llvm.struct<(i64, ptr)>

  // 将各个值传递给被调用方。
  llvm.call @foo(%1, %2) : (i64, !llvm.ptr)
  llvm.return
}
```

**生命周期**：无秩 memref 描述符的第二个元素，指向存储有秩 memref 描述符的内存。按照约定，这块内存分配在栈上，生命周期与当前函数一致。（*注意*：由于生命周期贯穿整个函数，在循环中创建多个无秩 memref 描述符可能导致栈溢出。）

如果需要从函数返回无秩描述符，其指向的有秩描述符会被拷贝到动态分配的内存中，无秩描述符内的指针也会相应更新。分配操作在返回前立即执行，释放内存的责任由调用方承担。

`func.call` 与 `func.call_indirect` 的默认转换会将有秩描述符拷贝到调用方栈上新分配的内存中，从而遵守“无秩描述符指向的有秩描述符存储在栈上”的约定。

#### 有秩 MemRef 的裸指针调用约定

“裸指针（Bare Pointer）”调用约定会将 `memref` 类型的函数参数转换为**单个**指向对齐后数据的指针。注意：该约定**仅作用于**函数签名场景，函数外的 memref 仍使用默认的描述符结构体。

该约定仅支持以下场景：
- 默认布局的 `memref` 类型；
- 所有维度均静态已知的 `memref` 类型；
- 分配指针与对齐指针一致的 `memref`。或者，分配与释放必须由同一个函数完成，因为传给被调用方的只有一个指针。

示例：
```
func.func @callee(memref<2x4xf32>)

func.func @caller(%0 : memref<2x4xf32>) {
  call @callee(%0) : (memref<2x4xf32>) -> ()
}

// ->

!descriptor = !llvm.struct<(ptr, ptr, i64,
                            array<2xi64>, array<2xi64>)>

llvm.func @callee(!llvm.ptr)

llvm.func @caller(%arg0: !llvm.ptr) {
  // 函数入口处定义描述符值。
  %0 = llvm.mlir.undef : !descriptor

  // 分配指针与对齐指针设为同一个值。
  %1 = llvm.insertelement %arg0, %0[0] : !descriptor
  %2 = llvm.insertelement %arg0, %1[1] : !descriptor

  // 偏移量设为零。
  %3 = llvm.mlir.constant(0 : index) : i64
  %4 = llvm.insertelement %3, %2[2] : !descriptor

  // 大小与步长由静态值推导。
  %5 = llvm.mlir.constant(2 : index) : i64
  %6 = llvm.mlir.constant(4 : index) : i64
  %7 = llvm.insertelement %5, %4[3, 0] : !descriptor
  %8 = llvm.insertelement %6, %7[3, 1] : !descriptor
  %9 = llvm.mlir.constant(1 : index) : i64
  %10 = llvm.insertelement %9, %8[4, 0] : !descriptor
  %11 = llvm.insertelement %10, %9[4, 1] : !descriptor

  // 函数调用对应提取对齐数据指针。
  %12 = llvm.extractelement %11[1] : !descriptor
  llvm.call @callee(%12) : (!llvm.ptr) -> ()
}
```

#### 无秩 MemRef 的裸指针调用约定

裸指针调用约定不支持无秩 memref，因为编译期无法获知其形状。

### 通用分配与释放函数

转换 Memref 方言时，分配与释放操作默认转换为对 `malloc`（若要求对齐分配则为 `aligned_alloc`）和 `free` 的调用。但也可以配置转换 Pass，将其转换为更通用的函数，由运行时库实现，从而支持自定义分配策略或运行时性能分析。

启用该模式时，被调用的函数名为 `_mlir_memref_to_llvm_alloc`、`_mlir_memref_to_llvm_aligned_alloc` 和 `_mlir_memref_to_llvm_free`，函数签名与 `malloc`、`aligned_alloc`、`free` 完全一致。

### C 兼容包装函数生成

在实际场景中，通常希望对外暴露的函数中，每个 MemRef 参数对应一个参数。当与 C 语言生成的 LLVM IR 交互时，代码必须遵守对应的调用约定。

向 LLVM 方言的转换提供了一个选项，可生成包装函数：包装函数接收的 memref 参数为“指向结构体的指针”，其类型与 Clang 编译 C 代码时生成的数据类型兼容。还可通过 `llvm.emit_c_interface` 单元属性，在函数粒度上控制是否生成这类包装函数。

具体来说，包装函数中的 memref 参数会被转换为指向结构体的指针，类型为 `{T*, T*, i64, i64[N], i64[N]}*`，其中 `T` 是转换后的元素类型，`N` 是 memref 的秩。该类型与 Clang 为以下 C++ 结构体模板实例（或等价 C 结构体）生成的类型兼容：

```cpp
template<typename T, size_t N>
struct MemRefDescriptor {
  T *allocated;
  T *aligned;
  intptr_t offset;
  intptr_t sizes[N];
  intptr_t strides[N];
};
```

此外，若原函数返回结构体类型，我们还会将返回值改写为指针参数：该特殊结果参数作为第一个参数传入，类型为指向结构体的指针。

启用该选项后，会执行以下逻辑：

对于 MLIR 模块中声明的**外部**函数：
1.  声明新函数 `_mlir_ciface_<原名称>`，其中 memref 参数转换为指向结构体的指针，其余参数按常规转换；若返回值为结构体类型，则转换为特殊的输出参数。
2.  为原函数补充函数体（使其不再是外部函数），逻辑为：
    1.  分配 memref 描述符；
    2.  填充描述符；
    3.  （若需要）为结果结构体分配空间；
    4.  将这些结构体的指针传入新声明的接口函数；
    5.  获取调用结果（可能从结果结构体中读取）；
    6.  将结果返回给调用方。

对于 MLIR 模块中定义的（非外部）函数：
1.  定义新函数 `_mlir_ciface_<原名称>`，其中 memref 参数转换为指向结构体的指针，其余参数按常规转换；若返回值为结构体类型，则转换为特殊的输出参数。
2.  在新函数体中生成 IR，逻辑为：
    1.  从指针中加载描述符；
    2.  将描述符拆包为独立的非聚合值；
    3.  将这些值传入原函数；
    4.  获取调用结果；
    5.  将结果拷贝到结果结构体中，或直接返回给调用方。

示例：
```mlir

func.func @qux(%arg0: memref<?x?xf32>) attributes {llvm.emit_c_interface}

// 转换为如下形式
// 为简洁使用类型别名：
!llvm.memref_2d = !llvm.struct<(ptr, ptr, i64, array<2xi64>, array<2xi64>)>

// 参数拆包后的函数。
llvm.func @qux(%arg0: !llvm.ptr, %arg1: !llvm.ptr,
               %arg2: i64, %arg3: i64, %arg4: i64,
               %arg5: i64, %arg6: i64) {
  // 按调用约定组装 memref 描述符。
  %0 = llvm.mlir.undef : !llvm.memref_2d
  %1 = llvm.insertvalue %arg0, %0[0] : !llvm.memref_2d
  %2 = llvm.insertvalue %arg1, %1[1] : !llvm.memref_2d
  %3 = llvm.insertvalue %arg2, %2[2] : !llvm.memref_2d
  %4 = llvm.insertvalue %arg3, %3[3, 0] : !llvm.memref_2d
  %5 = llvm.insertvalue %arg5, %4[4, 0] : !llvm.memref_2d
  %6 = llvm.insertvalue %arg4, %5[3, 1] : !llvm.memref_2d
  %7 = llvm.insertvalue %arg6, %6[4, 1] : !llvm.memref_2d

  // 将描述符存入栈分配的空间。
  %8 = llvm.mlir.constant(1 : index) : i64
  %9 = llvm.alloca %8 x !llvm.memref_2d
     : (i64) -> !llvm.ptr
  llvm.store %7, %9 : !llvm.memref_2d, !llvm.ptr

  // 调用接口函数。
  llvm.call @_mlir_ciface_qux(%9) : (!llvm.ptr) -> ()

  // 栈上的描述符会在返回时自动释放。
  llvm.return
}

// 接口函数。
llvm.func @_mlir_ciface_qux(!llvm.ptr)
```

```cpp
// 接口函数对应的 C 实现。
extern "C" {
void _mlir_ciface_qux(MemRefDescriptor<float, 2> *input) {
  // 具体实现
}
}
```

```mlir
func.func @foo(%arg0: memref<?x?xf32>) attributes {llvm.emit_c_interface} {
  return
}

// 转换为如下形式
// 为简洁使用类型别名：
!llvm.memref_2d = !llvm.struct<(ptr, ptr, i64, array<2xi64>, array<2xi64>)>

// 参数拆包后的函数。
llvm.func @foo(%arg0: !llvm.ptr, %arg1: !llvm.ptr,
               %arg2: i64, %arg3: i64, %arg4: i64,
               %arg5: i64, %arg6: i64) {
  llvm.return
}

// 可从 C 调用的接口函数。
llvm.func @_mlir_ciface_foo(%arg0: !llvm.ptr) {
  // 加载描述符。
  %0 = llvm.load %arg0 : !llvm.ptr -> !llvm.memref_2d

  // 按调用约定拆包描述符。
  %1 = llvm.extractvalue %0[0] : !llvm.memref_2d
  %2 = llvm.extractvalue %0[1] : !llvm.memref_2d
  %3 = llvm.extractvalue %0[2] : !llvm.memref_2d
  %4 = llvm.extractvalue %0[3, 0] : !llvm.memref_2d
  %5 = llvm.extractvalue %0[3, 1] : !llvm.memref_2d
  %6 = llvm.extractvalue %0[4, 0] : !llvm.memref_2d
  %7 = llvm.extractvalue %0[4, 1] : !llvm.memref_2d
  llvm.call @foo(%1, %2, %3, %4, %5, %6, %7)
    : (!llvm.ptr, !llvm.ptr, i64, i64, i64,
       i64, i64) -> ()
  llvm.return
}
```

```cpp
// 接口函数对应的 C 函数签名。
extern "C" {
void _mlir_ciface_foo(MemRefDescriptor<float, 2> *input);
}
```

```mlir
func.func @foo(%arg0: memref<?x?xf32>) -> memref<?x?xf32> attributes {llvm.emit_c_interface} {
  return %arg0 : memref<?x?xf32>
}

// 转换为如下形式
// 为简洁使用类型别名：
!llvm.memref_2d = !llvm.struct<(ptr, ptr, i64, array<2xi64>, array<2xi64>)>

// 参数拆包后的函数。
llvm.func @foo(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64,
               %arg3: i64, %arg4: i64, %arg5: i64, %arg6: i64)
    -> !llvm.memref_2d {
  %0 = llvm.mlir.undef : !llvm.memref_2d
  %1 = llvm.insertvalue %arg0, %0[0] : !llvm.memref_2d
  %2 = llvm.insertvalue %arg1, %1[1] : !llvm.memref_2d
  %3 = llvm.insertvalue %arg2, %2[2] : !llvm.memref_2d
  %4 = llvm.insertvalue %arg3, %3[3, 0] : !llvm.memref_2d
  %5 = llvm.insertvalue %arg5, %4[4, 0] : !llvm.memref_2d
  %6 = llvm.insertvalue %arg4, %5[3, 1] : !llvm.memref_2d
  %7 = llvm.insertvalue %arg6, %6[4, 1] : !llvm.memref_2d
  llvm.return %7 : !llvm.memref_2d
}

// 可从 C 调用的接口函数。
// 注意：返回的 memref 变为第一个参数
llvm.func @_mlir_ciface_foo(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
  %0 = llvm.load %arg1 : !llvm.ptr
  %1 = llvm.extractvalue %0[0] : !llvm.memref_2d
  %2 = llvm.extractvalue %0[1] : !llvm.memref_2d
  %3 = llvm.extractvalue %0[2] : !llvm.memref_2d
  %4 = llvm.extractvalue %0[3, 0] : !llvm.memref_2d
  %5 = llvm.extractvalue %0[3, 1] : !llvm.memref_2d
  %6 = llvm.extractvalue %0[4, 0] : !llvm.memref_2d
  %7 = llvm.extractvalue %0[4, 1] : !llvm.memref_2d
  %8 = llvm.call @foo(%1, %2, %3, %4, %5, %6, %7)
    : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> !llvm.memref_2d
  llvm.store %8, %arg0 : !llvm.memref_2d, !llvm.ptr
  llvm.return
}
```

```cpp
// 接口函数对应的 C 函数签名。
extern "C" {
void _mlir_ciface_foo(MemRefDescriptor<float, 2> *output,
                      MemRefDescriptor<float, 2> *input);
}
```

**设计原理**：引入辅助函数实现 C 兼容接口，优于直接修改调用约定，因为它能最大程度降低 C 兼容性对模块内部调用、或 MLIR 生成函数之间调用的影响。尤其是在循环中并行调用外部函数时，将 memref 描述符存在栈上可能导致栈溢出，或出现同一块地址的并发访问问题。辅助接口函数恰好充当了分配作用域。

此外，当面向 GPU 这类拥有独立内存空间的加速器时，按指针传递的栈上描述符需要被拷贝到设备内存，会带来显著开销。这种情况下，辅助接口函数在主机端执行，仅通过设备函数调用机制传递数值。

**限制**：目前无法为可变参数函数生成 C 接口，无论函数是否为外部函数。因为 C 函数无法像这样“转发”可变参数：
```c
void bar(int, ...);

void foo(int x, ...) {
  // 错误：无法转发可变参数。
  void bar(x, ...);
}
```

### 地址计算（Address Computation）

对 memref 元素的访问，会被转换为对描述符指向的缓冲区元素的访问。元素在缓冲区中的位置，通过将 memref 索引按行优先顺序线性化计算得到（词法上第一个索引变化最慢，与 C 语言类似，但会考虑步长）。线性地址的计算以 LLVM IR 方言的算术运算形式生成，步长从 memref 描述符中提取。

示例：

以下 memref 访问：
```mlir
%0 = memref.load %m[%1,%2,%3,%4] : memref<?x?x4x8xf32, offset: ?>
```

会被转换为等价于以下代码的形式：
```mlir
// 根据步长计算线性化索引。
// 当步长为动态值（或无显式步长时对应维度大小为动态）时，从描述符中提取步长值。
%stride1 = llvm.extractvalue[4, 0] : !llvm.struct<(ptr, ptr, i64,
                                                   array<4xi64>, array<4xi64>)>
%addr1 = arith.muli %stride1, %1 : i64

// 当步长为静态值（或无显式步长时尾部维度大小已知）时，直接使用常量。
// 自然步长等于当前维度之后所有维度大小的乘积。
%stride2 = llvm.mlir.constant(32 : index) : i64
%addr2 = arith.muli %stride2, %2 : i64
%addr3 = arith.addi %addr1, %addr2 : i64

%stride3 = llvm.mlir.constant(8 : index) : i64
%addr4 = arith.muli %stride3, %3 : i64
%addr5 = arith.addi %addr3, %addr4 : i64

// 单位步长的乘法可以省略。
%addr6 = arith.addi %addr5, %4 : i64

// 若线性偏移量已知为 0，也可省略。若为动态，则从描述符中提取。
%offset = llvm.extractvalue[2] : !llvm.struct<(ptr, ptr, i64,
                                               array<4xi64>, array<4xi64>)>
%addr7 = arith.addi %addr6, %offset : i64

// 所有访问都基于对齐指针进行。
%aligned = llvm.extractvalue[1] : !llvm.struct<(ptr, ptr, i64,
                                                array<4xi64>, array<4xi64>)>

// 获取数据指针地址。
%ptr = llvm.getelementptr %aligned[%addr7]
     : !llvm.struct<(ptr, ptr, i64, array<4xi64>, array<4xi64>)> -> !llvm.ptr

// 执行实际的加载。
%0 = llvm.load %ptr : !llvm.ptr -> f32
```

存储操作的地址计算逻辑完全相同，仅最终的存储指令不同。

注意：生成 memref 访问代码时，转换过程不会执行任何公共子表达式消除。

### 工具类（Utility Classes）

向 LLVM 方言转换的通用工具类位于 `lib/Conversion/LLVMCommon` 目录下，包括：

- `LLVMConversionTarget`：将所有 LLVM 方言运算标记为合法目标。
- `LLVMTypeConverter`：实现前文所述的默认类型转换规则。
- `ConvertOpToLLVMPattern`：在转换模式基类之上，扩展了 LLVM 方言专属的功能。
- `VectorConvertOpToLLVMPattern`：在上一类基础上，自动将高维向量上的运算展开为一维向量上的运算序列。
- `StructBuilder`：提供便捷的 API，用于构建创建或访问 LLVM 方言结构体类型值的 IR；`MemRefDescriptor`、`UrankedMemrefDescriptor` 和 `ComplexBuilder` 均派生自该类，分别对应可转换为结构体的内置类型。

## 翻译为 LLVM IR

包含 `llvm.func`、`llvm.mlir.global` 和 `llvm.metadata` 运算的 MLIR 模块，可按以下流程翻译为 LLVM IR 模块：

- 模块级全局变量翻译为 LLVM IR 全局值；
- 模块级元数据翻译为 LLVM IR 元数据，后续还可叠加运算级的元数据；
- 先在模块中声明所有函数，确保可被相互引用；
- 随后逐个翻译函数，每个函数都可访问完整的全局变量、元数据与函数映射关系；
- 函数内部按拓扑顺序遍历块，翻译为 LLVM IR 基本块。每个基本块中，为所有块参数创建 PHI 节点，但暂不连接到来源块。
- 每个块内的运算按顺序翻译。每个运算都可访问函数级的映射，以及 MLIR 与 LLVM IR 值（包括 PHI 节点）的映射。包含区域的运算需要负责翻译其内部的区域。
- 函数内所有运算翻译完成后，再将块的 PHI 节点连接到对应的源值——此时所有源值都已可用。

翻译机制通过方言接口 `LLVMTranslationDialectInterface` 提供扩展钩子，支持将自定义运算翻译为 LLVM IR：
- `convertOperation`：给定 `IRBuilderBase` 与各类映射表，将当前方言的运算翻译为 LLVM IR；
- `amendOperation`：若运算包含当前方言的属性，则执行附加操作，例如设置指令级元数据。

包含需要翻译为 LLVM IR 的运算或属性的方言，必须提供该接口的实现并注册到系统中。注意：注册可以不依赖方言对象本身，例如放在独立的库中，避免“主”方言库依赖 LLVM IR 库。

这些方法的实现可以使用传入的 [`ModuleTranslation`](https://mlir.llvm.org/doxygen/classmlir_1_1LLVM_1_1ModuleTranslation.html) 对象，该对象维护翻译状态，并提供大量工具函数。

注意：该扩展机制是**有意做了限制** 的。LLVM IR 的指令与类型集合规模小、相对稳定，MLIR 会对其进行完整建模。因此，扩展机制仅面向 LLVM IR 中更常被扩展的部分——内置函数与元数据。

扩展机制的主要目标是支持各类内置函数集合，例如代表特定指令集的内置函数。它不支持自定义类型或块的翻译，也不支持自定义模块级运算。这类变换应在 MLIR 内部完成，目标为标准的 MLIR 结构。

## 从 LLVM IR 导入

存在一个实验性流程，可将 LLVM IR 的一个有限子集导入 MLIR，生成 LLVM 方言运算。

```
  mlir-translate -import-llvm filename.ll
```