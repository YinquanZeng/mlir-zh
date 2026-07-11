# SPIR-V 方言到 LLVM 方言转换手册

本手册介绍从 [SPIR-V 方言](Dialects/SPIR-V.md) 到 [LLVM 方言](Dialects/LLVM.md) 的转换规则。默认读者已熟悉两种方言，文档将阐述在 LLVM 方言中建模 SPIR-V 概念背后的设计考量。该转换工作仍在持续推进，随着更多功能实现，内容会不断扩充。

可通过调用对应的转换 Pass 执行转换：

```shell
mlir-opt -convert-spirv-to-llvm <filename.mlir>
```

该 Pass 按本文档所述规则完成 SPIR-V 运算的类型与操作转换。

[TOC]

## 类型转换

本节介绍 SPIR-V 方言类型到 LLVM 方言类型的映射规则。

### 标量类型

| SPIR-V 方言 | LLVM 方言 |
|:------------: | :-----------------: |
| `i<bitwidth>`  | `!llvm.i<bitwidth>` |
| `si<bitwidth>` | `!llvm.i<bitwidth>` |
| `ui<bitwidth>` | `!llvm.i<bitwidth>` |
| `f16`          | `f16` |
| `f32`          | `f32` |
| `f64`          | `f64` |

### 向量类型

| SPIR-V 方言                    | LLVM 方言 |
:-------------------------------: | :-------------------------------:
`vector<<count> x <scalar-type>>` | `vector<<count> x <scalar-type>>`

### 指针类型

SPIR-V 指针携带存储类（Storage Class）信息。目前的转换**暂不处理**该信息。

| SPIR-V 方言                                | LLVM 方言 |
:-------------------------------------------: | :-------------------------:
`!spirv.ptr< <element-type>, <storage-class> >` | `!llvm.ptr`

### 数组类型

SPIR-V 区分普通数组类型与运行时数组类型（编译期长度未知）。在 LLVM 中，允许对数组进行越界索引，因此运行时数组可通过零长度数组类型实现。

此外，SPIR-V 支持数组步长（array stride）概念。目前仅支持自然步长（基于 [`VulkanLayoutUtils`][VulkanLayoutUtils]），此类数组同样映射为 LLVM 数组。

| SPIR-V 方言                         | LLVM 方言 |
:------------------------------------: | :-------------------------------------:
`!spirv.array<<count> x <element-type>>` | `!llvm.array<<count> x <element-type>>`
`!spirv.rtarray< <element-type> >`       | `!llvm.array<0 x <element-type>>`

### 结构体类型

SPIR-V 结构体类型的成员可携带修饰（decoration）与偏移信息。目前**不支持**结构体成员修饰的转换，详见[修饰转换](#Decorations-conversion)一节。

通常我们预期每个结构体成员都有自然的大小与对齐。但在部分场景下（例如图形领域），开发者会显式指定结构体成员的偏移位置。该场景目前**暂不支持**。因此我们遵循以下映射规则：

* 无偏移的结构体建模为 LLVM 紧凑结构体（packed structure）。
* 偏移自然的结构体（即偏移等于前序成员累积大小，或符合自然对齐要求）映射为自然填充的结构体。
* 偏移不自然的结构体（即偏移不等于前序成员累积大小）**暂不支持**。此类场景下可通过填充字段（例如整数）模拟偏移，但该设计需要在转换内存寻址相关运算时重新计算索引。

SPIR-V 结构体转换示例：
```mlir
!spirv.struct<i8, i32> => !llvm.struct<packed (i8, i32)>
!spirv.struct<i8 [0], i32 [4]> => !llvm.struct<(i8, i32)>

// 报错
!spirv.struct<i8 [0], i32 [8]>
```

### 未实现的类型

上述未提及的其余类型暂不支持转换，包括 `ImageType` 与 `MatrixType`。

## 运算转换

本节介绍 SPIR-V 方言运算到 LLVM 方言的转换规则，既包含已完成的转换模式，也包含仍在开发中的内容。

此外，部分运算在 LLVM 中没有明确的对应语义，其转换方案需社区逐例讨论。

### 算术运算

SPIR-V 算术运算大多在 LLVM 方言中有直接对应，`spirv.SMod` 与 `spirv.FMod` 属于少数例外。

| SPIR-V 方言运算 | LLVM 方言运算 |
:---------------: | :-------------:
`spirv.FAdd`        | `llvm.fadd`
`spirv.FDiv`        | `llvm.fdiv`
`spirv.FNegate`     | `llvm.fneg`
`spirv.FMul`        | `llvm.fmul`
`spirv.FRem`        | `llvm.frem`
`spirv.FSub`        | `llvm.fsub`
`spirv.IAdd`        | `llvm.add`
`spirv.IMul`        | `llvm.mul`
`spirv.ISub`        | `llvm.sub`
`spirv.SDiv`        | `llvm.sdiv`
`spirv.SRem`        | `llvm.srem`
`spirv.UDiv`        | `llvm.udiv`
`spirv.UMod`        | `llvm.urem`

### 位运算

SPIR-V 包含一系列位运算，可映射为 LLVM 方言运算、内置函数（intrinsic）或特定转换模式。

#### 直接转换

与算术运算类似，大多数位运算在 LLVM 中存在语义等价的运算：

| SPIR-V 方言运算 | LLVM 方言运算 |
:---------------: | :-------------:
`spirv.BitwiseAnd`  | `llvm.and`
`spirv.BitwiseOr`   | `llvm.or`
`spirv.BitwiseXor`  | `llvm.xor`

此外，部分位运算可通过 LLVM 内置函数实现：

| SPIR-V 方言运算 | LLVM 方言内置函数 |
:---------------: | :--------------------:
`spirv.BitCount`    | `llvm.intr.ctpop`
`spirv.BitReverse`  | `llvm.intr.bitreverse`

#### `spirv.Not`

`spirv.Not` 通过与全 1 掩码执行异或（xor）运算实现。

```mlir
                            %mask = llvm.mlir.constant(-1 : i32) : i32
%0 = spirv.Not %op : i32  =>  %0  = llvm.xor %op, %mask : i32
```

#### 位域运算

SPIR-V 方言包含三种位域运算：`spirv.BitFieldInsert`、`spirv.BitFieldSExtract` 与 `spirv.BitFieldUExtract`。本节先概述这类运算的通用转换设计，再分别介绍各运算的实现。

这类运算均接收 `base`、`offset` 与 `count`（`spirv.BitFieldInsert` 对应 `insert`）作为参数。有两点重要说明：

* `offset` 与 `count` 始终为标量。因此可能出现如下场景：

    ```mlir
    %0 = spirv.BitFieldSExtract %base, %offset, %count : vector<2xi32>, i8, i8
    ```

    为了执行下述转换算法，所有操作数需具备相同的类型与位宽。这需要将 `offset` 与 `count` 广播为向量形式，以上例为例：

    ```mlir
    // 广播 offset
    %offset0 = llvm.mlir.undef : vector<2xi8>
    %zero = llvm.mlir.constant(0 : i32) : i32
    %offset1 = llvm.insertelement %offset, %offset0[%zero : i32] : vector<2xi8>
    %one = llvm.mlir.constant(1 : i32) : i32
    %vec_offset = llvm.insertelement  %offset, %offset1[%one : i32] : vector<2xi8>

    // 广播 count
    // ...
    ```

* `offset` 与 `count` 的位宽可能与 `base` 不同。此时需对这两个操作数做零扩展（因为规范中它们被视为无符号数）或截断。对上例而言：

    ```mlir
    // 广播后对 offset 做零扩展
    %res_offset = llvm.zext %vec_offset: vector<2xi8> to vector<2xi32>
    ```

    此外，若 `offset` 或 `count` 的位宽大于 `base`，截断操作依然合法。这是因为该类运算的语义要求 `offset` 与 `count` 小于 `base` 的位宽，天然存在 64 的上限，用 8 位即可表示。

明确上述两种场景后，下面介绍运算及其操作数的具体转换。

##### `spirv.BitFieldInsert`

该运算通过一系列 LLVM 方言运算实现。第一步生成掩码，掩码中 [`offset`, `offset` + `count` - 1] 区间外的位全部置 1。随后从 `base` 中提取区间外保持不变的位，再与左移后的 `insert` 值进行按位或运算。

```mlir
// 生成掩码
// %minus_one = llvm.mlir.constant(-1 : i32) : i32
// %t0        = llvm.shl %minus_one, %count : i32
// %t1        = llvm.xor %t0, %minus_one : i32
// %t2        = llvm.shl %t1, %offset : i32
// %mask      = llvm.xor %t2, %minus_one : i32

// 从 base 中提取不变的位
// %new_base  = llvm.and %base, %mask : i32

// 插入新的位
// %sh_insert = llvm.shl %insert, %offset : i32
// %res       = llvm.or %new_base, %sh_insert : i32
%res = spirv.BitFieldInsert %base, %insert, %offset, %count : i32, i32, i32
```

##### `spirv.BitFieldSExtract`

实现该运算时，先将 `base` 左移 [sizeof(`base`) - (`count` + `offset`)] 位，使 `offset` + `count` - 1 对应的位成为最高有效位。随后执行算术右移，用符号位填充高位。

```mlir
// 计算左移位数
// %size    = llvm.mlir.constant(32 : i32) : i32
// %t0      = llvm.add %count, %offset : i32
// %t1      = llvm.sub %size, %t0 : i32

// 先左移再右移提取位域
// %sh_left = llvm.shl %base, %t1 : i32
// %t2      = llvm.add %offset, %t1 : i32
// %res     = llvm.ashr %sh_left, %t2 : i32
%res = spirv.BitFieldSExtract %base, %offset, %count : i32, i32, i32
```

##### `spirv.BitFieldUExtract`

该运算采用与 `spirv.BitFieldInsert` 类似的模式。首先生成 [0, `count` - 1] 位全 1 的掩码，随后将 `base` 右移 `offset` 位，再与掩码做按位与运算。

```mlir
// 生成掩码
// %minus_one = llvm.mlir.constant(-1 : i32) : i32
// %t0        = llvm.shl %minus_one, %count : i32
// mask       = llvm.xor  %t0, %minus_one : i32

// 移位 base 并应用掩码
// %sh_base   = llvm.lshr %base, %offset : i32
// %res       = llvm.and %sh_base, %mask : i32
%res = spirv.BitFieldUExtract %base, %offset, %count : i32, i32, i32
```

### 类型转换运算

#### 直接转换

| SPIR-V 方言运算 | LLVM 方言运算 |
:---------------: | :-------------:
`spirv.ConvertFToS` | `llvm.fptosi`
`spirv.ConvertFToU` | `llvm.fptoui`
`spirv.ConvertSToF` | `llvm.sitofp`
`spirv.ConvertUToF` | `llvm.uitofp`

#### spirv.Bitcast

该运算在 LLVM 中有直接对应：`llvm.bitcast`。单独列出是因为除普通标量、数值向量类型外，它还支持指针到指针的按位类型转换。

#### 特殊情况

特殊情况包括 `spirv.FConvert`、`spirv.SConvert` 与 `spirv.UConvert`。这类运算本质是截断或扩展。记操作数分量位宽为 A，结果分量位宽为 R，映射规则如下：

##### `spirv.FConvert`

| 情形 | LLVM 方言运算 |
:---: | :-------------:
A < R | `llvm.fpext`
A > R | `llvm.fptrunc`

##### `spirv.SConvert`

| 情形 | LLVM 方言运算 |
:---: | :-------------:
A < R | `llvm.sext`
A > R | `llvm.trunc`

##### `spirv.UConvert`

| 情形 | LLVM 方言运算 |
:---: | :-------------:
A < R | `llvm.zext`
A > R | `llvm.trunc`

根据 SPIR-V 方言规范，A = R 的情况不会出现：
> 结果类型的分量位宽不能与操作数的分量位宽相等。

### 比较运算

SPIR-V 比较运算映射为 LLVM 的 `icmp` 与 `fcmp` 运算。

| SPIR-V 方言运算            | LLVM 方言运算 |
:--------------------------: | :---------------:
`spirv.IEqual`                 | `llvm.icmp "eq"`
`spirv.INotEqual`              | `llvm.icmp "ne"`
`spirv.FOrdEqual`              | `llvm.fcmp "oeq"`
`spirv.FOrdGreaterThan`        | `llvm.fcmp "ogt"`
`spirv.FOrdGreaterThanEqual`   | `llvm.fcmp "oge"`
`spirv.FOrdLessThan`           | `llvm.fcmp "olt"`
`spirv.FOrdLessThanEqual`      | `llvm.fcmp "ole"`
`spirv.FOrdNotEqual`           | `llvm.fcmp "one"`
`spirv.FUnordEqual`            | `llvm.fcmp "ueq"`
`spirv.FUnordGreaterThan`      | `llvm.fcmp "ugt"`
`spirv.FUnordGreaterThanEqual` | `llvm.fcmp "uge"`
`spirv.FUnordLessThan`         | `llvm.fcmp "ult"`
`spirv.FUnordLessThanEqual`    | `llvm.fcmp "ule"`
`spirv.FUnordNotEqual`         | `llvm.fcmp "une"`
`spirv.SGreaterThan`           | `llvm.icmp "sgt"`
`spirv.SGreaterThanEqual`      | `llvm.icmp "sge"`
`spirv.SLessThan`              | `llvm.icmp "slt"`
`spirv.SLessThanEqual`         | `llvm.icmp "sle"`
`spirv.UGreaterThan`           | `llvm.icmp "ugt"`
`spirv.UGreaterThanEqual`      | `llvm.icmp "uge"`
`spirv.ULessThan`              | `llvm.icmp "ult"`
`spirv.ULessThanEqual`         | `llvm.icmp "ule"`

### 复合类型运算

目前转换支持 `spirv.CompositeExtract` 与 `spirv.CompositeInsert` 的重写模式。我们区分两种场景：复合对象为向量，以及复合对象为非向量类型（即结构体、数组、运行时数组）。

| 复合类型 | SPIR-V 方言运算      | LLVM 方言运算 |
:------------: | :--------------------: | :-------------------:
向量         | `spirv.CompositeExtract` | `llvm.extractelement`
向量         | `spirv.CompositeInsert`  | `llvm.insertelement`
非向量     | `spirv.CompositeExtract` | `llvm.extractvalue`
非向量     | `spirv.CompositeInsert`  | `llvm.insertvalue`

### `spirv.EntryPoint` 与 `spirv.ExecutionMode`

首先需要明确：LLVM 中没有入口点的直接表示。目前我们采用如下处理方式：

* `spirv.EntryPoint` 直接移除。
* 与之不同，`spirv.ExecutionMode` 可能包含入口点的重要信息，例如 `LocalSize` 提供的工作组大小信息可被复用。

为保留该信息，`spirv.ExecutionMode` 会被转换为一个结构体全局变量，存储执行模式 ID 及关联的参数。对应的 C 语言结构体形式如下：

```c
// 入口点无关联参数        // 入口点有关联参数
struct {                         struct {
  int32_t executionMode;             int32_t executionMode;
};                                   int32_t values[];
                                 };
```

```mlir
// spirv.ExecutionMode @empty "ContractionOff"
llvm.mlir.global external constant @{{.*}}() : !llvm.struct<(i32)> {
  %0   = llvm.mlir.undef : !llvm.struct<(i32)>
  %1   = llvm.mlir.constant(31 : i32) : i32
  %ret = llvm.insertvalue %1, %0[0] : !llvm.struct<(i32)>
  llvm.return %ret : !llvm.struct<(i32)>
}
```

### 逻辑运算

逻辑运算的转换模式与位运算类似，区别在于它们操作的是 `i1` 或 `i1` 向量类型。映射规则如下，用于模拟 SPIR-V 运算的行为：

| SPIR-V 方言运算     | LLVM 方言运算 |
:-------------------: | :--------------:
`spirv.LogicalAnd`      | `llvm.and`
`spirv.LogicalOr`       | `llvm.or`
`spirv.LogicalEqual`    | `llvm.icmp "eq"`
`spirv.LogicalNotEqual` | `llvm.icmp "ne"`

`spirv.LogicalNot` 的转换模式与按位 `spirv.Not` 相同，通过与全 1 掩码执行异或运算实现。

```mlir
                                  %mask = llvm.mlir.constant(-1 : i1) : i1
%0 = spirv.LogicalNot %op : i1  =>  %0    = llvm.xor %op, %mask : i1
```

### 内存运算

本节介绍 SPIR-V 方言中内存相关运算的转换模式。

#### `spirv.AccessChain`

`spirv.AccessChain` 映射为 `llvm.getelementptr` 运算。为生成合法的 LLVM 运算，需要在 `spirv.AccessChain` 的索引列表前添加一个 0 索引，以完成指针解引用。

```mlir
// 访问数组的第 1 个元素
%i   = spirv.Constant 1: i32
%var = spirv.Variable : !spirv.ptr<!spirv.struct<f32, !spirv.array<4xf32>>, Function>
%el  = spirv.AccessChain %var[%i, %i] : !spirv.ptr<!spirv.struct<f32, !spirv.array<4xf32>>, Function>, i32, i32

// 对应的 LLVM 方言代码
%i   = ...
%var = ...
%0   = llvm.mlir.constant(0 : i32) : i32
%el  = llvm.getelementptr %var[%0, %i, %i] : (!llvm.ptr, i32, i32, i32), !llvm.struct<packed (f32, array<4 x f32>)>
```

#### `spirv.Load` 与 `spirv.Store`

这两个运算转换为对应的 LLVM 运算：`llvm.load` 与 `llvm.store`。若运算携带内存访问属性，则根据属性值做如下处理：

* **对齐（Aligned）**：将对齐信息传递给 LLVM 运算构建器，例如：
  ```mlir
  // llvm.store %ptr, %val {alignment = 4 : i64} : !llvm.ptr
  spirv.Store "Function" %ptr, %val ["Aligned", 4] : f32
  ```
* **无（None）**：与无内存访问属性的情况处理一致。
* **非临时（Nontemporal）**：设置 `nontemporal` 标志，例如：
  ```mlir
  // %res = llvm.load %ptr {nontemporal} : !llvm.ptr
  %res = spirv.Load "Function" %ptr ["Nontemporal"] : f32
  ```
* **易失（Volatile）**：将运算标记为 `volatile`，例如：
  ```mlir
  // %res = llvm.load volatile %ptr : !llvm.ptr f32>
  %res = spirv.Load "Function" %ptr ["Volatile"] : f32
  ```

其余情况（`MakePointerAvailable`、`MakePointerVisible`、`NonPrivatePointer`）暂不支持，转换会失败。

#### `spirv.GlobalVariable` 与 `spirv.mlir.addressof`

`spirv.GlobalVariable` 通过 `llvm.mlir.global` 运算建模。但需要注意二者的差异：

在 SPIR-V 方言中，全局变量返回一个指针；而在 LLVM 方言中，全局变量存储的是实际值。该差异通过 `spirv.mlir.addressof` 与 `llvm.mlir.addressof` 运算处理，二者均返回指针，用于引用全局变量。

```mlir
// 原始 SPIR-V 模块
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @struct : !spirv.ptr<!spirv.struct<f32, !spirv.array<10xf32>>, Private>
  spirv.func @func() -> () "None" {
    %0 = spirv.mlir.addressof @struct : !spirv.ptr<!spirv.struct<f32, !spirv.array<10xf32>>, Private>
    spirv.Return
  }
}

// 转换结果
module {
  llvm.mlir.global private @struct() : !llvm.struct<packed (f32, [10 x f32])>
  llvm.func @func() {
    %0 = llvm.mlir.addressof @struct : !llvm.ptr
    llvm.return
  }
}
```

SPIR-V 到 LLVM 的转换不对工作组进行建模，即转换仅作用于当前调用（invocation）范围。这意味着支持存储类为 `Input`、`Output`、`Private` 的全局变量指针；同时，为支持 [SPIR-V CPU 运行器测试](#spir-v-cpu-runner-tests)，也允许 `StorageBuffer` 存储类。

此外，指定描述符集与绑定编号的 `bind`、指定 SPIR-V 内置变量的 `built_in` 修饰，均无法转换为 LLVM 方言。

目前，`llvm.mlir.global` 的链接规则为：`Private` 存储类对应 `private` 链接，其余存储类对应 `External` 链接，依据来自 SPIR-V 规范：
> 默认情况下，函数与全局变量属于模块私有，无法被其他模块访问。但模块可以导出或导入函数与全局（模块作用域）变量。

若全局变量指针为 `Input` 存储类，则会为 LLVM 运算添加 `constant` 标志：
```mlir
spirv.GlobalVariable @var : !spirv.ptr<f32, Input>    =>    llvm.mlir.global external constant @var() : f32
```

#### `spirv.Variable`

根据 SPIR-V 方言规范，`spirv.Variable` 在内存中分配一个对象，返回指向该对象的指针，可与 `spirv.Load` 和 `spirv.Store` 配合使用。它属于函数级变量。

`spirv.Variable` 建模为 `llvm.alloca` 运算。若带有初始化值，则额外生成一条存储指令。注意：数组与结构体暂不支持初始化，因为 LLVM 方言不支持这些类型的常量（TODO）。同时，目前仅支持通过 `spirv.Constant` 进行初始化。

```mlir
// 无初始化的 VariableOp 转换
                                                               %size = llvm.mlir.constant(1 : i32) : i32
%res = spirv.Variable : !spirv.ptr<vector<3xf32>, Function>   =>   %res  = llvm.alloca  %size x vector<3xf32> : (i32) -> !llvm.ptr

// 带初始化的 VariableOp 转换
                                                               %c    = llvm.mlir.constant(0 : i64) : i64
%c   = spirv.Constant 0 : i64                                    %size = llvm.mlir.constant(1 : i32) : i32
%res = spirv.Variable init(%c) : !spirv.ptr<i64, Function>    =>   %res  = llvm.alloca %[[SIZE]] x i64 : (i32) -> !llvm.ptr
                                                               llvm.store %c, %res : i64, !llvm.ptr
```

注意：若代码存在作用域嵌套，简单转换为 `alloca` 可能不足。例如将循环内执行的运算转换为 `alloca` 可能导致栈溢出。该场景可使用 `stacksave`/`stackrestore` 指令对处理（TODO）。

### 可直接转换的杂项运算

本节介绍多个不属于特定分类、但可直接转换为 LLVM 方言的 SPIR-V 运算。

| SPIR-V 方言运算 | LLVM 方言运算 |
:---------------: | :---------------:
`spirv.Select`      | `llvm.select`
`spirv.Undef`       | `llvm.mlir.undef`

### 移位运算

移位运算接收两个操作数：移位量 `shift` 与基值 `base`。

在 SPIR-V 方言中，`shift` 与 `base` 的位宽可以不同；而在 LLVM 方言中，二者必须位宽一致。由此产生以下转换规则：

* 若 `base` 与 `shift` 位宽相同，转换直接进行。
* 若 `base` 位宽大于 `shift`，先对移位量做符号扩展或零扩展，再传入移位运算。
* 其余情况视为非法转换。

```mlir
// 无需扩展的移位
%res0 = spirv.ShiftRightArithmetic %0, %2 : i32, i32  =>  %res0 = llvm.ashr %0, %2 : i32

// 需要扩展的移位
                                                        %ext  = llvm.sext %1 : i16 to i32
%res1 = spirv.ShiftRightArithmetic %0, %1 : i32, i16  =>  %res1 = llvm.ashr %0, %ext: i32
```

### `spirv.Constant`

目前 `spirv.Constant` 的转换仅支持标量与向量常量。

#### 映射规则

`spirv.Constant` 映射为 `llvm.mlir.constant`。这是一种直接的转换模式，仅在操作数为有符号或无符号整数时需特殊处理。

#### 特殊情况

SPIR-V 常量可以是有符号或无符号整数。由于 LLVM 方言没有有符号/无符号的语义区分，该场景需要单独处理。

转换会将常量值属性强转为无符号整数或无符号整数向量。该处理是正确的，因为在 SPIR-V 中与 LLVM 一样，整数的解释方式由运算指令决定。但实际硬件实现可能出现非预期行为，因此最好逐例处理——毕竟转换的目标并非覆盖所有极端边界情况。

```mlir
// %0 = llvm.mlir.constant(0 : i8) : i8
%0 = spirv.Constant  0 : i8

// %1 = llvm.mlir.constant(dense<[2, 3, 4]> : vector<3xi32>) : vector<3xi32>
%1 = spirv.Constant dense<[2, 3, 4]> : vector<3xui32>
```

### 未实现的运算

以下运算暂不支持：

* 所有原子运算
* 所有组（group）运算
* 所有矩阵运算
* 所有 OpenCL 运算

此外还包括：
* spirv.CompositeConstruct
* spirv.ControlBarrier
* spirv.CopyMemory
* spirv.FMod
* spirv.GL.Acos
* spirv.GL.Asin
* spirv.GL.Atan
* spirv.GL.Cosh
* spirv.GL.FSign
* spirv.GL.SAbs
* spirv.GL.Sinh
* spirv.GL.SSign
* spirv.MemoryBarrier
* spirv.mlir.referenceof
* spirv.SMod
* spirv.SpecConstant
* spirv.Unreachable
* spirv.VectorExtractDynamic

## 控制流转换

### 分支运算

`spirv.Branch` 与 `spirv.BranchConditional` 分别映射为 `llvm.br` 与 `llvm.cond_br`。`spirv.BranchConditional` 的分支权重会映射为 `llvm.cond_br` 对应的 `branch_weights` 属性；当生成标准 LLVM IR 时，`branch_weights` 会转换为与条件分支关联的 LLVM 元数据。

### `spirv.FunctionCall`

`spirv.FunctionCall` 映射为 `llvm.call`。例如：
```mlir
%0 = spirv.FunctionCall @foo() : () -> i32    =>    %0 = llvm.call @foo() : () -> f32
spirv.FunctionCall @bar(%0) : (i32) -> ()     =>    llvm.call @bar(%0) : (f32) -> ()
```

### `spirv.mlir.selection` 与 `spirv.mlir.loop`

`spirv.mlir.selection` 与 `spirv.mlir.loop` 内的控制流直接通过分支运算降级为 LLVM 形式。该转换仅适用于所有基本块都可达的选择结构与循环。此外，选择与循环的控制属性（例如 `Flatten` 或 `Unroll`）目前暂不支持。

```mlir
// 选择结构转换
%cond = spirv.Constant true                               %cond = llvm.mlir.constant(true) : i1
spirv.mlir.selection {
  spirv.BranchConditional %cond, ^true, ^false            llvm.cond_br %cond, ^true, ^false

^true:                                                                                              ^true:
  // 真分支代码                                    // 真分支代码
  spirv.Branch ^merge                             =>      llvm.br ^merge

^false:                                               ^false:
  // 假分支代码                                   // 假分支代码
  spirv.Branch ^merge                                     llvm.br ^merge

^merge:                                               ^merge:
  spirv.mlir.merge                                            llvm.br ^continue
}
// 剩余代码                                                                           ^continue:
                                                        // 剩余代码
```

```mlir
// 循环转换
%cond = spirv.Constant true                               %cond = llvm.mlir.constant(true) : i1
spirv.mlir.loop {
  spirv.Branch ^header                                    llvm.br ^header

^header:                                              ^header:
  // 循环头代码                                        // 循环头代码
  spirv.BranchConditional %cond, ^body, ^merge    =>      llvm.cond_br %cond, ^body, ^merge

^body:                                                ^body:
  // 循环体代码                                          // 循环体代码
  spirv.Branch ^continue                                  llvm.br ^continue

^continue:                                            ^continue:
  // 继续块代码                                      // 继续块代码
  spirv.Branch ^header                                    llvm.br ^header

^merge:                                               ^merge:
  spirv.mlir.merge                                            llvm.br ^remaining
}
// 剩余代码                                     ^remaining:
                                                        // 剩余代码
```

## 修饰转换

**注意：此类转换目前尚未实现**

## GLSL 扩展指令集

本节介绍 GLSL 扩展指令集中的 SPIR-V 运算到 LLVM 方言的映射规则。

### 直接转换

| SPIR-V 方言运算 | LLVM 方言运算 |
:---------------: | :----------------:
`spirv.GL.Ceil`     | `llvm.intr.ceil`
`spirv.GL.Cos`      | `llvm.intr.cos`
`spirv.GL.Exp`      | `llvm.intr.exp`
`spirv.GL.FAbs`     | `llvm.intr.fabs`
`spirv.GL.Floor`    | `llvm.intr.floor`
`spirv.GL.FMax`     | `llvm.intr.maxnum`
`spirv.GL.FMin`     | `llvm.intr.minnum`
`spirv.GL.Log`      | `llvm.intr.log`
`spirv.GL.Sin`      | `llvm.intr.sin`
`spirv.GL.Sqrt`     | `llvm.intr.sqrt`
`spirv.GL.SMax`     | `llvm.intr.smax`
`spirv.GL.SMin`     | `llvm.intr.smin`

### 特殊情况

`spirv.InverseSqrt` 映射为：
```mlir
                                           %one  = llvm.mlir.constant(1.0 : f32) : f32
%res = spirv.InverseSqrt %arg : f32    =>    %sqrt = "llvm.intr.sqrt"(%arg) : (f32) -> f32
                                           %res  = fdiv %one, %sqrt : f32
```

`spirv.Tan` 映射为：
```mlir
                                   %sin = "llvm.intr.sin"(%arg) : (f32) -> f32
%res = spirv.Tan %arg : f32    =>    %cos = "llvm.intr.cos"(%arg) : (f32) -> f32
                                   %res = fdiv %sin, %cos : f32
```

`spirv.Tanh` 基于公式 `tanh(x) = {exp(2x) - 1}/{exp(2x) + 1}` 建模：
```mlir
                                     %two   = llvm.mlir.constant(2.0: f32) : f32
                                     %2xArg = llvm.fmul %two, %arg : f32
                                     %exp   = "llvm.intr.exp"(%2xArg) : (f32) -> f32
%res = spirv.Tanh %arg : f32     =>    %one   = llvm.mlir.constant(1.0 : f32) : f32
                                     %num   = llvm.fsub %exp, %one : f32
                                     %den   = llvm.fadd %exp, %one : f32
                                     %res   = llvm.fdiv %num, %den : f32
```

## 函数转换及相关运算

### `spirv.func`

该运算声明或定义一个 SPIR-V 函数，转换为 `llvm.func`。转换过程包含函数签名转换，以及函数控制属性重映射为 LLVM 方言函数的 [`passthrough` 属性](Dialects/LLVM.md/#attribute-pass-through)。

以下映射规则用于将 [SPIR-V 函数控制属性][SPIRVFunctionAttributes] 映射为 [LLVM 函数属性][LLVMFunctionAttributes]：

| SPIR-V 函数控制属性 | LLVM 函数属性 |
:--------------------------------: | :---------------------------:
None                               | 不传递任何函数属性
Inline                             | `alwaysinline`
DontInline                         | `noinline`
Pure                               | `readonly`
Const                              | `readnone`

### `spirv.Return` 与 `spirv.ReturnValue`

在 LLVM IR 中，函数可以返回 0 个或 1 个值。因此我们将这两个运算统一映射为 `llvm.return`，根据是否带返回值选择对应形式。

## 模块运算

SPIR-V 中的模块包含一个区域，区域内有一个基本块，通过 `spirv.module` 运算定义，同时携带一系列属性：
* 寻址模型
* 内存模型
* 版本-能力-扩展（VCE）三元组属性

`spirv.module` 转换为 `ModuleOp`，作为 LLVM 运算的封闭作用域。目前 SPIR-V 模块属性会被忽略。

## SPIR-V CPU 运行器测试

`mlir-runner` 支持通过 SPIR-V 到 LLVM 方言转换，在 CPU 上执行 `gpu` 方言内核，这一机制称为“SPIR-V CPU 运行器”。使用时需传入 `--link-nested-modules` 标志。目前仅支持单线程内核。

如需构建所需的运行时库，需在 cmake 中添加选项：
`-DMLIR_ENABLE_SPIRV_CPU_RUNNER=1`

### 执行流水线

包含内核与宿主代码的 `gpu` 模块会经过以下变换：

* 将 `gpu` 模块转换为 SPIR-V 方言，降级 ABI 属性并更新版本、能力与扩展。
* 通过将启动运算转换为普通函数调用，模拟内核调用。宿主到设备的数据传输通过拷贝到全局变量实现，宿主与内核代码中都会创建对应的全局变量，在嵌套模块合并时完成链接。
* 通过本转换通路将 SPIR-V 方言内核转换为 LLVM 方言。

经过这些 Pass 后，IR 变为嵌套的 LLVM 模块——主模块代表宿主代码，另一个模块代表内核。这些模块会被链接，并通过 `ExecutionEngine` 执行。

### 流程示例

本节详细展示 SPIR-V CPU 运行器测试过程中的 IR 变化。首先给出初始 IR（为简化起见，省略了部分类型注解与函数实现）。

```mlir
gpu.module @foo {
  gpu.func @bar(%arg: memref<8xi32>) {
    // 内核代码。
    gpu.return
  }
}

func.func @main() {
  // 向缓冲区填充数据
  %buffer = memref.alloc : memref<8xi32>
  %data = ...
  call fillBuffer(%buffer, %data)

  "gpu.launch_func"(/*网格维度*/, %buffer) {
    kernel = @foo::bar
  }
}
```

将 `gpu` 方言降级为 SPIR-V 方言后，结果如下：

```mlir
spirv.module @__spv__foo /*此处为 VCE 三元组及其他元数据*/ {
  spirv.GlobalVariable @__spv__foo_arg bind(0,0) : ...
  spirv.func @bar() {
    // 内核代码。
  }
  spirv.EntryPoint @bar, ...
}

func.func @main() {
  // 向缓冲区填充数据。
  %buffer = memref.alloc : memref<8xi32>
  %data = ...
  call fillBuffer(%buffer, %data)

  "gpu.launch_func"(/*网格维度*/, %buffer) {
    kernel = @foo::bar
  }
}
```

随后，对宿主代码执行标准方言到 LLVM 方言的降级。

```mlir
spirv.module @__spv__foo /*此处为 VCE 三元组及其他元数据*/ {
  spirv.GlobalVariable @__spv__foo_arg bind(0,0) : ...
  spirv.func @bar() {
    // 内核代码。
  }
  spirv.EntryPoint @bar, ...
}

// 内核函数声明。
llvm.func @__spv__foo_bar() : ...

llvm.func @main() {
  // 向缓冲区填充数据。
  llvm.call fillBuffer(%buffer, %data)

  // 拷贝数据到全局变量，调用内核，再拷回数据。
  %addr = llvm.mlir.addressof @__spv__foo_arg_descriptor_set0_binding0 : ...
  "llvm.intr.memcpy"(%addr, %buffer) : ...
  llvm.call @__spv__foo_bar()
  "llvm.intr.memcpy"(%buffer, %addr) : ...

  llvm.return
}
```

最后，SPIR-V 模块转换为 LLVM，并解析符号名以完成链接。

```mlir
module @__spv__foo {
  llvm.mlir.global @__spv__foo_arg_descriptor_set0_binding0 : ...
  llvm.func @__spv__foo_bar() {
    // 内核代码。
  }
}

// 内核函数声明。
llvm.func @__spv__foo_bar() : ...

llvm.func @main() {
  // 向缓冲区填充数据。
  llvm.call fillBuffer(%buffer, %data)

  // 拷贝数据到全局变量，调用内核，再拷回数据。
  %addr = llvm.mlir.addressof @__spv__foo_arg_descriptor_set0_binding0 : ...
  "llvm.intr.memcpy"(%addr, %buffer) : ...
  llvm.call @__spv__foo_bar()
  "llvm.intr.memcpy"(%buffer, %addr) : ...

  llvm.return
}
```

[LLVMFunctionAttributes]：https://llvm.org/docs/LangRef.html#function-attributes
[SPIRVFunctionAttributes]: https://www.khronos.org/registry/spir-v/specs/unified1/SPIRV.html#_a_id_function_control_a_function_control
[VulkanLayoutUtils]: https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/SPIRV/LayoutUtils.h