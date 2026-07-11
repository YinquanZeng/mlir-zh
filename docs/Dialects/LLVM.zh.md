# 'llvm' 方言（Dialect）
本方言通过定义一一对应的运算（Operation）与类型，完成 [LLVM IR](https://llvm.org/docs/LangRef.html) 到 MLIR 的映射。LLVM IR 元数据一般使用 MLIR 属性（Attribute）表达，同时附带结构化校验能力。

本文中，**LLVM IR** 指代 [LLVM 中间表示](https://llvm.org/docs/LangRef.html)；**LLVM 方言 / LLVM IR 方言** 指代本文介绍的 MLIR 内置方言。

若无特殊说明，LLVM 方言运算的语义必须与 LLVM IR 指令完全对齐，任何语义偏差均视为 Bug。方言内同时包含若干辅助运算，用于抹平两类 IR 结构差异：例如 MLIR 没有 `phi` 运算，而 LLVM IR 没有独立 `constant` 指令。这类辅助运算统一添加 `mlir` 前缀，例如 `llvm.mlir.constant`，其中 `llvm.` 是方言命名空间前缀。

[TOC]

## 对 LLVM IR 的依赖约束
LLVM 方言不得依赖任何需要 `LLVMContext` 上下文才能存在的对象，例如原生 LLVM IR 指令、LLVM 原生类型。MLIR 提供了线程安全、可与整套基础设施兼容的替代实现。
方言仅允许依赖无需上下文的 LLVM IR 信息对象，例如数据布局（data layout）、目标三元组（triple）描述。

## 模块结构
IR 顶层模块使用 MLIR 内置 `ModuleOp`，完整支持其所有特性：模块可命名、可嵌套，同时遵循符号可见性（symbol visibility）规则。模块内部可容纳任意运算，包括 LLVM 函数、全局变量。

### 数据布局与目标三元组
IR 模块可通过 MLIR 属性附加可选的数据布局、目标三元组信息，对应属性分别为 `llvm.data_layout`、`llvm.target_triple`。二者均为字符串属性，语法与 LLVM IR [完全一致](https://llvm.org/docs/LangRef.html#data-layout)，并会做合法性校验。

定义示例：
```mlir
module attributes {llvm.data_layout = "e",
                   llvm.target_triple = "aarch64-linux-android"} {
  // 模块内部内容
}
```

### 函数
LLVM 函数由专用运算 `llvm.func` 表示，语法接近 MLIR 内置函数运算，额外支持 LLVM 特有特性：链接属性（linkage）、可变参数列表。运算完整说明见下文运算列表 [llvm.func](#llvmfunc-llvmllvmfuncop)。

### PHI 节点与块参数（Block Arguments）
MLIR 使用块参数替代 PHI 节点，完成基本块之间的值传递。因此 LLVM 方言没有与 LLVM IR `phi` 完全等价的运算。
所有终止运算（terminator）均可向后继块传递操作数；控制流跳转时，传入的值会自动作为目标块的块参数。

MLIR 示例：
```mlir
^bb1:
  %0 = llvm.addi %arg0, %cst : i32
  llvm.br ^bb2[%0: i32]

// 若控制流来自 ^bb1，则 %arg1 = %0
^bb2(%arg1: i32)
  // ...
```
等价 LLVM IR：
```llvm
%0:
  %1 = add i32 %arg0, %cst
  br %3

%3:
  %arg1 = phi [%1, %0], //...
```

由于无需通过块标识区分值来源，LLVM 方言允许终止运算跳转到同一个目标块，但传入不同参数：
```mlir
^bb1:
  llvm.cond_br %cond, ^bb2[%0: i32], ^bb2[%1: i32]

^bb2(%arg0: i32):
  // ...
```

### 上下文全局值（Context-Level Values）
LLVM IR 中常量、undef 等值会在上下文内唯一化（uniqued），可直接在指令中使用。出于线程安全与概念简洁性考量，MLIR 不支持这类隐式全局值。
取而代之，通过专用运算生成具备对应语义的普通 SSA 值：
[`llvm.mlir.constant`](#llvmmlirconstant-llvmconstantop)、
[`llvm.mlir.undef`](#llvmmlirundef-llvmundefop)、
[`llvm.mlir.poison`](#llvmmlirpoison-llvmpoisonop)、
[`llvm.mlir.zero`](#llvmmlirzero-llvmzeroop)。

注意：这类运算带有 `mlir.` 前缀，代表它们不属于原生 LLVM IR，仅为在 MLIR 中建模 LLVM 语义而增设。运算产出的值可像普通 SSA 值一样任意使用。

示例：
```mlir
// 生成结构体未定义值：i32 + float
%0 = llvm.mlir.undef : !llvm.struct<(i32, f32)>

// 空指针
%1 = llvm.mlir.zero : !llvm.ptr

// 零初始化结构体：i32 + float
%2 = llvm.mlir.zero :  !llvm.struct<(i32, f32)>

// i32 常量 42
%3 = llvm.mlir.constant(42 : i32) : i32

// 全填充稠密向量常量
%3 = llvm.mlir.constant(dense<1.0> : vector<4xf32>) : vector<4xf32>
```

常量语法中类型重复书写是历史遗留问题：LLVM 方言不使用内置类型承载带类型属性，未来会结合复合常量重新设计语法。

### 全局变量（Globals）
全局变量由模块级专用运算 [`llvm.mlir.global`](#llvmmlirglobal-llvmglobalop) 定义。全局变量属于 MLIR 符号，通过名称唯一标识。

MLIR 函数遵循 `IsolatedFromAbove` 约束：函数外部定义的值无法在函数内直接使用。因此配套提供 [`llvm.mlir.addressof`](#llvmmliraddressof-llvmaddressofop) 运算，在函数内生成存储**全局变量地址**的 SSA 值。
通过该指针可读取全局值；若全局未声明为常量，也可向指针写入新值。逻辑与 LLVM IR 一致：全局变量通过名称访问，底层为指针类型。

### 链接属性（Linkage）
LLVM 方言中模块级命名对象（函数、全局变量）可附加可选 `linkage` 属性，源自 LLVM IR [链接类型体系](https://llvm.org/docs/LangRef.html#linkage-types)。
链接属性关键字与 LLVM IR 完全一致，书写位置在运算名（`llvm.func` / `llvm.global`）与符号名之间。若未显式指定，默认链接类型为 `external`。
**linkage 与 MLIR 原生符号可见性（symbol visibility）是两套独立概念，不可混淆。**

### 属性透传（Attribute Pass-Through）
**警告：该特性严禁用于正式业务负载，仅用于快速原型验证。正式场景下，相关属性必须封装为方言一等公民概念。**

LLVM 方言提供 `passthrough` 属性，可将函数属性直接透传给底层 LLVM IR。该属性为数组属性，数组元素分为两类：
1. 纯字符串属性：字符串内容作为无参 LLVM 函数属性名；
2. 二元数组属性：包含两个字符串，第一个是属性名，第二个是属性值。
注意：即使是整型 LLVM 属性，值也必须以字符串形式书写。

示例：
```mlir
llvm.func @func() attributes {
  passthrough = ["readonly",           // 无参数属性
                 ["alignstack", "4"],  // 带整型值的属性
                 ["other", "attr"]]    // LLVM 未识别的自定义属性
} {
  llvm.return
}
```
若属性名不被 LLVM 识别，会以字符串自定义属性形式附着在 LLVM 函数上。

## 类型（Types）
LLVM 方言优先复用 MLIR 内置类型，同时补充一套配套类型，用于承载无法用内置类型表达的 LLVM IR 类型。
与所有 MLIR 上下文托管对象一致，LLVM 方言类型的创建、操作均为线程安全。

MLIR 不支持模块域命名类型声明（如 LLVM IR `%s = type {i32, i32}`）。所有类型必须在每次使用时完整书写；仅递归结构体例外：首次引用命名结构体时完整展开，后续可简写。
可使用 MLIR [类型别名](../LangRef.md/#type-aliases) 简化冗长类型书写。

LLVM 方言类型通用语法：以 `!llvm.` 开头，后跟类型标识（`ptr` 指针、`struct` 结构体等），尖括号内可选填写类型参数。
方言统一采用多层尖括号、关键字标识区分不同类型，不混用多种括号风格。尖括号内部可省略 `!llvm.` 前缀简化书写：解析器优先识别带 `!` 的方言类型或内置类型，无法匹配则按关键字解析。
例：`!llvm.struct<(!llvm.ptr, f32)>` 与 `!llvm.struct<(ptr, f32)>` 完全等价，后者为规范形式，代表包含指针与单精度浮点数的结构体。

### 内置类型兼容性（Built-in Type Compatibility）
LLVM 方言可接纳一部分内置类型，称为**兼容类型**，包含：
- 无符号整数 `iN`（`IntegerType`）
- 浮点类型：`bfloat`、`half`、`float`、`double`、`f80`、`f128`（`FloatType`）
- 一维无符号整数/浮点向量 `vector<NxT>`（`VectorType`）

注意：仅上述子集兼容，同类型族下其他类型不支持，例如有符号/无符号区分的整数。
提供工具函数 `bool LLVM::isCompatibleType(Type)` 用于类型兼容性校验。

每条 LLVM IR 类型严格对应唯一一种 MLIR 类型（内置类型 / LLVM 方言类型二选一）。
例如 `i32` 属于兼容内置类型，因此不存在 `!llvm.i32`；而结构体无对应内置类型，因此定义 `!llvm.struct<(T, ...)>`。

### 基础无参附加类型（Additional Simple Types）
以下无参数类型为 LLVM IR 独有，在 LLVM 方言中单独定义：
- `!llvm.ppc_fp128`（`LLVMPPCFP128Type`）：128 位 PPC 双64位浮点数
- `!llvm.token`（`LLVMTokenType`）：绑定指令、不可直接读取的标记值
- `!llvm.metadata`（`LLVMMetadataType`）：LLVM IR 元数据，仅当元数据无法用结构化 MLIR 属性表达时使用
- `!llvm.void`（`LLVMVoidType`）：无实际值，仅允许作为函数返回类型

上述类型一一对应 LLVM IR 同名类型，代表单一值（`void` 代表无返回值）。

### 参数化附加类型（Additional Parametric Types）
这类类型由内部子类型参数化构成（指针指向类型、数组元素类型等），子类型可为兼容内置类型或 LLVM 方言类型。

#### 指针类型（Pointer Types）
指针代表内存地址。
LLVM 采用[不透明指针（opaque pointer）](https://llvm.org/docs/OpaquePointers.html)：指针类型本身不携带指向数据的类型信息；与指针对应的行为逻辑全部封装在指令中，简化 LLVM IR。
指针可附加可选地址空间参数，地址空间用整型表示；若 MLIR 未来支持命名地址空间，该设计可能调整。

指针语法：
```
llvm-ptr-type ::= `!llvm.ptr` (`<` 整型字面量 `>`)?
```
尖括号内整型字面量为可选地址空间。底层统一由 `LLVMPointerType` 实现。

#### 数组类型（Array Types）
数组代表内存中连续元素序列；支持编译期未知索引访问、支持嵌套，但仅允许一维数组。
数组由固定长度、元素类型参数化。

语法：
```
llvm-array-type ::= `!llvm.array<` 整型字面量 `x` 类型 `>`
```
底层由 `LLVMArrayType` 实现。

#### 函数类型（Function Types）
函数类型描述函数签名，由返回类型、参数列表、可选可变参数标记组成。
与 MLIR 内置 `FunctionType` 不同，LLVM 方言函数 `LLVMFunctionType` 强制单一返回值；无返回函数返回 `!llvm.void`。

语法：
```
llvm-func-type ::= `!llvm.func<` 类型 `(` 类型列表 (`,` `...`)? `)` `>`
```

示例：
```mlir
!llvm.func<void ()>           // 无参无返回函数
!llvm.func<i32 (f32, i32)>    // 双参数、返回 i32
!llvm.func<void (i32, ...)>   // 至少一个参数的可变参数函数
```

LLVM 方言中函数并非一等公民，不存在函数类型的 SSA 值；仅可取函数地址，操作函数指针。

### 向量类型（Vector Types）
向量代表一组同类型元素，多用于单指令多数据流（SIMD）运算。向量存放于寄存器，仅支持常量索引访问元素。

向量由元素数量与元素类型参数化：分为**定长向量（fixed）**、**可伸缩向量（scalable）**（运行时实际长度为基础长度的整数倍）。
向量不支持嵌套，仅一维；可伸缩向量同样视为一维向量。

LLVM 方言直接复用 MLIR 内置 `vector` 类型。

配套工具函数：
- `bool LLVM::isCompatibleVectorType(Type)`：判断类型是否为 LLVM 兼容向量
- `llvm::ElementCount LLVM::getVectorNumElements(Type)`：获取向量元素计数（区分定长/可伸缩）

兼容向量示例：
```mlir
vector<42 x i32>                   // 42 个 32 位整型定长向量
vector<42 x !llvm.ptr>             // 42 个指针的向量
vector<[4] x i32>                  // 可伸缩向量，实际长度为 4 的整数倍
!llvm.array<2 x vector<2 x i32>>   // 二维数组：2 个长度为 2 的 i32 向量
!llvm.array<2 x vec<2 x ptr>>     // 2 个长度为 2 的指针向量构成的数组
```

### 结构体类型（Structure Types）
结构体用于内存中聚合一组不同类型成员，成员可为任意有大小的合法类型。

所有结构体统一由 `mlir::LLVM::LLVMStructType` 类实现，内部存储：可选名称、成员类型列表、标记掩码（区分命名/不透明/紧凑/未初始化状态）。
- **字面量结构体（literal struct）**：无名称，唯一性由内部成员列表决定；
- **标识结构体（identified struct）**：带名称，唯一性由名称决定。

#### 标识结构体（Identified Structure Types）
同一上下文内，标识结构体按名称唯一化。若创建同名结构体，直接返回已存在实例。
**MLIR 不会自动重命名冲突结构体**：MLIR 模块可任意嵌套，不存在 LLVM IR 同级模块命名域，因此无自动改名逻辑。

编程层面，标识结构体可先创建**未初始化实例**：仅绑定名称，成员列表后续通过 MLIR 类型修改接口填充。未初始化结构体可参与类型构造，但完整 IR 校验前必须完成初始化。
该机制用于构造递归、互相引用的结构体：未初始化类型可出现在自身成员定义中。

结构体初始化完成后成员列表不可修改；重复传入完全相同成员列表可重复初始化，否则修改操作失败。类型初始化线程安全，若并发线程提前完成初始化，当前线程初始化会返回失败。

标识结构体语法：
```
llvm-ident-struct-type ::= `!llvm.struct<` 字符串字面量, `opaque` `>`
                         | `!llvm.struct<` 字符串字面量, `packed`?
                           `(` 类型/引用列表  `)` `>`
类型/引用列表 ::= 逗号分隔、可空的类型或结构体引用
类型/引用 ::= 任意兼容类型（可省略 !llvm.）
            | 可选 !llvm. 前缀 + `struct<` 字符串字面量 `>`
```

#### 字面量结构体（Literal Structure Types）
唯一性由成员列表决定，可附加 `packed` 紧凑标记。
字面量结构体不支持递归，但可嵌套其他结构体；创建时必须一次性传入完整成员列表。

语法：
```
llvm-literal-struct-type ::= `!llvm.struct<` `packed`? `(` 类型列表 `)` `>`
类型列表 ::= 逗号分隔、可空的类型（可省略 !llvm.）
```

#### 结构体类型示例
```mlir
!llvm.struct<>                  // 非法写法
!llvm.struct<()>                // 空字面量结构体
!llvm.struct<(i32)>             // 单成员字面量结构体
!llvm.struct<(struct<(i32)>)>   // 嵌套结构体
!llvm.struct<packed (i8, i32)>  // 紧凑字面量结构体
!llvm.struct<"a">               // 递归引用，仅允许嵌套在其他结构体内部，顶层非法
!llvm.struct<"a", ()>           // 空命名结构体（区分递归简写形式）
!llvm.struct<"a", opaque>       // 不透明命名结构体
!llvm.struct<"a", (i32, ptr)>        // 普通命名结构体
!llvm.struct<"a", packed (i8, i32)>  // 紧凑命名结构体
```

### 不支持的类型
LLVM IR `label` 类型无对应方言类型：MLIR 中基本块不是一等值，无需专用类型。

## 运算（Operations）
LLVM 方言所有运算均采用自定义打印格式，运算助记符为 LLVM IR 指令名加前缀 `llvm.`。

[include "Dialects/LLVMOps.md"]

## LLVM IR 内置函数运算（Intrinsics）
MLIR 运算体系是开放设计，无需硬性区分“核心运算”与“内置函数”。通用 LLVM IR 内置函数全部建模为 LLVM 方言一等运算；
硬件平台专属内置函数（NVVM、ROCDL 等）独立拆分为专用方言。

[include "Dialects/LLVMIntrinsicOps.md"]

### 调试信息（Debug Info）
LLVM 方言调试信息通过**位置（Location）** 搭配一组镜像 LLVM IR DINode 元数据结构的属性共同表达：
1.  调试作用域：附加在方言运算的融合位置（`FusedLoc`）上，融合位置元数据存储 `DIScopeAttr`；
2.  函数子程序信息：`llvm.func` 的子程序调试信息同样通过融合位置挂载，元数据为 `DISubprogramAttr`。