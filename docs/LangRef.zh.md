# MLIR 语言参考手册（MLIR Language Reference）

MLIR（多级中间表示，Multi-Level IR）是一种编译器中间表示，与传统的三地址 SSA（静态单赋值）表示（如 [LLVM IR](http://llvm.org/docs/LangRef.html) 或 [SIL](https://github.com/apple/swift/blob/main/docs/SIL.rst)）有相似之处，但它将多面体循环优化的概念作为一等概念引入。

这种混合设计经过优化，可用于表示、分析和转换高层数据流图，以及为高性能数据并行系统生成的目标特定代码。除了强大的表示能力之外，其统一连贯的设计还提供了一套框架，可实现从数据流图到高性能目标特定代码的逐步降级（lower）。

本文档定义并阐述了 MLIR 中的核心概念，定位为严谨的参考手册——[设计原理文档](Rationale/Rationale.md)、[术语表](../getting_started/Glossary.md)及其他内容另行存放。

MLIR 设计为三种使用形态：适合调试的人类可读文本形态、适合程序化转换与分析的内存中形态，以及适合存储与传输的紧凑序列化形态。三种形态描述的语义内容完全一致。本文档介绍人类可读的文本形态。

[TOC]

## 高层结构（High-Level Structure）

MLIR 本质上基于一种图状数据结构，其中节点称为 **操作（Operation）**，边称为 **值（Value）**。每个值有且仅有一个定义来源：要么来自某个操作的结果，要么是块参数（Block Argument），且每个值都具备由 [类型系统](#type-system) 定义的 **值类型（Value Type）**。[操作](#operations) 包含在 [块（Block）](#blocks) 中，块则包含在 [区域（Region）](#regions) 中。操作在其所属块内有序排列，块在其所属区域内有序排列，但这种顺序的语义意义取决于具体的 [区域类型](Interfaces.md/#regionkindinterfaces)。操作内部还可以包含区域，从而支持层级化结构的表示。

操作可以表示多种多样的概念：高层概念包括函数定义、函数调用、缓冲区分配、缓冲区视图/切片、进程创建等；底层概念包括目标无关算术运算、目标特定指令、配置寄存器、逻辑门等。MLIR 中用不同的操作来表示这些不同概念，且可用操作集合可以无限制扩展。

MLIR 还提供了可扩展的操作转换框架，沿用了编译器中常见的 [Pass（优化遍）](Passes.md) 概念。要让任意 Pass 集合能处理任意操作集合，会带来显著的扩展性挑战——因为每一项转换都可能需要考虑所有操作的语义。为了解决这一复杂度问题，MLIR 允许通过 **特质（Trait）** 和 **接口（Interface）** 来抽象描述操作的语义，让转换可以更通用地作用于各类操作。特质通常用于描述合法 IR 的验证约束，从而捕获并校验复杂的不变量（参见 [Op 与 Operation](Tutorials/Toy/Ch-2.md/#op-vs-operation-using-mlir-operations)）。

MLIR 的一个典型应用是表示基于 [SSA（静态单赋值）](https://en.wikipedia.org/wiki/Static_single_assignment_form) 的中间表示（如 LLVM 核心 IR）：通过选择合适的操作类型来定义模块、函数、分支、内存分配，并通过验证约束保证 SSA 支配性（Dominance）性质。MLIR 包含的一系列方言（Dialect）就定义了这类结构。但 MLIR 的通用性足以表示其他类编译器数据结构，例如语言前端的抽象语法树、目标特定后端的生成指令，或是高层综合工具中的电路。

以下是一个 MLIR 模块的示例：

```mlir
// 使用乘法内核实现计算 A*B，并通过 TensorFlow 操作打印结果
// A 和 B 的维度部分已知，假设二者形状匹配
func.func @mul(%A: tensor<100x?xf32>, %B: tensor<?x50xf32>) -> (tensor<100x50xf32>) {
  // 使用 dim 操作计算 %A 的内部维度
  %n = memref.dim %A, 1 : tensor<100x?xf32>

  // 分配可寻址“缓冲区”，并将张量 %A、%B 拷贝到缓冲区中
  %A_m = memref.alloc(%n) : memref<100x?xf32>
  bufferization.materialize_in_destination %A in writable %A_m
      : (tensor<100x?xf32>, memref<100x?xf32>) -> ()

  %B_m = memref.alloc(%n) : memref<?x50xf32>
  bufferization.materialize_in_destination %B in writable %B_m
      : (tensor<?x50xf32>, memref<?x50xf32>) -> ()

  // 调用 @multiply 函数，传入 memref 作为参数，返回乘法结果
  %C_m = call @multiply(%A_m, %B_m)
          : (memref<100x?xf32>, memref<?x50xf32>) -> (memref<100x50xf32>)

  memref.dealloc %A_m : memref<100x?xf32>
  memref.dealloc %B_m : memref<?x50xf32>

  // 将缓冲区数据加载为高层“张量”值
  %C = memref.tensor_load %C_m : memref<100x50xf32>
  memref.dealloc %C_m : memref<100x50xf32>

  // 调用 TensorFlow 内置函数打印结果张量
  "tf.Print"(%C){message: "mul result"} : (tensor<100x50xf32>) -> (tensor<100x50xf32>)

  return %C : tensor<100x50xf32>
}

// 实现两个 memref 相乘并返回结果的函数
func.func @multiply(%A: memref<100x?xf32>, %B: memref<?x50xf32>)
          -> (memref<100x50xf32>)  {
  // 计算 %A 的内部维度
  %n = memref.dim %A, 1 : memref<100x?xf32>

  // 为乘法结果分配内存
  %C = memref.alloc() : memref<100x50xf32>

  // 乘法循环嵌套
  affine.for %i = 0 to 100 {
     affine.for %j = 0 to 50 {
        memref.store 0 to %C[%i, %j] : memref<100x50xf32>
        affine.for %k = 0 to %n {
           %a_v  = memref.load %A[%i, %k] : memref<100x?xf32>
           %b_v  = memref.load %B[%k, %j] : memref<?x50xf32>
           %prod = arith.mulf %a_v, %b_v : f32
           %c_v  = memref.load %C[%i, %j] : memref<100x50xf32>
           %sum  = arith.addf %c_v, %prod : f32
           memref.store %sum, %C[%i, %j] : memref<100x50xf32>
        }
     }
  }
  return %C : memref<100x50xf32>
}
```

## 符号表示法（Notation）

MLIR 拥有简洁无二义的语法，能够在文本形态下实现可靠的双向转换（round-trip）。这对于编译器开发至关重要——例如理解代码在转换过程中的状态、编写测试用例等场景。

本文档使用 [扩展巴科斯-瑙尔范式（EBNF）](https://en.wikipedia.org/wiki/Extended_Backus%E2%80%93Naur_form) 描述语法。

以下是本文档使用的 EBNF 语法规则，以黄色框呈现：

```
alternation ::= expr0 | expr1 | expr2  // 三者择一
sequence    ::= expr0 expr1 expr2      // 按顺序依次匹配
repetition0 ::= expr*  // 出现 0 次或多次
repetition1 ::= expr+  // 出现 1 次或多次
optionality ::= expr?  // 出现 0 次或 1 次
grouping    ::= (expr) // 括号内的内容为一个整体分组
literal     ::= `abcd` // 精确匹配字面量 `abcd`
```

代码示例以蓝色框呈现：

```
// 上述语法的一个使用示例：
// 可以匹配：ba, bana, boma, banana, banoma, bomana...
example ::= `b` (`an` | `om`)* `a`
```

### 通用语法（Common syntax）

本文档中使用以下核心语法产生式：

```
// TODO: 明确词法分析（token）与语法分析（grammar）的划分
digit     ::= [0-9]
hex_digit ::= [0-9a-fA-F]
letter    ::= [a-zA-Z]
id-punct  ::= [$._-]

integer-literal ::= decimal-literal | hexadecimal-literal
decimal-literal ::= digit+
hexadecimal-literal ::= `0x` hex_digit+
float-literal ::= [-+]?[0-9]+[.][0-9]*([eE][-+]?[0-9]+)?
string-literal  ::= `"` [^"\n\f\v\r]* `"`   TODO: 定义转义规则
```

此处未列出，但 MLIR 支持注释。注释采用标准 BCPL 语法，以 `//` 开头，直至行尾。

### 顶层产生式（Top level Productions）

```
// 顶层产生式
toplevel := (operation | attribute-alias-def | type-alias-def)*
```

`toplevel` 是 MLIR 语法解析器的顶层入口，顶层可以声明 [操作](#operations)、[属性别名](#attribute-value-aliases) 和 [类型别名](#type-aliases)。

### 标识符与关键字（Identifiers and keywords）

语法：

```
// 标识符
bare-id ::= (letter|[_]) (letter|digit|[_$.])*
bare-id-list ::= bare-id (`,` bare-id)*
value-id ::= `%` suffix-id
alias-name :: = bare-id
suffix-id ::= (digit+ | ((letter|id-punct) (letter|id-punct|digit)*))

symbol-ref-id ::= `@` (suffix-id | string-literal) (`::` symbol-ref-id)?
value-use-list ::= value-use (`,` value-use)*

// 值的使用，例如作为操作的操作数
value-use ::= value-id (`#` decimal-literal)?
value-use-list ::= value-use (`,` value-use)*
```

标识符用于命名值、类型、函数等实体，由 MLIR 代码编写者指定。标识符可以是描述性的（如 `%batch_size`、`@matmul`），也可以是自动生成的无意义名称（如 `%23`、`@func42`）。值标识符名称可以出现在 MLIR 文本文件中，但不会作为 IR 的一部分持久化——打印器会为它们生成 `%42` 这样的匿名名称。

MLIR 通过为标识符添加特殊前缀符（sigil，如 `%`、`#`、`@`、`^`、`!`），保证标识符永远不会与关键字冲突。在某些无歧义的上下文中（例如仿射表达式），为简洁起见标识符不带前缀。未来版本的 MLIR 新增关键字时，也不会与现有标识符产生冲突。

值标识符仅在其定义所在的（嵌套）区域内 [有效](#value-scoping)，在该区域外无法访问或引用。映射函数中的参数标识符在映射体范围内有效。特定操作可能会进一步限制其内部区域中可见的标识符范围。例如，具备 [SSA 控制流语义](#control-flow-and-ssacfg-regions) 的区域中，值的作用域受 [SSA 支配性](https://en.wikipedia.org/wiki/Dominator_\(graph_theory\)) 的标准定义约束。另一个例子是 [IsolatedFromAbove 特质](Traits/#isolatedfromabove)，它限制操作直接访问外层区域中定义的值。

函数标识符与映射标识符与 [符号（Symbol）](SymbolsAndSymbolTables.md) 相关联，其作用域规则由符号属性决定。

## 方言（Dialects）

方言（Dialect）是接入并扩展 MLIR 生态的核心机制。通过方言可以定义新的 [操作](#operations)、[属性（Attribute）](#attributes) 和 [类型](#type-system)。每个方言都拥有唯一的命名空间（namespace），作为其定义的所有属性、操作、类型的前缀。例如，[仿射方言（Affine dialect）](Dialects/Affine.md) 的命名空间为 `affine`。

MLIR 允许多种方言（甚至是非主线的第三方方言）共存于同一个模块中。方言由特定的 Pass 生成与消费。MLIR 提供了一套 [转换框架](DialectConversion.md)，用于实现不同方言之间以及方言内部的转换。

MLIR 支持的部分方言：
- [仿射方言（Affine dialect）](Dialects/Affine.md)
- [函数方言（Func dialect）](Dialects/Func.md)
- [GPU 方言（GPU dialect）](Dialects/GPU.md)
- [LLVM 方言（LLVM dialect）](Dialects/LLVM.md)
- [SPIR-V 方言（SPIR-V dialect）](Dialects/SPIR-V.md)
- [向量化方言（Vector dialect）](Dialects/Vector.md)

### 目标特定操作（Target specific operations）

方言提供了模块化的方式，让各目标平台可以直接向 MLIR 暴露目标特定操作。例如，部分目标平台通过 LLVM 生成代码。LLVM 既包含丰富的目标无关内建函数（intrinsic，如带溢出检查的加法），也为支持的目标平台提供目标特定操作（如向量置换操作）。在 MLIR 中，LLVM 内建函数通过以 `llvm.` 开头的操作来表示。

示例：

```mlir
// LLVM 写法: %x = call {i16, i1} @llvm.sadd.with.overflow.i16(i16 %a, i16 %b)
%x:2 = "llvm.sadd.with.overflow.i16"(%a, %b) : (i16, i16) -> (i16, i1)
```

这类操作仅在以 LLVM 为后端时生效（例如面向 CPU 和 GPU 的场景），且必须与 LLVM 对这些内建函数的定义保持一致。

## 操作（Operations）

语法：

```
operation             ::= op-result-list? (generic-operation | custom-operation)
                          trailing-location?
generic-operation     ::= string-literal `(` value-use-list? `)`  successor-list?
                          dictionary-properties? region-list? dictionary-attribute?
                          `:` function-type
custom-operation      ::= bare-id custom-operation-format
op-result-list        ::= op-result (`,` op-result)* `=`
op-result             ::= value-id (`:` integer-literal)?
successor-list        ::= `[` successor (`,` successor)* `]`
successor             ::= caret-id (`:` block-arg-list)?
dictionary-properties ::= `<` dictionary-attribute `>`
region-list           ::= `(` region (`,` region)* `)`
dictionary-attribute  ::= `{` (attribute-entry (`,` attribute-entry)*)? `}`
trailing-location     ::= `loc` `(` location `)`
```

MLIR 引入了统一的 **操作（Operation）** 概念，用于描述不同层级的抽象与计算。MLIR 中的操作是完全可扩展的（不存在固定的操作清单），且具备应用特定的语义。例如，MLIR 支持 [目标无关操作](Dialects/MemRef.md)、[仿射操作](Dialects/Affine.md) 以及 [目标特定机器操作](#target-specific-operations)。

操作的内部表示十分简洁：每个操作由唯一的字符串标识（如 `dim`、`tf.Conv2d`、`x86.repmovsb`、`ppc.eieio` 等），可以返回零个或多个结果，接收零个或多个操作数，具备 [属性集（Properties）](#properties) 存储空间、一个 [属性（Attribute）](#attributes) 字典，拥有零个或多个后继块，以及零个或多个内嵌的 [区域](#regions)。操作的通用打印形式会完整呈现所有这些元素，并通过函数类型指明结果与操作数的类型。

示例：

```mlir
// 一个产生两个结果的操作
// %result 的结果可以通过 <名称> `#` <序号> 语法访问
%result:2 = "foo_div"() : () -> (f32, i32)

// 美观形式：为每个结果定义独立名称
%foo, %bar = "foo_div"() : () -> (f32, i32)

// 调用名为 tf.scramble 的 TensorFlow 函数，传入两个输入，
// 并在 properties 中存储属性 "fruit"
%2 = "tf.scramble"(%result#0, %bar) <{fruit = "banana"}> : (f32, i32) -> f32

// 调用带有可丢弃属性的操作
%foo, %bar = "foo_div"() {some_attr = "value", other_attr = 42 : i64} : () -> (f32, i32)
```

除了上述基础语法外，各方言还可以注册已知操作，从而支持 **自定义汇编形式** 来解析和打印操作。下文列出的操作集中会同时展示两种形式。

### 内置操作（Builtin Operations）

[内置方言（builtin dialect）](Dialects/Builtin.md) 定义了少量通用操作，可被所有 MLIR 方言广泛使用——例如简化方言间/方言内转换的通用类型转换操作。该方言还定义了顶层的 `module` 操作，作为常用的 IR 容器。

## 块（Blocks）

语法：

```
block           ::= block-label operation+
block-label     ::= block-id block-arg-list? `:`
block-id        ::= caret-id
caret-id        ::= `^` suffix-id
value-id-and-type ::= value-id `:` type

// 非空名称与类型列表
value-id-and-type-list ::= value-id-and-type (`,` value-id-and-type)*

block-arg-list ::= `(` value-id-and-type-list? `)`
```

**块（Block）** 是操作的有序列表。在 [SSACFG 区域](#control-flow-and-ssacfg-regions) 中，每个块对应编译器中的 [基本块（Basic Block）](https://en.wikipedia.org/wiki/Basic_block)：块内的指令按顺序执行，终结符操作（terminator）实现基本块之间的控制流分支。

块中的最后一个操作必须是 [终结符操作](#control-flow-and-ssacfg-regions)。仅包含单个块的区域可以通过为外层操作添加 `NoTerminator` 特质来豁免该要求。顶层的 `ModuleOp` 就是这类操作的例子：它定义了该特质，其块主体没有终结符。

MLIR 中的块可以接收块参数列表，语法形式与函数参数类似。块参数绑定的值由具体操作的语义决定。区域入口块的块参数同时也是区域的参数，其绑定的值由外层操作的语义决定；其他块的块参数则由指向该块的终结符操作（如分支指令）的语义决定。在具备 [控制流](#control-flow-and-ssacfg-regions) 的区域中，MLIR 利用这一结构隐式表示控制流相关值的传递，避免了传统 SSA 表示中 PHI 节点的复杂细节。需要注意的是，与控制流无关的值可以直接引用，无需通过块参数传递。

以下是一个展示分支、返回和块参数的简单函数示例：

```mlir
func.func @simple(i64, i1) -> i64 {
^bb0(%a: i64, %cond: i1): // 被 ^bb0 支配的代码可以引用 %a
  cf.cond_br %cond, ^bb1, ^bb2

^bb1:
  cf.br ^bb3(%a: i64)    // 分支将 %a 作为参数传递

^bb2:
  %b = arith.addi %a, %a : i64
  cf.br ^bb3(%b: i64)    // 分支将 %b 作为参数传递

// ^bb3 接收一个名为 %c 的参数，来自前驱块
// 然后将 %c 和 %a 一起传给 bb4。%a 直接来自其定义操作，
// 不需要通过 ^bb3 的参数传递
^bb3(%c: i64):
  cf.br ^bb4(%c, %a : i64, i64)

^bb4(%d : i64, %e : i64):
  %0 = arith.addi %d, %e : i64
  return %0 : i64   // return 也是一种终结符
}
```

**背景说明**：与“PHI 节点即操作”的传统 SSA IR（如 LLVM）相比，“块参数”的表示方式消除了 IR 中的大量特殊情况。例如，SSA 的 [并行复制语义](https://ieeexplore.ieee.org/document/4907656) 在这种设计下一目了然；函数参数也不再是特殊情况，而是成为了入口块的参数（更多设计原理参见 [块参数 vs PHI 节点](Rationale/Rationale.md/#block-arguments-vs-phi-nodes)）。此外，块是无法用操作来表示的基础概念——因为操作内定义的值无法在操作外部访问。

## 区域（Regions）

### 定义（Definition）

区域是 MLIR [块](#blocks) 的有序列表。区域内部的语义并非由 IR 强制规定，而是由包含该区域的外层操作定义。MLIR 目前定义了两类区域：[SSACFG 区域](#control-flow-and-ssacfg-regions)（描述块之间的控制流）和 [图区域（Graph regions）](#graph-regions)（不要求块之间存在控制流）。操作内部的区域类型通过 [RegionKindInterface](Interfaces.md/#regionkindinterfaces) 来描述。

区域本身没有名称或地址，只有区域内的块才有。区域必须包含在操作内部，不具备类型或属性。区域中的第一个块是特殊的“入口块（entry block）”。入口块的参数同时也是区域自身的参数。入口块不能被其他块列为后继块。区域的语法如下：

```
region      ::= `{` entry-block? block* `}`
entry-block ::= operation+
```

函数体就是区域的一个典型例子：它由块构成的控制流图（CFG）组成，并且具备其他类型区域可能没有的额外语义约束。例如，在函数体中，块终结符要么跳转到其他块，要么从函数返回，且 `return` 的参数类型必须与函数签名的结果类型一致；同理，函数参数必须与区域参数的类型和数量匹配。一般来说，包含区域的操作可以任意定义这些对应关系。

**入口块** 是位于区域开头、不带标签也不带参数的块。它支持“用区域开启新作用域”这一常见模式。

### 值作用域（Value Scoping）

区域为程序提供了层级化封装：终结符操作无法引用（即跳转到）不在同一区域内的块。同理，区域也为值的可见性提供了自然的作用域：区域内定义的值不会逃逸到外层区域（如果存在外层区域）。默认情况下，只要外层操作的操作数可以合法引用某个值，区域内部的操作就可以引用该外部值；但这一行为可以通过特质（例如 [OpTrait::IsolatedFromAbove](Traits/#isolatedfromabove)）或自定义验证器加以限制。

示例：

```mlir
  "any_op"(%a) ({ // 如果 %a 在外层区域的作用域内...
     // 那么它在这里也处于作用域内
    %new_value = "another_op"(%a) : (i64) -> (i64)
  }) : (i64) -> (i64)
```

MLIR 定义了通用的“层级支配性”概念，跨层级地判定一个值是否“在作用域内”、是否可被某个操作使用。同一区域内，值能否被另一个操作使用由区域类型决定。如果一个操作的父节点位于同一区域内，那么该操作可以使用某个值当且仅当它的父节点可以使用该值。区域参数定义的值始终可以被区域内任意深度嵌套的操作使用。区域内定义的值永远不能在区域外使用。

### 控制流与 SSACFG 区域（Control Flow and SSACFG Regions）

在 MLIR 中，区域的控制流语义由 [RegionKind::SSACFG](Interfaces.md/#regionkindinterfaces) 标记。通俗来说，这类区域支持“操作按顺序执行”的语义：操作执行前，其操作数具备确定的值；操作执行后，操作数的值保持不变，操作结果也具备确定的值。块内的操作依次执行，直到遇到块末尾的终结符操作——此时控制流将转移，执行其他位置的操作。下一条执行指令的选择过程就是“控制流传递”。

一般而言，当控制流传递到某个操作时，MLIR 并不限制控制流何时进入或退出该操作包含的区域。但当控制流进入一个区域时，总是从区域的第一个块（即 **入口块**）开始。每个块末尾的终结符操作通过显式指定后继块来表达控制流。控制流只能转移到指定的后继块之一（如 `branch` 操作），或者返回到外层操作（如 `return` 操作）。没有后继块的终结符操作只能将控制流返回给外层操作。在这些约束之内，终结符操作的具体语义由所属方言的具体操作决定。（除入口块外）未被任何终结符列为后继的块被定义为不可达块，可以在不影响外层操作语义的前提下移除。

尽管控制流总是通过入口块进入区域，但可以通过任意带有合适终结符的块退出区域。标准方言利用这一特性定义了具备“单入口多出口（SEME）”区域的操作：控制流可以流经区域内的不同块，并通过任意带有 `return` 操作的块退出。这种行为与大多数编程语言中的函数体类似。此外，控制流也可能无法到达块或区域的末尾——例如函数调用永不返回的情况。

示例：

```mlir
func.func @accelerator_compute(i64, i1) -> i64 { // 一个 SSACFG 区域
^bb0(%a: i64, %cond: i1): // 被 ^bb0 支配的代码可以引用 %a
  cf.cond_br %cond, ^bb1, ^bb2

^bb1:
  // 这里定义的 %value 不支配 ^bb2
  %value = "op.convert"(%a) : (i64) -> i64
  cf.br ^bb3(%a: i64)    // 分支将 %a 作为参数传递

^bb2:
  accelerator.launch() { // 一个 SSACFG 区域
    ^bb0:
      // "accelerator.launch" 内部的区域代码可以引用 %a，但不能引用 %value
      %new_value = "accelerator.do_something"(%a) : (i64) -> ()
  }
  // %new_value 不能在区域外被引用

^bb3:
  ...
}
```

#### 多区域操作（Operations with Multiple Regions）

包含多个区域的操作同样完全决定了这些区域的语义。具体来说，当控制流传递到某个操作时，操作可以将控制流转到其包含的任意区域。当控制流从某个区域退出并返回外层操作时，外层操作可以将控制流传递到同一操作内的任意其他区域。操作也可以将控制流同时传递到多个内嵌区域。此外，操作还可以将控制流传递到其他操作定义的区域——例如调用操作会跳转到被调用函数对应的区域。这种控制传递通常与外层区域内基本块之间的控制流传递相互独立。

#### 闭包（Closure）

借助区域可以定义创建闭包的操作——例如将区域体“装箱”为操作产出的一个值。具体语义由操作自行定义。需要注意的是，如果某个操作会触发区域的异步执行，那么调用该操作的一方负责等待区域执行完毕，以保证所有直接引用的值保持存活。

### 图区域（Graph Regions）

在 MLIR 中，具备图状语义的区域由 [RegionKind::Graph](Interfaces.md/#regionkindinterfaces) 标记。图区域适用于无控制流的并发语义，或是对通用有向图数据结构建模。当值之间存在耦合的循环依赖、且依赖关系没有天然顺序时，适合用图区域表示。例如，图区域中的操作可以表示独立的控制线程，而值表示数据流。与 MLIR 的通用原则一致，区域的具体语义完全由其外层操作决定。图区域只能包含单个基本块（即入口块）。

**设计原理**：尽管没有特殊的语义原因，但目前图区域被限定为只能包含单个基本块。加入这一限制是为了更方便地稳定 Pass 基础设施，以及让处理图区域的常用 Pass 能正确处理反馈环。未来如果出现需要多块图区域的场景，可能会放开这一限制。

在图区域中，MLIR 操作天然对应图的节点，而每个 MLIR 值对应连接单个源节点与多个目的节点的多边（multi-edge）。区域内由操作结果定义的所有值都在区域作用域内，可被区域内任意其他操作访问。在图区域中，块内操作的顺序与区域内块的顺序都不具备语义意义，非终结符操作可以被自由重排（例如通过规范化 Pass）。其他类型的图（如多源多目的节点的图）也可以通过将图边表示为 MLIR 操作来实现。

注意，循环既可以出现在图区域的单个块内，也可以出现在基本块之间。

```mlir
"test.graph_region"() ({ // 一个图区域
  %1 = "op1"(%1, %3) : (i32, i32) -> (i32)  // 合法：此处可以使用 %1、%3
  %2 = "test.ssacfg_region"() ({
     %5 = "op2"(%1, %2, %3, %4) : (i32, i32, i32, i32) -> (i32) // 合法：%1、%2、%3、%4 都定义在外层区域
  }) : () -> (i32)
  %3 = "op2"(%1, %4) : (i32, i32) -> (i32)  // 合法：此处可以使用 %4
  %4 = "op3"(%1) : (i32) -> (i32)
}) : () -> ()
```

### 参数与结果（Arguments and Results）

区域第一个块的参数被视为区域自身的参数。这些参数的来源由父操作的语义定义，可能对应操作自身使用的部分值。

区域会产出一个（可能为空的）值列表。区域结果与操作结果之间的关系由操作语义定义。

## 类型系统（Type System）

MLIR 中的每个值都具备由类型系统定义的类型。MLIR 采用开放类型系统（即不存在固定的类型清单），类型可以具备应用特定的语义。MLIR 方言可以定义任意数量的类型，对其表示的抽象层次没有限制。

```
type ::= type-alias | dialect-type | builtin-type

type-list-no-parens ::=  type (`,` type)*
type-list-parens ::= `(` `)`
                   | `(` type-list-no-parens `)`

// 引用指定类型值的常用写法
ssa-use-and-type ::= ssa-use `:` type
ssa-use ::= value-use

// 非空名称与类型列表
ssa-use-and-type-list ::= ssa-use-and-type (`,` ssa-use-and-type)*

function-type ::= (type | type-list-parens) `->` (type | type-list-parens)
```

### 类型别名（Type Aliases）

```
type-alias-def ::= `!` alias-name `=` type
type-alias ::= `!` alias-name
```

MLIR 支持为类型定义命名别名。类型别名是一个标识符，可以代替其所定义的类型使用。别名 **必须** 在使用前定义。别名名称不能包含 `.`，因为带 `.` 的名称保留给 [方言类型](#dialect-types) 使用。

示例：

```mlir
!avx_m128 = vector<4 x f32>

// 使用原始类型
"foo"(%x) : vector<4 x f32> -> ()

// 使用类型别名
"foo"(%x) : !avx_m128 -> ()
```

### 方言类型（Dialect Types）

与操作类似，方言也可以对类型系统进行自定义扩展。

```
dialect-namespace ::= bare-id

dialect-type ::= `!` (opaque-dialect-type | pretty-dialect-type)
opaque-dialect-type ::= dialect-namespace dialect-type-body
pretty-dialect-type ::= dialect-namespace `.` pretty-dialect-type-lead-ident
                                              dialect-type-body?
pretty-dialect-type-lead-ident ::= `[A-Za-z][A-Za-z0-9._]*`

dialect-type-body ::= `<` dialect-type-contents+ `>`
dialect-type-contents ::= dialect-type-body
                            | `(` dialect-type-contents+ `)`
                            | `[` dialect-type-contents+ `]`
                            | `{` dialect-type-contents+ `}`
                            | [^\[<({\]>)}\0]+
```

方言类型通常以不透明形式指定：类型的内容定义在由方言命名空间与 `<>` 包裹的主体中。请看以下示例：

```mlir
// TensorFlow 字符串类型
!tf<string>

// 带有复杂组件的类型
!foo<something<abcd>>

// 更复杂的类型示例
!foo<"a123^^^" + bar>
```

足够简洁的方言类型可以使用更美观的格式，将部分语法展开为等价但更轻量的形式：

```mlir
// TensorFlow 字符串类型
!tf.string

// 带有复杂组件的类型
!foo.something<abcd>
```

参见 [此处](DefiningDialects/AttributesAndTypes.md) 了解如何定义方言类型。

### 内置类型（Builtin Types）

[内置方言](Dialects/Builtin.md) 定义了一组可被所有其他方言直接使用的类型，涵盖基础整数类型、浮点类型、函数类型等多种类别。

## 属性集（Properties）

属性集（Properties）是直接存储在 Operation 类上的额外数据成员，用于存储 [固有属性（inherent attributes）](#attributes) 及其他任意数据。数据的语义由具体操作决定，可通过 [接口](Interfaces.md) 的访问器及其他方法暴露。属性集始终可以序列化为 Attribute，以便进行通用打印。

## 属性（Attributes）

语法：

```
attribute-entry ::= (bare-id | string-literal) `=` attribute-value
attribute-value ::= attribute-alias | dialect-attribute | builtin-attribute
```

属性（Attribute）是在操作上指定常量数据的机制，用于那些绝不允许使用变量的位置——例如 [`cmpi` 操作](Dialects/ArithOps.md/#arithcmpi-arithcmpiop) 的比较谓词。每个操作都拥有一个属性字典，将一组属性名映射到属性值。MLIR 内置方言开箱即用地提供了丰富的 [内置属性值](#builtin-attribute-values)（如数组、字典、字符串等）。此外，各方言也可以定义自己的 [方言属性值](#dialect-attribute-values)。

对于尚未采用属性集（Properties）的方言，操作上的顶层属性字典具备特殊语义。根据字典键是否带有方言前缀，属性条目分为两类：

- **固有属性（inherent attributes）**：操作语义定义本身固有的属性。操作自身负责校验这些属性的合法性。例如 `arith.cmpi` 操作的 `predicate` 属性。这类属性的名称不能以方言前缀开头。
- **可丢弃属性（discardable attributes）**：语义由操作外部定义，但必须与操作语义兼容。这类属性的名称必须以方言前缀开头，由对应前缀的方言负责校验。例如 `gpu.container_module` 属性。

注意，属性值本身可以是字典属性，但只有操作上的顶层字典属性才适用上述分类规则。

当操作采用属性集（Properties）机制后，只有可丢弃属性存储在顶层字典中，固有属性则存储在属性集存储空间里。

### 属性值别名（Attribute Value Aliases）

```
attribute-alias-def ::= `#` alias-name `=` attribute-value
attribute-alias ::= `#` alias-name
```

MLIR 支持为属性值定义命名别名。属性别名是一个标识符，可以代替其所定义的属性值使用。别名 **必须** 在使用前定义。别名名称不能包含 `.`，因为带 `.` 的名称保留给 [方言属性值](#dialect-attribute-values) 使用。

示例：

```mlir
#map = affine_map<(d0) -> (d0 + 10)>

// 使用原始属性
%b = affine.apply affine_map<(d0) -> (d0 + 10)> (%a)

// 使用属性别名
%b = affine.apply #map(%a)
```

### 方言属性值（Dialect Attribute Values）

与操作类似，方言也可以定义自定义的属性值。

```
dialect-namespace ::= bare-id

dialect-attribute ::= `#` (opaque-dialect-attribute | pretty-dialect-attribute)
opaque-dialect-attribute ::= dialect-namespace dialect-attribute-body
pretty-dialect-attribute ::= dialect-namespace `.` pretty-dialect-attribute-lead-ident
                                              dialect-attribute-body?
pretty-dialect-attribute-lead-ident ::= `[A-Za-z][A-Za-z0-9._]*`

dialect-attribute-body ::= `<` dialect-attribute-contents+ `>`
dialect-attribute-contents ::= dialect-attribute-body
                            | `(` dialect-attribute-contents+ `)`
                            | `[` dialect-attribute-contents+ `]`
                            | `{` dialect-attribute-contents+ `}`
                            | [^\[<({\]>)}\0]+
```

方言属性通常以不透明形式指定：属性的内容定义在由方言命名空间与 `<>` 包裹的主体中。请看以下示例：

```mlir
// 字符串属性
#foo<string<"">>

// 复杂属性
#foo<"a123^^^" + bar>
```

足够简洁的方言属性可以使用更美观的格式，将部分语法展开为等价但更轻量的形式：

```mlir
// 字符串属性
#foo.string<"">
```

参见 [此处](DefiningDialects/AttributesAndTypes.md) 了解如何定义方言属性值。

### 内置属性值（Builtin Attribute Values）

[内置方言](Dialects/Builtin.md) 定义了一组可被所有其他方言直接使用的属性值，涵盖基础整数与浮点值、属性字典、稠密多维数组等多种类型。

### IR 版本控制（IR Versioning）

方言可以通过 `BytecodeDialectInterface` 选择启用版本控制机制。该接口为方言提供了少量钩子，用于管理编码在字节码文件中的版本号。版本号采用惰性加载方式，可在解析输入 IR 时获取版本信息，并让每个带有版本信息的方言有机会在解析完成后通过 `upgradeFromVersion` 方法执行 IR 升级。自定义属性与类型的编码也可以通过 `readAttribute` 和 `readType` 方法，根据方言版本进行升级。

对于方言可以编码哪些信息来实现版本控制，MLIR 不作限制。目前，版本控制仅支持字节码格式。
