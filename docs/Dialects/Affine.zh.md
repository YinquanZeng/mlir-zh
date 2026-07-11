# 'affine' 方言（Dialect）
本方言为仿射运算与程序分析提供一套强大的抽象体系。

[TOC]

## 多面体结构（Polyhedral Structures）
MLIR 采用多面体编译领域的技术，使依赖分析、循环变换高效且可靠。本节介绍全文反复用到的核心概念。

### 维度（Dimensions）与符号（Symbols）
维度、符号是多面体结构中仅有的两类标识符，类型固定为 [`index`](Builtin.md/#indextype)。
维度写在圆括号 `()` 内声明，符号写在方括号 `[]` 内声明。

示例：
```mlir
// 二维映射到三维的仿射映射
// d0/d1 是维度，s0 是符号
#affine_map2to3 = affine_map<(d0, d1)[s0] -> (d0, d1 + s0, d1 - s0)>
```

维度标识符对应底层载体的维度（映射、集合，具象为循环嵌套、张量）；例如三层循环嵌套会对应三个维度标识符。
符号标识符代表一段代码区域内可视为常量的未知量。

MLIR 各类运算会将 SSA 值绑定到维度或符号，同样用圆括号/方括号区分二者。

语法：
```
// 传给维度标识符的 SSA 值列表
dim-use-list ::= `(` ssa-use-list? `)`

// 用于绑定符号的 SSA 值列表
symbol-use-list ::= `[` ssa-use-list? `]`

// 绝大多数绑定 SSA 值的结构会同时声明维度与符号
dim-and-symbol-use-list ::= dim-use-list symbol-use-list?
```

绑定给维度、符号的 SSA 值类型必须是 `index`。

示例：
```mlir
#affine_map2to3 = affine_map<(d0, d1)[s0] -> (d0, d1 + s0, d1 - s0)>
// 将 %N 绑定为 affine_map2to3 中的符号 s0
%x = memref.alloc()[%N] : memref<40x50xf32, #affine_map2to3>
```

### 维度与符号的绑定约束
affine 方言对维度、符号标识符施加约束，以此支撑强大的分析与变换。
SSA 值若要绑定为**符号标识符**，必须满足以下任一条件：
1.  带有 `AffineScope` 特征运算的区域参数（例如 `FuncOp`）；
2.  定义在 `AffineScope` 运算顶层的值（直接被该运算包裹）；
3.  支配当前使用点所在 `AffineScope` 的值；
4.  `arith.constant` 常量运算的结果；
5.  无副作用 `Pure` 运算的结果，且其所有操作数均为合法符号；
6.  [`memref.dim`](MemRef.md/#memrefdim-mlirmemrefdimop) 运算结果：
    - 操作数 memref 是 `AffineScope` 的参数；
    - 或对应维度是静态值，或是已绑定合法符号的动态维度。

*注：若 SSA 值使用点不在任何带 `AffineScope` 特征的运算内部，则仅能使用规则 4~6。*

由规则 3 可知：符号的合法性与 SSA 值的使用位置强相关。
维度可绑定所有合法符号能绑定的值，额外还可绑定：
- 外层 [`affine.for`](#affinefor-affineaffineforop)、[`affine.parallel`](#affineparallel-affineaffineparallelop) 的循环迭代变量；
- [`affine.apply`](#affineapply-affineaffineapplyop) 运算结果（表达式内部可递归使用其他维度、符号）。

### 仿射表达式（Affine Expressions）
语法：
```
affine-expr ::= `(` affine-expr `)`
              | affine-expr `+` affine-expr
              | affine-expr `-` affine-expr
              | `-`? integer-literal `*` affine-expr
              | affine-expr `ceildiv` integer-literal
              | affine-expr `floordiv` integer-literal
              | affine-expr `mod` integer-literal
              | `-`affine-expr
              | bare-id
              | `-`? integer-literal

multi-dim-affine-expr ::= `(` `)`
                        | `(` affine-expr (`,` affine-expr)* `)`
```

- `ceildiv`：向上取整除法，结果为大于等于商的最小整数；
- `floordiv`：向下取整除法，结果为小于等于商的最大整数；
- `mod`：取模运算，第二个操作数恒为正，因此结果永远非负；
- `ceildiv`/`floordiv`/`mod` 的整型字面量操作数必须为正数；
- `bare-id`：标识符，类型一定是 [`index`](Builtin.md/#indextype)。

**运算符优先级（从高到低）**
1. 括号；2. 一元负号；3. 取模、乘法、向下取整除、向上取整除；4. 加减。
所有运算符均为左结合。

**多维仿射表达式**：圆括号包裹、逗号分隔的一组一维仿射表达式。

**背景概念**
非正式定义：仿射函数 = 线性函数 + 常数。
严格数学定义：函数 $f$ 输入向量 $\vec{v} \in \mathbb{Z}^n$，若可写作 $f(\vec{v}) = M \vec{v} + \vec{c}$，则称 $f$ 为多维仿射函数。其中 $M$ 是整数常数矩阵 $\mathbb{Z}^{m \times n}$，$\vec{c}$ 是整数常数向量；$m$ 为函数输出维度。

MLIR 拓展了仿射函数定义，允许对正整数常量做 `floordiv`/`ceildiv`/`mod`。多面体编译领域将这类拓展形式称为**拟仿射函数（quasi-affine functions）**。MLIR 用 `affine map` 指代这类多维拟仿射函数。

示例：
$(i+j+1, j)$、$(i \mod 2, j+i)$、$(j, i/4, i \mod 4)$、$(2i+1, j)$ 是关于 $(i,j)$ 的二维仿射函数；
$(i \cdot j, i^2)$、$(i \mod j, i/j)$ 不属于仿射函数。

### 仿射映射（Affine Maps）
语法：
```
affine-map-inline
   ::= dim-and-symbol-value-lists `->` multi-dim-affine-expr
```

维度、符号列表内标识符必须唯一，且是多维仿射表达式中仅能出现的标识符。
映射中带有符号称为**符号仿射映射（symbolic affine map）**，无符号称为**无符号仿射映射（non-symbolic affine map）**。

**背景概念**
仿射映射是数学函数：输入一组维度索引与符号，输出一组结果，中间用仿射表达式组合输入。
区分维度与符号的原因：
- 维度：调用映射时传入（例如通过 `affine.apply`）；
- 符号：映射定义时绑定（例如创建 memref 时指定内存[布局映射](Builtin.md/#layout)）。

仿射映射是 MLIR 各类核心结构的基础。严格的格式约束让映射可支撑强大的分析、变换，同时对常用运算保持闭包性质。

#### 具名仿射映射
语法：
```
affine-map-id ::= `#` suffix-id

// 仿射映射定义写在文件头部
affine-map-def    ::= affine-map-id `=` affine-map-inline
module-header-def ::= affine-map-def

// 使用时可内嵌书写，或引用已定义名称
affine-map ::= affine-map-id | affine-map-inline
```

仿射映射可在使用点内嵌定义，也可提取到文件头部命名，后续通过名称复用。

示例：
```mlir
// 外部定义仿射映射并复用
#affine_map42 = affine_map<(d0, d1)[s0] -> (d0, d0 + d1 + s0 floordiv 2)>

// alloc 运算引用映射，将 SSA 值 %N 绑定为符号 s0
%a = memref.alloc()[%N] : memref<4x4xf32, #affine_map42>

// 等价写法：直接内嵌仿射映射
%b = memref.alloc()[%N] : memref<4x4xf32, affine_map<(d0, d1)[s0] -> (d0, d0 + d1 + s0 floordiv 2)>>
```

### 半仿射映射（Semi-affine maps）
半仿射映射是仿射映射的拓展：允许**符号标识符**参与乘法、`floordiv`、`ceildiv`、`mod`。因此半仿射映射是仿射映射的超集。

半仿射表达式语法：
```
semi-affine-expr ::= `(` semi-affine-expr `)`
                   | semi-affine-expr `+` semi-affine-expr
                   | semi-affine-expr `-` semi-affine-expr
                   | symbol-or-const `*` semi-affine-expr
                   | semi-affine-expr `ceildiv` symbol-or-const
                   | semi-affine-expr `floordiv` symbol-or-const
                   | semi-affine-expr `mod` symbol-or-const
                   | bare-id
                   | `-`? integer-literal

symbol-or-const ::= `-`? integer-literal | symbol-id

multi-dim-semi-affine-expr ::= `(` semi-affine-expr (`,` semi-affine-expr)* `)`
```

运算符优先级、结合性与[仿射表达式](#affine-expressions)完全一致。

半仿射映射语法：
```
semi-affine-map-inline
   ::= dim-and-symbol-value-lists `->` multi-dim-semi-affine-expr
```

半仿射映射支持内嵌定义，或提取到文件头部命名复用。
```
semi-affine-map-id ::= `#` suffix-id

// 半仿射映射定义写在文件头部
semi-affine-map-def ::= semi-affine-map-id `=` semi-affine-map-inline
module-header-def ::= semi-affine-map-def

// 使用可内嵌或引用名称
semi-affine-map ::= semi-affine-map-id | semi-affine-map-inline
```

### 整数集合（Integer Sets）
整数集合是一组仿射约束的合取式，约束作用于一组标识符。标识符分为两类：集合维度标识符、集合符号标识符；集合以符号为参数。
语法区分：维度列表写圆括号，符号列表写方括号。

仿射约束语法：
```
affine-constraint ::= affine-expr `>=` `affine-expr`
                    | affine-expr `<=` `affine-expr`
                    | affine-expr `==` `affine-expr`
affine-constraint-conjunction ::= affine-constraint (`,` affine-constraint)*
```

整数集合可内嵌定义，或提取到文件头部命名复用。
```
integer-set-id ::= `#` suffix-id

integer-set-inline
   ::= dim-and-symbol-value-lists `:` '(' affine-constraint-conjunction? ')'

// 集合声明写在文件头部
integer-set-decl ::= integer-set-id `=` integer-set-inline

// 使用可内嵌或引用名称
integer-set ::= integer-set-id | integer-set-inline
```

集合维度数 = 维度列表中标识符数量。约束表达式仅能使用集合的维度、符号标识符。无约束集合代表所有维度无边界。

示例：
```mlir
// 二维整数集合，带两个符号参数
#set42 = affine_set<(d0, d1)[s0, s1]
   : (d0 >= 0, -d0 + s0 - 1 >= 0, d1 >= 0, -d1 + s1 - 1 >= 0)>

// 在 Region 内使用
affine.if #set42(%i, %j)[%M, %N] {
  ...
}
```
`d0`、`d1` 是集合维度标识符；`s0`、`s1` 是符号标识符。

## 运算（Operations）
[include "Dialects/AffineOps.md"]

### `affine.dma_start`（mlir::AffineDmaStartOp）
语法：
```
operation ::= `affine.dma_start` ssa-use `[` multi-dim-affine-map-of-ssa-ids `]`, `[` multi-dim-affine-map-of-ssa-ids `]`, `[` multi-dim-affine-map-of-ssa-ids `]`, ssa-use `:` memref-type
```

`affine.dma_start` 启动**非阻塞 DMA**，完成源 memref 到目标 memref 的数据搬运。
源、目标 memref 维度可不同，但元素类型必须一致。

操作数依次为：
1. 源 memref + 源下标；
2. 目标 memref + 目标下标；
3. 同步标记 tag memref + tag 下标；
4. 传输元素总数 `num_elements`；
可选后缀参数：`stride`、`number_of_elements_per_stride`。

tag 位置供 `affine.dma_wait` 查询传输完成状态。
源、目标、tag 的下标约束与 `affine.load`/`affine.store` 完全一致：每个维度下标必须是循环迭代变量、符号构成的仿射表达式。

可选步长参数规则：要么两个都写，要么都省略；`num_elements` 必须是 `number_of_elements_per_stride` 的整数倍。
步长逻辑：在编号更小的内存空间中，每隔 `stride` 个元素搬运 `number_of_elements_per_stride` 个元素，直至凑够总数量。

示例 1：
从内存空间 0 的 `%src[%i+3, %j]` 搬运 256 个 f32，写入内存空间 1 的 `%dst[%k+7, %l]`：
```mlir
%num_elements = arith.constant 256
%idx = arith.constant 0 : index
%tag = memref.alloc() : memref<1xi32, 4>
affine.dma_start %src[%i + 3, %j], %dst[%k + 7, %l], %tag[%idx],
  %num_elements :
    memref<40x128xf32, 0>, memref<2x1024xf32, 1>, memref<1xi32, 2>
```

示例 2：带步长参数
```mlir
affine.dma_start %src[%i, %j], %dst[%k, %l], %tag[%idx], %num_elements,
  %stride, %num_elt_per_stride : ...
```

### `affine.dma_wait`（mlir::AffineDmaWaitOp）
语法：
```
operation ::= `affine.dma_wait` ssa-use `[` multi-dim-affine-map-of-ssa-ids `]`, ssa-use `:` memref-type
```

`affine.dma_wait` 阻塞等待，直到与 `%tag[%index]` 绑定的 DMA 传输完成。
`%tag` 是 memref，下标约束同 load/store：必须由循环迭代变量、符号构成仿射表达式。`%num_elements` 为对应 DMA 的总传输元素数。

示例：
```mlir
affine.dma_start %src[%i, %j], %dst[%k, %l], %tag[%index], %num_elements :
  memref<2048xf32, 0>, memref<256xf32, 1>, memref<1xi32, 2>
...
affine.dma_wait %tag[%index], %num_elements : memref<1xi32, 2>
```