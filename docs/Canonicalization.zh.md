# 操作规范化（Operation Canonicalization）

规范化（Canonicalization）是编译器 IR 设计的重要组成部分：它能够简化可靠编译器变换的实现，便于分析代码的优劣，还能推动针对特定层级 IR 设计目标的深入讨论。Dan Gohman 撰写了[一篇文章](https://sunfishcode.github.io/blog/2018/10/22/Canonicalization.html)探讨了这些问题；如果你不熟悉相关概念，值得一读。

大多数编译器都包含规范化 Pass，有时还会包含多种不同的规范化 Pass（例如 LLVM 中的 instcombine、dag combine 等）。由于 MLIR 是一种多层级 IR，我们可以提供一套统一的规范化基础设施，在其支持的各类 IR 中复用。本文档介绍了通用设计思路、执行的全局规范化规则，并设置了专门章节收录各 IR 专属规则以供参考。

[TOC]

## 通用设计

MLIR 包含一个统一的规范化 Pass，它会以贪心方式迭代应用所有已加载 Dialect 的规范化模式（canonicalization pattern）。规范化属于尽力而为的操作，不保证能将整个 IR 转换为标准形式。它会持续应用模式，直到达到不动点（fixpoint）或超出最大迭代/重写次数（由 Pass 选项指定）。这样设计出于效率考虑，同时也能避免有缺陷的模式导致无限循环。

规范化模式随操作本身一同注册，因此每个 Dialect 可以统一定义自身的操作集合与对应的规范化规则。

关于规范化模式，有以下几点核心原则：

*   规范化的目标是提升后续分析与优化的效率。因此，直接的性能提升并非规范化的必要条件。
*   Pass 流水线不应依赖规范化 Pass 保证正确性。即便移除所有规范化 Pass，流水线也应能正确运行。
*   模式的重复应用应当收敛。不稳定或循环的重写属于缺陷：它们会降低规范化 Pass 的可预测性与有效性（例如部分模式可能无法被应用），并阻碍 Pass 收敛。
*   当操作数存在重复时，通常应向值使用次数更少的操作形式规范化。因为部分模式仅在值仅有单个使用者时匹配。例如，将 `x + x` 规范化为 `x * 2` 通常是更优选择，因为它将 x 的使用次数减少了一次。
*   只要可能，完全消除操作始终是更优选择，例如通过折叠已知恒等式（如 `x + 0 = x`）。
*   运行开销高（即时间复杂度为 O(n)）或包含复杂代价模型的模式不属于规范化范畴：由于算法会迭代执行直到不动点，我们需要模式执行速度快（尤其是匹配阶段）。
*   规范化不应丢失原始操作的语义：始终能从变换后的 IR 中还原出原始信息。

## 什么是标准形式？

MLIR 中没有形式化定义的标准形式。事实上的标准形式会随着社区新增、移除或修改规范化模式与折叠器而持续演进。

规范化 Pass 被众多项目使用，但它不提供对单个模式或折叠规则的细粒度控制，因此对标准形式的修改可能引发争议。某个变换是否应当纳入标准形式需要具体问题具体分析，但社区公认的常见规范化操作包括：

* 恒等式/空操作消除。例如，将 `arith.addi(%x, %c0)` 折叠为 `%x`，或删除 `memref.copy(%x, %x)`。
* 标量常量折叠。例如，将 `arith.addi(%c1, %c2)` 折叠为 `%c3`。
* 逆操作折叠。例如，将 `arith.xori(arith.xori(%x, %a), %a)` 折叠为 `%x`。
* 未使用/冗余值消除。例如，移除 `scf.for` 操作中未使用的循环携带变量，或移除 `scf.if` 中冗余的结果（当两个分支返回相同值时）。
* 简单控制流简化。例如，内联 `scf.if %true` 的 then 分支体，并删除该 `scf.if` 操作。
* 同类型链式元数据/形状操作折叠。例如，将两次连续的 `linalg.transpose` 替换为单次 `linalg.transpose`。
* 动态类型到静态类型的精化，例如将常量尺寸折叠到塑形类型中。例如，将 `%v = tensor.empty(%c5) : tensor<?xf32>` 重写为 `%0 = tensor.empty() : tensor<5xf32>` 加上 `%v = tensor.cast %0 : tensor<5xf32> to tensor<?xf32>`。
* 类型转换传播/折叠，例如将类型转换下推到操作内部，或在能引入更多静态类型信息时消除转换。例如，将 `tensor.insert_slice(%src, tensor.cast(%dst))`（其中转换将 `tensor<5xf32>` 转为 `tensor<?xf32>`）重写为 `tensor.cast(tensor.insert_slice(%src, %dst))`。

> 注意：部分规范化操作在可能导致 IR 体积爆炸时不会被应用。（例如，当它们会生成“大”张量/向量属性时。）
>
> 注意：部分 Dialect 定义了多种 IR 形式，有时取决于后续的变换（[示例](https://mlir.llvm.org/docs/Rationale/RationaleLinalgDialect/#interchangeability-of-formsa-nameformsa)）。这些形式与 MLIR 的规范化机制无关。

## 全局应用规则

以下变换适用于所有层级的 IR：

*   消除无副作用且无使用者的操作。
*   常量折叠——例如 `(addi 1, 2)` 变为 `3`。常量折叠钩子由操作自身定义。
*   将可交换操作的常量操作数移至右侧——例如 `(addi 4, x)` 变为 `(addi x, 4)`。
*   `constant-like` 操作会被去重，并提升到第一个父屏障区域（barrier region）的入口基本块中。屏障区域指与上层隔离的区域（例如函数的入口块），或通过 `DialectFoldInterface` 的 `shouldMaterializeInto` 方法标记为屏障的区域。

## 定义规范化规则

有两种机制可用于定义规范化规则：通用的 `RewritePattern` 和 `fold` 方法。

### 使用 `RewritePattern` 进行规范化

该机制允许以 `RewritePattern` 集合的形式提供规范化规则，既可以用 C++ 命令式定义，也可以声明式地写为[声明式重写规则（Declarative Rewrite Rules）](DeclarativeRewrites.md)。模式重写基础设施支持表达多种类型的规范化操作。这类变换可以简单到将乘法替换为移位，也可以复杂到将条件分支替换为无条件分支。

在 [ODS](DefiningDialects/Operations.md) 中，操作可以设置 `hasCanonicalizer` 位或 `hasCanonicalizeMethod` 位，以自动生成 `getCanonicalizationPatterns` 方法的声明：

```tablegen
def MyOp : ... {
  // 为该操作定义一整套通用模式
  let hasCanonicalizer = 1;
}

def OtherOp : ... {
  // 单个 matchAndRewrite 风格的 RewritePattern 方法即可满足需求
  let hasCanonicalizeMethod = 1;
}
```

随后可在源文件中提供规范化模式的实现：

```cpp
void MyOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                       MLIRContext *context) {
  patterns.add<...>(...);
}

LogicalResult OtherOp::canonicalize(OtherOp op, PatternRewriter &rewriter) {
  // 在此编写模式与重写逻辑
  return failure();
}
```

有关定义操作重写的更多信息，请参见[快速入门指南](Tutorials/QuickstartRewrites.md)。

### 使用 `fold` 方法进行规范化

`fold` 机制是一种有意受限但功能强大的机制，可在编译器的众多位置执行规范化。例如，除了规范化 Pass 之外，`fold` 还会在[方言转换基础设施（Dialect Conversion）](DialectConversion.md)中用作合法化机制，也可以通过 `OpBuilder::createOrFold` 在任意位置直接调用。

`fold` 的限制在于：不允许创建新操作，且只能替换（不能删除）根操作。它支持就地修改操作，或返回一组已存在的值（或属性）来替换原操作。这保证了 `fold` 方法是纯粹的“局部”变换，无需模式重写器即可调用。

在 [ODS](DefiningDialects/Operations.md) 中，操作可以设置 `hasFolder` 位来生成 `fold` 方法的声明。根据操作的结构不同，该方法的形式也有所区别。

```tablegen
def MyOp : ... {
  let hasFolder = 1;
}
```

若操作仅有单个结果，将生成如下方法：

```cpp
/// 该钩子的实现仅允许对操作执行以下修改：
///
///  1. 不修改操作与 IR，返回 nullptr。
///  2. 就地修改操作，不改动 IR 其他部分，返回操作自身。
///  3. 返回一个已存在的值或属性以替代该操作。调用方会移除原操作并使用该结果。
///
OpFoldResult MyOp::fold(FoldAdaptor adaptor) {
  ...
}
```

否则将生成如下方法：

```cpp
/// 该钩子的实现仅允许对操作执行以下修改：
///
///  1. 不修改操作与 IR，返回 failure()。
///  2. 就地修改操作，不改动 IR 其他部分，返回 success()。
///  3. 返回一组已存在的值或属性以替代该操作。此时需填充 results 列表并返回 success()。
///     results 列表必须与操作的结果一一对应，不支持部分折叠。调用方会移除原操作并使用这些结果。
///
/// 注意：该机制无法用于移除无结果的操作。
LogicalResult MyOp::fold(FoldAdaptor adaptor,
                         SmallVectorImpl<OpFoldResult> &results) {
  ...
}
```

在上述方法中，都会传入一个 `FoldAdaptor` 对象，它为每个操作数提供了 getter，返回对应的常量属性。这些操作数是实现了 `ConstantLike` trait 的操作。若任一操作数非常量，则返回空的 `Attribute` 值。例如，若 MyOp 有三个操作数 [`a`, `b`, `c`]，但只有 `b` 是常量，则 `adaptor` 的 `getA()` 和 `getC()` 将返回空 Attribute，`getB()` 返回 b 的常量值。

上述代码中还用到了 `OpFoldResult`。该类表示折叠操作结果的可能形式：要么是 SSA `Value`，要么是 `Attribute`（对应常量结果）。若返回 SSA `Value`，则**必须**对应一个已存在的值。`fold` 方法不允许生成新的 `Value`。返回的 `Attribute` 值的形式没有特殊限制，但必须确保特定 `Type` 的 Attribute 表示形式保持一致。

当操作的 `fold` 钩子执行失败时，Dialect 可以通过实现 `DialectFoldInterface` 并重写 fold 钩子来提供兜底方案。

#### 从属性生成常量

当 `fold` 方法返回 `Attribute` 作为结果时，表示该结果是“常量”。该 `Attribute` 即为该值的常量表示。规范化 Pass 等 `fold` 方法的使用者会将这些 Attribute 具体化为 IR 中的常量操作。为支持这种具体化，操作所属的 Dialect 必须实现 `materializeConstant` 钩子。该钩子接收一个 `Attribute` 值（通常由 fold 返回），并生成一个“类常量（constant-like）”操作来表示该值。

在 [ODS](DefiningDialects/_index.md) 中，Dialect 可以设置 `hasConstantMaterializer` 位来生成 `materializeConstant` 方法的声明。

```tablegen
def MyDialect : ... {
  let hasConstantMaterializer = 1;
}
```

随后可在源文件中实现常量的具体化：

```cpp
/// 该钩子用于根据给定的属性值与目标结果类型，具体化单个常量操作。
/// 该方法应使用传入的 builder 创建操作，且不改变插入位置。
/// 生成的操作应当是类常量的。成功时应返回代表常量值的结果，失败时返回 nullptr。
Operation *MyDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                          Type type, Location loc) {
  ...
}
```

### 规范化实现选型：`fold` 方法 vs `RewriterPattern`

只要可以用 `fold` 方法实现的规范化，就应当优先使用 `fold`；否则再使用 `RewritePattern`。