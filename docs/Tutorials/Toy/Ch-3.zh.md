# 第 3 章：高层语言专属分析与变换

[TOC]

创建一个能紧密贴合输入语言语义的**方言（Dialect）**，可以让我们在 MLIR 中完成各类需要高层语言信息的分析、变换与优化——这类工作通常只能在语言的 AST 上执行。例如，`clang` 就拥有一套相当重量级的机制，用于实现 C++ 的模板实例化。

我们将编译器变换分为两类：**局部变换**与**全局变换**。本章将重点介绍如何利用 Toy 方言及其高层语义，实现一类在 LLVM 中难以完成的局部模式匹配变换。为此，我们将使用 MLIR 的 [通用 DAG 重写器](../../PatternRewriter.md)（Generic DAG Rewriter）。

实现模式匹配变换有两种方式：
1. 命令式：基于 C++ 手写模式匹配与重写逻辑
2. 声明式：基于规则的模式匹配与重写，采用表驱动的 [声明式重写规则](../../DeclarativeRewrites.md)（Declarative Rewrite Rule, DRR）

注意：使用 DRR 要求操作必须按照 [第 2 章](Ch-2.md) 介绍的 ODS 框架进行定义。

## 使用 C++ 风格模式匹配优化 Transpose

我们从一个简单的模式入手：消除连续两次相互抵消的转置操作，即 `transpose(transpose(X)) -> X`。对应的 Toy 示例如下：

```toy
def transpose_transpose(x) {
  return transpose(transpose(x));
}
```

它对应如下 IR：

```mlir
toy.func @transpose_transpose(%arg0: tensor<*xf64>) -> tensor<*xf64> {
  %0 = toy.transpose(%arg0 : tensor<*xf64>) to tensor<*xf64>
  %1 = toy.transpose(%0 : tensor<*xf64>) to tensor<*xf64>
  toy.return %1 : tensor<*xf64>
}
```

这个变换是非常典型的例子：在 Toy IR 上匹配它轻而易举，但对 LLVM 来说却相当困难。比如目前 Clang 无法优化掉临时数组，朴素转置的计算会被展开为两层循环：

```cpp
#define N 100
#define M 100

void sink(void *);
void double_transpose(int A[N][M]) {
  int B[M][N];
  for(int i = 0; i < N; ++i) {
    for(int j = 0; j < M; ++j) {
       B[j][i] = A[i][j];
    }
  }
  for(int i = 0; i < N; ++i) {
    for(int j = 0; j < M; ++j) {
       A[i][j] = B[j][i];
    }
  }
  sink(A);
}
```

如果采用 C++ 方式实现重写——在 IR 中匹配树形模式并替换为另一组操作，我们可以实现一个 `RewritePattern`，接入 MLIR 的 `Canonicalizer` Pass：

```cpp
/// 消除 transpose(transpose(x)) -> x
struct SimplifyRedundantTranspose : public mlir::OpRewritePattern<TransposeOp> {
  /// 注册该模式，匹配 IR 中所有的 toy.transpose 操作。
  /// benefit（收益值）由框架用来对模式排序，按收益从高到低依次执行。
  SimplifyRedundantTranspose(mlir::MLIRContext *context)
      : OpRewritePattern<TransposeOp>(context, /*benefit=*/1) {}

  /// 该方法尝试匹配模式并重写 IR。rewriter 参数负责协调整个重写流程，
  /// 我们通过它来对 IR 执行修改。
  llvm::LogicalResult
  matchAndRewrite(TransposeOp op,
                  mlir::PatternRewriter &rewriter) const override {
    // 获取当前转置操作的输入值
    mlir::Value transposeInput = op.getOperand();
    TransposeOp transposeInputOp = transposeInput.getDefiningOp<TransposeOp>();

    // 输入是否由另一个转置操作定义？若不是，则匹配失败
    if (!transposeInputOp)
      return failure();

    // 匹配到冗余转置，使用重写器完成替换
    rewriter.replaceOp(op, {transposeInputOp.getOperand()});
    return success();
  }
};
```

该重写器的实现在 `ToyCombine.cpp` 中。[规范化 Pass（Canonicalization Pass）](../../Canonicalization.md) 会以贪心、迭代的方式应用各个操作定义的变换。为了让规范化 Pass 执行我们新增的变换，我们需要设置 `hasCanonicalizer = 1`，并将模式注册到规范化框架中：

```cpp
// 注册我们的模式，供规范化框架进行重写
void TransposeOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.add<SimplifyRedundantTranspose>(context);
}
```

我们还需要修改主文件 `toyc.cpp`，搭建优化流水线。在 MLIR 中，优化通过 `PassManager` 执行，整体用法与 LLVM 类似：

```cpp
  mlir::PassManager pm(module->getName());
  pm.addNestedPass<mlir::toy::FuncOp>(mlir::createCanonicalizerPass());
```

最后，执行 `toyc-ch3 test/Examples/Toy/Ch3/transpose_transpose.toy -emit=mlir -opt`，即可观察模式的生效效果：

```mlir
toy.func @transpose_transpose(%arg0: tensor<*xf64>) -> tensor<*xf64> {
  %0 = toy.transpose(%arg0 : tensor<*xf64>) to tensor<*xf64>
  toy.return %arg0 : tensor<*xf64>
}
```

如预期所示，函数现在直接返回输入参数，跳过了一次转置。但还有一次转置没有被消除——这显然不够理想。

原因在于：我们的模式只把最后一次转置替换成了函数输入，却留下了已经不再被使用的转置操作。规范化器本身具备清理死操作的能力，但 MLIR 会保守地假设操作可能存在副作用，因此不会随意删除。我们可以通过给 `TransposeOp` 添加 `Pure` 特质（表示操作无副作用）来解决这个问题：

```tablegen
def TransposeOp : Toy_Op<"transpose", [Pure]> {...}
```

重新执行 `toyc-ch3 test/transpose_transpose.toy -emit=mlir -opt`：

```mlir
toy.func @transpose_transpose(%arg0: tensor<*xf64>) -> tensor<*xf64> {
  toy.return %arg0 : tensor<*xf64>
}
```

完美！所有 `transpose` 操作都被消除，代码达到最优状态。

下一节我们将使用 DRR，对 Reshape 操作进行模式匹配优化。

## 使用 DRR 优化 Reshape

声明式、基于规则的模式匹配与重写（DRR）是一种基于操作 DAG 的声明式重写框架，它以表格化语法描述重写规则：

```tablegen
class Pattern<
    dag sourcePattern, list<dag> resultPatterns,
    list<dag> additionalConstraints = [],
    dag benefitsAdded = (addBenefit 0)>;
```

和上面的冗余转置优化类似，冗余 reshape 优化用 DRR 可以写得非常简洁：

```tablegen
// Reshape(Reshape(x)) = Reshape(x)
def ReshapeReshapeOptPattern : Pat<(ReshapeOp(ReshapeOp $arg)),
                                   (ReshapeOp $arg)>;
```

每个 DRR 模式自动生成的对应 C++ 代码，可以在构建目录下的 `path/to/BUILD/tools/mlir/examples/toy/Ch3/ToyCombine.inc` 中找到。

DRR 还支持为变换添加参数约束——当变换的生效依赖于参数或结果的某些属性时使用。例如：当 reshape 的输入与输出形状完全相同时，该 reshape 是冗余的，可以直接消除。对应的规则如下：

```tablegen
def TypesAreIdentical : Constraint<CPred<"$0.getType() == $1.getType()">>;
def RedundantReshapeOptPattern : Pat<
  (ReshapeOp:$res $arg), (replaceWithValue $arg),
  [(TypesAreIdentical $res, $arg)]>;
```

部分优化需要对指令参数做额外的计算变换。这可以通过 `NativeCodeCall` 实现：它支持调用 C++ 辅助函数或内联 C++ 代码，完成更复杂的逻辑。

`FoldConstantReshape` 就是这类优化的典型：当 reshape 的输入是常量时，我们可以直接把常量重塑为目标形状，彻底消除 reshape 操作：

```tablegen
def ReshapeConstant : NativeCodeCall<"$0.reshape(($1.getType()).cast<ShapedType>())">;
def FoldConstantReshapeOptPattern : Pat<
  (ReshapeOp:$res (ConstantOp $arg)),
  (ConstantOp (ReshapeConstant $arg, $res))>;
```

我们用下面的 `trivial_reshape.toy` 程序演示这些 reshape 优化：

```toy
def main() {
  var a<2,1> = [1, 2];
  var b<2,1> = a;
  var c<2,1> = b;
  print(c);
}
```

它对应的初始 IR 如下：

```mlir
module {
  toy.func @main() {
    %0 = toy.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf64>
    %1 = toy.reshape(%0 : tensor<2xf64>) to tensor<2x1xf64>
    %2 = toy.reshape(%1 : tensor<2x1xf64>) to tensor<2x1xf64>
    %3 = toy.reshape(%2 : tensor<2x1xf64>) to tensor<2x1xf64>
    toy.print %3 : tensor<2x1xf64>
    toy.return
  }
}
```

执行 `toyc-ch3 test/Examples/Toy/Ch3/trivial_reshape.toy -emit=mlir -opt`，观察优化后的结果：

```mlir
module {
  toy.func @main() {
    %0 = toy.constant dense<[[1.000000e+00], [2.000000e+00]]> : tensor<2x1xf64>
    toy.print %0 : tensor<2x1xf64>
    toy.return
  }
}
```

如预期所示，经过规范化后，所有 reshape 操作都被消除。

关于声明式重写的更多细节，可以参考 [表驱动声明式重写规则（DRR）](../../DeclarativeRewrites.md)。

本章介绍了如何通过通用钩子使用核心变换。在 [下一章](Ch-4.md) 中，我们将介绍如何通过接口（Interface）使用扩展性更强的通用方案。
