# 第 5 章：面向优化的部分降级——下沉到更低层级方言

[TOC]

到了这一步，我们已经迫不及待要生成实际代码，让 Toy 语言真正运行起来。我们最终会用 LLVM 生成代码，但如果只展示 LLVM 的构建器接口未免有些乏味。因此本章将介绍如何通过**渐进式降级（progressive lowering）**实现转换——让多种方言在同一个函数中共存，逐步完成降级。

为了让过程更有价值，本章我们将复用 `Affine` 方言中已有的仿射变换优化能力。该方言专为程序中的计算密集型部分设计，能力范围有限：比如它不支持、也不应该支持 `toy.print` 这类内置操作。

因此我们的策略是：将 Toy 中计算密集的部分降级到 `Affine` 方言，而 `print` 的降级则留到[下一章](Ch-6.md)直接对接 `LLVM IR` 方言完成。

在本次降级过程中，我们会将 Toy 使用的 [TensorType（张量类型）](../../Dialects/Builtin.md/#rankedtensortype)，降级为通过仿射循环嵌套进行索引的 [MemRefType（内存引用类型）](../../Dialects/Builtin.md/#memreftype)。
- 张量（Tensor）是抽象的值类型数据序列，不对应任何具体内存；
- 而 MemRef 代表更低层级的缓冲区访问，是对一块内存区域的具体引用。

# 方言转换（Dialect Conversion）

MLIR 包含大量不同的方言，因此必须有一套统一的框架来实现方言之间的[转换](../../../getting_started/Glossary.md/#conversion)，这就是 `DialectConversion` 框架的作用。该框架可以将一组「非法」操作转换为一组「合法」操作。使用该框架需要提供两项核心要素（第三项可选）：

*   **转换目标（Conversion Target）**
    -   正式定义本次转换中哪些操作或方言是合法的。不合法的操作需要通过重写模式完成[合法化（legalization）](../../../getting_started/Glossary.md/#legalization)。

*   **重写模式集合（Rewrite Patterns）**
    -   一组[模式](../QuickstartRewrites.md)，用于将「非法」操作转换为零个或多个「合法」操作。

*   （可选）**类型转换器（Type Converter）**
    -   用于转换基本块参数的类型。本次降级我们暂时不需要用到它。

## 转换目标

我们的目标是：将 Toy 中计算密集的操作，转换为 `Affine`、`Arith`、`Func` 和 `MemRef` 方言的操作组合，以便后续优化。首先定义转换目标：

```cpp
void ToyToAffineLoweringPass::runOnOperation() {
  // 第一步定义转换目标，它规定了本次降级的最终合法范围。
  mlir::ConversionTarget target(getContext());

  // 指定本次降级允许使用的合法方言：Affine、Arith、Func 和 MemRef。
  target.addLegalDialect<affine::AffineDialect, arith::ArithDialect,
                         func::FuncDialect, memref::MemRefDialect>();

  // 将 Toy 方言标记为非法，确保所有 Toy 操作都必须被转换，否则转换失败。
  // 由于我们要做的是部分降级，需要把不需要降级的 toy.print 显式标记为合法。
  // 注意：toy.print 的操作数仍需要被更新（因为我们从 TensorType 转为 MemRefType），
  // 因此只有当它的操作数全部合法时，才将其视为合法操作。
  target.addIllegalDialect<ToyDialect>();
  target.addDynamicallyLegalOp<toy::PrintOp>([](toy::PrintOp op) {
    return llvm::none_of(op->getOperandTypes(), llvm::IsaPred<TensorType>);
  });
  ...
}
```

上面我们先把 Toy 方言设为非法，再把 print 操作设为合法，反过来写也可以。**单个操作的规则优先级始终高于方言级别的规则**，因此顺序不影响最终结果。详见 `ConversionTarget::getOpInfo` 的文档。

## 转换模式

定义好转换目标后，我们就可以定义「非法」操作到「合法」操作的转换规则。
与[第 3 章](Ch-3.md)介绍的规范化框架类似，[`DialectConversion` 框架](../../DialectConversion.md)使用一类特殊的 `ConversionPattern` 执行转换逻辑。

`ConversionPattern` 和传统 `RewritePattern` 的区别在于：它额外接收一个 `operands`（或称 `adaptor`）参数，里面存放的是已经被重映射/替换后的操作数。这在处理类型转换时非常有用——模式匹配的是旧类型的操作，但实际计算时使用的是新类型的值。

在本次降级中，这一特性正好适配从当前使用的 [TensorType](../../Dialects/Builtin.md/#rankedtensortype) 到 [MemRefType](../../Dialects/Builtin.md/#memreftype) 的转换。我们来看 `toy.transpose` 操作的降级代码片段：

```cpp
/// 将 toy.transpose 操作降级为仿射循环嵌套。
struct TransposeOpLowering : public OpConversionPattern<toy::TransposeOp> {
  using OpConversionPattern<toy::TransposeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(toy::TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto loc = op->getLoc();
    lowerOpToLoops(op, rewriter,
                   [&](OpBuilder &builder, ValueRange loopIvs) {
                     Value input = adaptor.getInput();

                     // 通过逆序索引读取输入，实现元素转置。
                     SmallVector<Value, 2> reverseIvs(llvm::reverse(loopIvs));
                     return affine::AffineLoadOp::create(builder, loc, input,
                                                         reverseIvs);
                   });
    return success();
  }
};
```

接下来我们准备降级过程中使用的模式列表：

```cpp
void ToyToAffineLoweringPass::runOnOperation() {
  ...

  // 转换目标定义完成后，只需提供用于降级 Toy 操作的模式集合即可。
  mlir::RewritePatternSet patterns(&getContext());
  patterns.add<..., TransposeOpLowering>(&getContext());

  ...
```

## 部分降级

模式定义完成后，就可以执行实际的降级了。`DialectConversion` 框架提供了多种降级模式，由于我们暂时不转换 `toy.print`，因此采用**部分降级（partial lowering）**模式。

```cpp
void ToyToAffineLoweringPass::runOnOperation() {
  ...

  // 目标和重写模式都准备好后，就可以执行转换了。
  // 如果有任何「非法」操作未被成功转换，转换会返回失败。
  if (mlir::failed(mlir::applyPartialConversion(getOperation(), target, patterns)))
    signalPassFailure();
}
```

### 部分降级的设计考量

在看降级结果之前，我们先聊聊部分降级的设计权衡。
本次降级中，我们从值类型的 TensorType 转换为分配式的缓冲区类型 MemRefType。但由于 `toy.print` 没有降级，我们需要临时在两个世界之间搭一座桥。常见的方案有三种，各有优劣：

*   **从缓冲区生成 load 操作**
    从缓冲区类型生成 load 操作，把值重新物化为值类型。这样 `toy.print` 的定义可以完全不用改。
    缺点是：`affine` 方言的优化效果会受限，因为 load 本质上是一次完整的数据拷贝，而这次拷贝在优化执行之后才会显现，优化阶段无法消除它。

*   **生成适配降级后类型的新版 toy.print**
    再定义一个降级版本的 `toy.print`，直接操作降级后的类型。
    好处是对优化器来说没有隐藏的、不必要的拷贝。
    缺点是需要新增一个操作定义，很多逻辑会和原版重复。虽然可以在 [ODS](../../DefiningDialects/Operations.md) 中定义基类来简化，但仍然需要分开处理两个操作。

*   **修改 toy.print，让它同时支持降级后的类型**
    直接修改现有的 `toy.print` 定义，让它可以接受降级后的类型。
    好处是实现简单、不会引入额外的隐藏拷贝、也不需要新增操作定义。
    缺点是会导致 `Toy` 方言中混合不同的抽象层级。

为了简化实现，本次降级我们采用第三种方案。需要在操作定义文件中更新 PrintOp 的类型约束：

```tablegen
def PrintOp : Toy_Op<"print"> {
  ...

  // print 操作接收一个输入张量进行打印。
  // 同时允许 F64MemRef 类型，以支持部分降级期间的互操作。
  let arguments = (ins AnyTypeOf<[F64Tensor, F64MemRef]>:$input);
}
```

## 完整 Toy 示例

我们来看一个具体的例子：

```mlir
toy.func @main() {
  %0 = toy.constant dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
  %2 = toy.transpose(%0 : tensor<2x3xf64>) to tensor<3x2xf64>
  %3 = toy.mul %2, %2 : tensor<3x2xf64>
  toy.print %3 : tensor<3x2xf64>
  toy.return
}
```

把仿射降级加入流水线后，我们会生成如下 IR：

```mlir
func.func @main() {
  %cst = arith.constant 1.000000e+00 : f64
  %cst_0 = arith.constant 2.000000e+00 : f64
  %cst_1 = arith.constant 3.000000e+00 : f64
  %cst_2 = arith.constant 4.000000e+00 : f64
  %cst_3 = arith.constant 5.000000e+00 : f64
  %cst_4 = arith.constant 6.000000e+00 : f64

  // 为输入和输出分配缓冲区。
  %0 = memref.alloc() : memref<3x2xf64>
  %1 = memref.alloc() : memref<3x2xf64>
  %2 = memref.alloc() : memref<2x3xf64>

  // 用常量值初始化输入缓冲区。
  affine.store %cst, %2[0, 0] : memref<2x3xf64>
  affine.store %cst_0, %2[0, 1] : memref<2x3xf64>
  affine.store %cst_1, %2[0, 2] : memref<2x3xf64>
  affine.store %cst_2, %2[1, 0] : memref<2x3xf64>
  affine.store %cst_3, %2[1, 1] : memref<2x3xf64>
  affine.store %cst_4, %2[1, 2] : memref<2x3xf64>

  // 从输入缓冲区读取转置后的值，存入下一个缓冲区。
  affine.for %arg0 = 0 to 3 {
    affine.for %arg1 = 0 to 2 {
      %3 = affine.load %2[%arg1, %arg0] : memref<2x3xf64>
      affine.store %3, %1[%arg0, %arg1] : memref<3x2xf64>
    }
  }

  // 执行乘法并存入输出缓冲区。
  affine.for %arg0 = 0 to 3 {
    affine.for %arg1 = 0 to 2 {
      %3 = affine.load %1[%arg0, %arg1] : memref<3x2xf64>
      %4 = affine.load %1[%arg0, %arg1] : memref<3x2xf64>
      %5 = arith.mulf %3, %4 : f64
      affine.store %5, %0[%arg0, %arg1] : memref<3x2xf64>
    }
  }

  // 打印缓冲区中的值。
  toy.print %0 : memref<3x2xf64>
  memref.dealloc %2 : memref<2x3xf64>
  memref.dealloc %1 : memref<3x2xf64>
  memref.dealloc %0 : memref<3x2xf64>
  return
}
```

## 利用仿射优化能力

我们这种朴素的降级虽然结果正确，但效率上还有很大优化空间。比如 `toy.mul` 的降级生成了一些冗余的 load 操作。我们看看在流水线中加入现成的优化 Pass 能带来怎样的改善。
加入 `LoopFusion`（循环融合）和 `AffineScalarReplacement`（仿射标量替换） Pass 后，结果如下：

```mlir
func.func @main() {
  %cst = arith.constant 1.000000e+00 : f64
  %cst_0 = arith.constant 2.000000e+00 : f64
  %cst_1 = arith.constant 3.000000e+00 : f64
  %cst_2 = arith.constant 4.000000e+00 : f64
  %cst_3 = arith.constant 5.000000e+00 : f64
  %cst_4 = arith.constant 6.000000e+00 : f64

  // 为输入和输出分配缓冲区。
  %0 = memref.alloc() : memref<3x2xf64>
  %1 = memref.alloc() : memref<2x3xf64>

  // 用常量值初始化输入缓冲区。
  affine.store %cst, %1[0, 0] : memref<2x3xf64>
  affine.store %cst_0, %1[0, 1] : memref<2x3xf64>
  affine.store %cst_1, %1[0, 2] : memref<2x3xf64>
  affine.store %cst_2, %1[1, 0] : memref<2x3xf64>
  affine.store %cst_3, %1[1, 1] : memref<2x3xf64>
  affine.store %cst_4, %1[1, 2] : memref<2x3xf64>

  affine.for %arg0 = 0 to 3 {
    affine.for %arg1 = 0 to 2 {
      // 从输入缓冲区读取转置后的值。
      %2 = affine.load %1[%arg1, %arg0] : memref<2x3xf64>

      // 执行乘法并存入输出缓冲区。
      %3 = arith.mulf %2, %2 : f64
      affine.store %3, %0[%arg0, %arg1] : memref<3x2xf64>
    }
  }

  // 打印缓冲区中的值。
  toy.print %0 : memref<3x2xf64>
  memref.dealloc %1 : memref<2x3xf64>
  memref.dealloc %0 : memref<3x2xf64>
  return
}
```

可以看到：冗余的内存分配被移除了，两个循环嵌套被融合了，不必要的 load 操作也被消除了。
你可以编译 `toyc-ch5` 自行验证：
`toyc-ch5 test/Examples/Toy/Ch5/affine-lowering.mlir -emit=mlir-affine`
加上 `-opt` 参数还可以查看优化后的效果。

本章我们探讨了面向优化的部分降级的相关内容。[下一章](Ch-6.md)我们将继续方言转换的话题，对接 LLVM 完成最终的代码生成。