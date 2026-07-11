# 模式重写：通用 DAG 到 DAG 重写

[TOC]

本文详细介绍 MLIR 中模式重写基础设施的设计与 API——这是一套通用的 DAG 到 DAG 转换框架。该框架在 MLIR 中被广泛用于规范化（canonicalization）、方言转换（conversion）以及各类通用转换场景。

如需了解 DAG 到 DAG 转换的入门介绍，以及该框架的设计初衷，请参阅[通用 DAG 重写器设计理念](Rationale/RationaleGenericDAGRewriter.md)。

## 引言

模式重写框架大体可分为两部分：**模式定义（Pattern Definition）**与**模式应用（Pattern Application）**。

## 定义模式

模式通过继承 `RewritePattern` 类进行定义。该类是 MLIR 中所有重写模式的基类，由以下几个核心部分组成：

### 收益值（Benefit）

收益值代表应用某个模式的预期收益。该值在模式构造时为静态属性，但可以在模式初始化阶段动态计算，例如允许基于领域特定信息（如目标架构）推导收益值。这一限制使得模式融合、将模式编译为高效状态机成为可能。

[Thier, Ertl, 和 Krall](https://dl.acm.org/citation.cfm?id=3179501) 的研究表明，匹配谓词（match predicate）几乎可以完全替代动态计算成本的需求：只需为每种可能的成本值实例化一份相同的模式，再通过谓词来守护匹配过程即可。

### 根操作名称（Root Operation Name，可选）

模式所匹配的根操作的名称。如果指定了该属性，只有对应名称的根操作才会被传入 `matchAndRewrite` 实现。若未指定，则任意类型的操作都可能被传入。只要条件允许，都应当指定根操作名称，因为这能简化应用成本模型时的模式分析。

若要匹配任意类型的操作，必须传入一个特殊标签以显式声明该意图：`MatchAnyOpTypeTag`。

### `matchAndRewrite` 实现

这部分代码负责匹配给定的根 `Operation`，并执行 IR 的重写。`RewritePattern` 通过 `matchAndRewrite` 方法来提供该实现。**在确认匹配成功之前，不得执行任何 IR 变更**。示例如下：

```cpp
class MyPattern : public RewritePattern {
public:
  /// 该重载构造的模式仅匹配根名称为 `MyOp` 的操作。
  MyPattern(PatternBenefit benefit, MLIRContext *context)
      : RewritePattern(MyOp::getOperationName(), benefit, context) {}
  /// 该重载构造的模式可匹配任意操作类型。
  MyPattern(PatternBenefit benefit)
      : RewritePattern(benefit, MatchAnyOpTypeTag()) {}

  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
    // `matchAndRewrite` 方法同时完成匹配与变更操作。
    // 注意：必须在确认匹配成功后，才可执行 IR 变更。
  }
};
```

#### 约束条件

*   所有 IR 变更（包括操作创建）**必须**通过传入的 `PatternRewriter` 执行。该类提供了模式中所有可能变更的钩子。例如，不能直接调用操作自身的 `erase` 方法来删除操作，而应使用 `PatternRewriter` 对应的钩子（此处为 `eraseOp`）。
*   根操作必须满足以下三种情况之一：原地更新、被替换、被删除。
*   `matchAndRewrite` 当且仅当 IR 被修改时，必须返回 `success`。

### 应用递归

递归是模式重写中的一个重要议题：一个模式的输出结果往往也能被该模式自身匹配。例如，假设有一个模式可以从循环操作中剥离一次迭代，若循环中有多个可剥离的迭代，该模式在应用过程中可能会被多次触发。

从模式实现来看，递归应用的边界通常是明确的（比如循环中已无可剥离迭代）；但从模式驱动程序的视角来看，这种递归存在潜在风险。很多时候模式的递归应用意味着匹配逻辑存在 bug——这类 bug 一般不会导致崩溃，但会让应用过程陷入无限循环。

因此，模式重写基础设施采用保守假设：默认所有模式都不具备合法的有界递归能力，一旦检测到递归就会报错。如果某个模式确认可以安全处理递归，可以在初始化时调用 `setHasBoundedRewriteRecursion` 进行标记。这会告知模式驱动程序：该模式允许递归应用，且自身能够安全处理这种情况。

### 调试名称与标签

为了便于调试，模式可以指定：
- 调试名称（通过 `setDebugName`）：应对应唯一标识该模式的标识符；
- 调试标签集合（通过 `addDebugLabels`）：对应唯一标识一组模式的标识符。

这些信息会被各类工具用于辅助模式重写的调试，例如在调试日志中输出、提供模式过滤能力等。简单示例如下：

```cpp
class MyPattern : public RewritePattern {
public:
  /// 继承 RewritePattern 的构造函数。
  using RewritePattern::RewritePattern;

  void initialize() {
    setDebugName("MyPattern");
    addDebugLabels("MyRewritePass");
  }

  // ...
};

void populateMyPatterns(RewritePatternSet &patterns, MLIRContext *ctx) {
  // 也可以在插入模式时附加调试标签，便于为一组模式统一添加公共标签。
  patterns.addWithLabel<MyPattern, ...>("MyRewritePatterns", ctx);
}
```

### 初始化

模式的若干状态需要显式初始化，例如如果模式可以安全处理递归应用，就需要设置 `setHasBoundedRewriteRecursion`。模式状态既可以在构造函数中初始化，也可以通过工具方法 `initialize` 钩子完成。使用 `initialize` 钩子后，无需为了注入额外的模式状态初始化而重写模式构造函数。示例如下：

```cpp
class MyPattern : public RewritePattern {
public:
  /// 继承 RewritePattern 的构造函数。
  using RewritePattern::RewritePattern;

  /// 初始化模式。
  void initialize() {
    /// 标记该模式可以安全处理递归应用。
    setHasBoundedRewriteRecursion();
  }

  // ...
};
```

### 构造

构造 `RewritePattern` 应当使用静态工具方法 `RewritePattern::create<T>`。该方法会确保模式被正确初始化，做好插入 `RewritePatternSet` 的准备。

## 模式重写器（Pattern Rewriter）

`PatternRewriter` 是一个特殊的类，用于让模式与模式应用的驱动程序进行交互。如前文所述，**所有** IR 变更（包括操作创建）都必须通过 `PatternRewriter` 类执行——这是因为底层的模式驱动程序可能维护着一些状态，IR 变更会导致这些状态失效。

以下展示了部分常用的 `PatternRewriter` API，完整的最新 API 请参阅[类文档](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/PatternMatch.h#L235)：

*   删除操作：`eraseOp`

该方法用于删除没有结果、或所有结果都已知无使用的操作。

*   通知匹配失败原因：`notifyMatchFailure`

该方法允许在 `matchAndRewrite` 中提供诊断信息，说明模式匹配失败的原因。该信息以何种形式展示给用户，由具体的模式驱动程序决定。

*   替换操作：`replaceOp` / `replaceOpWithNewOp`

该方法用一组给定值替换操作的结果，并删除原操作。

*   原地更新操作：`(start|cancel|finalize)OpModification`

这是一组方法，提供了类似事务的 API，用于在模式中原地更新操作的属性、位置、操作数或后继块。原地更新事务通过 `startOpModification` 启动，可以通过 `cancelOpModification` 取消，或通过 `finalizeOpModification` 提交。同时提供了便捷封装 `modifyOpInPlace`，可以用一个回调包裹启动与提交流程。

*   OpBuilder API

`PatternRewriter` 继承自 `OpBuilder` 类，因此具备 `OpBuilder` 的全部功能，包括操作创建，以及多种实用的属性与类型构造方法。

## 模式应用

定义好一组模式后，需要将它们收集起来，交给特定的驱动程序执行应用。一个驱动程序包含几个高层部分：

*   输入 `RewritePatternSet`

驱动程序的输入模式以 `RewritePatternSet` 的形式提供。该类提供了简洁的 API 来构建模式列表。

*   驱动专属的 `PatternRewriter`

为了确保驱动程序的状态不会因模式重写器中的 IR 变更而失效，驱动程序必须提供一个重写了必要钩子的 `PatternRewriter` 实例。如果驱动程序不需要监听某些变更，也可以使用默认实现，直接执行变更操作。

*   模式应用与成本模型

每个驱动程序都需要自行定义操作遍历顺序以及模式成本模型，但最终的模式应用都通过 `PatternApplicator` 类执行。该类接收 `RewritePatternSet` 作为输入，并根据指定的成本模型对模式进行转换。成本模型会利用驱动所需的各类信息，为每个模式计算最终收益值。

成本模型计算完成后，驱动程序即可通过 `PatternApplicator::matchAndRewrite` 开始对操作执行模式匹配与重写。

示例如下：

```cpp
class MyPattern : public RewritePattern {
public:
  MyPattern(PatternBenefit benefit, MLIRContext *context)
      : RewritePattern(MyOp::getOperationName(), benefit, context) {}
};

/// 填充模式列表。
void collectMyPatterns(RewritePatternSet &patterns, MLIRContext *ctx) {
  patterns.add<MyPattern>(/*benefit=*/1, ctx);
}

/// 定义驱动程序使用的自定义 PatternRewriter。
class MyPatternRewriter : public PatternRewriter {
public:
  MyPatternRewriter(MLIRContext *ctx) : PatternRewriter(ctx) {}

  /// 在此处重写必要的 PatternRewriter 钩子。
};

/// 将自定义驱动应用到 `op` 上。
void applyMyPatternDriver(Operation *op,
                          const FrozenRewritePatternSet &patterns) {
  // 初始化自定义 PatternRewriter。
  MyPatternRewriter rewriter(op->getContext());

  // 创建 applicator 并应用成本模型。
  PatternApplicator applicator(patterns);
  applicator.applyCostModel([](const Pattern &pattern) {
    // 应用默认成本模型。
    // 注意：此处仅作演示。如果确实需要默认成本模型，
    //       应直接使用 `applicator.applyDefaultCostModel()`。
    return pattern.getBenefit();
  });

  // 尝试匹配并应用模式。
  LogicalResult result = applicator.matchAndRewrite(op, rewriter);
  if (failed(result)) {
    // ... 没有模式被成功应用。
  }
  // ... 模式已成功应用。
}
```

## 常用模式驱动程序

MLIR 提供了若干常用的模式驱动程序，适配不同的使用场景。

### 方言转换驱动（Dialect Conversion Driver）

该驱动提供了一套框架，基于“合法性”概念在方言之间、方言内部执行操作转换。该框架允许通过一组基于模式的操作重写规则，将非法操作转换为目标转换支持的操作，同时也支持类型转换。关于该驱动的更多信息可参阅[此处](DialectConversion.md)。

### 遍历式模式重写驱动（Walk Pattern Rewrite Driver）

这是一种轻量快速的驱动：它遍历指定操作，并应用局部收益最高的模式。模式的收益完全由模式自身声明的收益值决定；当两个模式局部收益相同时，由模式在列表中的相对顺序决定优先级。

该驱动执行后序遍历。注意：它会遍历指定操作的内部区域，但不会访问该操作本身。

该驱动不会（重新）访问被修改或新替换的操作，也不支持对同一操作进行渐进式重写。仅支持删除当前匹配的操作及其后代操作与块。如果你的模式集合需要这些能力，可以考虑使用贪婪式模式重写驱动，代价是会增加额外开销。

该驱动通过 `walkAndApplyPatterns` 函数对外暴露。

注意：该驱动通过 `RewriterBase` 提供的回调监听 IR 变化。模式必须将所有 IR 变更通知给重写器，不得绕过重写器 API 直接修改操作。

#### 调试

可以通过传入 `--debug-only=walk-rewriter` 命令行标志来调试遍历式模式重写驱动，该标志会打印出被访问和被匹配的操作。

### 贪婪式模式重写驱动（Greedy Pattern Rewrite Driver）

该驱动以工作列表（worklist）驱动的方式处理操作，贪婪地应用局部收益最高的模式（与遍历式驱动的收益判定规则一致）。模式会被迭代应用到操作上，直到达到不动点，或耗尽可配置的最大迭代次数后结束。

该驱动有两种使用形式：

*   `applyPatternsGreedily`（“基于区域的驱动”）：将模式应用到指定区域或容器操作内的所有操作上（不包含容器操作本身），即工作列表初始化为容器内的所有操作。
*   `applyOpPatternsGreedily`（“基于操作的驱动”）：将模式应用到传入的操作列表上，即工作列表初始化为指定的操作集合。

该驱动可通过 `GreedyRewriteConfig` 进行配置。基于区域的驱动支持两种初始工作列表填充方式：

*   自顶向下遍历：按前序遍历容器操作/区域。通常编译时间效率更高。
*   自底向上遍历：默认设置。先通过后序遍历构建初始工作列表，再反转工作列表。对于存在歧义的模式集合，这种方式可能匹配到更大的模式。

默认情况下，被原地修改的操作和新创建的操作会被重新加入工作列表。超出驱动可配置“作用域”的操作不会被加入工作列表。此外，“严格模式”可以在重写过程中限制特定操作被加入工作列表：

*   `GreedyRewriteStrictness::AnyOp`：不排除任何操作（超出作用域的操作除外）。
*   `GreedyRewriteStrictness::ExistingAndNewOps`：仅初始工作列表中已有的操作和新创建的操作会被加入工作列表。
*   `GreedyRewriteStrictness::ExistingOps`：仅初始工作列表中已有的操作会被加入工作列表。

注意：该驱动通过 `RewriterBase` 提供的回调监听 IR 变化。模式必须将所有 IR 变更通知给重写器，不得绕过重写器 API 直接修改操作。

注意：MLIR 中的[规范化](Canonicalization.md)[Pass](Passes.md/#-canonicalize)使用的就是该驱动。

#### 调试

如需调试贪婪式模式重写驱动的执行过程，可以使用 `-debug-only=greedy-rewriter`。该命令行标志会仅为贪婪式模式重写器激活 LLVM 的调试日志机制。输出以树形结构格式化，与模式应用过程的结构一一对应，包含重写器执行的所有动作、操作的处理方式、模式的应用情况，以及失败原因。

输出示例如下：

```
//===-------------------------------------------===//
Processing operation : 'cf.cond_br'(0x60f000001120) {
  "cf.cond_br"(%arg0)[^bb2, ^bb2] {operandSegmentSizes = array<i32: 1, 0, 0>} : (i1) -> ()

  * Pattern SimplifyConstCondBranchPred : 'cf.cond_br -> ()' {
  } -> failure : pattern failed to match

  * Pattern SimplifyCondBranchIdenticalSuccessors : 'cf.cond_br -> ()' {
    ** Insert  : 'cf.br'(0x60b000003690)
    ** Replace : 'cf.cond_br'(0x60f000001120)
  } -> success : pattern applied successfully
} -> success : pattern matched
//===-------------------------------------------===//
```

这段输出描述了对 `cf.cond_br` 操作的处理过程：首先尝试应用 `SimplifyConstCondBranchPred` 模式，匹配失败；随后应用另一个模式 `SimplifyCondBranchIdenticalSuccessors`，成功匹配 `cf.cond_br` 并将其替换为 `cf.br`。

## 调试

### 模式过滤

为了简化测试用例的定义与缩减，`FrozenRewritePatternSet` 类内置了过滤能力，可以控制哪些模式会被提供给模式驱动执行应用。

过滤行为通过在构造 `FrozenRewritePatternSet` 时传入 `disabledPatterns` 和 `enabledPatterns` 列表来指定：
- `disabledPatterns` 列表：包含模式应用阶段需要禁用的模式的调试名称或标签，即需要被过滤掉的模式。
- `enabledPatterns` 列表：包含模式应用阶段需要启用的模式的调试名称或标签，不满足该条件的模式都会被过滤掉。

注意：即使模式匹配了 `enabledPatterns` 中的条件，只要同时出现在 `disabledPatterns` 中，也会被过滤掉。

示例如下：

```cpp
void MyPass::initialize(MLIRContext *context) {
  // 无显式禁用的模式。
  SmallVector<std::string> disabledPatterns;
  // 仅启用调试名称或标签为 `MyRewritePatterns` 的模式。
  SmallVector<std::string> enabledPatterns(1, "MyRewritePatterns");

  RewritePatternSet rewritePatterns(context);
  // ...
  frozenPatterns = FrozenRewritePatternSet(rewritePatterns, disabledPatterns,
                                           enabledPatterns);
}
```

### 通用 Pass 工具

使用重写模式的 Pass 应当尽量提供一组通用的选项与开关，以便在不同 Pass、项目之间切换时简化调试体验。为此，MLIR 提供了一组通用工具，定义自定义 Pass 时可以轻松引入。这些工具定义在 `mlir/Rewrite/PassUtil.td` 中，示例用法如下：

```tablegen
def MyRewritePass : Pass<"..."> {
  let summary = "...";
  let constructor = "createMyRewritePass()";

  // 继承 `RewritePassUtils` 中的通用模式重写选项。
  let options = RewritePassUtils.options;
}
```

#### 重写 Pass 选项

本节介绍用于控制重写模式应用行为的常用 Pass 选项。

##### 模式过滤

对外暴露两个通用的模式过滤选项：`disable-patterns` 和 `enable-patterns`，分别对应上文[模式过滤](#模式过滤)章节中 `disabledPatterns` 和 `enabledPatterns` 列表的行为。这些选项的 TableGen 定义片段如下：

```tablegen
ListOption<"disabledPatterns", "disable-patterns", "std::string",
           "Labels of patterns that should be filtered out during application">,
ListOption<"enabledPatterns", "enable-patterns", "std::string",
           "Labels of patterns that should be used during application, all "
           "other patterns are filtered out">,
```

在 Pass 中构造 `FrozenRewritePatternSet` 时，可以使用这些选项来实现过滤行为：

```cpp
void MyRewritePass::initialize(MLIRContext *context) {
  RewritePatternSet rewritePatterns(context);
  // ...

  // 构造 `FrozenRewritePatternSet` 时传入过滤列表选项。
  frozenPatterns = FrozenRewritePatternSet(rewritePatterns, disabledPatterns,
                                           enabledPatterns);
}
```