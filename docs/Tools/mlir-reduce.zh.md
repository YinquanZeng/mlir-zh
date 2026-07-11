# MLIR Reduce（MLIR 故障用例精简工具）

[TOC]

MLIR 输入在经过一系列变换后可能触发 Bug。为了定位问题根因，或是验证修复后的效果，开发者需要能够缩小 Bug 复现用例（reproducer）的规模。本文档介绍 `mlir-reduce` 工具——它的定位类似于 [bugpoint](https://llvm.org/docs/CommandGuide/bugpoint.html)，用于缩减触发错误所需的最小输入规模。

`mlir-reduce` 支持多种输入精简方式，包括直接删除复现错误非必需的代码、启发式地应用精简模式（reducer pattern），或是结合优化 Pass 对输入进行精简。使用该工具的第一步是提供一条命令，用于判断输入是否**符合目标特征（interesting）**——即是否呈现出你想要定位的目标现象。例如，你可以判断 `mlir-opt` 对指定 MLIR 输入运行后是否会报错。选择对应的精简策略后，`mlir-reduce` 会自动完成剩余工作。

## 使用方法

`mlir-reduce` 采用**精简树算法（reduction-tree algorithm）**对输入进行精简。它会生成多个精简后的输出，并根据树遍历策略在其中进一步迭代精简。不同的策略会产生不同的精简结果，时间复杂度也各不相同。可以通过 `-reduction-tree='traversal-mode=0'` 参数选择遍历模式，示例如下。

### 编写特征判定测试脚本

如前文所述，你需要向 `mlir-reduce` 提供一条命令，用于识别符合目标特征的用例。对于精简过程中生成的每一个中间输出，`mlir-reduce` 都会运行该命令进行校验；脚本返回 1 表示该用例符合目标特征，返回 0 则表示不符合。示例脚本如下：

```shell
mlir-opt -convert-vector-to-spirv $1 | grep "failed to materialize"
if [[ $? -eq 1 ]]; then
  exit 1
else
  exit 0
fi
```

使用示例如下，注意 `test` 参数是模式参数的一部分：

```shell
mlir-reduce $INPUT -reduction-tree='traversal-mode=0 test=$TEST_SCRIPT'
```

## 可用精简策略

### 运算消除

`mlir-reduce` 会尝试直接删除运算（Operation）。这是最激进的精简方式——只要最终保留的错误信息仍能被测试脚本判定为符合特征，它就可能生成语法非法的输出。为了避免这种情况，`mlir-reduce` 会始终执行合法性校验，同时也要求用户提供合法的初始输入。

### 重写为更简单形式

在某些场景下，将运算重写为更简单、更短小的形式，仍然可以保留目标特征。例如，`mlir-reduce` 会尝试将秩未知的 `tensor<?xindex>` 重写为秩确定的形式，比如 `tensor<1xi32>`。这不仅能得到更简单的运算，还能借助更精确的类型信息带来更多的精简空间。

MLIR 支持多方言（Dialect）扩展，`mlir-reduce` 也同样支持每个方言自定义重写模式。也就是说，你可以定义方言专属的精简重写模式。为此，你需要实现 `DialectReductionPatternInterface` 接口，示例如下：

```cpp
#include "mlir/Reducer/ReductionPatternInterface.h"

struct MyReductionPatternInterface : public DialectReductionPatternInterface {
  virtual void
  populateReductionPatterns(RewritePatternSet &patterns) const final {
    populateMyReductionPatterns(patterns);
  }
}
```

`mlir-reduce` 会调用 `populateReductionPatterns` 方法，收集各方言提供的精简重写模式。提示：如果你使用 [DRR（声明式重写）](../DeclarativeRewrites.md) 编写精简模式，可以直接使用 `mlir-tblgen` 生成的 `populateWithGenerated` 方法。

### 结合内置优化 Pass 精简

MLIR 提供了大量变换 Pass，其中部分可用于缩小输入规模，例如符号死代码消除（Symbol-DCE）。`mlir-reduce` 会将这类 Pass 与上述两种策略结合调度执行。

## 构建自定义 mlir-reduce

在以下场景中，你需要构建自定义版本的 `mlir-reduce`：
1.  定义了自定义语法；
2.  故障仅出现在特定方言中；
3.  存在方言专属的精简模式。

你需要链接 `MLIRReduceLib` 库，并按如下方式实现入口：

```cpp
#include "mlir/Tools/mlir-reduce/MlirReduceMain.h"
using namespace mlir;

int main(int argc, char **argv) {
  DialectRegistry registry;
  registerMyDialects(registry);
  // 注册 DialectReductionPatternInterface（如有）
  MLIRContext context(registry);
  return failed(mlirReduceMain(argc, argv, context));
}

```

## 后续工作

`mlir-reduce` 目前仍缺少以下特性：

*   `-reduction-tree` 目前仅支持「单路径（Single-Path）」遍历模式，扩展更多遍历策略有望获得更好的精简效果。
*   支持中断时输出当前最优结果。精简过程可能耗时较长，若能在触发中断时返回已得到的最优精简结果，使用体验会更好。
