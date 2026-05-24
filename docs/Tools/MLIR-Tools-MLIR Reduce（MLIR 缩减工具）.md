# CodeDocs 2.2 MLIR Reduce（MLIR 缩减工具）

MLIR 输入在经过一系列变换后可能会触发漏洞。为定位问题根源，或在修复后辅助验证，开发者需要能够缩减漏洞复现用例的体积。本文档介绍**mlir-reduce**，该工具功能类似**bugpoint**，可缩减触发错误所需的输入体积。

**mlir-reduce**支持多种方式缩减输入，包括直接删除复现错误无需的代码、启发式应用缩减模式，或运行优化 passes 来缩减输入。使用该工具的第一步，是提供一条命令，用于判断某个输入是否为**感兴趣（interesting）的用例——即具备你需要聚焦的特征。例如，你可能需要判断mlir-opt**处理某份 MLIR 输入后是否执行失败。之后选择缩减策略，**mlir-reduce**会完成剩余工作。

---

## 使用方法

**mlir-reduce**采用**缩减树（reduction-tree）**算法缩减输入。它会生成多份缩减后的输出，并依据树遍历策略在这些输出间进一步缩减。不同策略会得到不同结果，时间复杂度也不同。例如可通过`-reduction-tree='traversal-mode=0'`选择遍历模式。

### 编写感兴趣用例检测脚本

如前所述，你需要向**mlir-reduce**提供一条命令，用于识别目标用例。**mlir-reduce**会对缩减过程中生成的每份中间输出执行该命令；脚本应**对感兴趣用例返回 1**，**其他情况返回 0**。示例脚本如下：

```bash

mlir-opt -convert-vector-to-spirv $1 | grep "failed to materialize"
if [[ $? -eq 1 ]]; then
  exit 1
else
  exit 0
fi
```

示例用法如下，注意`test`是模式参数的一部分：

```bash

mlir-reduce $INPUT -reduction-tree='traversal-mode=0 test=$TEST_SCRIPT'
```

---

## 可用缩减策略

### 操作消除（Operation elimination）

**mlir-reduce**会尝试直接删除操作。这是最激进的缩减方式，只要能保留检测脚本所关注的错误信息，即使输出变为无效也会执行。为避免此类问题，**mlir-reduce**会始终检查合法性，同时也要求用户提供合法输入。

### 重写为更简单形式（Rewrite patterns into simpler forms）

某些场景下，将操作重写为更简单、更精简的形式仍可保留感兴趣特征。例如，**mlir-reduce**会尝试把带未知秩的`tensor<?xindex>`重写为固定秩类型，如`tensor<1xi32>`。这不仅能得到更简单的操作，精确的类型信息还会带来更多后续缩减机会。

MLIR 支持**方言（dialect）**，**mlir-reduce**也为每种方言提供重写模式支持。这意味着你可以编写**方言专属缩减模式**。实现方式是继承并实现**DialectReductionPatternInterface**，示例如下：

```cpp

#include "mlir/Reducer/ReductionPatternInterface.h"
struct MyReductionPatternInterface : public DialectReductionPatternInterface {
  virtual void
  populateReductionPatterns(RewritePatternSet &patterns) const final {
    populateMyReductionPatterns(patterns);
  }
}
```

**mlir-reduce**会调用`populateReductionPatterns`来收集各方言提供的缩减重写模式。提示：若使用**DRR**编写缩减模式，可借助**mlir-tblgen**生成的`populateWithGenerated`方法。

### 内置优化 passes 缩减（Reduce with built-in optimization passes）

MLIR 提供大量变换 passes，其中部分可用于缩减输入体积，例如**Symbol-DCE**。**mlir-reduce**会将这些 passes 与前述两种策略配合调度执行。

---

## 构建自定义 mlir-reduce

出现以下情况时，需要构建专属**mlir-reduce**：

1. 定义了自定义语法

2. 故障仅针对特定方言

3. 需要方言专属缩减模式

将其与**MLIRReduceLib**链接，实现方式如下：

```cpp

#include "mlir/Tools/mlir-reduce/MlirReduceMain.h"
using namespace mlir;
int main(int argc, char **argv) {
  DialectRegistry registry;
  registerMyDialects(registry);
  // 若有需要，注册 DialectReductionPatternInterface
  MLIRContext context(registry);
  return failed(mlirReduceMain(argc, argv, context));
}
```

---

## 未来工作

**mlir-reduce**目前缺少若干功能：

- `-reduction-tree`当前仅支持**单路径（Single-Path）**遍历模式，扩展更多遍历策略可获得更好缩减效果。

- 中断时输出当前最优结果。缩减过程可能耗时较长，触发中断时能得到当前最优结果会更友好。
