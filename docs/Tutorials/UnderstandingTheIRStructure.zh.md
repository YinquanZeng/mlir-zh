# 理解 MLIR IR 结构
MLIR 语言参考手册中介绍了 IR 的[高层结构](../LangRef.md/#high-level-structure)，本文档将通过实例拆解这套层级结构，同时配套讲解用于操作 IR 的 C++ API。

我们将实现一个[Operation Pass](../PassManagement.md/#operation-pass)：遍历输入的任意 MLIR IR，并逐层打印内部所有语法实体。
Pass（广义上几乎所有 IR 语法单元）都以一个 Operation 作为根节点。绝大多数场景下顶层算子是 `ModuleOp`；MLIR 的 `PassManager` 仅支持对顶层 `ModuleOp` 执行处理逻辑。
因此我们的遍历逻辑会从一个 Operation 开始，实现入口如下：
```cpp
void runOnOperation() override {
  Operation *op = getOperation();
  resetIndent();
  printOperation(op);
}
```

## 递归遍历 IR 嵌套层级
MLIR IR 是递归嵌套结构：一个 `Operation` 可以包含一到多个嵌套 `Region`；每个 `Region` 内部是一组 `Block`；每个 `Block` 又包裹一串 `Operation`。
我们用三个函数分层完成遍历：`printOperation()`、`printRegion()`、`printBlock()`。

第一个函数会先打印当前算子自身属性，再遍历其附属的所有嵌套 Region 并递归打印：
```cpp
void printOperation(Operation *op) {
  // 打印算子基础信息
  printIndent() << "visiting op: '" << op->getName() << "' with "
                << op->getNumOperands() << " operands and "
                << op->getNumResults() << " results\n";
  // 打印算子所有属性
  if (!op->getAttrs().empty()) {
    printIndent() << op->getAttrs().size() << " attributes:\n";
    for (NamedAttribute attr : op->getAttrs())
      printIndent() << " - '" << attr.getName() << "' : '"
                    << attr.getValue() << "'\n";
  }

  // 递归遍历算子绑定的每一个 Region
  printIndent() << " " << op->getNumRegions() << " nested regions:\n";
  auto indent = pushIndent();
  for (Region &region : op->getRegions())
    printRegion(region);
}
```

`Region` 本身不存储其他数据，仅维护一组 `Block` 链表：
```cpp
void printRegion(Region &region) {
  // Region 仅由若干 Block 组成，无其他独立内容
  printIndent() << "Region with " << region.getBlocks().size()
                << " blocks:\n";
  auto indent = pushIndent();
  for (Block &block : region.getBlocks())
    printBlock(block);
}
```

最后，`Block` 包含入参列表与一串 `Operation`，同时维护后继分支信息：
```cpp
void printBlock(Block &block) {
  // 打印 Block 固有属性：参数、后继分支、内部算子数量
  printIndent()
      << "Block with " << block.getNumArguments() << " arguments, "
      << block.getNumSuccessors()
      << " successors, and "
      // 注意：.size() 遍历链表，时间复杂度 O(n)
      << block.getOperations().size() << " operations\n";

  // Block 的核心作用是承载算子列表，递归打印每个算子
  auto indent = pushIndent();
  for (Operation &op : block.getOperations())
    printOperation(&op);
}
```

该完整 Pass 源码在仓库中可查阅：
[TestPrintNesting.cpp](https://github.com/llvm/llvm-project/blob/main/mlir/test/lib/IR/TestPrintNesting.cpp)
执行命令：`mlir-opt -test-print-nesting`。

### 运行示例
将上述 Pass 作用于如下 IR 文件，完整命令：
`mlir-opt -test-print-nesting -allow-unregistered-dialect llvm-project/mlir/test/IR/print-ir-nesting.mlir`
```mlir
"builtin.module"() ( {
  %results:4 = "dialect.op1"() {"attribute name" = 42 : i32} : () -> (i1, i16, i32, i64)
  "dialect.op2"() ( {
    "dialect.innerop1"(%results#0, %results#1) : (i1, i16) -> ()
  },  {
    "dialect.innerop2"() : () -> ()
    "dialect.innerop3"(%results#0, %results#2, %results#3)[^bb1, ^bb2] : (i1, i32, i64) -> ()
  ^bb1(%1: i32):  // pred: ^bb0
    "dialect.innerop4"() : () -> ()
    "dialect.innerop5"() : () -> ()
  ^bb2(%2: i64):  // pred: ^bb0
    "dialect.innerop6"() : () -> ()
    "dialect.innerop7"() : () -> ()
  }) {"other attribute" = 42 : i64} : () -> ()
}) : () -> ()
```

输出打印结果：
```
visiting op: 'builtin.module' with 0 operands and 0 results
 1 nested regions:
  Region with 1 blocks:
    Block with 0 arguments, 0 successors, and 2 operations
      visiting op: 'dialect.op1' with 0 operands and 4 results
      1 attributes:
       - 'attribute name' : '42 : i32'
       0 nested regions:
      visiting op: 'dialect.op2' with 0 operands and 0 results
      1 attributes:
       - 'other attribute' : '42 : i64'
       2 nested regions:
        Region with 1 blocks:
          Block with 0 arguments, 0 successors, and 1 operations
            visiting op: 'dialect.innerop1' with 2 operands and 0 results
             0 nested regions:
        Region with 3 blocks:
          Block with 0 arguments, 2 successors, and 2 operations
            visiting op: 'dialect.innerop2' with 0 operands and 0 results
             0 nested regions:
            visiting op: 'dialect.innerop3' with 3 operands and 0 results
             0 nested regions:
          Block with 1 arguments, 0 successors, and 2 operations
            visiting op: 'dialect.innerop4' with 0 operands and 0 results
             0 nested regions:
            visiting op: 'dialect.innerop5' with 0 operands and 0 results
             0 nested regions:
          Block with 1 arguments, 0 successors, and 2 operations
            visiting op: 'dialect.innerop6' with 0 operands and 0 results
             0 nested regions:
            visiting op: 'dialect.innerop7' with 0 operands and 0 results
             0 nested regions:
```

## 其他 IR 遍历工具
手动递归拆解 IR 嵌套层级较为繁琐，MLIR 提供多组辅助遍历接口。

### 过滤迭代器：`getOps<OpTy>()`
`Block` 提供模板方法 `getOps<OpTy>()`，可生成过滤后的算子迭代器，示例：
```cpp
auto varOps = entryBlock.getOps<spirv::GlobalVariableOp>();
for (spirv::GlobalVariableOp gvOp : varOps) {
   // 处理当前 Block 内所有 GlobalVariableOp
   ...
}
```

同理，`Region` 也拥有同名 `getOps` 接口，会遍历该 Region 下所有 Block 内匹配类型的算子。

### Walk 深度遍历接口
`getOps<OpTy>()` 仅能遍历单层 Block / Region 下直接子算子；若需要**深度递归遍历整个嵌套树**，可使用 `Operation` / `Block` / `Region` 统一提供的 `walk()` 辅助函数。
该接口接收一个回调函数，会递归遍历当前语法实体下所有嵌套算子（包含自身）并触发回调，默认后序遍历。
```cpp
// 递归遍历函数内所有 Region、Block，对每一个算子执行回调（后序）
getFunction().walk([&](mlir::Operation *op) {
  // 处理算子 op
});
```

回调可限定算子类型，仅匹配指定算子才执行逻辑，例如只遍历 `LinalgOp`：
```cpp
getFunction().walk([](LinalgOp linalgOp) {
  // 处理所有嵌套的 LinalgOp
});
```

回调可返回 `WalkResult::interrupt()` 提前终止遍历，例如遍历查找合法 `AllocOp`，遇到非法算子立即中断：
```cpp
WalkResult result = getFunction().walk([&](AllocOp allocOp) {
  if (!isValid(allocOp))
    return WalkResult::interrupt();
  return WalkResult::advance();
});
if (result.wasInterrupted())
  // 存在不合法 AllocOp
  ...
```

## 遍历 Def-Use 链（定义-使用链）
IR 中另一组核心关联关系是 `Value` 与其使用者之间的绑定。
根据[语言参考](../LangRef.md/#high-level-structure)定义：
每一个 `Value` 只能是两种来源之一：`BlockArgument`（块参数）、或某个 `Operation` 的输出结果（一个算子可产出多个结果，每个结果都是独立 Value）。
`Value` 的使用者是各类 `Operation`：算子的每个入参都会引用一个 Value。

### 遍历算子入参、溯源 Value 生产者
示例代码遍历算子所有操作数，打印每个 Value 的产生来源：
```cpp
// 打印每个操作数对应的生产者信息
for (Value operand : op->getOperands()) {
  if (Operation *producer = operand.getDefiningOp()) {
    llvm::outs() << "  - Operand produced by operation '"
                 << producer->getName() << "'\n";
  } else {
    // 若无生产者算子，说明该 Value 是 Block 入参
    auto blockArg = cast<BlockArgument>(operand);
    llvm::outs() << "  - Operand produced by Block argument, number "
                 << blockArg.getArgNumber() << "\n";
  }
}
```

### 遍历算子输出结果、查询 Value 所有使用者
遍历算子产出的所有 Value，并打印每个结果的全部使用者：
```cpp
// 打印每个输出结果的使用方信息
llvm::outs() << "Has " << op->getNumResults() << " results:\n";
for (auto indexedResult : llvm::enumerate(op->getResults())) {
  Value result = indexedResult.value();
  llvm::outs() << "  - Result " << indexedResult.index();
  if (result.use_empty()) {
    llvm::outs() << " has no uses\n";
    continue;
  }
  if (result.hasOneUse())
    llvm::outs() << " has a single use: ";
  else
    llvm::outs() << " has " << result.getNumUses() << " uses:\n";
  for (Operation *userOp : result.getUsers()) {
    llvm::outs() << "    - " << userOp->getName() << "\n";
  }
}
```

该 Def-Use 打印 Pass 完整源码地址：
[TestPrintDefUse.cpp](https://github.com/llvm/llvm-project/blob/main/mlir/test/lib/IR/TestPrintDefUse.cpp)
运行命令：`mlir-opt -test-print-defuse`。

Value 与使用者的链式关系示意图：
![Index Map Example](../includes/img/DefUseChains.svg)  

Value 的所有使用记录（`OpOperand` / `BlockOperand`）存储在双向链表中，该结构在**全部使用替换（RAUW，Replace All Uses With）** 场景下效率极高：
![Index Map Example](../includes/img/Use-list.svg)  
