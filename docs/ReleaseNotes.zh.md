# MLIR 版本说明

本文旨在梳理 LLVM 各发布版本中 MLIR 的重要变更与背景，内容以尽力维护的方式持续更新。

目前 MLIR 社区并未对 LLVM 发布分支做专门的版本质量认证，发布版本仅为发布节点时 MLIR 开发主线的快照。

[TOC]

## LLVM 20
除 `mlir-cpu-runner` 之外的所有 MLIR 运行器（runner）均已移除，其功能已合并至 `mlir-cpu-runner`，同时该工具已正式更名为 `mlir-runner`。

## LLVM 18
### Properties：属性机制的延伸
参见下文 LLVM 17 相关说明。方言配置项 `let usePropertiesForAttributes = 1;` 现已成为默认行为。你可以将其设为 0 以回退到旧有行为，该开关将在 LLVM 19 中被移除。

## LLVM 17
另请参阅 [弃用与重构](https://mlir.llvm.org/deprecation/) 文档。

### 字节码（Bytecode）
MLIR 现已支持[字节码序列化格式](https://mlir.llvm.org/docs/BytecodeFormat/)，具备版本兼容能力，支持双向兼容方案，并拥有懒加载特性。

### Properties：超越属性的存储机制
这是一套全新的操作数据存储机制，无需依赖属性（attribute）即可实现操作信息的存储。你可以在方言定义中使用 `let usePropertiesForAttributes = 1;`，为 ODS 定义的固有属性启用 Properties 存储方式（该标志将在下一版本成为默认值）。详情可参考开放会议的[演示幻灯片](https://mlir.llvm.org/OpenMeetings/2023-02-09-Properties.pdf)与[会议录播](https://youtu.be/7ofnlCFzlqg)。

### Action：MLIR 编译器的追踪与调试
[Action](https://mlir.llvm.org/docs/ActionTracing/) 是一套全新的机制，可封装任意粒度的转换逻辑，使框架能够拦截转换的执行，用于调试或追踪场景——包括以编程方式跳过某个转换（可类比 LLVM 中的“编译器燃料”与“调试计数器”）。因此，“执行一个 Pass”是一个 Action，“尝试应用一条规范化重写模式”、“对循环执行分块变换”也同样是 Action。

详情可参考开放会议的[演示幻灯片](https://mlir.llvm.org/OpenMeetings/2023-02-23-Actions.pdf)与[会议录播](https://youtu.be/ayQSyekVa3c)。

### Transform 方言
可参考这场 EuroLLVM 主题演讲与[在线教程](https://mlir.llvm.org/docs/Tutorials/transform/)。

### 其他变更
- 新增对 [distinct 属性](https://mlir.llvm.org/docs/Dialects/Builtin/#distinctattribute)的支持。
- “资源（Resources）”（一种在 MLIR 上下文之外存储数据的机制）与“配置”现已可随 IR 一同序列化。