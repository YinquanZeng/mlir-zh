# Transform 方言教程

MLIR 通过 **Transform 方言** 支持以声明式规范来控制编译器变换。它允许使用者直接利用编译器 IR 本身来发起编译器变换请求：这些变换描述既可以嵌入到被变换的原始 IR 中（类似编译指示 pragma 的用法），也可以独立提供（类似调度语言的模式）。

本教程将介绍 MLIR Transform 方言的核心概念与相关基础设施，并结合三个实际使用场景进行演示：
- 组合（上游）MLIR 中已有的 Transform 方言操作，执行一系列优化变换，为 MLIR 线性代数运算生成高效代码。
- 定义全新的 Transform 方言操作，并改造已有的变换代码，使其适配 Transform 方言的基础设施。
- 在带有自定义方言、变换与 Pass 的下游非主线（out-of-tree）项目中搭建并使用 Transform 方言基础设施。

完成本教程学习后，读者将能够在工作中应用 Transform 方言，并在需要时对其进行扩展。学习本教程需要具备 MLIR 基础知识，可参考 [Toy 教程](../../Tutorials/Toy/_index.zh.md) 入门 MLIR。

本教程包含以下章节：
- [第 0 章](../../Tutorials/transform/Ch0.zh.md)：「结构化」Linalg 运算入门
- [第 1 章](../../Tutorials/transform/Ch1.zh.md)：组合已有变换
- [第 2 章](../../Tutorials/transform/Ch2.zh.md)：添加简单的新型变换操作
- [第 3 章](../../Tutorials/transform/Ch3.zh.md)：超越简单变换操作
- [第 4 章](../../Tutorials/transform/Ch4.zh.md)：用变换操作匹配负载 IR
- [第 H 章](../../Tutorials/transform/ChH.zh.md)：复现 Halide 调度

本教程对应的代码位于 `mlir/Examples/transform` 目录，对应的测试用例位于 `mlir/test/Examples/transform` 目录。