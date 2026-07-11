# Toy 教程

本教程将带你从零实现一门基于 MLIR 的简易 Toy 语言，旨在系统介绍 MLIR 的核心概念；重点讲解**方言（Dialect）** 如何便捷地支持语言特有的语法结构与编译变换，同时提供一条平滑降级到 LLVM 或其他代码生成基础设施的路径。本教程的整体设计参考了 [LLVM Kaleidoscope 教程](https://llvm.org/docs/tutorial/MyFirstLanguageFrontend/index.html) 的模式。

另一套优质入门资源是 2020 年 LLVM 开发者大会的分享：
- 线上[录播](https://www.youtube.com/watch?v=Y4SvqTtOIDk)（该链接为境外站点，当前环境无法访问）
- 配套[幻灯片](https://llvm.org/devmtg/2020-09/slides/MLIR_Tutorial.pdf)

本教程默认你已克隆并完成 MLIR 的编译构建；若尚未准备环境，请先参阅 [MLIR 入门指南](../../../getting_started/)。

本教程共分为以下章节：
- [第 1 章](../../Tutorials/Toy/Ch-1.zh.md)：Toy 语言简介与抽象语法树（AST）定义
- [第 2 章](../../Tutorials/Toy/Ch-2.zh.md)：遍历 AST 生成 MLIR 方言，讲解 MLIR 基础概念。本章将演示如何为自定义操作逐步附加语义
- [第 3 章](../../Tutorials/Toy/Ch-3.zh.md)：基于模式重写系统实现高层语言专属优化
- [第 4 章](../../Tutorials/Toy/Ch-4.zh.md)：借助接口（Interfaces）编写与方言无关的通用变换。本章将展示如何将方言专属信息接入形状推导、函数内联等通用变换流程
- [第 5 章](../../Tutorials/Toy/Ch-5.zh.md)：部分降级（Partial Lowering）到更低层级方言。我们会将部分高层语言语义转换为通用的仿射（Affine）方言以开展优化
- [第 6 章](../../Tutorials/Toy/Ch-6.zh.md)：降级到 LLVM 并完成代码生成。本章以 LLVM IR 为代码生成目标，详细讲解降级框架的更多能力
- [第 7 章](../../Tutorials/Toy/Ch-7.zh.md)：扩展 Toy：支持复合类型。本章将演示如何在 MLIR 中添加自定义类型，以及它如何融入现有编译流水线

[第一章](Ch-1.md) 将正式开启 Toy 语言与 AST 的讲解。