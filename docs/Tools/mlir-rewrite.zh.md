# mlir-rewrite
该工具用于简化 .mlir 文件的重写工作，内置了若干重写能力，下文将介绍相关功能与使用方法。

> 注意：该工具目前仍处于极早期开发阶段。与其说是完整工具，不如说是一套逐步扩充的实用函数集合。当前推荐的使用方式是在代码分支上按需定制修改（如注册方言、添加重写逻辑等），以此辅助完成重命名、向上游贡献实用工具函数、为其他开发者的迁移工作提供便利，最终逐步完善成型。待工具具备真正可用的完整功能后，应参照 mlir-opt 的架构进行重构。

[TOC]

## simple-rename（简单重命名）
该功能针对指定运算（op），基于子串匹配完成内容重命名。其中文本的匹配与替换基于 LLVM 的正则替换（regex sub）实现，运算名称则通过普通字符串比较匹配。使用示例如下：

```
mlir-rewrite input.mlir -o output.mlir --simple-rename \
   --simple-rename-op-name="test.concat" --simple-rename-match="axis" \
                                         --simple-rename-replace="bxis"
```

该命令的作用是：在所有 `test.concat` 运算对应的文本范围内，将子串 `axis` 替换为 `bxis`。
