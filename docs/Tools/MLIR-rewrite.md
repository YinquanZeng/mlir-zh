# 简体中文翻译
# MLIR重写工具
用于简化**.mlir**文件改写操作的工具。下文会介绍内置改写规则及使用方式。

**备注**：该工具仍处于开发初期阶段。现阶段它更像是实用功能合集，尚未成型为成熟工具。实际使用时，可在分支内按需修改代码，例如注册方言、编写改写逻辑，以此完成名称替换、归集通用工具函数、辅助代码迁移，后续再逐步完善整合。待功能稳定可用后，会参照**mlir-opt**的代码架构进行重构。

## 简易名称替换
依据子字符串，对指定算子进行名称替换。
匹配替换逻辑采用LLVM正则替换规则，算子名称则通过普通字符串比对判定。

### 使用示例
```bash
mlir-rewrite input.mlir -o output.mlir --simple-rename \
   --simple-rename-op-name="test.concat" --simple-rename-match="axis" \
                                         --simple-rename-replace="bxis"
```
该命令会将**test.concat**算子对应代码范围内，所有`axis`字符串统一替换为`bxis`。