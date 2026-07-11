# mlir-opt 使用指南
`mlir-opt` 是命令行工具，用于在 MLIR 中间表示上执行 Pass 优化与层级 lowering 转换。
本文档会讲解 `mlir-opt` 的基础用法、实操示例，以及开发调试常用技巧。

前置依赖：
- [从源码编译 MLIR](/getting_started/)
- [MLIR 语言参考手册](/docs/LangRef/)

[TOC]

## mlir-opt 基础介绍
`mlir-opt` 工具会将文本格式 IR 或字节码 IR 加载至内存数据结构，可选择执行一组 Pass 流水线，最终将 IR 序列化输出（默认输出文本格式）。
该工具定位为**测试、调试专用工具**。

编译完整 MLIR 工程后，二进制文件 `mlir-opt` 位于 `build/bin` 目录，是执行 Pass、层级转换、输出调试与诊断信息的入口。

直接不带任何参数运行 `mlir-opt`：会从标准输入读取文本/字节码 IR，完成语法解析与合法性校验，再将格式化文本 IR 输出至标准输出。这是快速校验 MLIR 代码语法是否合法的常用方式。

执行 `mlir-opt --help` 可查看全部命令行参数（参数总数近千个）。
每个 Pass 都对应独立命令行参数，但官方更推荐使用 `--pass-pipeline` 统一编排流水线，而非零散传递单个 Pass 参数。

## 执行单个 Pass
下面以 [`convert-to-llvm`](/docs/Passes/#-convert-to-llvm) Pass 为例，该 Pass 会将所有受支持的方言转换为 `llvm` 方言，处理如下 IR 代码：
```mlir
// mlir/test/Examples/mlir-opt/ctlz.mlir
module {
  func.func @main(%arg0: i32) -> i32 {
    %0 = math.ctlz %arg0 : i32
    func.return %0 : i32
  }
}
```

完成 MLIR 编译后，在 `llvm-project` 根目录执行下述命令：
```bash
build/bin/mlir-opt --pass-pipeline="builtin.module(convert-math-to-llvm)" mlir/test/Examples/mlir-opt/ctlz.mlir
```

输出结果：
```mlir
module {
  func.func @main(%arg0: i32) -> i32 {
    %0 = "llvm.intr.ctlz"(%arg0) <{is_zero_poison = false}> : (i32) -> i32
    return %0 : i32
  }
}
```

> 说明：文中 `llvm` 指代 MLIR 内置 `llvm` 方言；若要生成原生 LLVM IR，还需通过 `mlir-translate` 做后续处理。

## 带配置参数的 Pass 执行方式
本节演示如何运行携带自定义配置项的 Pass。
下述 IR 包含多层循环，存在较差缓存局部性：
```mlir
// mlir/test/Examples/mlir-opt/loop_fusion.mlir
module {
  func.func @producer_consumer_fusion(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
    %0 = memref.alloc() : memref<10xf32>
    %1 = memref.alloc() : memref<10xf32>
    %cst = arith.constant 0.000000e+00 : f32
    affine.for %arg2 = 0 to 10 {
      affine.store %cst, %0[%arg2] : memref<10xf32>
      affine.store %cst, %1[%arg2] : memref<10xf32>
    }
    affine.for %arg2 = 0 to 10 {
      %2 = affine.load %0[%arg2] : memref<10xf32>
      %3 = arith.addf %2, %2 : f32
      affine.store %3, %arg0[%arg2] : memref<10xf32>
    }
    affine.for %arg2 = 0 to 10 {
      %2 = affine.load %1[%arg2] : memref<10xf32>
      %3 = arith.mulf %2, %2 : f32
      affine.store %3, %arg1[%arg2] : memref<10xf32>
    }
    return
  }
}
```

使用 [`affine-loop-fusion`](/docs/Passes/#-affine-loop-fusion) 循环融合 Pass 处理，命令如下：
```bash
build/bin/mlir-opt --pass-pipeline="builtin.module(affine-loop-fusion)" mlir/test/Examples/mlir-opt/loop_fusion.mlir
```

执行后会完成循环融合，输出：
```mlir
module {
  func.func @producer_consumer_fusion(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
    %alloc = memref.alloc() : memref<1xf32>
    %alloc_0 = memref.alloc() : memref<1xf32>
    %cst = arith.constant 0.000000e+00 : f32
    affine.for %arg2 = 0 to 10 {
      affine.store %cst, %alloc[0] : memref<1xf32>
      affine.store %cst, %alloc_0[0] : memref<1xf32>
      %0 = affine.load %alloc_0[0] : memref<1xf32>
      %1 = arith.mulf %0, %0 : f32
      affine.store %1, %arg1[%arg2] : memref<10xf32>
      %2 = affine.load %alloc[0] : memref<1xf32>
      %3 = arith.addf %2, %2 : f32
      affine.store %3, %arg0[%arg2] : memref<10xf32>
    }
    return
  }
}
```

该 Pass 支持自定义参数控制行为，例如参数 `fusion-compute-tolerance`，释义为「融合循环时可容忍的额外计算量增长比例」。
若将该参数设为 0，Pass 将不再执行循环融合，命令：
```bash
build/bin/mlir-opt --pass-pipeline="builtin.module(affine-loop-fusion{fusion-compute-tolerance=0})" \
mlir/test/Examples/mlir-opt/loop_fusion.mlir
```

输出结果维持原始三层循环结构，无融合：
```mlir
module {
  func.func @producer_consumer_fusion(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
    %alloc = memref.alloc() : memref<10xf32>
    %alloc_0 = memref.alloc() : memref<10xf32>
    %cst = arith.constant 0.000000e+00 : f32
    affine.for %arg2 = 0 to 10 {
      affine.store %cst, %alloc[%arg2] : memref<10xf32>
      affine.store %cst, %alloc_0[%arg2] : memref<10xf32>
    }
    affine.for %arg2 = 0 to 10 {
      %0 = affine.load %alloc[%arg2] : memref<10xf32>
      %1 = arith.addf %0, %0 : f32
      affine.store %1, %arg0[%arg2] : memref<10xf32>
    }
    affine.for %arg2 = 0 to 10 {
      %0 = affine.load %alloc_0[%arg2] : memref<10xf32>
      %1 = arith.mulf %0, %0 : f32
      affine.store %1, %arg1[%arg2] : memref<10xf32>
    }
    return
  }
}
```

### Pass 参数语法说明
传递 Pass 参数格式：`{option1=value1 option2=value2 ...}`，大括号内使用空格分隔多组 `键=值` 参数对。

## 命令行构建多级 Pass 流水线
`--pass-pipeline` 参数支持将多个 Pass 组合为完整流水线。
前文示例均使用最简流水线：单 Pass 挂载至顶层 `builtin.module` 操作上执行。
关于**Pass 挂载锚点**可参考文档：[Pass anchoring](/docs/PassManagement/#oppassmanager)，锚点定义了 Pass 仅能在指定 Operation 节点上运行。

绝大多数 Pass 的锚点是 `builtin.module`；若在 `builtin.module(pass-name)` 内部传入锚点为其他 Operation 的 Pass，该 Pass 不会生效。

### 串联多个 Pass
流水线字符串内使用英文逗号分隔多个 Pass，格式示例：
`--pass-pipeline="builtin.module(pass1,pass2)"`
Pass 会按书写顺序依次执行。

### 多层嵌套锚点流水线写法
若 Pass 拥有非顶层的锚点，流水线必须书写对应层级嵌套结构。
以下 IR 包含冗余计算，且冗余代码分布在两层不同嵌套结构中：
```mlir
module {
  module {
    func.func @func1(%arg0: i32) -> i32 {
      %0 = arith.addi %arg0, %arg0 : i32
      %1 = arith.addi %arg0, %arg0 : i32
      %2 = arith.addi %0, %1 : i32
      func.return %2 : i32
    }
  }

  gpu.module @gpu_module {
    gpu.func @func2(%arg0: i32) -> i32 {
      %0 = arith.addi %arg0, %arg0 : i32
      %1 = arith.addi %arg0, %arg0 : i32
      %2 = arith.addi %0, %1 : i32
      gpu.return %2 : i32
    }
  }
}
```

下述流水线仅对两层 `builtin.module` 内部的 `func.func` 执行 CSE（公共子表达式消除），同时执行 canonicalize 规范化与 convert-to-llvm 转换：
```bash
build/bin/mlir-opt mlir/test/Examples/mlir-opt/ctlz.mlir --pass-pipeline='
    builtin.module(
        builtin.module(
            func.func(cse,canonicalize),
            convert-to-llvm
        )
    )'
```

输出中 `gpu.module` 内部无任何优化处理，保持原样：
```mlir
module {
  module {
    llvm.func @func1(%arg0: i32) -> i32 {
      %0 = llvm.add %arg0, %arg0 : i32
      %1 = llvm.add %0, %0 : i32
      llvm.return %1 : i32
    }
  }
  gpu.module @gpu_module {
    gpu.func @func2(%arg0: i32) -> i32 {
      %0 = arith.addi %arg0, %arg0 : i32
      %1 = arith.addi %arg0, %arg0 : i32
      %2 = arith.addi %0, %1 : i32
      gpu.return %2 : i32
    }
  }
}
```

### 嵌套锚点流水线性能优势
使用嵌套锚点定义流水线还有性能收益：带锚点的 Pass 可以在 IR 子集上并行执行，提升多线程运行效率与线程内缓存局部性。
举例：即便 Pass 不限制锚点为 `func.func`，`builtin.module(func.func(cse, canonicalize))` 的执行效率也高于 `builtin.module(cse, canonicalize)`。

流水线文本语法完整规范见文档：[the docs](/docs/PassManagement/#textual-pass-pipeline-specification)
Pass 基础设施通用介绍：[Pass Infrastructure](/docs/PassManagement/#)

## 高频实用命令行参数
- `--debug`：打印所有 `LLVM_DEBUG` 宏输出的调试日志
- `--debug-only="my-tag"`：仅打印标记为 `my-tag` 的调试日志；对应源码文件中需定义 `#define DEBUG_TYPE "my-tag"`，常用于只查看单个 Pass 的调试信息
  - `"greedy-rewriter"`：仅打印贪心重写引擎的匹配、应用日志
  - `"dialect-conversion"`：仅打印方言转换框架的转换流程日志
- `--emit-bytecode`：输出 MLIR 字节码格式文件
- `--mlir-pass-statistics`：打印所有执行 Pass 的统计数据，基于 [pass statistics](/docs/PassManagement/#pass-statistics) 机制生成
- `--mlir-print-ir-after-all`：每执行完一个 Pass 后打印完整 IR
  - 配套参数：`--mlir-print-ir-after-change`、`--mlir-print-ir-after-failure`；同时存在 `before` 系列参数（执行 Pass 前打印 IR）
  - IR 打印配套：搭配 `--mlir-print-ir-tree-dir` 可将每一步 IR 输出至指定目录分层文件，替代终端大批量打印，便于分文件对比查看
- `--mlir-timing`：输出每个 Pass 的执行耗时统计

## 延伸阅读
- [Pass 完整列表](/docs/Passes/)
- [方言完整列表](/docs/Dialects/)