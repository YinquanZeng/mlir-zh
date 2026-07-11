# 备注基础设施（Remark Infrastructure）

备注（Remark）是编译器输出的**结构化、同时支持人类阅读与机器解析的记录**，用于传达以下信息：
- 已应用的编译变换
- 未生效的优化
- 编译决策的背后原因

**`RemarkEngine`（备注引擎）** 会在编译过程中收集所有备注，并将其分发到可插拔的**流输出器（Streamer）**。默认情况下，MLIR 与 LLVM 的 [`llvm::remarks`](https://llvm.org/docs/Remarks.html) 基础设施深度集成，支持以下能力：
- 在 Pass 执行过程中流式输出备注
- 序列化为 **YAML** 或 **LLVM 比特流（Bitstream）** 格式

***

## 总览
- **按需启用**：默认关闭，未启用时零运行时开销。
- **上下文级配置**：在 `MLIRContext` 上进行全局配置。
- **多格式支持**：可使用 LLVM 备注引擎（YAML / 比特流）或自定义流输出器。
- **四种类型**：`Passed`（已通过）、`Missed`（未命中）、`Failure`（失败）、`Analysis`（分析）。
- **轻量 API**：采用 `<<` 流式写入接口，风格与 MLIR 诊断体系一致。

***

## 架构
备注系统由两大核心组件构成：

### RemarkEngine（备注引擎）
备注引擎由 `MLIRContext` 持有，核心职责包括：
- 接收已完成的 `InFlightRemark`（进行中备注）对象
- 可选地将备注同步输出到 `DiagnosticEngine`（诊断引擎）
- 将备注分发到当前安装的流输出器

### MLIRRemarkStreamerBase
这是一个抽象的后端接口，仅包含一个核心钩子：

```cpp
virtual void streamOptimizationRemark(const Remark &remark) = 0;
```

默认实现为 **`MLIRLLVMRemarkStreamer`**，它负责将 `mlir::Remark` 适配为 LLVM 备注格式，并通过 `llvm::remarks::RemarkStreamer` 输出 YAML 或比特流格式。

**所有权链路：** `MLIRContext` → `RemarkEngine` → `MLIRRemarkStreamerBase`

***

## 备注类别
MLIR 内置四种备注类别：

### Passed（已通过）
表示优化或变换成功执行。

```
[Passed] RemarkName | Category:Vectorizer:myPass1 | Function=foo | Remark="vectorized loop", tripCount=128
```

### Missed（未命中）
表示优化未被应用，通常会附带可操作的反馈信息。

```
[Missed]  | Category:Unroll | Function=foo | Reason="tripCount=4 < threshold=256", Suggestion="increase unroll to 128"
```

### Failure（失败）
表示优化已尝试执行但未能完成。与 `Missed` 不同，该类型代表优化主动执行后出错，而非条件不满足直接跳过。

例如，当用户指定 `--use-max-register=100` 但寄存器分配器无法满足该约束时：

```
[Failed] Category:RegisterAllocator | Reason="Limiting to use-max-register=100 failed; it now uses 104 registers for better performance"
```

### Analysis（分析）
中性的信息输出，常用于性能分析与调试。

```
[Analysis] Category:Register | Remark="Kernel uses 168 registers"
[Analysis] Category:Register | Remark="Kernel uses 10kB local memory"
```

***

## 输出备注
使用 `remark::*` 辅助函数创建**进行中备注（in-flight remark）**，再通过 `<<` 运算符追加内容。

### 配置备注选项
每个备注支持四个字段（类型均为 `StringRef`）：

| 字段             | 说明                                   |
|------------------|----------------------------------------|
| **Name**         | 备注的唯一标识名称                     |
| **Category**     | 高层分类                               |
| **Sub-category** | 细粒度子分类                           |
| **Function**     | 备注所属的函数                         |

### 基础示例

```cpp
#include "mlir/IR/Remarks.h"

LogicalResult MyPass::runOnOperation() {
  Location loc = getOperation()->getLoc();

  auto opts = remark::RemarkOpts::name("VectorizeLoop")
                  .category("Vectorizer")
                  .subCategory("MyPass")
                  .function("foo");

  // Passed：变换执行成功
  remark::passed(loc, opts)
      << "vectorized loop"
      << remark::metric("tripCount", 128);

  // Analysis：信息类输出
  remark::analysis(loc, opts)
      << "Kernel uses 168 registers";

  // Missed：优化未应用（附带原因与建议）
  remark::missed(loc, opts)
      << remark::reason("tripCount={0} < threshold={1}", 4, 256)
      << remark::suggest("increase unroll factor to {0}", 128);

  // Failure：优化尝试执行但失败
  remark::failed(loc, opts)
      << remark::reason("unsupported pattern encountered");

  return success();
}
```

***

## 指标与辅助函数
所有辅助函数均支持 [LLVM formatv 格式化字符串](https://llvm.org/docs/ProgrammersManual.html#formatting-strings-the-formatv-function)，且采用惰性构建机制——备注禁用时不会产生任何运行时开销。

| 辅助函数                     | 说明                                     |
|------------------------------|------------------------------------------|
| `remark::metric(key, value)` | 添加结构化的键值对指标                   |
| `remark::add(fmt, ...)`      | `metric("Remark", ...)` 的简写形式       |
| `remark::reason(fmt, ...)`   | `metric("Reason", ...)` 的简写形式       |
| `remark::suggest(fmt, ...)`  | `metric("Suggestion", ...)` 的简写形式   |

### 字符串简写
直接追加普通字符串：

```cpp
remark::passed(loc, opts) << "vectorized loop";
```

等价于：

```cpp
remark::passed(loc, opts) << remark::metric("Remark", "vectorized loop");
```

### 自定义指标
添加结构化数据以提升机器可读性：

```cpp
remark::passed(loc, opts)
    << "loop optimized"
    << remark::metric("TripCount", 128)
    << remark::metric("VectorWidth", 4);
```

***

## 输出策略
`RemarkEngine` 支持可插拔的输出策略，用于控制哪些备注会被实际输出。

### RemarkEmittingPolicyAll（全输出策略）
无条件输出**所有**备注。

### RemarkEmittingPolicyFinal（最终生效策略）
仅输出每个代码位置的**最后一条**备注。该策略适用于多 Pass 编译器场景：早期 Pass 可能上报失败，但后续 Pass 成功完成优化，此时仅保留最终的成功结果。

**示例：仅成功的备注会被输出**

```cpp
auto opts = remark::RemarkOpts::name("Unroller").category("LoopUnroll");

// 第一个 Pass：上报失败
remark::failed(loc, opts) << "Loop could not be unrolled";

// 后续 Pass：上报成功（最终仅输出这条）
remark::passed(loc, opts) << "Loop unrolled successfully";
```

你也可以通过继承策略接口实现自定义策略。

***

## 启用备注

### 方案一：LLVM 备注流输出器（YAML 或比特流）
将备注持久化到文件，用于编译后分析：

```cpp
// 配置分类过滤
remark::RemarkCategories cats{
    /*passed=*/   "LoopUnroll",
    /*missed=*/   std::nullopt,
    /*analysis=*/ std::nullopt,
    /*failed=*/   "LoopUnroll"
};

// 使用最终生效策略
std::unique_ptr<remark::RemarkEmittingPolicyFinal> policy =
        std::make_unique<remark::RemarkEmittingPolicyFinal>();

remark::enableOptimizationRemarksWithLLVMStreamer(
    context, outputFile, llvm::remarks::Format::YAML, std::move(policy), cats);
```

**YAML 输出**（人类可读）：

```yaml
--- !Passed
pass:     Vectorizer:MyPass
name:     VectorizeLoop
function: foo
loc:      input.mlir:12:3
args:
  - Remark:    vectorized loop
  - tripCount: 128
```

**比特流格式**：紧凑的二进制格式，适用于大规模编译分析。

### 方案二：诊断引擎输出（无流输出器）
将备注同步输出到标准诊断通道：

```cpp
// 配置分类过滤
remark::RemarkCategories cats{
    /*passed=*/   "LoopUnroll",
    /*missed=*/   std::nullopt,
    /*analysis=*/ std::nullopt,
    /*failed=*/   "LoopUnroll"
};

// 使用最终生效策略
std::unique_ptr<remark::RemarkEmittingPolicyFinal> policy =
        std::make_unique<remark::RemarkEmittingPolicyFinal>();

remark::enableOptimizationRemarks(
    context,
    /*streamer=*/ nullptr,
    /*policy=*/ std::move(policy),
    cats,
    /*printAsEmitRemarks=*/ true);
```

### 方案三：自定义流输出器
实现自定义后端，支持特殊的输出格式：

```cpp
class MyStreamer : public MLIRRemarkStreamerBase {
public:
  void streamOptimizationRemark(const Remark &remark) override {
    // 自定义序列化逻辑
  }
};

auto streamer = std::make_unique<MyStreamer>();
remark::enableOptimizationRemarks(context, std::move(streamer), cats);
```