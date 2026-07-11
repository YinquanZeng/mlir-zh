# Action：基于 MLIR 的编译器追踪与调试机制
[TOC]

配套资料：本次功能演示的 MLIR 公开会议 [幻灯片](https://mlir.llvm.org/OpenMeetings/2023-02-23-Actions.pdf) 与[录播视频](https://youtu.be/ayQSyekVa3c)

## 概述
`Action` 是一种封装任意粒度变换逻辑的机制，框架可拦截这类 Action 用于调试、性能追踪，也支持代码层面跳过指定变换（原理对标 LLVM 中的 compiler fuel、debug counters）。
例如：执行单个 Pass、单次尝试匹配规范化 Pattern、循环分块（tile loop），都可以封装为一个 Action。

在 MLIR 中，Pass 与 Pattern 是封装通用 IR 变换的核心抽象。传统观测变换流程的手段是开启 IR 调试打印（如 `-mlir-print-ir-after-all`，每轮 Pass 后打印完整 IR）；还可通过 `-debug` 输出变换内部更细粒度日志。
但该方案存在扩展性缺陷：所有日志混杂在单一流中，文件体量巨大，事后人工检索成本极高；多轮编译日志收集、分析耗时严重，仅适用于小规模输入程序。

`Action` 框架不假设上层驱动程序的执行调度逻辑，仅提供一套标准化接口打通变换逻辑与外部观测/控制模块。Action 完整工作流如下：
1. 编译器开发者自定义 `Action` 类，代表待封装的变换或工具逻辑；
2. 根据需求拆分独立变换单元，通过 `MLIRContext` 分发执行；
3. 外部模块向 Action 管理器注册**Action Handler（动作处理器）**，实现变换执行前后的自定义逻辑。

文档不限制“外部模块”的具体实现形态，方便拓展各类定制化处理器。

## 将变换逻辑封装为 Action
无论是全新代码还是已有代码接入 Action 追踪，分为两步：1）定义 `Action` 子类；2）将变换逻辑包裹进 Lambda 回调。

Action 无粒度约束：最小可封装单次常量折叠，最大可封装整套 Pass 流水线。一个自定义 Action 标准定义模板：
```cpp
/// 自定义 Action 最简实现：继承 tracing::ActionImpl
class MyCustomAction : public tracing::ActionImpl<MyCustomAction> {
public:
  using Base = tracing::ActionImpl<MyCustomAction>;
  /// Action 构造入参为 IRUnit 数组，IRUnit 可为 Operation / Block / Region，
  /// 用于标识本次变换影响的 IR 上下文单元
  MyCustomAction(ArrayRef<IRUnit> irUnits)
      : Base(irUnits) {}
  /// 全局唯一标识标签，日志过滤、计数器匹配时使用
  static constexpr StringLiteral tag = "unique-tag-for-my-action";
  /// Action 功能描述文本
  static constexpr StringLiteral desc =
      "This action will encapsulate a some very specific transformation";
};
```

通过 `MLIRContext::executeAction` 分发执行该 Action，将变换逻辑作为回调传入：
```cpp
context->executeAction<ApplyPatternAction>(
    [&]() {
      rewriter.setInsertionPoint(op);

      ... // 变换核心逻辑
    },
    /*IRUnits=*/{op, region});
```

Action 可携带任意自定义负载数据，扩展示例如下：
```cpp
/// 自定义 Action 可新增任意成员变量承载上下文数据
class MyCustomAction : public tracing::ActionImpl<MyCustomAction> {
public:
  using Base = tracing::ActionImpl<MyCustomAction>;
  /// 构造函数可拓展自定义参数
  MyCustomAction(ArrayRef<IRUnit> irUnits, int count, PaddingStyle padding)
      : Base(irUnits), count(count), padding(padding) {}
  static constexpr StringLiteral tag = "unique-tag-for-my-action";
  static constexpr StringLiteral desc =
      "This action will encapsulate a some very specific transformation";
  // 自定义负载字段
  int count;
  PaddingStyle padding;
};
```

分发时需按构造函数顺序传入额外参数：
```cpp
context->executeAction<ApplyPatternAction>(
    [&]() {
      rewriter.setInsertionPoint(op);

      ...
    },
    /*IRUnits=*/{op, region},
    /*count=*/count,
    /*padding=*/padding);
```

## 拦截捕获 Action
所有通过 Action 封装的变换，均可向 `MLIRContext` 注册处理器进行拦截：
```cpp
  // 可注册到上下文的 Action Handler 函数签名
  using HandlerTy =
      std::function<void(function_ref<void()>, const tracing::Action &)>;

  /// 注册全局 Action 处理器；传入 nullptr 可清空已注册处理器
  void registerActionHandler(HandlerTy handler);
```

Handler 接收两个参数：
1. 包裹变换逻辑的回调函数；
2. 当前执行的 Action 对象只读引用。

Handler 完全掌控执行流程：可直接返回、不调用回调，**跳过本次变换执行**。

## MLIR 内置开箱即用 Action 处理器
MLIR 预实现了多款通用处理器，绝大多数基于 MLIR 开发的编译器可直接使用。

### Debug Counters（调试计数器）
定位编译 bug 时，**二分调试法（bisection）** 是高效根因定位手段。`Debug Counters` 为 Action 提供二分调试能力：为指定 Action 绑定计数器，通过数值控制该 Action 是否执行。

计数器由 `skip`（跳过次数）与 `count`（执行次数）两个参数控制：
- `skip`：跳过前 N 次 Action 执行；负值代表永不跳过；
- `count`：跳过完成后，最多执行 N 次；负值代表无次数上限、持续执行。

示例配置：`skip=47`、`count=2`：前47次直接跳过，第48、49次正常执行，后续全部禁止执行。
配合自动化脚本遍历计数器参数，可精准定位触发 bug 的单次 Action 执行。

> 注意：DebugCounter 处理器不支持多线程编译，仅可在关闭多线程的 MLIRContext 中使用（启动参数 `-mlir-disable-threading`）。

#### 命令行配置参数
`mlir-debug-counter` 主参数，接收逗号分隔键值对：`<action标签>-skip=数值` / `<action标签>-count=数值`。
以前文 `MyCustomAction` 为例：
```shell
$ mlir-opt foo.mlir -mlir-debug-counter=unique-tag-for-my-action-skip=47,unique-tag-for-my-action-count=2
```

上述配置会跳过前47次 `MyCustomAction`，仅执行2次后永久禁用。

> 限制：单个 Action 仅支持一组 skip/count，无法配置多段分段跳过/执行序列。

`mlir-print-debug-counter` 参数可在编译结束后打印全部计数器统计，输出格式：
```shell
DebugCounter counters:
<action-tag>                   : {<current-count>,<skip>,<count>}
```

示例：统计 Action 总执行次数、永久开启执行：
```shell
$ mlir-opt foo.mlir -mlir-debug-counter=unique-tag-for-my-action-skip=-1 -mlir-print-debug-counter --pass-pipeline="builtin.module(func.func(my-pass))" --mlir-disable-threading

DebugCounter counters:
unique-tag-for-my-action         : {370,-1,-1}
```

### ExecutionContext（执行上下文）
`ExecutionContext` 是一套可组合的组件，整合编译器调试工具通用能力，作为 Handler 注册到 MLIRContext：


核心能力：全局追踪所有 Action，维护线程独立的 Action 调用栈；作为中间层调度 Action 执行流程，支持调试器注入、人工控制执行。

1. **Observer（观测器）**：可注册多个。每次 Action 分发时，执行变换前后都会遍历通知全部 Observer；
2. **BreakpointManager（断点管理器）**：可注册多个。Action 分发时依次匹配管理器，命中有效断点则触发上层回调，未命中则直接执行变换；
3. **全局控制回调**：同一时间仅允许注册一个，断点命中时触发。返回 `Control` 枚举控制后续流程：
```cpp
/// 供上层调试器控制 Action 执行行为的枚举
enum Control {
  Apply = 1,  // 正常执行当前 Action
  Skip = 2,   // 跳过当前 Action
  Step = 3,   // 执行当前 Action，下一层任意嵌套 Action 前暂停
  Next = 4,   // 执行当前 Action，当前 Action 结束后暂停
  Finish = 5  // 执行当前 Action，仅退出最外层父算子后暂停；无外层算子则持续运行
};
```

#### 调试器交互钩子
MLIR 内置适配 gdb/lldb 的交互式调试回调，两种启用方式：
1. 代码手动挂载：`mlir::setupDebuggerExecutionContextHook(executionContext);`
2. mlir-opt 命令行参数：`--mlir-enable-debugger-hook`

该运行时对外暴露一组 C API，调试器可调用实现：
- 按 Action 标签、IR 源码行列号设置断点；
- 动态修改返回的 `Control` 控制指令；
- 维护浏览游标，遍历、检查当前 Action 绑定的 IR。

该实现可作为自定义程序调度控制逻辑的参考样例。

#### Logging Observer（日志观测器）
内置日志输出观测器，将所有 Action 执行记录写入指定文件。
mlir-opt 使用参数：
- `--log-actions-to=<filename>`：输出日志文件路径；
- `--log-mlir-actions-filter=<FileLineCol>`：按 IR 源码行列过滤输出日志。

> 注意：当前日志观测器非线程安全，多线程编译场景不可用。
