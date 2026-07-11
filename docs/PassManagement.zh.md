# Pass 基础设施（Pass Infrastructure）

[TOC]

Pass 是实现程序转换与优化的基础架构。本文概述 MLIR 中 Pass 基础设施的整体架构与使用方法。

参见 [MLIR 规范](LangRef.md)，了解更多 MLIR 及其核心特性（如 IR 结构、操作）的内容。

参见 [MLIR 重写入门](Tutorials/QuickstartRewrites.md)，快速上手 MLIR 中的图重写。如果转换涉及操作 DAG 的模式匹配，推荐从该文档入手。

## 操作级 Pass（Operation Pass）

在 MLIR 中，最核心的抽象与转换单元是[操作（operation）](LangRef.md/#operations)。因此，Pass 管理器被设计为可处理不同嵌套层级的操作实例。下文将 Pass 所处理的操作称为“当前操作”。

[Pass 管理器](#pass-manager)的结构与嵌套概念将在下文详细说明。MLIR 中所有 Pass 都派生自 `OperationPass`，且必须遵守以下约束；任何违反约束的行为都会在多线程等高级场景下引发异常：

*   不得读取当前操作的兄弟操作的状态，也不得访问这些兄弟操作嵌套的子操作。
    *   其他线程可能正在并行修改这些操作。
    *   允许读取祖先/父操作的状态。
*   不得修改当前操作嵌套范围之外的操作状态，包括在祖先/父块中添加、修改或删除其他操作。
    *   其他线程可能正在同时处理这些操作。
    *   例外：当前操作的属性（attribute）可自由修改，这是当前操作唯一允许被修改的部分（不允许修改操作数等内容）。
*   不得在多次 `runOnOperation` 调用之间保留可变的 Pass 状态。一个 Pass 可能会在多个不同操作上执行，且执行顺序没有保证。
    *   多线程场景下，单个 Pass 实例甚至不一定会在 IR 中的所有操作上执行。因此，Pass 不能依赖“会在所有操作上运行”这一假设。
*   不得持有任何全局可变状态（例如源文件中的静态变量）。所有可变状态都应由 Pass 实例自身维护。
*   必须支持拷贝构造
    *   Pass 管理器可能会创建 Pass 的多个实例，以并行处理多个操作。

### 操作无关的操作级 Pass（Op-Agnostic Operation Passes）

默认情况下，操作级 Pass 是**操作无关（op-agnostic）** 的，即它会作用于所属 Pass 管理器对应的操作类型上。这意味着一个 Pass 可以在多种不同类型的操作上运行。操作无关 Pass 在编写时不应假设其所运行的操作的具体类型，典型例子包括[规范化 Pass（Canonicalization）](Passes.md/#-canonicalize)与[公共子表达式消除 Pass（CSE）](Passes.md/#-cse)。

要编写一个操作无关的操作级 Pass，派生类必须满足以下要求：

*   继承自 CRTP 类 `OperationPass`。
*   重写虚方法 `void runOnOperation()`。

一个简单的 Pass 示例如下：

```cpp
/// 这里使用 CRTP 工具类 `PassWrapper` 提供必要的工具钩子。仅直接用 C++ 定义的 Pass 需要该类，
/// 声明式定义的 Pass 会使用更简洁的机制来提供这些工具。
struct MyOperationPass : public PassWrapper<MyOperationPass, OperationPass<>> {
  void runOnOperation() override {
    // 获取当前正在处理的操作
    Operation *op = getOperation();
    ...
  }
};
```

### 带过滤的操作级 Pass（Filtered Operation Pass）

如果 Pass 需要限制仅在特定类型或特定类别的操作上执行，可以在此基础上增加过滤机制，从而将“操作无关”的 Pass 转变为面向特定上下文的 Pass。Pass 的执行过滤有多种实现方式，适用于不同的上下文场景：

### 操作级 Pass：静态调度过滤

静态过滤可为 Pass 可调度的操作类型施加额外约束。这类过滤通常用于编写约束更强的 Pass，使其仅能在满足条件的操作上调度。例如，可以指定 Pass 仅在某一类操作上运行，或是仅在实现了特定接口、特型（trait），或满足其他适用于该操作所有实例的约束的操作上运行。以下是一个仅允许在实现了 `FunctionOpInterface` 的操作上调度的 Pass 示例：

```cpp
struct MyFunctionPass : ... {
  /// 该方法用于提供额外的静态过滤逻辑，返回 Pass 是否可以调度在给定操作类型上。
  bool canScheduleOn(RegisteredOperationName opInfo) const override {
    return opInfo.hasInterface<FunctionOpInterface>();
  }

  void runOnOperation() {
    // 这里可以安全地转换为 FunctionOpInterface，因为 canScheduleOn 保证了
    // 本 Pass 只会在实现该接口的操作上执行。
    FunctionOpInterface op = cast<FunctionOpInterface>(getOperation()); 
  }
};
```

当带静态过滤的 Pass 被添加到[特定操作 Pass 管理器](#oppassmanager)时，系统会断言 Pass 管理器对应的操作类型满足 Pass 的静态约束。当被添加到[操作无关 Pass 管理器](#oppassmanager)时，该 Pass 管理器及其内部包含的所有 Pass 都会继承这个 Pass 的静态约束。例如，若 Pass 按 `FunctionOpInterface` 过滤（如上例中的 `MyFunctionPass`），那么 Pass 管理器内**所有** Pass 执行时都只会考虑实现了 `FunctionOpInterface` 的操作。这一不变性需要特别注意：向操作无关 Pass 管理器中每添加一个 Pass，都会进一步收窄可调度的操作范围。请看以下示例：

```mlir
func.func @foo() {
  // ...
  return
}

module @someModule {
  // ...
}
```

如果我们对上述 MLIR 片段应用操作无关流水线 `any(cse,my-function-pass)`，它只会在 `foo` 函数操作上运行。这是因为 `my-function-pass` 带有静态过滤约束，仅调度在实现了 `FunctionOpInterface` 的操作上。请记住，整个 Pass 管理器都会继承该约束，因此 `someModule` 不会被任何 Pass 处理——包括原本可以在任意操作上调度的 `cse`。

#### 操作级 Pass：按操作类型静态过滤

上一节介绍了静态过滤 Pass 可调度操作类型的通用机制。MLIR 在该机制之上提供了语法糖，用于简化仅针对单一操作类型的 Pass 定义。此时只需向 `OperationPass` 基类传入目标操作类型，即可自动实现对该操作类型的过滤：

```cpp
/// 这里使用 CRTP 工具类 `PassWrapper` 提供必要的工具钩子。仅直接用 C++ 定义的 Pass 需要该类，
/// 声明式定义的 Pass 会使用更简洁的机制来提供这些工具。
struct MyFunctionPass : public PassWrapper<MyOperationPass, OperationPass<func::FuncOp>> {
  void runOnOperation() {
    // 获取当前正在处理的操作
    func::FuncOp op = getOperation();
  }
};
```

#### 操作级 Pass：按接口静态过滤

上一节介绍了静态过滤 Pass 可调度操作类型的通用机制。MLIR 在该机制之上提供了语法糖，用于简化仅针对特定操作接口的 Pass 定义。此时只需继承 `InterfacePass` 基类即可。该类与 `OperationPass` 类似，但需要传入目标接口类型，并自动实现对该接口的过滤：

```cpp
/// 这里使用 CRTP 工具类 `PassWrapper` 提供必要的工具钩子。仅直接用 C++ 定义的 Pass 需要该类，
/// 声明式定义的 Pass 会使用更简洁的机制来提供这些工具。
struct MyFunctionPass : public PassWrapper<MyOperationPass, InterfacePass<FunctionOpInterface>> {
  void runOnOperation() {
    // 获取当前正在处理的操作
    FunctionOpInterface op = getOperation();
  }
};
```

### 依赖方言（Dependent Dialects）

方言（Dialect）中的实体（操作、类型、属性等）在创建前必须先加载到 `MLIRContext` 中。在多线程 Pass 流水线开始执行前，也必须先加载所有相关方言。因此，如果一个 Pass 可能创建某个尚未保证加载的方言中的实体，就必须重写 `getDependentDialects()` 方法，显式声明所依赖的方言列表。
另请参见 [TableGen 规范](#tablegen-specification) 中的 `dependentDialects` 字段。

### 初始化（Initialization）

在某些场景下，Pass 可能包含动态构建的状态，且这些状态在每次 Pass 运行时重复计算的开销很高。例如使用基于 [PDL](Dialects/PDLOps.md) 的[模式匹配](PatternRewriter.md)时，模式会在运行时编译为字节码。针对这类场景，Pass 可以重写以下钩子来初始化这些重量级状态：

*   `LogicalResult initialize(MLIRContext *context)`

该钩子在整条 Pass 流水线的一次完整运行中仅执行一次，因此它无法访问 `runOnOperation` 调用时的运行时状态。具体来说，所有对 `MLIRContext` 的访问都应通过传入的 `context` 参数完成，禁止使用 `getContext`、`getOperation`、`getAnalysis` 等依赖单次运行状态的方法。
若初始化过程中发生错误，Pass 应输出错误诊断信息并返回 `failure()`，这将中止整条 Pass 流水线的执行。

## 分析管理（Analysis Management）

与转换 Pass 并列的重要概念是分析（Analysis）。概念上分析与转换 Pass 类似，区别在于分析仅计算特定操作的信息而不修改操作本身。在 MLIR 中，分析不是 Pass，而是独立的类，采用按需懒计算并缓存的机制，避免不必要的重复计算。MLIR 中的分析必须满足以下要求：

*   提供合法的构造函数，参数为 `Operation*`，或 `Operation*` 与 `AnalysisManager &`。
    *   应通过传入的 `AnalysisManager &` 查询所需的依赖分析。
*   不得修改传入的操作。

分析可以提供额外的钩子以控制各类行为：

*   `bool isInvalidated(const AnalysisManager::PreservedAnalyses &)`

给定一个已保留分析集合，该方法返回分析是否应当被判定为失效。这支持更细粒度的失效判断：某些分析虽未被显式标记为保留，但根据其他性质（如其他分析的保留情况）可能仍然有效（或失效）。如果分析依赖其他分析，则必须同时检查依赖项是否已失效。

### 查询分析

`OperationPass` 基类提供了工具方法，用于查询和保留当前处理操作的分析。

*   OperationPass 自动提供以下查询分析的工具方法：
    *   `getAnalysis<>`
        -   获取当前操作的分析，若不存在则构建。
    *   `getCachedAnalysis<>`
        -   仅在当前操作的分析已存在时获取，不主动构建。
    *   `getCachedParentAnalysis<>`
        -   仅在指定父操作的分析已存在时获取，不主动构建。
    *   `getCachedChildAnalysis<>`
        -   仅在指定子操作的分析已存在时获取，不主动构建。
    *   `getChildAnalysis<>`
        -   获取指定子操作的分析，若不存在则构建。

结合上面定义的示例 Pass，来看一些用法：

```cpp
/// 一个示例分析类
struct MyOperationAnalysis {
  // 基于传入的操作计算分析结果
  MyOperationAnalysis(Operation *op);
};

struct MyOperationAnalysisWithDependency {
  MyOperationAnalysisWithDependency(Operation *op, AnalysisManager &am) {
    // 请求其他分析作为依赖
    MyOperationAnalysis &otherAnalysis = am.getAnalysis<MyOperationAnalysis>();
    ...
  }

  bool isInvalidated(const AnalysisManager::PreservedAnalyses &pa) {
    // 检查自身及其依赖的分析是否被判定为失效
    return !pa.isPreserved<MyOperationAnalysisWithDependency>() ||
           !pa.isPreserved<MyOperationAnalysis>();
  }
};

void MyOperationPass::runOnOperation() {
  // 查询当前操作的 MyOperationAnalysis
  MyOperationAnalysis &myAnalysis = getAnalysis<MyOperationAnalysis>();

  // 查询当前操作的 MyOperationAnalysis 缓存实例，不存在则不计算
  auto optionalAnalysis = getCachedAnalysis<MyOperationAnalysis>();
  if (optionalAnalysis)
    ...

  // 查询当前操作的父操作的 MyOperationAnalysis 缓存实例，不存在则不计算
  auto optionalAnalysis = getCachedParentAnalysis<MyOperationAnalysis>();
  if (optionalAnalysis)
    ...
}
```

### 保留分析

被 Pass 查询后构建的分析会被缓存，避免后续重复请求时不必要的计算。为防止分析结果过期，Pass 默认会使所有分析失效。若要避免失效，Pass 必须显式标记已知仍然有效的分析。

*   所有 Pass 类都自动提供以下保留分析的工具方法：
    *   `markAllAnalysesPreserved`
    *   `markAnalysesPreserved<>`

```cpp
void MyOperationPass::runOnOperation() {
  // 标记所有分析均为保留状态。当 Pass 可以保证未执行任何转换时适用。
  markAllAnalysesPreserved();

  // 标记特定分析为保留状态。当执行了部分转换，但某些分析不受影响或被显式保留时使用。
  markAnalysesPreserved<MyAnalysis, MyAnalyses...>();
}
```

## Pass 失败（Pass Failure）

MLIR 允许 Pass 优雅地失败。当 Pass 的某些不变性被破坏、可能导致 IR 处于无效状态时，就会触发失败。遇到这种情况时，Pass 可以通过 `signalPassFailure` 方法直接向 Pass 管理器发送失败信号。如果某个 Pass 在执行中发出失败信号，流水线中后续的 Pass 都将停止执行，且顶层的 `PassManager::run` 调用会返回 `failure`。

```cpp
void MyOperationPass::runOnOperation() {
  // 不变性被破坏时发出失败信号
  if (some_broken_invariant)
    return signalPassFailure();
}
```

## Pass 管理器（Pass Manager）

前面几节介绍了不同类型的 Pass 及其不变性。本节介绍 Pass 管理器的概念，以及如何用它配置和调度 Pass 流水线。Pass 管理主要涉及两个类：`PassManager` 和 `OpPassManager`。`PassManager` 是顶层入口，包含整条 Pass 流水线的各类配置；`OpPassManager` 用于调度在特定嵌套层级运行的 Pass。顶层的 `PassManager` 同时也兼具 `OpPassManager` 的功能。

### OpPassManager

`OpPassManager` 本质上是一组 Pass 的集合，这些 Pass 被锚定在指定的嵌套层级的操作上执行。Pass 管理器可以是**特定操作（op-specific）**的（锚定在某一种具体操作类型上），也可以是**操作无关（op-agnostic）**的（不限制具体操作，可在所有符合条件的操作类型上执行）。作为 Pass 管理器锚点的操作类型必须满足以下要求：

*   必须已注册，且标记了 [`IsolatedFromAbove`](Traits/#isolatedfromabove) 特型。
    *   Pass 不应修改当前处理操作之上或同级的操作。如果操作不具备隔离性，可能会意外修改或遍历不该访问的操作的 SSA 使用列表。

可通过 `addPass` 向 Pass 管理器中添加 Pass。

`OpPassManager` 通常通过 `nest<OpT>` 或 `nestAny` 方法，在已有的 `OpPassManager` 中显式嵌套流水线来创建。前者指定嵌套 Pass 管理器所处理的操作类型；后者嵌套一个操作无关的 Pass 管理器，可在任意符合条件的操作类型上运行。这里的“嵌套”对应 IR 中[区域（Region）](LangRef.md/#regions)的[结构嵌套关系](Tutorials/UnderstandingTheIRStructure.md)。

例如，以下 `.mlir` 文件：

```mlir
module {
  spirv.module "Logical" "GLSL450" {
    func @foo() {
      ...
    }
  }
}
```

具有如下嵌套结构：

```
`builtin.module`
  `spirv.module`
    `spirv.func`
```

以下示例构建了一条适配上述结构的流水线：

```cpp
// 创建顶层 PassManager
auto pm = PassManager::on<ModuleOp>(ctx);

// 在顶层模块操作上添加一个 Pass
pm.addPass(std::make_unique<MyModulePass>());

// 嵌套一个 Pass 管理器，处理直接位于顶层模块下的 spirv.module 操作
OpPassManager &nestedModulePM = pm.nest<spirv::ModuleOp>();
nestedModulePM.addPass(std::make_unique<MySPIRVModulePass>());

// 再嵌套一个 Pass 管理器，处理嵌套在 SPIRV 模块内的函数
OpPassManager &nestedFunctionPM = nestedModulePM.nest<func::FuncOp>();
nestedFunctionPM.addPass(std::make_unique<MyFunctionPass>());

// 嵌套一个操作无关的 Pass 管理器。它会在任意符合条件的操作上运行，
// 例如 func.func、spirv.func、spirv.module、builtin.module 等
OpPassManager &nestedAnyPM = nestedModulePM.nestAny();
nestedAnyPM.addPass(createCanonicalizePass());
nestedAnyPM.addPass(createCSEPass());

// 在顶层模块上运行 Pass 管理器
ModuleOp m = ...;
if (failed(pm.run(m)))
    ... // 某个 Pass 发出了失败信号
```

上述 Pass 管理器包含如下流水线结构：

```
OpPassManager<ModuleOp>
  MyModulePass
  OpPassManager<spirv::ModuleOp>
    MySPIRVModulePass
    OpPassManager<func::FuncOp>
      MyFunctionPass
    OpPassManager<>
      Canonicalizer
      CSE
```

这些流水线每次只在一个操作上执行。也就是说，对于一系列连续的 `func::FuncOp` 级 Pass，会先在第一个函数上执行全部 Pass，再在第二个函数上执行全部 Pass，依此类推直到整个程序处理完毕。这种机制有诸多优势：

*   提升编译器的缓存命中率，因为每次只处理一个函数，而非遍历整个程序。
*   提升多线程性能：减少了需要调度的任务数量，同时提高了单个任务的执行效率。每条完整的函数级流水线都可以异步地在各个函数上运行。

## 动态 Pass 流水线（Dynamic Pass Pipelines）

在某些场景下，在一个 Pass 内部运行另一条 Pass 流水线会很有用，可以基于当前操作的某些不变性进行动态配置或过滤。例如，[内联 Pass](Passes.md/#-inline) 在执行内联时可能希望运行过程内简化 Pass，以获得更优的代价模型和更好的内联效果。为此，Pass 可以通过 `LogicalResult Pass::runPipeline(OpPassManager &, Operation *)` 方法，在当前操作或其嵌套的任意子操作上运行任意 `OpPassManager`。该方法返回动态流水线执行成功或失败，与顶层 `PassManager::run` 方法的返回语义一致。简单示例如下：

```cpp
void MyModulePass::runOnOperation() {
  ModuleOp module = getOperation();
  if (hasSomeSpecificProperty(module)) {
    OpPassManager dynamicPM("builtin.module");
    ...; // 构建动态流水线
    if (failed(runPipeline(dynamicPM, module)))
      return signalPassFailure();
  }
}
```

注意：尽管上例中动态流水线是在 `runOnOperation` 方法内构建的，但这并非必要做法。`OpPassManager` 类支持安全的拷贝构造，因此在可能的情况下应缓存流水线实例。

当 Pass 流水线需要以嵌套方式运行，即无法与主流水线一起静态调度时，就应使用本节介绍的机制。尤其要注意，通常不应在 Pass 内部直接构造 `PassManager`。使用 `runPipeline` 还能确保所有分析、[插桩（instrumentation）](#pass-instrumentation) 以及其他 Pass 管理器相关组件都能与动态流水线协同工作。

## 实例级 Pass 选项（Instance Specific Pass Options）

MLIR 提供了内置机制，允许 Pass 定义用于配置自身行为的选项。这些选项在 Pass 构造时解析，且每个 Pass 实例独立解析。选项通过 `Option<>` 和 `ListOption<>` 类定义，大体遵循 [LLVM 命令行](https://llvm.org/docs/CommandLine.html) 标志的定义规则。与 LLVM 命令行功能的一个主要区别是：所有 `ListOption` 都以逗号分隔，且列表单个元素内部的子范围中包含的逗号不会被当作顶层列表的分隔符。

```cpp
struct MyPass ... {
  /// 确保拥有合法的默认构造函数和拷贝构造函数，以保证选项正确初始化。
  MyPass() = default;
  MyPass(const MyPass& pass) {}

  /// 描述之后的参数会分别转发给 llvm::cl::list 和 llvm::cl::opt。
  Option<int> exampleOption{*this, "flag-name", llvm::cl::desc("...")};
  ListOption<int> exampleListOption{*this, "list-flag-name", llvm::cl::desc("...")};
};
```

对于 Pass 流水线，`PassPipelineRegistration` 模板接受一个额外的模板参数，用于可选的选项结构体定义。该结构体应继承自 `mlir::PassPipelineOptions`，并包含所需的流水线选项。使用 `PassPipelineRegistration` 时，构造函数接收的回调函数签名为 `void (OpPassManager &pm, const MyPipelineOptions&)`，函数内部根据选项构建 Pass 并传入 Pass 管理器：

```cpp
struct MyPipelineOptions : public PassPipelineOptions {
  // 这些选项的结构与 Pass 选项一致。
  Option<int> exampleOption{*this, "flag-name", llvm::cl::desc("...")};
  ListOption<int> exampleListOption{*this, "list-flag-name",
                                    llvm::cl::desc("...")};
};

void registerMyPasses() {
  PassPipelineRegistration<MyPipelineOptions>(
    "example-pipeline", "Run an example pipeline.",
    [](OpPassManager &pm, const MyPipelineOptions &pipelineOptions) {
      // 初始化 Pass 管理器
    });
}
```

## Pass 统计（Pass Statistics）

统计是追踪编译器行为、评估各类转换效果的一种手段。观察特定转换对给定输入的作用以及触发频率通常很有价值。Pass 统计与每个 Pass 实例绑定，因此可以观察将某个转换放在流水线不同位置的效果，例如回答“在这里再跑一次 CSE 会怎样？”这类问题。

可通过 `Pass::Statistic` 类为 Pass 添加统计项。该类的构造参数包括：所属 Pass、统计项名称、描述。该类的行为类似于原子无符号整数，可以进行递增等更新操作。这些统计与 [`llvm::Statistic`](http://llvm.org/docs/ProgrammersManual.html#the-statistic-class-stats-option) 复用同一套基础设施，因此使用约束也类似。收集到的统计信息可以通过 [Pass 管理器](#pass-manager) 的 `PassManager::enableStatistics` 接口以编程方式输出；也可以通过命令行参数 `-mlir-pass-statistics` 和 `-mlir-pass-statistics-display` 输出。

示例如下：

```cpp
struct MyPass ... {
  /// 确保拥有合法的默认构造函数和拷贝构造函数，以保证选项正确初始化。
  MyPass() = default;
  MyPass(const MyPass& pass) {}
  StringRef getArgument() const final {
    // 该参数是 Pass 在文本形式（例如命令行）中的标识符
    return "argument";
  }
  StringRef getDescription() const final {
    // Pass 的简短描述
    return  "description";
  }
  /// 定义 MyPass 执行过程中追踪的统计项
  Statistic exampleStat{this, "exampleStat", "An example statistic"};

  void runOnOperation() {
    ...

    // 命中某个不变性后更新统计值
    ++exampleStat;

    ...
  }
};
```

收集到的统计可以以两种视图聚合展示：

流水线视图，按 Pass 管理器的结构展示，为默认视图：

```shell
$ mlir-opt -pass-pipeline='any(func.func(my-pass,my-pass))' foo.mlir -mlir-pass-statistics

===-------------------------------------------------------------------------===
                         ... Pass statistics report ...
===-------------------------------------------------------------------------===
'func.func' Pipeline
  MyPass
    (S) 15 exampleStat - An example statistic
  VerifierPass
  MyPass
    (S)  6 exampleStat - An example statistic
  VerifierPass
VerifierPass
```

列表视图，将同一种 Pass 的所有实例统计聚合在一起：

```shell
$ mlir-opt -pass-pipeline='any(func.func(my-pass,my-pass))' foo.mlir -mlir-pass-statistics -mlir-pass-statistics-display=list

===-------------------------------------------------------------------------===
                         ... Pass statistics report ...
===-------------------------------------------------------------------------===
MyPass
  (S) 21 exampleStat - An example statistic
```

## Pass 注册（Pass Registration）

在前面各类 Pass 的定义示例中，已经简要出现过 `PassRegistration` 类。该机制用于注册 Pass 类，使其可以在[文本化 Pass 流水线描述](#textual-pass-pipeline-specification)中被创建并使用。注册示例如下：

```cpp
void registerMyPass() {
  PassRegistration<MyPass>();
}
```

*   `MyPass` 是派生 Pass 类的名称。
*   Pass 的 `getArgument()` 方法返回用于引用该 Pass 的标识符。
*   Pass 的 `getDescription()` 方法提供 Pass 的简短说明。

对于无法默认构造的 Pass，`PassRegistration` 支持传入一个可选的创建回调：

```cpp
void registerMyPass() {
  PassRegistration<MyParametricPass>(
    []() -> std::unique_ptr<Pass> {
      std::unique_ptr<Pass> p = std::make_unique<MyParametricPass>(/*options*/);
      /*... 非平凡的 Pass 配置逻辑 ...*/;
      return p;
    });
}
```

这种注册方式可用于例如从命令行参数读取 Pass 配置并传入 Pass 构造函数的场景。

注意：请确保 Pass 的拷贝构造不会共享数据，因为 [Pass 管理器](#pass-manager) 可能会创建 Pass 的多个副本以并行运行。

### Pass 流水线注册

上面介绍的是注册具体派生 Pass 类的机制。在此基础上，MLIR 也支持以类似方式注册自定义 Pass 流水线，使 `mlir-opt` 等工具可以像使用 Pass 一样使用自定义流水线，便于封装常见的流水线（如 “-O1” 系列优化）。流水线通过 `PassPipelineRegistration` 注册，机制与 Pass 类似，区别在于该类多接收一个流水线构建器参数，用于修改传入的 `OpPassManager`。

```cpp
void pipelineBuilder(OpPassManager &pm) {
  pm.addPass(std::make_unique<MyPass>());
  pm.addPass(std::make_unique<MyOtherPass>());
}

void registerMyPasses() {
  // 注册已有的流水线构建函数
  PassPipelineRegistration<>(
    "argument", "description", pipelineBuilder);

  // 注册内联的流水线构建函数
  PassPipelineRegistration<>(
    "argument", "description", [](OpPassManager &pm) {
      pm.addPass(std::make_unique<MyPass>());
      pm.addPass(std::make_unique<MyOtherPass>());
    });
}
```

### 文本化 Pass 流水线规范

前面几节介绍了如何为 Pass 和 Pass 流水线注册参数名与说明。注册完成后，就可以通过字符串描述来配置 Pass 管理器。这对于 `mlir-opt` 这类从命令行配置 Pass 管理器的工具尤其有用，也可作为使用[动态 Pass 流水线](#dynamic-pass-pipelines)的 Pass 的选项。

为了能够完整描述 Pass 流水线的结构，MLIR 支持自定义的流水线文本描述语法。文本描述包含嵌套结构、要运行的 Pass/流水线的参数名，以及这些 Pass/流水线的选项。文本流水线由一系列名称组成，每个名称自身可以递归包含嵌套的流水线描述。规范语法如下：

```ebnf
pipeline          ::= op-anchor `(` pipeline-element (`,` pipeline-element)* `)`
pipeline-element  ::= pipeline | (pass-name | pass-pipeline-name) options?
options           ::= '{' (key ('=' value)?)+ '}'
```

*   `op-anchor`（操作锚点）
    *   对应锚定 Pass 管理器执行的助记名称。可以是 Pass 所作用的操作名称（例如 `func.func`、`builtin.module`），或是 `any`，表示操作无关的 Pass 管理器，可在任意符合条件的操作上运行（即任何可作为 Pass 管理器锚点的操作）。
*   `pass-name` | `pass-pipeline-name`（Pass 名 / 流水线名）
    *   对应已注册的 Pass 或 Pass 流水线的参数名，例如 `cse`、`canonicalize`。
*   `options`（选项）
    *   选项是特定的键值对，对应 Pass 或 Pass 流水线定义的配置项，详见[“实例级 Pass 选项”](#instance-specific-pass-options)一节。该节中也包含了文本流水线中的选项用法示例。

例如，以下流水线：

```shell
$ mlir-opt foo.mlir -cse -canonicalize -convert-func-to-llvm='use-bare-ptr-memref-call-conv=1'
```

也可以通过 `-pass-pipeline` 参数指定为：

```shell
# 将 cse 和 canonicalize 锚定在 func.func 操作上
$ mlir-opt foo.mlir -pass-pipeline='builtin.module(func.func(cse,canonicalize),convert-func-to-llvm{use-bare-ptr-memref-call-conv=1})'

# 将 cse 和 canonicalize 锚定在任意符合条件的根操作上
$ mlir-opt foo.mlir -pass-pipeline='builtin.module(any(cse,canonicalize),convert-func-to-llvm{use-bare-ptr-memref-call-conv=1})'
```

若要支持通过 `OpPassManager::printAsTextualPipeline(raw_ostream&)` 将 Pass 往返转换为文本表示，需要重写 `StringRef Pass::getArgument()` 方法，指定 Pass 注册时使用的参数名。

## 声明式 Pass 规范

Pass 的部分特性可以通过声明式方式定义，形式与[操作定义](DefiningDialects/Operations.md)类似。这种规范能够简化 Pass 定义过程中的多种机制，可用于自动生成 Pass 注册调用、通用 Pass 工具代码，以及 Pass 文档。

我们先看一段用 C++ 定义的 Pass：

```cpp
struct MyPass : PassWrapper<MyPass, OperationPass<ModuleOp>> {
  MyPass() = default;
  MyPass(const MyPass &) {}

  ...

  // 定义所有选项
  Option<bool> option{
      *this, "example-option",
      llvm::cl::desc("An example option"), llvm::cl::init(true)};
  ListOption<int64_t> listOption{
      *this, "example-list",
      llvm::cl::desc("An example list option")};

  // 定义所有统计量
  Statistic statistic{this, "example-statistic", "An example statistic"};
};

/// 对外暴露 Pass 创建接口
std::unique_ptr<Pass> foo::createMyPass() {
  return std::make_unique<MyPass>();
}

/// 注册该 Pass
void foo::registerMyPass() {
  PassRegistration<MyPass>();
}
```

对应的声明式定义如下：

```tablegen
def MyPass : Pass<"my-pass", "ModuleOp"> {
  let summary = "My Pass Summary";
  let description = [{
    在这里可以对 `MyPass` 进行更详尽的描述，包括其各类约束与行为。
  }];

  // 定义所有选项
  let options = [
    Option<"option", "example-option", "bool", /*default=*/"true",
           "An example option">,
    ListOption<"listOption", "example-list", "int64_t",
               "An example list option">
  ];

  // 定义所有统计量
  let statistics = [
    Statistic<"statistic", "example-statistic", "An example statistic">
  ];
}
```

使用 `gen-pass-decls` 生成器，可以自动生成上述大部分样板代码。该生成器接收 `-name` 参数，作为当前生成的这一组 Pass 的标识标签。生成器产出的代码具备三类功能：

第一类是将声明的 Pass 注册到全局注册表中。针对每个 Pass，生成器会生成一个 `registerPassName` 函数（其中 `PassName` 对应 TableGen 中定义的 Pass 名称）。同时还会生成一个 `registerGroupPasses` 函数（其中 `Group` 对应通过 `-name` 传入的标签），用于一次性注册当前组内的所有 Pass。

可以通过定义 `GEN_PASS_REGISTRATION` 宏来启用整组 Pass 的注册声明，也可以通过定义 `GEN_PASS_REGISTRATION_PASSNAME` 宏逐个启用单个 Pass 的注册声明——其中 `PASSNAME` 是 Pass 名称的大写形式（与 Pass 定义和声明的命名规则一致）。

```cpp
// TableGen 编译参数：-gen-pass-decls -name="Example"

// Passes.h

namespace foo {
#define GEN_PASS_REGISTRATION
#include "Passes.h.inc"
} // namespace foo

void registerMyPasses() {
  // 注册所有 Pass
  foo::registerExamplePasses();
  
  // 或者

  // 单独注册 `MyPass`
  foo::registerMyPass();
}
```

第二类功能是提供 Pass 选项的配置方式。生成的配置类命名格式为 `MyPassOptions`，其中 `MyPass` 对应 TableGen 中 Pass 定义的名称。可配置的参数与 TableGen 文件中声明的选项一一对应。可以通过定义 `GEN_PASS_DECL` 宏启用整组 Pass 的配置类声明，也可以通过定义 `GEN_PASS_DECL_PASSNAME` 宏逐个启用单个 Pass 的声明，`PASSNAME` 为 TableGen 中 Pass 名称的大写形式。

```cpp
// .h.inc

#ifdef GEN_PASS_DECL_MYPASS

struct MyPassOptions {
    bool option = true;
    ::llvm::ArrayRef<int64_t> listOption;
};

#undef GEN_PASS_DECL_MYPASS
#endif // GEN_PASS_DECL_MYPASS
```

自动生成的文件中还会包含默认构造函数的声明。

```cpp
// .h.inc

#ifdef GEN_PASS_DECL_MYPASS
...

std::unique_ptr<::mlir::Pass> createMyPass();
std::unique_ptr<::mlir::Pass> createMyPass(const MyPassOptions &options);

#undef GEN_PASS_DECL_MYPASS
#endif // GEN_PASS_DECL_MYPASS
```

该生成器的第三类功能是为每个 Pass 生成一个基类，其中包含 Pass 定义相关的绝大部分样板代码。这些基类命名格式为 `MyPassBase`，声明在 `impl` 命名空间内，`MyPass` 对应 TableGen 中 Pass 定义的名称。我们可以按如下方式改写原始的 C++ Pass 定义：

```cpp
// MyPass.cpp

/// 引入生成的 Pass 基类定义
namespace foo {
#define GEN_PASS_DEF_MYPASS
#include "Passes.h.inc"
}

/// 主类继承自生成的基类
struct MyPass : foo::impl::MyPassBase<MyPass> {
  using MyPassBase::MyPassBase;

  /// 选项与统计量的定义现在由基类自动生成，使用方式保持不变
};
```

通过定义对应的预处理宏 `GEN_PASS_DEF_PASSNAME`（`PASSNAME` 为 TableGen 中 Pass 名称的大写形式），即可启用对应单个 Pass 的基类定义。
生成的默认构造函数要求实际 Pass 类的名称与 TableGen 中定义的名称一致。

使用 `gen-pass-doc` 生成器，可以为每个 Pass 生成 Markdown 格式的文档。真实 MLIR Pass 的输出示例可参考 [Passes.md](Passes.md)。

### TableGen 规范说明

`Pass` 类用于开启一个新的 Pass 定义。该类接收两个参数：一个是 Pass 对应的注册标识参数，另一个是可选字符串，对应 Pass 所作用的操作类型。该类包含以下字段：

*   `summary`
    -   Pass 的单行简短摘要，在注册 Pass 时作为描述信息。
*   `description`
    -   Pass 的详细长描述，用于生成 Pass 文档。
*   `dependentDialects`
    -   字符串列表，代表该 Pass 可能引入实体（属性/操作/类型等）的所有 `Dialect` 类。
*   `options`
    -   Pass 使用的选项列表。
*   `statistics`
    -   Pass 使用的统计量列表。
*   `constructor`
    -   用于创建 Pass 默认实例的代码块。
        指定该字段后，会禁用该 Pass 构造函数的自动生成。这是一项遗留选项，不建议使用。

#### 选项（Options）

选项可以通过 `Option` 和 `ListOption` 类进行声明。`Option` 类接收以下模板参数：

*   C++ 变量名
    -   生成的选项变量所使用的名称。
*   参数名（argument）
    -   选项的命令行参数名称。
*   类型（type）
    -   选项的 C++ 类型。
*   默认值（default value）
    -   选项的默认取值。
*   描述（description）
    -   选项的单行说明。
*   附加选项标志（additional option flags）
    -   字符串，包含构造该选项所需的其他附加参数。

```tablegen
def MyPass : Pass<"my-pass"> {
  let options = [
    Option<"option", "example-option", "bool", /*default=*/"true",
           "An example option">,
  ];
}
```

`ListOption` 类包含以下字段：

*   C++ 变量名
    -   生成的选项变量所使用的名称。
*   参数名（argument）
    -   选项的命令行参数名称。
*   元素类型（element type）
    -   列表元素的 C++ 类型。
*   描述（description）
    -   选项的单行说明。
*   附加选项标志（additional option flags）
    -   字符串，包含构造该选项所需的其他附加参数。

```tablegen
def MyPass : Pass<"my-pass"> {
  let options = [
    ListOption<"listOption", "example-list", "int64_t",
               "An example list option">
  ];
}
```

#### 统计量（Statistic）

统计量可以通过 `Statistic` 类声明，它接收以下模板参数：

*   C++ 变量名
    -   生成的统计量变量所使用的名称。
*   显示名称（display name）
    -   展示统计量时使用的名称。
*   描述（description）
    -   统计量的单行说明。

```tablegen
def MyPass : Pass<"my-pass"> {
  let statistics = [
    Statistic<"statistic", "example-statistic", "An example statistic">
  ];
}
```

## Pass 插桩框架（Pass Instrumentation）

MLIR 提供了一套可定制框架，用于对 Pass 执行过程和分析计算进行插桩，核心是 `PassInstrumentation` 类。该类为 Pass 管理器提供了一系列钩子，用于监听各类事件：

*   `runBeforePipeline`
    *   在一条 Pass 流水线（即 Pass 管理器）执行前触发该回调。
*   `runAfterPipeline`
    *   在一条 Pass 流水线执行完成后触发（无论执行成功与否）。
*   `runBeforePass`
    *   在单个 Pass 执行前触发该回调。
*   `runAfterPass`
    *   在单个 Pass 成功执行后触发该回调。若触发了该钩子，则**不会**再触发 `runAfterPassFailed`。
*   `runAfterPassFailed`
    *   在单个 Pass 执行失败后触发该回调。若触发了该钩子，则**不会**再触发 `runAfterPass`。
*   `runBeforeAnalysis`
    *   在某个分析计算开始前触发该回调。
    *   如果当前分析依赖其他分析作为前置，那么依赖分析的 `runBeforeAnalysis`/`runAfterAnalysis` 钩子对会在当前分析的钩子对内部被调用。
*   `runAfterAnalysis`
    *   在某个分析计算完成后触发该回调。

PassInstrumentation 实例可以通过 `addInstrumentation` 方法直接注册到 [Pass 管理器](#pass-manager) 实例上。
添加到 Pass 管理器的插桩器以栈式顺序执行：即最后一个执行 `runBefore*` 钩子的插桩器，会第一个执行对应的 `runAfter*` 钩子。
`PassInstrumentation` 类的所有钩子都保证线程安全执行，无需额外同步。下面是一个统计 `DominanceInfo` 分析计算次数的插桩示例：

```cpp
struct DominanceCounterInstrumentation : public PassInstrumentation {
  /// 支配关系计算的累计次数
  unsigned &count;

  DominanceCounterInstrumentation(unsigned &count) : count(count) {}
  void runAfterAnalysis(llvm::StringRef, TypeID id, Operation *) override {
    if (id == TypeID::get<DominanceInfo>())
      ++count;
  }
};

MLIRContext *ctx = ...;
PassManager pm(ctx);

// 向 Pass 管理器添加插桩
unsigned domInfoCount;
pm.addInstrumentation(
    std::make_unique<DominanceCounterInstrumentation>(domInfoCount));

// 在模块操作上运行 Pass 管理器
ModuleOp m = ...;
if (failed(pm.run(m)))
    ...

llvm::errs() << "DominanceInfo was computed " << domInfoCount << " times!\n";
```

### 标准插桩工具

MLIR 基于 Pass 插桩框架内置了若干实用的开发工具。这些插桩工具对所有 MLIR Pass 框架使用者直接可用。

#### Pass 耗时统计（Pass Timing）

PassTiming 插桩工具提供 Pass 执行与分析计算的耗时信息，可以快速查看哪些 Pass 耗时最长，以及单个 Pass 对整条流水线总耗时的影响。用户可以通过 PassManager 的 `enableTiming` 方法直接启用该插桩。
在 `mlir-opt` 工具中，也可以通过 `-mlir-timing` 参数启用该功能。
PassTiming 提供了多种耗时结果展示模式，分别说明如下：

##### 列表展示模式（List Display Mode）

该模式下，结果按总耗时排序以列表形式展示，每个 Pass/分析实例会聚合为一条独立结果。该视图适合快速概览流水线中耗时最高的分析与 Pass。
在 mlir-opt 中通过 `-mlir-timing-display=list` 启用该展示模式。

```shell
$ mlir-opt foo.mlir -mlir-disable-threading -pass-pipeline='builtin.module(func.func(cse,canonicalize),convert-func-to-llvm)' -mlir-timing -mlir-timing-display=list

===-------------------------------------------------------------------------===
                         ... Execution time report ...
===-------------------------------------------------------------------------===
  Total Execution Time: 0.0135 seconds

  ----Wall Time----  ----Name----
    0.0135 (100.0%)  root
    0.0041 ( 30.1%)  Parser
    0.0018 ( 13.3%)  ConvertFuncToLLVMPass
    0.0011 (  8.2%)  Output
    0.0007 (  5.2%)  Pipeline Collection : ['func.func']
    0.0006 (  4.6%)  'func.func' Pipeline
    0.0005 (  3.5%)  Canonicalizer
    0.0001 (  0.9%)  CSE
    0.0001 (  0.5%)  (A) DataLayoutAnalysis
    0.0000 (  0.1%)  (A) DominanceInfo
    0.0058 ( 43.2%)  Rest
    0.0135 (100.0%)  Total
```

通过 `-mlir-output-format=json` 参数可以将结果输出为 JSON 格式。

```shell
$ mlir-opt foo.mlir -mlir-disable-threading -pass-pipeline='builtin.module(func.func(cse,canonicalize),convert-func-to-llvm)' -mlir-timing -mlir-timing-display=list -mlir-output-format=json

[
{"wall": {"duration":   0.0135, "percentage": 100.0}, "name": "root"},
{"wall": {"duration":   0.0041, "percentage":  30.1}, "name": "Parser"},
{"wall": {"duration":   0.0018, "percentage":  13.3}, "name": "ConvertFuncToLLVMPass"},
{"wall": {"duration":   0.0011, "percentage":   8.2}, "name": "Output"},
{"wall": {"duration":   0.0007, "percentage":   5.2}, "name": "Pipeline Collection : ['func.func']"},
{"wall": {"duration":   0.0006, "percentage":   4.6}, "name": "'func.func' Pipeline"},
{"wall": {"duration":   0.0005, "percentage":   3.5}, "name": "Canonicalizer"},
{"wall": {"duration":   0.0001, "percentage":   0.9}, "name": "CSE"},
{"wall": {"duration":   0.0001, "percentage":   0.5}, "name": "(A) DataLayoutAnalysis"},
{"wall": {"duration":   0.0000, "percentage":   0.1}, "name": "(A) DominanceInfo"},
{"wall": {"duration":   0.0058, "percentage":  43.2}, "name": "Rest"},
{"wall": {"duration":   0.0135, "percentage": 100.0}, "name": "Total"}
]
```

##### 树形展示模式（Tree Display Mode）

该模式下，结果以嵌套流水线视图展示，与 Pass 管理器内部执行的流水线结构一一对应。该视图适合定位流水线中具体的耗时部位，也可以用于判断分析何时被失效、何时被重新计算。这是默认的展示模式。

```shell
$ mlir-opt foo.mlir -mlir-disable-threading -pass-pipeline='builtin.module(func.func(cse,canonicalize),convert-func-to-llvm)' -mlir-timing

===-------------------------------------------------------------------------===
                         ... Execution time report ...
===-------------------------------------------------------------------------===
  Total Execution Time: 0.0127 seconds

  ----Wall Time----  ----Name----
    0.0038 ( 30.2%)  Parser
    0.0006 (  4.8%)  'func.func' Pipeline
    0.0001 (  0.9%)    CSE
    0.0000 (  0.1%)      (A) DominanceInfo
    0.0005 (  3.7%)    Canonicalizer
    0.0017 ( 13.7%)  ConvertFuncToLLVMPass
    0.0001 (  0.6%)    (A) DataLayoutAnalysis
    0.0010 (  8.2%)  Output
    0.0054 ( 42.5%)  Rest
    0.0127 (100.0%)  Total
```

通过 `-mlir-output-format=json` 参数可以将结果输出为 JSON 格式。

```shell
$ mlir-opt foo.mlir -mlir-disable-threading -pass-pipeline='builtin.module(func.func(cse,canonicalize),convert-func-to-llvm)' -mlir-timing -mlir-output-format=json

[
{"wall": {"duration":   0.0038, "percentage":  30.2}, "name": "Parser", "passes": [
{}]},
{"wall": {"duration":   0.0006, "percentage":   4.8}, "name": "'func.func' Pipeline", "passes": [
  {"wall": {"duration":   0.0001, "percentage":   0.9}, "name": "CSE", "passes": [
    {"wall": {"duration":   0.0000, "percentage":   0.1}, "name": "(A) DominanceInfo", "passes": [
    {}]},
  {}]},
  {"wall": {"duration":   0.0005, "percentage":   3.7}, "name": "Canonicalizer", "passes": [
  {}]},
{}]},
{"wall": {"duration":   0.0017, "percentage":  13.7}, "name": "ConvertFuncToLLVMPass", "passes": [
  {"wall": {"duration":   0.0001, "percentage":   0.6}, "name": "(A) DataLayoutAnalysis", "passes": [
  {}]},
{}]},
{"wall": {"duration":   0.0010, "percentage":   8.2}, "name": "Output", "passes": [
{}]},
{"wall": {"duration":   0.0054, "percentage":  42.5}, "name": "Rest"},
{"wall": {"duration":   0.0127, "percentage": 100.0}, "name": "Total"}
]
```

##### 多线程 Pass 耗时统计

当 Pass 管理器启用多线程时，展示的含义会略有变化。首先会新增一列 `User Time`（用户态时间），展示所有线程累计的总耗时。其次，`Wall Time`（挂钟时间）列展示所有线程中最长的单线程耗时。
也就是说，`Wall Time` 列反映的是直观的物理流逝时间，而 `User Time` 展示的是总 CPU 耗时。

```shell
$ mlir-opt foo.mlir -pass-pipeline='builtin.module(func.func(cse,canonicalize),convert-func-to-llvm)'  -mlir-timing

===-------------------------------------------------------------------------===
                      ... Pass execution timing report ...
===-------------------------------------------------------------------------===
  Total Execution Time: 0.0078 seconds

   ---User Time---   ---Wall Time---  --- Name ---
   0.0177 ( 88.5%)     0.0057 ( 71.3%)  'func.func' Pipeline
   0.0044 ( 22.0%)     0.0015 ( 18.9%)    CSE
   0.0029 ( 14.5%)     0.0012 ( 15.2%)      (A) DominanceInfo
   0.0038 ( 18.9%)     0.0015 ( 18.7%)    VerifierPass
   0.0089 ( 44.6%)     0.0025 ( 31.1%)    Canonicalizer
   0.0006 (  3.0%)     0.0002 (  2.6%)    VerifierPass
   0.0004 (  2.2%)     0.0004 (  5.4%)  VerifierPass
   0.0013 (  6.5%)     0.0013 ( 16.3%)  LLVMLoweringPass
   0.0006 (  2.8%)     0.0006 (  7.0%)  VerifierPass
   0.0200 (100.0%)     0.0081 (100.0%)  Total
```

#### IR 打印（IR Printing）

调试过程中，在 Pass 流水线的不同阶段打印 IR 通常非常有用，这就是 IR 打印插桩的作用。该插桩支持按 Pass 名称过滤，有条件地在 Pass 执行前后打印 IR。
可以通过 PassManager 的 `enableIRPrinting` 方法直接添加该插桩。`mlir-opt` 提供了多个实用参数来使用该功能：

*   `mlir-print-ir-before=(逗号分隔的Pass列表)`
    *   在列表中每个 Pass 执行前打印 IR。
*   `mlir-print-ir-before-all`
    *   在流水线中每一个 Pass 执行前都打印 IR。

```shell
$ mlir-opt foo.mlir -pass-pipeline='func.func(cse)' -mlir-print-ir-before=cse

*** IR Dump Before CSE ***
func.func @simple_constant() -> (i32, i32) {
  %c1_i32 = arith.constant 1 : i32
  %c1_i32_0 = arith.constant 1 : i32
  return %c1_i32, %c1_i32_0 : i32, i32
}
```

*   `mlir-print-ir-after=(逗号分隔的Pass列表)`
    *   在列表中每个 Pass 执行后打印 IR。
*   `mlir-print-ir-after-all`
    *   在流水线中每一个 Pass 执行后都打印 IR。

```shell
$ mlir-opt foo.mlir -pass-pipeline='func.func(cse)' -mlir-print-ir-after=cse

*** IR Dump After CSE ***
func.func @simple_constant() -> (i32, i32) {
  %c1_i32 = arith.constant 1 : i32
  return %c1_i32, %c1_i32 : i32, i32
}
```

*   `mlir-print-ir-after-change`
    *   仅当 Pass 修改了 IR 时，才在执行后打印 IR。可以减少“无变化”Pass 的 IR 输出量。
    *   注意：变更检测通过对比 Pass 执行前后操作的哈希值实现，这会带来额外的哈希计算运行时开销；在极少数情况下，受哈希算法碰撞率影响，可能出现误判。
    *   注意：该选项需要与上述任一 `mlir-print-ir-after` 选项配合使用，单独启用该选项不会开启打印功能。

```shell
$ mlir-opt foo.mlir -pass-pipeline='func.func(cse,cse)' -mlir-print-ir-after=cse -mlir-print-ir-after-change

*** IR Dump After CSE ***
func.func @simple_constant() -> (i32, i32) {
  %c1_i32 = arith.constant 1 : i32
  return %c1_i32, %c1_i32 : i32, i32
}
```

*   `mlir-print-ir-after-failure`
    *   仅在 Pass 执行失败后打印 IR。
    *   该选项**不应**与上述其他 `mlir-print-ir-after` 参数同时使用。

```shell
$ mlir-opt foo.mlir -pass-pipeline='func.func(cse,bad-pass)' -mlir-print-ir-after-failure

*** IR Dump After BadPass Failed ***
func.func @simple_constant() -> (i32, i32) {
  %c1_i32 = arith.constant 1 : i32
  return %c1_i32, %c1_i32 : i32, i32
}
```

*   `mlir-print-ir-module-scope`
    *   始终打印顶层模块操作，忽略 Pass 的类型与操作嵌套层级。
    *   注意：模块级打印仅建议在禁用多线程时使用（`-mlir-disable-threading`）

```shell
$ mlir-opt foo.mlir -mlir-disable-threading -pass-pipeline='func.func(cse)' -mlir-print-ir-after=cse -mlir-print-ir-module-scope

*** IR Dump After CSE ***  ('func.func' operation: @bar)
func.func @bar(%arg0: f32, %arg1: f32) -> f32 {
  ...
}

func.func @simple_constant() -> (i32, i32) {
  %c1_i32 = arith.constant 1 : i32
  %c1_i32_0 = arith.constant 1 : i32
  return %c1_i32, %c1_i32_0 : i32, i32
}

*** IR Dump After CSE ***  ('func.func' operation: @simple_constant)
func.func @bar(%arg0: f32, %arg1: f32) -> f32 {
  ...
}

func.func @simple_constant() -> (i32, i32) {
  %c1_i32 = arith.constant 1 : i32
  return %c1_i32, %c1_i32 : i32, i32
}
```

*   `mlir-print-ir-tree-dir=(目录路径)`
    *   不设置该选项时，插桩打印的 IR 会输出到标准错误流（`stderr`）。如果通过该选项指定一个目录，每个 Pass 对应的输出会写入到以该目录为根的目录树文件中。生成的路径会反映 IR 的嵌套结构与 Pass 流水线层级。
    *   下面的示例展示了：对包含两个 `func.func`、嵌套在两层 `builtin.module` 中的 IR 运行一条 Pass 流水线后，生成的文件树结构。
    *   子目录的命名会反映父操作的名称以及操作对应的符号名（如果存在）。
    *   打印器会为 Pass 目标操作及其“上层隔离”父操作维护一个计数器。每个文件名会以目标操作的计数器值作为数字前缀，再依次拼接各层父操作的计数器值。
        通过这种命名方式，可以清晰区分哪些 Pass 是并发执行、哪些有明确的先后顺序。在下面的示例中，两个 `1_1_pass4.mlir` 文件里，第一个 `1` 对应父操作的计数器，第二个 `1` 对应各自函数的计数器。

```
$ pipeline="builtin.module(pass1,pass2,func.func(pass3,pass4),pass5)"
$ mlir-opt foo.mlir -pass-pipeline="$pipeline" -mlir-print-ir-tree-dir=/tmp/pipeline_output
$ tree /tmp/pipeline_output

/tmp/pass_output
├── builtin_module_the_symbol_name
│   ├── 0_pass1.mlir
│   ├── 1_pass2.mlir
│   ├── 2_pass5.mlir
│   ├── func_func_my_func_name
│   │   ├── 1_0_pass3.mlir
│   │   ├── 1_1_pass4.mlir
│   ├── func_func_my_other_func_name
│   │   ├── 1_0_pass3.mlir
│   │   ├── 1_1_pass4.mlir
```

*   `mlir-use-nameloc-as-prefix`
    * 如果源 IR 中包含命名位置（`loc("named_location")`），开启该参数后，会使用位置中的名称（`named_location`）作为对应 SSA 标识符的前缀：
    
      ```mlir
      %1 = memref.load %0[] : memref<i32> loc("alice")  
      %2 = memref.load %0[] : memref<i32> loc("bob")
      %3 = memref.load %0[] : memref<i32> loc("bob")
      ```
      
      打印结果为：
    
      ```mlir
      %alice = memref.load %0[] : memref<i32>
      %bob = memref.load %0[] : memref<i32>
      %bob_0 = memref.load %0[] : memref<i32>
      ```
      
    如果新创建的操作沿用了对应的位置信息，这些名称也会在 Pass 执行过程中被保留。

## 崩溃与失败复现

MLIR 的 [Pass 管理器](#pass-manager) 内置了一套机制，可以在发生崩溃或 [Pass 执行失败](#pass-failure) 时生成可复现用例。
该功能可以通过 `PassManager::enableCrashReproducerGeneration` 方法启用，也可以通过命令行参数 `mlir-pass-pipeline-crash-reproducer` 启用。两种方式都需要传入一个参数，对应复现用例输出的 `.mlir` 文件名。
复现用例中包含执行时 Pass 管理器的配置，以及所有 Pass 运行前的初始 IR。复现用例以外部资源的形式存储在汇编格式中。一个典型的复现用例格式如下：

```mlir
module {
  func.func @foo() {
    ...
  }
}

{-#
  external_resources: {
    mlir_reproducer: {
      pipeline: "builtin.module(func.func(cse,canonicalize),inline)",
      disable_threading: true,
      verify_each: true
    }
  }
#-}
```

导出的配置可以通过 `-run-reproducer` 参数传递给 `mlir-opt`。工具会解析复现用例中的配置，并调整对应的 opt 运行状态（例如配置 Pass 管理器、上下文等）。

除了指定文件名，还可以注册一个 `ReproducerStreamFactory` 函数，在崩溃时被调用，并将复现用例写入其提供的流中。

### 本地复现用例生成

向 `PassManager::enableCrashReproducerGeneration` 传入额外参数，或在命令行中指定 `mlir-pass-pipeline-local-reproducer`，可以指示 Pass 管理器尝试生成“本地”复现用例。
该模式会尝试生成包含**失败 Pass 执行前一刻 IR** 的复现用例。当确认崩溃发生在某个特定 Pass 内部，或者原始输入依赖的组件（如方言、Pass）不一定可用时，该功能非常实用。

注意：生成本地复现用例需要禁用多线程（`-mlir-disable-threading`）

例如，若前例中的失败来自 `canonicalize` Pass，则会生成如下复现用例：

```mlir
module {
  func.func @foo() {
    ...
  }
}

{-#
  external_resources: {
    mlir_reproducer: {
      pipeline: "builtin.module(func.func(canonicalize))",
      disable_threading: true,
      verify_each: true
    }
  }
#-}
```
