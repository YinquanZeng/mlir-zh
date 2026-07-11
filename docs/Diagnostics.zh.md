# 诊断基础设施（Diagnostic Infrastructure）

[TOC]

本文介绍 MLIR 诊断基础设施的使用方式与接口机制。

关于 MLIR 整体、IR 结构、操作等更多信息，请参见 [MLIR 规范](LangRef.md)。

## 源码位置（Source Locations）

源码位置信息对任何编译器都至关重要，它是调试能力与错误上报的基础。[内置方言](Dialects/Builtin.md)根据不同场景需求，提供了多种类型的位置属性。

## 诊断引擎（Diagnostic Engine）

`DiagnosticEngine` 是 MLIR 中诊断体系的核心接口。它负责管理诊断处理器的注册，同时提供发射诊断的核心 API。

诊断处理器的签名通常为 `LogicalResult(Diagnostic &)`：
- 返回 `success` 表示该诊断已被完全处理和消费；
- 返回 `failure` 表示该诊断应继续向上传播给之前注册的其他处理器。

可以通过 `MLIRContext` 实例访问诊断引擎：

```cpp
DiagnosticEngine& engine = ctx->getDiagEngine();

/// 处理上报的诊断。
// 返回 success 表示诊断已被完全处理；
// 返回 failure 表示诊断应继续传播给上一级处理器。
DiagnosticEngine::HandlerID id = engine.registerHandler(
    [](Diagnostic &diag) -> LogicalResult {
  bool should_propagate_diagnostic = ...;
  return failure(should_propagate_diagnostic);
});

// 也可以省略返回值，此时引擎默认所有诊断都被消费（即返回 success）。
DiagnosticEngine::HandlerID id = engine.registerHandler([](Diagnostic &diag) {
  return;
});

// 使用完毕后注销该处理器。
engine.eraseHandler(id);
```

### 构造诊断

如上文所述，`DiagnosticEngine` 提供了发射诊断的核心 API。调用引擎的 `emit` 方法可以发射一条新诊断，该方法返回一个 [进行中诊断（InFlightDiagnostic）](#inflight-diagnostic)，可对其进一步修改。

```cpp
InFlightDiagnostic emit(Location loc, DiagnosticSeverity severity);
```

不过在 MLIR 中，通常不直接使用 `DiagnosticEngine` 发射诊断。[操作（Operation）](LangRef.md/#operations) 提供了更便捷的诊断发射方法：

```cpp
// mlir 命名空间下的通用 emit 方法
InFlightDiagnostic emitError/Remark/Warning(Location);

// 以下方法直接使用操作自身携带的位置
InFlightDiagnostic Operation::emitError/Remark/Warning();

// 该方法生成的诊断会自动带上 "'op-name' op " 前缀
InFlightDiagnostic Operation::emitOpError();
```

## 诊断（Diagnostic）

MLIR 中的 `Diagnostic` 包含向用户上报消息所需的全部信息，本质上由四大核心组件构成：

*   [源码位置](#source-locations)
*   严重级别（Severity Level）
    - 错误（Error）、说明（Note）、备注（Remark）、警告（Warning）
*   诊断参数（Diagnostic Arguments）
    - 用于构造最终输出消息的参数集合
*   元数据（Metadata）
    - 附加的辅助信息，可用于在源码位置与严重级别之外标识诊断（例如供诊断处理器做过滤）。元数据不会出现在输出消息中。

### 追加参数

构造好诊断对象后，用户就可以开始组合消息内容。诊断的输出消息由一系列附加到其上的诊断参数拼接而成。可以通过多种方式向诊断追加新参数：

```cpp
// 用于组合诊断的几类典型对象
Attribute fooAttr;
Type fooType;
SmallVector<int> fooInts;

// 可以通过流操作符组合诊断内容
op->emitError() << "Compose an interesting error: " << fooAttr << ", " << fooType
                << ", (" << fooInts << ')';

// 最终可能生成类似输出：
"Compose an interesting error: @foo, i32, (0, 1, 2)"
```

附加到诊断上的操作，在严重级别为 `Error` 时会以通用形式打印；其他级别下则使用自定义操作打印机。

```cpp
// anotherOp 会以通用形式打印，例如：
// %3 = "arith.addf"(%arg4, %2) : (f32, f32) -> f32
op->emitError() << anotherOp;

// anotherOp 会使用自定义打印机打印，例如：
// %3 = arith.addf %arg4, %2 : f32
op->emitRemark() << anotherOp;
```

要让自定义类型兼容诊断输出，需要实现以下友元函数：

```cpp
friend mlir::Diagnostic &operator<<(
    mlir::Diagnostic &diagnostic, const MyType &foo);
```

### 附加说明

与许多其他编译器框架不同，MLIR 中的 `note`（说明）不能独立发射，必须显式附加到另一条非 note 类型的诊断上。

发射诊断时，可以通过 `attachNote` 直接附加说明。如果附加说明时未显式指定源码位置，说明将自动继承父诊断的位置。

```cpp
// 附加一条带显式源码位置的说明
op->emitError("...").attachNote(noteLoc) << "...";

// 附加一条继承父位置的说明
op->emitError("...").attachNote() << "...";
```

### 管理元数据

元数据是一个由 `DiagnosticArgument` 组成的可变向量，可以像普通 vector 一样访问和修改。

## 进行中诊断（InFlight Diagnostic）

在了解诊断对象的基础上，我们介绍 `InFlightDiagnostic`：它是对诊断对象的 RAII 封装，代表一条即将上报的诊断。借助它可以在诊断“在途”期间继续修改内容；如果用户没有主动上报，诊断会在对象析构时自动上报。

```cpp
{
  InFlightDiagnostic diag = op->emitError() << "...";
}  // 诊断在此处自动上报
```

## 诊断配置选项

MLIR 提供了若干选项，用于控制和优化诊断的行为。这些选项可通过 `MLIRContext` 配置，也可通过 `registerMLIRContextCLOptions` 方法注册到命令行。各选项说明如下：

### 诊断附带打印操作

命令行参数：`-mlir-print-op-on-diagnostic`

当通过 `Operation::emitError/...` 在操作上发射诊断时，会将该操作的文本形式打印出来，并作为一条 note 附加到诊断中。该选项有助于理解出现问题的操作当前形态，尤其适合调试验证器失败的场景。

输出示例如下：

```shell
test.mlir:3:3: error: 'module_terminator' op expects parent op 'builtin.module'
  "module_terminator"() : () -> ()
  ^
test.mlir:3:3: note: see current operation: "module_terminator"() : () -> ()
  "module_terminator"() : () -> ()
  ^
```

### 诊断附带打印堆栈

命令行参数：`-mlir-print-stacktrace-on-diagnostic`

发射诊断时，将当前调用堆栈作为 note 附加到诊断中。该选项有助于定位是编译器的哪一部分产生了对应诊断。

输出示例如下：

```shell
test.mlir:3:3: error: 'module_terminator' op expects parent op 'builtin.module'
  "module_terminator"() : () -> ()
  ^
test.mlir:3:3: note: diagnostic emitted with trace:
 #0 0x000055dd40543805 llvm::sys::PrintStackTrace(llvm::raw_ostream&) llvm/lib/Support/Unix/Signals.inc:553:11
 #1 0x000055dd3f8ac162 emitDiag(mlir::Location, mlir::DiagnosticSeverity, llvm::Twine const&) /lib/IR/Diagnostics.cpp:292:7
 #2 0x000055dd3f8abe8e mlir::emitError(mlir::Location, llvm::Twine const&) /lib/IR/Diagnostics.cpp:304:10
 #3 0x000055dd3f998e87 mlir::Operation::emitError(llvm::Twine const&) /lib/IR/Operation.cpp:324:29
 #4 0x000055dd3f99d21c mlir::Operation::emitOpError(llvm::Twine const&) /lib/IR/Operation.cpp:652:10
 #5 0x000055dd3f96b01c mlir::OpTrait::HasParent<mlir::ModuleOp>::Impl<mlir::ModuleTerminatorOp>::verifyTrait(mlir::Operation*) /mlir/IR/OpDefinition.h:897:18
 #6 0x000055dd3f96ab38 mlir::Op<mlir::ModuleTerminatorOp, mlir::OpTrait::ZeroOperands, mlir::OpTrait::ZeroResults, mlir::OpTrait::HasParent<mlir::ModuleOp>::Impl, mlir::OpTrait::IsTerminator>::BaseVerifier<mlir::OpTrait::HasParent<mlir::ModuleOp>::Impl<mlir::ModuleTerminatorOp>, mlir::OpTrait::IsTerminator<mlir::ModuleTerminatorOp> >::verifyTrait(mlir::Operation*) /mlir/IR/OpDefinition.h:1052:29
 #  ...
  "module_terminator"() : () -> ()
  ^
```

## 常用诊断处理器

要对接诊断基础设施，用户需要向[诊断引擎](#diagnostic-engine)注册诊断处理器。考虑到大量用户有相似的处理器需求，MLIR 内置了几种常用的诊断处理器，可直接使用。

### 作用域诊断处理器（Scoped Diagnostic Handler）

这是一个简单的 RAII 类，会自动注册和注销给定的诊断处理器。该类既可直接使用，也可作为基类派生出自定义处理器。

```cpp
// 直接构造处理器
MLIRContext context;
ScopedDiagnosticHandler scopedHandler(&context, [](Diagnostic &diag) {
  ...
});

// 与其他处理器结合使用
class MyDerivedHandler : public ScopedDiagnosticHandler {
  MyDerivedHandler(MLIRContext *ctx) : ScopedDiagnosticHandler(ctx) {
    // 设置由 RAII 管理的处理器
    setHandler([&](Diagnostic diag) {
      ...
    });
  }
};
```

### SourceMgr 诊断处理器（SourceMgr Diagnostic Handler）

该诊断处理器是对 `llvm::SourceMgr` 实例的封装，支持在源文件对应行内联显示诊断消息。当需要显示诊断对应的源码行时，该处理器还会自动将首次遇到的源文件加载到 SourceMgr 中。`mlir-opt` 工具中使用的就是该处理器。

```shell
$ mlir-opt foo.mlir

/tmp/test.mlir:6:24: error: expected non-function type
func.func @foo() -> (index, ind) {
                       ^
```

要在自己的工具中使用该处理器，添加如下代码：

```cpp
SourceMgr sourceMgr;
MLIRContext context;
SourceMgrDiagnosticHandler sourceMgrHandler(sourceMgr, &context);
```

#### 位置过滤

在某些场景下，诊断的调用栈位置可能非常深，其中很多栈帧与用户源码无关。这种情况通常出现在用户代码与大型框架或库代码交织的场景中，无关的框架源码位置会掩盖诊断的实际上下文。

为缓解这个问题，`SourceMgrDiagnosticHandler` 支持过滤向用户展示的位置。启用过滤只需在构造处理器时传入一个过滤函数，用于指示哪些位置应当显示。示例如下：

```cpp
// 定义控制位置是否显示的函数，返回 true 表示显示，false 表示不显示。
// 过滤容器类型的位置（如 NameLoc）时，该函数不应递归进入子位置；
// 嵌套位置的递归处理由调用方自动完成。
auto shouldShowFn = [](Location loc) -> bool {
  FileLineColLoc fileLoc = dyn_cast<FileLineColLoc>(loc);

  // 非文件位置不做过滤
  // 注意：调用方会自动递归进入必要的子位置
  if (!fileLoc)
    return true;

  // 不显示框架代码对应的文件位置
  return !fileLoc.getFilename().strref().contains("my/framework/source/");
};

SourceMgr sourceMgr;
MLIRContext context;
SourceMgrDiagnosticHandler sourceMgrHandler(sourceMgr, &context, shouldShowFn);
```

注意：如果所有位置都被过滤掉，仍会显示调用栈中的第一个位置。

### SourceMgr 诊断验证处理器（SourceMgr Diagnostic Verifier Handler）

该处理器包装了 `llvm::SourceMgr`，用于验证上下文中是否产生了预期的诊断，常用于测试。

使用该处理器时，需要在源文件中以如下形式标注预期的诊断：

*   `expected-(error|note|remark|warning)(-re)? {{ message }}`

其中 `message` 是期望出现在生成诊断中的子串。后缀 `-re` 可启用正则匹配，此时 `message` 可在 `{{` `}}` 块内定义正则匹配规则。正则匹配器支持扩展 POSIX 正则表达式（ERE）。

示例如下：

```mlir
// 期望同一行出现错误
func.func @bad_branch() {
  cf.br ^missing  // expected-error {{reference to an undefined block}}
}

// 期望下一行出现错误
func.func @foo(%a : f32) {
  // expected-error@+1 {{unknown comparison predicate "foo"}}
  %result = arith.cmpf "foo", %a, %a : f32
  return
}

// 期望下方行出现备注（注解行不含诊断标记）
// expected-remark@below {{remark on function below}}
// expected-remark@below {{another remark on function below}}
func.func @bar(%a : f32)

// 期望上方行出现备注（注解行不含诊断标记）
func.func @baz(%a : f32)
// expected-remark@above {{remark on function above}}
// expected-remark@above {{another remark on function above}}

// 期望错误中包含父函数名，使用正则避免硬编码名称
func.func @foo() -> i32 {
  // expected-error-re@+1 {{'func.return' op has 0 operands, but enclosing function (@{{.*}}) returns 1}}
  return
}
```

如果出现了未预期的诊断，或者预期的诊断未产生，该处理器都会上报错误：

```shell
$ mlir-opt foo.mlir

/tmp/test.mlir:6:24: error: unexpected error: expected non-function type
func.func @foo() -> (index, ind) {
                       ^

/tmp/test.mlir:15:4: error: expected remark "expected some remark" was not produced
// expected-remark {{expected some remark}}
   ^~~~~~~~~~~~~~~~~~~~~~~~~~
```

与 [SourceMgr 诊断处理器](#sourcemgr-diagnostic-handler) 类似，可通过以下方式将该处理器加入工具：

```cpp
SourceMgr sourceMgr;
MLIRContext context;
SourceMgrDiagnosticVerifierHandler sourceMgrHandler(sourceMgr, &context);
```

### 并行诊断处理器（Parallel Diagnostic Handler）

MLIR 从设计之初就面向多线程。多线程场景下一个重要的原则是**确定性**：多线程执行的行为应当与单线程完全一致。对诊断而言，这意味着无论使用多少线程，诊断的输出顺序都应当相同。`ParallelDiagnosticHandler` 就是为了解决这个问题而设计的。

创建该类型的处理器后，唯一需要做的是：让每个发射诊断的线程设置对应的 `orderID`。`orderID` 对应同步执行时诊断产生的顺序。

例如，单线程下按顺序处理操作列表 `[a, b, c]`，处理操作 `a` 产生的诊断会先于 `b` 和 `c` 出现，这个顺序就与 `orderID` 一一对应：处理 `a` 的线程应将 `orderID` 设为 `0`，处理 `b` 的设为 `1`，依此类推。这样处理器就能根据接收线程对诊断做确定性排序。

简单示例如下：

```cpp
MLIRContext *context = ...;
ParallelDiagnosticHandler handler(context);

// 并行处理一系列操作
std::vector<Operation *> opsToProcess = ...;
llvm::parallelFor(0, opsToProcess.size(), [&](size_t i) {
  // 通知处理器当前线程正在处理第 i 个操作
  handler.setOrderIDForThread(i);
  auto *op = opsToProcess[i];
  ...

  // 通知处理器当前线程的诊断已处理完毕
  handler.eraseOrderIDForThread();
});
```