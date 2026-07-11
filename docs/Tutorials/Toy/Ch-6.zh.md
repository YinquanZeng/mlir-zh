# 第 6 章：降级到 LLVM 与代码生成

[TOC]

在[上一章](Ch-5.md)中，我们介绍了[方言转换](../../DialectConversion.md)框架，并将大量 Toy 操作部分降级为仿射循环嵌套以进行优化。本章我们将最终降级到 LLVM，完成代码生成。

## 降级到 LLVM

本次降级依然会借助方言转换框架完成核心的转换工作，但不同的是，这次我们要执行**全量转换**，下沉到 [LLVM 方言](../../Dialects/LLVM.md)。
幸运的是，到目前为止，绝大部分 Toy 操作都已经完成降级，仅剩 `toy.print` 一个操作。在正式转换到 LLVM 之前，我们先处理 `toy.print` 的降级：将它降级为一个非仿射循环嵌套，在循环中为每个元素调用一次 `printf`。

注意：方言转换框架支持**传递式降级（transitive lowering）**，因此我们不需要直接生成 LLVM 方言的操作。传递式降级指的是：转换框架可以应用多轮重写模式，逐步完成一个操作的全部合法化。在本例中，我们生成的是结构化循环嵌套，而非 LLVM 方言中分支形式的循环；只要循环操作本身有对应的降级到 LLVM 的路径，整个降级流程就能正常完成。

降级过程中，我们可以通过如下方式获取或构建 `printf` 的函数声明：

```cpp
/// 返回 printf 函数的符号引用，若模块中不存在则插入其声明。
static FlatSymbolRefAttr getOrInsertPrintf(PatternRewriter &rewriter,
                                           ModuleOp module,
                                           LLVM::LLVMDialect *llvmDialect) {
  auto *context = module.getContext();
  if (module.lookupSymbol<LLVM::LLVMFuncOp>("printf"))
    return SymbolRefAttr::get(context, "printf");

  // 创建 printf 的函数声明，签名为：
  //   * `i32 (i8*, ...)`
  auto llvmI32Ty = IntegerType::get(context, 32);
  auto llvmI8PtrTy =
      LLVM::LLVMPointerType::get(IntegerType::get(context, 8));
  auto llvmFnType = LLVM::LLVMFunctionType::get(llvmI32Ty, llvmI8PtrTy,
                                                /*isVarArg=*/true);

  // 将 printf 函数插入父模块的函数体开头。
  PatternRewriter::InsertionGuard insertGuard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());
  LLVM::LLVMFuncOp::create(rewriter, module.getLoc(), "printf", llvmFnType);
  return SymbolRefAttr::get(context, "printf");
}
```

printf 操作的降级逻辑定义完成后，我们就可以配置降级所需的全部组件。这些组件和[上一章](Ch-5.md)定义的大体相同。

### 转换目标

本次转换中，除了顶层模块操作之外，其余所有内容都将降级到 LLVM 方言。

```cpp
  mlir::ConversionTarget target(getContext());
  target.addLegalDialect<mlir::LLVMDialect>();
  target.addLegalOp<mlir::ModuleOp>();
```

### 类型转换器

本次降级还需要将当前使用的 MemRef 类型转换为 LLVM 中的表示形式。为此我们在降级流程中引入类型转换器（TypeConverter），它定义了一种类型到另一种类型的映射规则。当降级涉及基本块参数的复杂转换时，必须使用类型转换器。由于我们没有 Toy 方言特有的自定义类型需要降级，使用默认的转换器即可满足需求。

```cpp
  LLVMTypeConverter typeConverter(&getContext());
```

### 转换模式

转换目标定义完成后，我们需要提供降级用的重写模式集合。到编译流程的这一阶段，IR 中混合了 `toy`、`affine`、`arith` 以及 `std` 等方言的操作。幸运的是，`affine`、`arith` 和 `std` 方言都已经提供了转换到 LLVM 方言所需的模式集合，这些模式依托**传递式降级**能力，支持分多阶段完成 IR 降级。

```cpp
  mlir::RewritePatternSet patterns(&getContext());
  mlir::populateAffineToStdConversionPatterns(patterns, &getContext());
  mlir::cf::populateSCFToControlFlowConversionPatterns(patterns, &getContext());
  mlir::arith::populateArithToLLVMConversionPatterns(typeConverter,
                                                          patterns);
  mlir::populateFuncToLLVMConversionPatterns(typeConverter, patterns);
  mlir::cf::populateControlFlowToLLVMConversionPatterns(patterns, &getContext());

  // Toy 方言仅剩 PrintOp 需要手动降级。
  patterns.add<PrintOpLowering>(&getContext());
```

### 全量降级

我们需要完全降级到 LLVM，因此使用 `FullConversion` 模式。它会保证转换完成后，IR 中只保留合法操作。

```cpp
  mlir::ModuleOp module = getOperation();
  if (mlir::failed(mlir::applyFullConversion(module, target, patterns)))
    signalPassFailure();
```

回到我们的运行示例，原始 Toy IR 如下：

```mlir
toy.func @main() {
  %0 = toy.constant dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
  %2 = toy.transpose(%0 : tensor<2x3xf64>) to tensor<3x2xf64>
  %3 = toy.mul %2, %2 : tensor<3x2xf64>
  toy.print %3 : tensor<3x2xf64>
  toy.return
}
```

降级到 LLVM 方言后，生成的代码如下：

```mlir
llvm.func @free(!llvm<"i8*">)
llvm.func @printf(!llvm<"i8*">, ...) -> i32
llvm.func @malloc(i64) -> !llvm<"i8*">
llvm.func @main() {
  %0 = llvm.mlir.constant(1.000000e+00 : f64) : f64
  %1 = llvm.mlir.constant(2.000000e+00 : f64) : f64

  ...

^bb16:
  %221 = llvm.extractvalue %25[0] : !llvm<"{ double*, i64, [2 x i64], [2 x i64] }">
  %222 = llvm.mlir.constant(0 : index) : i64
  %223 = llvm.mlir.constant(2 : index) : i64
  %224 = llvm.mul %214, %223 : i64
  %225 = llvm.add %222, %224 : i64
  %226 = llvm.mlir.constant(1 : index) : i64
  %227 = llvm.mul %219, %226 : i64
  %228 = llvm.add %225, %227 : i64
  %229 = llvm.getelementptr %221[%228] : (!llvm."double*">, i64) -> !llvm<"f64*">
  %230 = llvm.load %229 : !llvm<"double*">
  %231 = llvm.call @printf(%207, %230) : (!llvm<"i8*">, f64) -> i32
  %232 = llvm.add %219, %218 : i64
  llvm.br ^bb15(%232 : i64)

  ...

^bb18:
  %235 = llvm.extractvalue %65[0] : !llvm<"{ double*, i64, [2 x i64], [2 x i64] }">
  %236 = llvm.bitcast %235 : !llvm<"double*"> to !llvm<"i8*">
  llvm.call @free(%236) : (!llvm<"i8*">) -> ()
  %237 = llvm.extractvalue %45[0] : !llvm<"{ double*, i64, [2 x i64], [2 x i64] }">
  %238 = llvm.bitcast %237 : !llvm<"double*"> to !llvm<"i8*">
  llvm.call @free(%238) : (!llvm<"i8*">) -> ()
  %239 = llvm.extractvalue %25[0] : !llvm<"{ double*, i64, [2 x i64], [2 x i64] }">
  %240 = llvm.bitcast %239 : !llvm<"double*"> to !llvm<"i8*">
  llvm.call @free(%240) : (!llvm<"i8*">) -> ()
  llvm.return
}
```

关于降级到 LLVM 方言的更多深入细节，可参考 [LLVM IR 目标后端](../../TargetLLVMIR.md)。

## 代码生成：走出 MLIR

到这里我们已经站在了代码生成的临界点：我们已经能生成 LLVM 方言的代码，接下来只需要导出为标准 LLVM IR，并搭建 JIT 运行即可。

### 导出 LLVM IR

当模块中的操作全部属于 LLVM 方言后，我们就可以将其导出为 LLVM IR。通过编程方式调用如下工具函数即可完成：

```cpp
  std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(module);
  if (!llvmModule)
    /* ... 转换过程出错 ... */
```

将模块导出为 LLVM IR 后，生成的代码如下：

```llvm
define void @main() {
  ...

102:
  %103 = extractvalue { double*, i64, [2 x i64], [2 x i64] } %8, 0
  %104 = mul i64 %96, 2
  %105 = add i64 0, %104
  %106 = mul i64 %100, 1
  %107 = add i64 %105, %106
  %108 = getelementptr double, double* %103, i64 %107
  %109 = memref.load double, double* %108
  %110 = call i32 (i8*, ...) @printf(i8* getelementptr inbounds ([4 x i8], [4 x i8]* @frmt_spec, i64 0, i64 0), double %109)
  %111 = add i64 %100, 1
  cf.br label %99

  ...

115:
  %116 = extractvalue { double*, i64, [2 x i64], [2 x i64] } %24, 0
  %117 = bitcast double* %116 to i8*
  call void @free(i8* %117)
  %118 = extractvalue { double*, i64, [2 x i64], [2 x i64] } %16, 0
  %119 = bitcast double* %118 to i8*
  call void @free(i8* %119)
  %120 = extractvalue { double*, i64, [2 x i64], [2 x i64] } %8, 0
  %121 = bitcast double* %120 to i8*
  call void @free(i8* %121)
  ret void
}
```

如果对生成的 LLVM IR 开启优化，代码会被大幅精简：

```llvm
define void @main()
  %0 = tail call i32 (i8*, ...) @printf(i8* nonnull dereferenceable(1) getelementptr inbounds ([4 x i8], [4 x i8]* @frmt_spec, i64 0, i64 0), double 1.000000e+00)
  %1 = tail call i32 (i8*, ...) @printf(i8* nonnull dereferenceable(1) getelementptr inbounds ([4 x i8], [4 x i8]* @frmt_spec, i64 0, i64 0), double 1.600000e+01)
  %putchar = tail call i32 @putchar(i32 10)
  %2 = tail call i32 (i8*, ...) @printf(i8* nonnull dereferenceable(1) getelementptr inbounds ([4 x i8], [4 x i8]* @frmt_spec, i64 0, i64 0), double 4.000000e+00)
  %3 = tail call i32 (i8*, ...) @printf(i8* nonnull dereferenceable(1) getelementptr inbounds ([4 x i8], [4 x i8]* @frmt_spec, i64 0, i64 0), double 2.500000e+01)
  %putchar.1 = tail call i32 @putchar(i32 10)
  %4 = tail call i32 (i8*, ...) @printf(i8* nonnull dereferenceable(1) getelementptr inbounds ([4 x i8], [4 x i8]* @frmt_spec, i64 0, i64 0), double 9.000000e+00)
  %5 = tail call i32 (i8*, ...) @printf(i8* nonnull dereferenceable(1) getelementptr inbounds ([4 x i8], [4 x i8]* @frmt_spec, i64 0, i64 0), double 3.600000e+01)
  %putchar.2 = tail call i32 @putchar(i32 10)
  ret void
}
```

导出 LLVM IR 的完整代码位于 `examples/toy/Ch6/toyc.cpp` 的 `dumpLLVMIR()` 函数中：

```cpp
int dumpLLVMIR(mlir::ModuleOp module) {
  // 将包含 LLVM 方言的模块转换为 LLVM IR，使用全新的 LLVM 上下文。
  // 注意：LLVM 本身非线程安全，并发使用同一上下文需要外部加锁。
  llvm::LLVMContext llvmContext;
  auto llvmModule = mlir::translateModuleToLLVMIR(module, llvmContext);
  if (!llvmModule) {
    llvm::errs() << "Failed to emit LLVM IR\n";
    return -1;
  }

  // 初始化 LLVM 目标后端。
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  mlir::ExecutionEngine::setupTargetTriple(llvmModule.get());

  /// 可选：对 LLVM 模块运行优化流水线。
  auto optPipeline = mlir::makeOptimizingTransformer(
      /*optLevel=*/EnableOpt ? 3 : 0, /*sizeLevel=*/0,
      /*targetMachine=*/nullptr);
  if (auto err = optPipeline(llvmModule.get())) {
    llvm::errs() << "Failed to optimize LLVM IR " << err << "\n";
    return -1;
  }
  llvm::errs() << *llvmModule << "\n";
  return 0;
}
```

### 搭建 JIT

我们可以使用 `mlir::ExecutionEngine` 基础设施为包含 LLVM 方言的模块搭建 JIT 运行环境。它是对 LLVM JIT 的工具封装，可直接接收 `.mlir` 文件作为输入。
搭建 JIT 的完整代码位于 `Ch6/toyc.cpp` 的 `runJit()` 函数中：

```cpp
int runJit(mlir::ModuleOp module) {
  // 初始化 LLVM 目标后端。
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();

  // 执行引擎内部使用的优化流水线。
  auto optPipeline = mlir::makeOptimizingTransformer(
      /*optLevel=*/EnableOpt ? 3 : 0, /*sizeLevel=*/0,
      /*targetMachine=*/nullptr);

  // 创建 MLIR 执行引擎。执行引擎会立即对模块完成 JIT 编译。
  auto maybeEngine = mlir::ExecutionEngine::create(module,
      /*llvmModuleBuilder=*/nullptr, optPipeline);
  assert(maybeEngine && "failed to construct an execution engine");
  auto &engine = maybeEngine.get();

  // 调用 JIT 编译后的函数。
  auto invocationResult = engine->invoke("main");
  if (invocationResult) {
    llvm::errs() << "JIT invocation failed\n";
    return -1;
  }

  return 0;
}
```

你可以在构建目录下直接体验：

```shell
$ echo 'def main() { print([[1, 2], [3, 4]]); }' | ./bin/toyc-ch6 -emit=jit
1.000000 2.000000
3.000000 4.000000
```

你还可以尝试 `-emit=mlir`、`-emit=mlir-affine`、`-emit=mlir-llvm` 和 `-emit=llvm` 等选项，对比不同层级的中间表示。也可以使用 [`--mlir-print-ir-after-all`](../../PassManagement.md/#ir-printing) 等参数，跟踪 IR 在整个流水线中的演变过程。

本节使用的示例代码可在 `test/Examples/Toy/Ch6/llvm-lowering.mlir` 中找到。

到目前为止，我们只使用了基础数据类型。在[下一章](Ch-7.md)中，我们将引入复合的结构体（struct）类型。