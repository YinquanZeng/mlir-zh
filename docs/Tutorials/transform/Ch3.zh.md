# 第3章：超越简单变换操作

## 类型约束与ApplyEach Trait

逐一对每个**payload操作** 独立执行、且要求操作属于特定类型的变换操作，是一种高频出现的模式。我们可以使用 **Transform方言（Transform dialect）** 的类型来指定类型前置条件。具体而言，我们可以将操作数的预期类型，从宽泛的 `TransformHandleTypeInterface` 收窄为更具体的 `Transform_ConcreteOp<"func.call">`。

此外，我们借助 `TransformEachOpTrait` 提供 `apply` 方法的骨架实现，自动完成校验、遍历payload操作、结果拼接等逻辑。优化后的**ODS** 操作定义如下：

```tablegen
// 位于 MyExtension.td 文件中

// 定义新操作。按照约定，操作名前缀为方言扩展名称 "my."，完整操作名还会额外增加 "transform." 前缀
def ChangeCallTargetOp : Op<Transform_Dialect, "my.change_call_target",
    // 声明该操作实现了必需的 TransformOpInterface 与 MemoryEffectsOpInterface
    // 使用 TransformEach trait 提供 TransformOpInterface 的实现
    [TransformOpInterface, TransformEachOpTrait,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  // 提供简要说明与详细描述。建议在详细描述中说明对操作数的影响，以及操作对各类失败模式的处理方式
  let summary = "将call操作的被调用方修改为指定目标";
  let description = [{
    对于与句柄关联的每一个 `func.call` payload操作，将其被调用方修改为该操作属性指定的符号名称。

    若操作数关联的payload操作不是 `func.call`，则生成可静默失败（silenceable failure）。
    仅读取操作数，不做修改。
  }];

  // 参数包括指向payload操作的句柄，以及指定新被调用方的属性
  // 句柄必须实现 TransformHandleTypeInterface
  // 这里使用字符串属性，因为符号可能不存在于变换IR中，否则校验可能失败
  let arguments = (ins
    Transform_ConcreteOpType<"func.call">:$call,
    StrAttr:$new_target);

  // 无结果输出，因为该变换不会产生新的payload操作
  let results = (outs);

  // 定义简洁的语法格式
  let assemblyFormat = "$call `,` $new_target attr-dict `:` type($call)";

  // 声明作用于单个payload操作的接口实现函数
  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::func::CallOp call,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}
```

如此一来，我们无需手动编写带循环的 `apply` 方法，只需定义作用于单个payload操作的函数，其余逻辑都由该Trait自动处理。

```cpp
::mlir::DiagnosedSilenceableFailure ChangeCallTargetOp::applyToOne(
    ::mlir::transform::TransformRewriter &rewriter,
    ::mlir::func::CallOp call,
    ::mlir::transform::ApplyToEachResultList &results,
    ::mlir::transform::TransformState &state) {
  // 执行实际的变换逻辑
  updateCallee(call, getNewTarget());
  // 返回成功状态
  return DiagnosedSilenceableFailure::success();
}
```

## 定义变换类型

除了操作之外，Transform方言还允许扩展定义并注入自定义的属性与类型。如前文所示，变换类型用于对payload操作施加约束。我们的调用重写操作目前仅支持 `func.call`，我们可以将其泛化，使其支持所有实现了 `CallOpInterface` 的payload操作，但Transform方言目前没有提供能检查操作是否实现该接口的类型。我们在自己的扩展中定义一个这样的类型。

类型的定义方式与使用ODS定义普通方言类型完全一致。

```tablegen
// Transform方言支持定义并注入额外的类型
def CallOpInterfaceHandle
  : TypeDef<Transform_Dialect, "CallOpInterfaceHandle",
      // 该类型必须实现 TransformHandleTypeInterface
      [DeclareTypeInterfaceMethods<TransformHandleTypeInterface>]> {

  // 提供类型的常规组成部分：描述、助记符与语法格式
  let summary = "指向实现了CallOpInterface的payload操作的句柄";
  let mnemonic = "my.call_op_interface";
  let assemblyFormat = "";
}
```

为简洁起见，我们省略**Tablegen**生成声明与定义的步骤，这与常规方言类型的生成流程完全相同。

要完成变换类型的定义，还必须实现对应的接口方法。

```cpp
// 位于 MyExtension.cpp 文件中

// 接口声明了该方法，用于校验类型对payload操作的约束
// 返回值为三态结果（成功/可静默失败/确定性失败）
mlir::DiagnosedSilenceableFailure
mlir::transform::CallOpInterfaceHandleType::checkPayload(
    // 诊断信息的输出位置
    mlir::Location loc,
    // 即将与该类型句柄关联的payload操作列表
    llvm::ArrayRef<mlir::Operation *> payload) const {

  // 要求所有payload操作都实现 CallOpInterface，逐一检查
  for (Operation *op : payload) {
    if (llvm::isa<mlir::CallOpInterface>(op))
      continue;

    // 按照约定，该校验器始终返回可静默失败，因为它检查的是前置条件
    DiagnosedSilenceableFailure diag = emitSilenceableError(loc)
        << "要求payload操作实现 CallOpInterface";
    diag.attachNote(op->getLoc()) << "违规操作位置";
    return diag;
  }

  // 全部校验通过，返回成功
  return DiagnosedSilenceableFailure::success();
}

```

新增的属性和类型需要和操作一起，在扩展中完成注册。

```cpp
// 位于 MyExtension.cpp 文件中

void MyExtension::init() {
  // ...

  registerTypes<
#define GET_TYPEDEF_LIST
#include "MyExtensionTypes.cpp.inc"
  >();
}
```

该类型现在可直接在Transform方言中使用，也可用于操作定义中。

在之前的Tablegen定义中，`$call` 的类型必须是 `Transform_ConcreteOp<"func.call">`；将 `CallOpInterfaceHandle` 加入 `$call` 的允许类型列表后，对应的句柄就可以指向任意实现了该接口的操作。

```tablegen
def ChangeCallTargetOp : ... {
    let arguments = (ins
    // 句柄既可以指向具体的 `func.call` 操作，也可以指向任意实现了 `CallOpInterface` 的操作
    AnyTypeOf<[Transform_ConcreteOpType<"func.call">, CallOpInterfaceHandle]>:$call,
    StrAttr:$new_target); 
}
```

我们可以将以下代码加入 `sequence.mlir`，并通过解释器执行。

```mlir
  // 转换为我们自定义的新类型
  %casted = transform.cast %call : !transform.any_op to !transform.my.call_op_interface
  // 使用我们自定义的新操作
  transform.my.change_call_target %casted, "microkernel" : !transform.my.call_op_interface
```

## 操作数消耗

作为练习，我们修改上述重写操作，使其消耗输入操作数。当变换需要将 `func.call` 重写为自定义操作 `my.mm4` 时，就需要这种消耗语义。

由于输入句柄会被消耗，该操作可以返回一个新的句柄，指向新生成的payload操作。除此之外，变换操作的ODS定义保持不变。

```tablegen
// 位于 MyExtension.td 文件中

// 定义另一个变换操作
def CallToOp : Op<Transform_Dialect, "my.call_to_op",
     // 声明该操作实现了必需的 TransformOpInterface 与 MemoryEffectsOpInterface
     // 使用 TransformEach trait 提供 TransformOpInterface 的实现
    [TransformOpInterface, TransformEachOpTrait,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  // 为简洁起见，省略摘要与详细描述

  // 参数为指向payload操作的句柄
  let arguments = (ins CallOpInterfaceHandle:$call);

  // 结果为指向变换过程中新生成payload操作的句柄
  let results = (outs TransformHandleTypeInterface:$transformed);

  // 定义简洁的语法格式
  let assemblyFormat = "$call attr-dict `:` functional-type(operands, results)";

  // 声明作用于单个payload操作的接口实现函数
  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::CallOpInterface call,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}
```

接下来看接口方法的实现。

```cpp
// 位于 MyExtension.cpp 文件中

::mlir::DiagnosedSilenceableFailure CallToOp::applyToOne(
    ::mlir::transform::TransformRewriter &rewriter,
    ::mlir::CallOpInterface call,
    ::mlir::transform::ApplyToEachResultList &results,
    ::mlir::transform::TransformState &state) {
  // 执行实际的重写逻辑
  Operation *rewritten = rewriteToOp(call);

  // 若重写返回空指针则报错。注意此时重写器可能已经不可逆地修改了payload IR
  // 因此返回确定性失败（definite failure）
  if (!rewritten) {
    return emitDefiniteError() << "将call重写为目标操作失败";
  }

  // 执行成功时，将生成的操作加入结果列表
  // 每次执行时，每个结果都必须对应恰好一个实体
  // 最终句柄会关联到每次执行生成的对应值组成的列表
  results.push_back(rewritten);

  // 全部正常，返回成功
  return DiagnosedSilenceableFailure::success();
}

void CallToOp::getEffects(
    ::llvm::SmallVectorImpl<::mlir::MemoryEffects::EffectInstance> &effects) {
  // 通过副作用声明表示：输入句柄被消耗，结果句柄被生成
  consumesHandle(getCall(), effects);
  producesHandle(getTransformed(), effects);

  // 声明payload IR被修改
  modifiesPayload(effects);
}
```

这些实现的整体流程与前一个示例类似。操作执行时还需要指定与输出句柄关联的结果实体。操作成功时，必须为**所有**结果指定关联的实体，即便列表为空也不例外；未满足该要求时会触发断言。执行失败时，解释器会自动将所有未定义的结果关联到空列表。

注意，由于 `applyToOne` 每次执行都要求每个结果句柄对应一个payload实体，因此当输入句柄非空时，无法通过该方法返回关联空列表的句柄。这种场景需要直接实现 `apply` 方法。

```cpp
::mlir::DiagnosedSilenceableFailure SomeOtherOp::apply(
    ::mlir::transform::TransformRewriter &rewriter,
    ::mlir::transform::TransformResults &results,
    ::mlir::transform::TransformState &state) {
  // ...

  // 将结果 `transformed` 关联到空的payload操作列表
  results.set(cast<OpResult>(getTransformed()), {});
  return DiagnosedSilenceableFailure::success();
}
```

## 内存效果Trait

一些常见的内存效果模式也封装为了Trait，以减少样板代码。

*   `FunctionalStyleTransformOpTrait`：表示所有句柄类型的操作数都会被消耗，所有结果都会被生成，且payload IR会被修改。
*   `NavigationTransformOpTrait`：表示所有句柄类型的操作数仅作读取，所有结果都会被生成，且payload IR仅作读取。

使用这些Trait后，无需再声明或定义 `MemoryEffectsOpInterface` 的方法。

```tablegen
// 位于 MyExtension.td 文件中

// 定义另一个变换操作
def CallToOp : Op<Transform_Dialect, "my.call_to_op",
     // 声明该操作实现了必需的 TransformOpInterface
     // 使用 TransformEach trait 提供该接口的实现
    [TransformOpInterface, TransformEachOpTrait,
     // 声明该操作实现了必需的 MemoryEffectsOpInterface
     // 使用 FunctionalStyle trait 提供该接口的实现
     MemoryEffectsOpInterface, FunctionalStyleTransformOpTrait]> {
  // 为简洁起见，省略摘要与详细描述

  // 参数为指向payload操作的句柄
  let arguments = (ins CallOpInterfaceHandle:$call);

  // 结果为指向变换过程中新生成payload操作的句柄
  let results = (outs TransformHandleTypeInterface:$transformed);

  // 定义简洁的语法格式
  let assemblyFormat = "$call attr-dict `:` functional-type(operands, results)";

  // 声明作用于单个payload操作的接口实现函数
  let extraClassDeclaration = [{
    ::mlir::DiagnosedSilenceableFailure applyToOne(
        ::mlir::transform::TransformRewriter &rewriter,
        ::mlir::CallOpInterface call,
        ::mlir::transform::ApplyToEachResultList &results,
        ::mlir::transform::TransformState &state);
  }];
}
```

## 附录：自动生成的文档

[include "Tutorials/transform/MyExtensionCh3.md"]