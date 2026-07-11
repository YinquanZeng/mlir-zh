# 第4章：使用变换操作匹配 Payload 操作

**可查看持续集成测试的MLIR文件版本：[mlir/test/Examples/transform/Ch4](https://github.com/llvm/llvm-project/tree/main/mlir/test/Examples/transform/Ch4)**

到目前为止，我们执行变换方言（Transform dialect）脚本时，都默认调用方在启动变换方言解释器时已经识别出了特定的 **payload 操作**。这与“由方言驱动变换”的理念存在偏差——因为变换目标必须通过变换方言解释器之外的机制来识别，例如通过C++代码以编程方式调用解释器，或是像前几章那样通过 Pass 参数传入。这种模式还会带来额外的工程开销：既提升了C++侧与解释器交互的复杂度，也增加了同时操作两套接口的认知负担。为解决这一问题，变换方言提供了一组专门用于**匹配（match）** 待变换 payload 操作的操作。

匹配操作本质上是带有额外约定的变换操作。具体来说，它们不会修改 payload IR；当操作数（通常是 payload 操作的句柄）关联的 payload IR 对象不满足期望属性（如操作名、操作数类型等）时，匹配操作会返回失败。借助简单的组合操作，我们可以直接在变换方言内部搭建一套高层的“匹配-重写”基础设施。

## 简单匹配

我们重新审视第1章中的“全连接层”示例（出自[第1章](Ch1.md/#chaining-transformations-with-handles)），为方便阅读重述如下：

```mlir
// 待优化的原始函数
func.func @fc_relu(%lhs: tensor<512x512xf32>, %rhs: tensor<512x512xf32>,
                   %bias: tensor<512x512xf32>, %output: tensor<512x512xf32>)
                   -> tensor<512x512xf32> {
  // 矩阵乘法
  %matmul = linalg.matmul
            ins(%lhs, %rhs: tensor<512x512xf32>, tensor<512x512xf32>)
            outs(%output: tensor<512x512xf32>) -> tensor<512x512xf32>

  // 逐元素加法
  %biased = linalg.elementwise kind=#linalg.elementwise_kind<add>
    ins(%matmul, %bias : tensor<512x512xf32>, tensor<512x512xf32>)
    outs(%output : tensor<512x512xf32>) -> tensor<512x512xf32>

  // 与0逐元素取最大值（ReLU）
  %c0f = arith.constant 0.0 : f32
  %relued = linalg.elementwise kind=#linalg.elementwise_kind<max_signed>
    ins(%biased, %c0f : tensor<512x512xf32>, f32)
    outs(%output : tensor<512x512xf32>) -> tensor<512x512xf32>
  func.return %relued : tensor<512x512xf32>
}
```

在第1章中，我们调用测试用的变换解释器 Pass 时，需要通过额外参数 `bind-first-extra-to-ops=linalg.matmul bind-second-extra-to-ops=linalg.elementwise` 来为操作句柄绑定初始关联关系。现在我们可以改用匹配操作，直接在 payload IR 中查找目标操作。匹配操作可以与普通变换操作结合使用，例如通过 `transform.collect_matching` 组合操作，借助**命名序列（named sequence）**的概念组织匹配逻辑。

```mlir
// 包含命名序列的模块必须添加该属性，以启用校验
module @transforms attributes { transform.with_named_sequence } {
  // 入口点。唯一参数是传入变换解释器的根操作（通常是 Pass 的作用根）
  transform.named_sequence @__transform_main(
      %root: !transform.any_op {transform.readonly}) {
    // 在根操作范围内收集匹配命名序列规则的操作
    // 若命名序列以可静默失败（silenceable failure）终止，则静默该失败（错误信息会输出到调试流）
    // 若命名序列执行成功，则将其返回的结果追加到当前操作的结果中
    %elemwise = transform.collect_matching @match_elemwise in %root
      : (!transform.any_op) -> !transform.any_op
    %matmul = transform.collect_matching @match_matmul in %root
      : (!transform.any_op) -> !transform.any_op
    transform.include @print_elemwise failures(propagate)  (%elemwise)
      : (!transform.any_op) -> ()
    transform.include @print_matmul failures(propagate)  (%matmul)
      : (!transform.any_op) -> ()

    transform.yield
  }

  // 匹配序列：接收一个待匹配操作，只要嵌套的任意操作产生失败，整个匹配就视为失败
  // 匹配成功时，该操作 yield 的值会被转发给后续的重写序列
  transform.named_sequence @match_elemwise(
      %entry: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %entry ["linalg.elementwise"]
      : !transform.any_op
    transform.yield %entry : !transform.any_op
  }
  transform.named_sequence @match_matmul(
      %entry: !transform.any_op {transform.readonly}) -> !transform.any_op {
    transform.match.operation_name %entry ["linalg.matmul"] : !transform.any_op
    transform.yield %entry : !transform.any_op
  }

  // 重写序列，执行具体的变换或调试操作
  transform.named_sequence @print_elemwise(
      %elemwise_binary: !transform.any_op {transform.readonly}) {
    transform.debug.emit_remark_at
      %elemwise_binary, "elementwise binary" : !transform.any_op
    transform.yield
  }
  transform.named_sequence @print_matmul(
      %matmul: !transform.any_op {transform.readonly}) {
    transform.debug.emit_remark_at %matmul, "matmul" : !transform.any_op
    transform.yield
  }
}
```

该脚本无需额外参数，直接使用正式版解释器 Pass 在翻译单元的根操作上执行即可：`mlir-opt --transform-interpreter`。执行后会在 `linalg.elementwise` 和 `linalg.matmul` 操作处输出对应的备注信息。
在调试构建版本中，基础设施还提供了便捷的匹配过程调试方法：向 `mlir-opt` 或派生工具传入 `-debug-only=transform-matcher` 参数，即可将匹配操作产生的可静默失败信息打印到调试流中，例如：

```
<...>
[transform-matcher] matching %0 = linalg.matmul ins(%arg0, %arg1 : tensor<512x512xf32>, tensor<512x512xf32>) outs(%arg3 : tensor<512x512xf32>) -> tensor<512x512xf32> @0x5622eee08410
[transform-matcher] matcher match_elemwise failed: wrong operation name
<...>
```

至此，我们已经可以迁移第1章的其余变换脚本，只需把 `%arg1` 替换为 `%matmul`、`%arg2` 替换为 `%elemwise` 即可。

## 匹配操作链

上面的匹配器还比较基础，它会匹配 payload 根节点下**所有**指定类型的操作。这些操作之间可能毫无关联，甚至可能分属不同的函数；即便在同一个函数中，如果存在多组同类操作，我们也无法通过这种方式区分它们。在实际场景中，我们希望匹配一组有依赖关系的操作：比如 matmul 的结果被 elementwise 操作使用，而后者的结果又喂给下一个 elementwise 操作，形成完整的计算链。

我们可以通过如下匹配序列实现这一需求。

```mlir
// 匹配序列，接收待匹配操作，所有嵌套操作执行成功则匹配成功
// 从 use-def 链的最后一个操作向前回溯匹配——因为每个操作数（use）都有且仅有一个定义（def）
transform.named_sequence @match_matmul_elemwise(
    %last: !transform.any_op {transform.readonly})
    -> (!transform.any_op, !transform.any_op, !transform.any_op) {
  // 链尾操作必须是 elementwise 二元操作
  transform.match.operation_name %last ["linalg.elementwise"]
    : !transform.any_op
  // 它的第0个操作数必须由另一个操作定义，此处获取该定义操作的句柄
  // 我们已知该操作是二元操作，第0个操作数必然存在；即便没有这个前提
  // 当 %last 操作数不足时，该操作也会自动返回可静默失败
  %middle = transform.get_producer_of_operand %last[0]
    : (!transform.any_op) -> !transform.any_op
  // 该定义操作本身也必须是 elementwise 二元操作
  transform.match.operation_name %middle ["linalg.elementwise"]
    : !transform.any_op
  // 该操作的第0个操作数同样必须由另一个操作定义
  %matmul = transform.get_producer_of_operand %middle[0]
    : (!transform.any_op) -> !transform.any_op
  // 最上游的操作必须是 matmul
  transform.match.operation_name %matmul ["linalg.matmul"] : !transform.any_op
  // 分别返回 matmul 和两个 elementwise 操作的句柄
  transform.yield %matmul, %middle, %last
    : !transform.any_op, !transform.any_op, !transform.any_op
}
```

即使存在其他不相关的 elemwise 和 matmul 操作，该匹配器也能正确识别出**存在依赖关系**的三元操作组，而不是按遍历顺序返回零散的操作。
我们可以类似上一节的方式使用它，示例如下：

```mlir
// 备选入口点
transform.named_sequence @__transform_main(
    %root: !transform.any_op {transform.readonly}) {
  // 在根操作范围内收集匹配命名序列规则的操作组
  %matmul, %el1, %el2 = transform.collect_matching @match_matmul_elemwise in %root
    : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
  %elemwise = transform.merge_handles %el1, %el2 : !transform.any_op

  transform.include @print_elemwise failures(propagate)  (%elemwise)
    : (!transform.any_op) -> ()
  transform.include @print_matmul failures(propagate)  (%matmul)
    : (!transform.any_op) -> ()

  transform.yield
}
```

## 定义匹配操作

上面的操作链匹配器在存在其他操作时也能正确工作，但在很多场景下健壮性仍有不足。具体来说，`transform.get_producer_of_operand %last[0]` 要求 elementwise 操作的**第0个**操作数必须由其他操作产生。但许多二元操作满足交换律，变换策略通常与操作数位置无关。

借此机会，我们来定义一个新的匹配操作：只要**任意一个**操作数满足嵌套匹配条件，该操作就返回成功；同时返回匹配到的操作数位置，以及匹配过程中产生的其他状态值。

匹配操作的定义方式与其他变换操作类似，唯一区别是需要额外实现 `MatchOpInterface` 接口。注意该接口目前**没有要求实现任何方法**（未来可能会补充），它仅作为一种校验约定，标识该操作用于匹配，不会修改 payload IR。
我们的操作的最小定义如下：

```tablegen
// 定义新操作。按照约定，名称以 `match` 开头，后接方言扩展名称
def HasOperandSatisfyingOp : TransformDialectOp<"match.my.has_operand_satisfying",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<TransformOpInterface>,
     // 除 TransformOpInterface 外，额外实现 MatchOpInterface
     // 该接口目前仅作为标记接口，没有必须实现的方法
     MatchOpInterface,
     SingleBlockImplicitTerminator<"::mlir::transform::YieldOp">]> {
  let summary = "任意操作数满足所有嵌套条件则返回成功";
  let arguments = (ins TransformHandleTypeInterface:$op);
  let results = (outs TransformParamTypeInterface:$position,
                      Variadic<Transform_AnyHandleOrParamType>:$results);

  // 匹配操作可以包含区域，支持任意复杂的匹配逻辑
  let regions = (region SizedRegion<1>:$body);
  let hasVerifier = 1;
  let assemblyFormat = [{
    $op `:` functional-type($op, results) attr-dict-with-keyword $body
  }];
}
```

该操作接收一个句柄（指向待匹配操作数的 payload 操作），附带一个单基本块的区域（region）用于存放匹配条件；返回匹配成功的操作数位置，以及区域内成功匹配后 yield 的其他变换值。

匹配逻辑实现在 `TransformOpInterface` 的 `apply` 方法中，可以与其他变换操作灵活组合。解释器状态管理、递归进入基本块等能力，与普通变换操作完全一致。
匹配操作的约定：
- 匹配失败时返回**可静默失败（silenceable failure）**；
- 遇到确定性失败（definite failure）时立即向上传播；
- 如果包含嵌套操作，通常需要捕获并静默嵌套操作产生的可静默失败。

对于我们的操作，匹配逻辑本质上是一个循环：遍历单个 payload 操作的所有操作数，依次执行嵌套的变换操作，直到某个操作数满足全部条件。

```cpp
// 匹配操作与其他变换操作一样实现 `apply` 方法
// 它们不应修改 payload，而是通过三态结果标识匹配成功/失败，以及不可恢复错误
mlir::DiagnosedSilenceableFailure
mlir::transform::HasOperandSatisfyingOp::apply(
    mlir::transform::TransformRewriter &rewriter,
    mlir::transform::TransformResults &results,
    mlir::transform::TransformState &state) {
  // 为简化实现，此处仅处理单个 payload 操作
  // 实际实现中可使用 `SingleOpMatcher` trait 简化代码并明确语义约定
  auto payloadOps = state.getPayloadOps(getOp());
  if (!llvm::hasSingleElement(payloadOps))
    return emitSilenceableError() << "expected single payload";

  // 遍历 payload 操作的所有操作数，逐个尝试用区域内的逻辑匹配
  Operation *payload = *payloadOps.begin();
  for (OpOperand &operand : payload->getOpOperands()) {
    // 为区域内定义的变换值创建作用域，对应操作附带区域的语法作用域
    // 作用域对象销毁时（本轮迭代结束），期间关联的所有 payload 值会自动解除绑定
    // 将块参数句柄与当前操作数绑定
    auto matchScope = state.make_region_scope(getBody());
    if (failed(state.mapBlockArgument(getBody().getArgument(0),
                                      {operand.get()}))) {
      return DiagnosedSilenceableFailure::definiteFailure();
    }

    // 在当前映射下依次执行所有嵌套匹配器，检查是否全部成功
    bool matchSucceeded = true;
    for (Operation &matcher : getBody().front().without_terminator()) {
      // 匹配操作的执行方式与任意变换操作一致
      DiagnosedSilenceableFailure diag =
          state.applyTransform(cast<TransformOpInterface>(matcher));

      // 确定性失败立即向上传播，属于不可恢复错误
      if (diag.isDefiniteFailure())
        return diag;

      // 成功则继续检查剩余条件
      if (diag.succeeded())
        continue;

      // 记录匹配失败的调试信息，终止当前操作数的匹配
      assert(diag.isSilenceableFailure());
      DEBUG_MATCHER(DBGS_MATCHER()
                    << "failed to match operand #" << operand.getOperandNumber()
                    << ": " << diag.getMessage());
      (void)diag.silence();
      matchSucceeded = false;
      break;
    }
    // 当前操作数匹配失败，尝试下一个操作数
    if (!matchSucceeded)
      continue;

    // 执行到此处说明当前操作数匹配成功
    // 将终止符操作数的映射关系重映射到当前操作的结果上
    // 同时将参数结果设置为匹配到的操作数位置
    // 注意：尽管作用域即将结束，在此处设置结果是安全的
    // 因为解释器会在 `apply` 返回后才将结果整合进 `state`
    SmallVector<SmallVector<MappedValue>> yieldedMappings;
    transform::detail::prepareValueMappings(
        yieldedMappings, getBody().front().getTerminator()->getOperands(),
        state);
    results.setParams(cast<OpResult>(getPosition()),
                      {rewriter.getI32IntegerAttr(operand.getOperandNumber())});
    for (auto &&[result, mapping] : llvm::zip(getResults(), yieldedMappings))
      results.setMappedValues(result, mapping);
    return DiagnosedSilenceableFailure::success();
  }

  // 所有操作数均匹配失败
  return emitSilenceableError()
         << "none of the operands satisfied the conditions";
}
```

按照约定，实现 `MatchOpInterface` 的操作不得修改 payload IR，因此必须在副作用声明中指明：仅读取操作数句柄、仅读取 payload。

```cpp
void transform::CollectMatchingOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getRoot(), effects);
  producesHandle(getResults(), effects);
  onlyReadsPayload(effects);
}
```

该操作现在可以加入变换方言扩展，加载后即可在匹配器中使用。
具体来说，我们用它来匹配示例中“max”elementwise 操作：它的任意一个操作数都可以由前一个 elementwise 操作产生。为简化逻辑，前一个 elementwise 操作仍要求第0个操作数由 matmul 产生。
更新后的匹配序列如下：

```mlir
transform.named_sequence @match_matmul_elemwise(
    %last: !transform.any_op {transform.readonly})
    -> (!transform.any_op, !transform.any_op, !transform.any_op,
        !transform.param<i32>) {
  // 链尾操作必须是 elementwise 二元操作
  transform.match.operation_name %last ["linalg.elementwise"]
    : !transform.any_op

  // 它的任意一个操作数必须由另一个操作定义，此处获取该定义操作的句柄
  // 通过自定义的匹配操作实现：逐个尝试操作数，执行区域内的匹配逻辑
  %pos, %middle = transform.match.my.has_operand_satisfying %last
      : (!transform.any_op) -> (!transform.param<i32>, !transform.any_op) {
  ^bb0(%operand: !transform.any_value):
    // 操作数必须由某个操作定义
    %def = transform.get_defining_op %operand
      : (!transform.any_value) -> !transform.any_op
    // 定义操作本身必须是 elementwise 二元操作
    transform.match.operation_name %def ["linalg.elementwise"]
      : !transform.any_op
    transform.yield %def : !transform.any_op
  }

  // 该操作的第0个操作数同样必须由另一个操作定义
  %matmul = transform.get_producer_of_operand %middle[0]
    : (!transform.any_op) -> !transform.any_op
  // 最上游的操作必须是 matmul
  transform.match.operation_name %matmul ["linalg.matmul"] : !transform.any_op
  // 分别返回 matmul、两个 elementwise 操作的句柄，以及匹配到的操作数位置
  transform.yield %matmul, %middle, %last, %pos
    : !transform.any_op, !transform.any_op, !transform.any_op,
      !transform.param<i32>
}
```

这样就实现了预期效果：无论是 `max(add(matmul(...), bias), 0)` 还是 `max(0, add(matmul(...), bias))` 都能被正确匹配。
其中 `%pos` 是一个变换方言**参数（parameter）**，用于存储在整个变换执行过程中保持恒定的实体列表。参数通常是数值，也可以是任意 MLIR 属性。

为了演示多组操作会被独立匹配，我们使用 `transform.foreach_match` 操作。它可以在变换方言内实现简单的高层模式重写（更复杂或底层的模式重写建议使用 PDL(L) 或 C++ 重写 API）。
它将一个匹配命名序列映射到一个动作命名序列，每当匹配成功时就执行对应的动作序列。

```mlir
// 遍历操作数句柄关联的 payload IR，对每个操作执行 @match_matmul_elemwise
// 若命名序列执行成功（所有嵌套匹配操作都未产生可静默失败），则调用 @print_matmul_elemwise
// 并将匹配 yield 的值作为参数传入
// 若命名序列以可静默失败终止，则静默该失败（信息输出到调试流）
// 确定性失败与往常一样，会立即无条件向上传播
transform.foreach_match in %root
  @match_matmul_elemwise -> @print_matmul_elemwise
  : (!transform.any_op) -> !transform.any_op
```

`@print_matmul_elemwise` 命名序列可在 `multiple.mlir` 中查看，它会利用操作数位置参数来区分不同的匹配组。

## 针对推导特征的匹配器

上面介绍的匹配序列虽然可以驱动变换方言解释器内部的变换，但能力还比较基础——大多依赖操作名和 use-def 链。基于 API 或各类声明式重写规则的实现，表达能力也相差无几，有时甚至更简洁。

变换方言匹配操作的真正威力，在于可以定义针对 payload **推导属性（inferred properties）**的匹配器——这些属性无法直接从操作属性或 IR 组件的简单关系中获取。

我们稍作修改就能直观感受到这类匹配器的价值：如果矩阵乘法不用 `linalg.matmul`，而是用 `linalg.generic` 以张量收缩的特例形式表达，那么基于操作名的匹配器就失效了。但这种表示非常常见，既可能出现在原始输入中，也可能在变换过程中产生——例如高维收缩被拆解为循环嵌套的矩阵乘法时。

一个 `linalg.generic` 操作要成为（可带转置的）矩阵乘法，必须满足以下特征：

*   总秩为 3；
*   两个输入以迭代维度的投影置换（projected permutation）方式访问；
*   一个输出以迭代维度的投影置换方式访问；
*   迭代维度可划分为 LHS 并行维度、RHS 并行维度和约简维度；
*   主体块由一次乘法和一次加法组成。

这些特征大多可以从操作属性推导而来——比如总秩对应 `iterators` 属性的条目数——但几乎没有任何一项能直接从 IR 或声明式规则中读取，声明式匹配通常只能检查属性或类型是否存在、是否完全匹配。
变换方言允许我们在匹配操作的 `apply` 方法中实现这些特征判断逻辑，并在多种匹配场景中复用。对于结构化线性代数 payload 操作，`structured` 扩展已经提供了大量这类匹配操作，足以让我们几乎逐条对照上述特征，实现一个矩阵乘法匹配器。

```mlir
transform.named_sequence @match_generic_matmul(
    %candidate: !transform.any_op {transform.readonly}) -> !transform.any_op {
  // 匹配结构化线性代数操作
  transform.match.structured %candidate : !transform.any_op {
  ^bb0(%c: !transform.any_op):
    // 秩等于3
    %rank = transform.match.structured.rank %c
      : (!transform.any_op) -> !transform.param<i64>
    %c3 = transform.param.constant 3 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %rank, %c3 : !transform.param<i64>

    // 有2个输入
    %n_ins = transform.match.structured.num_inputs %c
      : (!transform.any_op) -> !transform.param<i64>
    %c2 = transform.param.constant 2 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %n_ins, %c2 : !transform.param<i64>

    // 有1个输出（注意：目标传递风格的结构化操作，init 数量与输出数量一致）
    %n_inits = transform.match.structured.num_inits %c
      : (!transform.any_op) -> !transform.param<i64>
    %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %n_inits, %c1 : !transform.param<i64>

    // 所有输入和 init 均以投影置换方式访问
    transform.match.structured.input %c[all] {projected_permutation}
      : !transform.any_op
    transform.match.structured.init %c[0] {projected_permutation}
      : !transform.any_op

    // 计算体为 mulf/addf 收缩，且维度划分符合要求
    transform.match.structured.body %c
      { contraction = ["arith.mulf", "arith.addf"] } : !transform.any_op
    %batch, %lhs, %rhs, %reduction =
    transform.match.structured.classify_contraction_dims %c
      : (!transform.any_op)
      -> (!transform.param<i64>, !transform.param<i64>, !transform.param<i64>,
          !transform.param<i64>)


    // LHS、RHS、约简维度各1个，批处理维度0个
    %n_batch = transform.num_associations %batch
      : (!transform.param<i64>) -> !transform.param<i64>
    %n_lhs = transform.num_associations %lhs
      : (!transform.param<i64>) -> !transform.param<i64>
    %n_rhs = transform.num_associations %rhs
      : (!transform.param<i64>) -> !transform.param<i64>
    %n_reduction = transform.num_associations %reduction
      : (!transform.param<i64>) -> !transform.param<i64>
    %c0 = transform.param.constant 0 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %n_batch, %c0 : !transform.param<i64>
    transform.match.param.cmpi eq %n_lhs, %c1 : !transform.param<i64>
    transform.match.param.cmpi eq %n_rhs, %c1 : !transform.param<i64>
    transform.match.param.cmpi eq %n_reduction, %c1 : !transform.param<i64>
  }
  transform.yield %candidate : !transform.any_op
}
```

虽然这个示例用到的收缩专用匹配器背后有相当复杂的 C++ 实现，但变换方言的灵活性足够支撑我们自行实现这套判断逻辑。
例如，我们可以将每个输入的访问映射作为参数取出，再提取出访问的维度作为其他参数，通过比对来验证下标是否符合要求：在 m,n,k 的循环记号下，LHS 为 m,k、RHS 为 k,n、输出/init 为 m,n。

## 附录：自动生成的文档

[include "Tutorials/transform/MyExtensionCh4.md"]