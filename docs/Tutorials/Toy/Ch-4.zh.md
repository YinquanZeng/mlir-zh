# 第 4 章：通过接口实现通用变换

[TOC]

## 背景：应对可扩展中间表示的挑战

MLIR 通过方言（Dialect）支持表达多种不同层级的抽象，我们之前定义的 Toy 方言就是其中一例。尽管不同方言代表的抽象各不相同，但总有一类通用的变换与分析是我们希望复用的。问题在于：如果为每一种方言都单独实现每一种变换，会产生大量重复代码——因为底层算法往往高度相似，甚至完全一致。我们希望让各类变换能够以不透明的方式对接 Toy 这样的方言，获取所需信息。

如[第 3 章](Ch-3.md)所见，MLIR 为部分核心变换提供了一组内置钩子，我们通过操作上的钩子（`getCanonicalizationPatterns`）注册了规范化规则。但这类钩子的扩展性有限。因此，MLIR 设计了更通用的解决方案——**接口（Interface）**，让 MLIR 的基础设施和它的表示层一样具备可扩展性。接口提供了一套通用机制，让方言和操作可以向变换或分析提供所需信息。

## 形状推导：为代码生成做准备

目前我们的 Toy IR 基于泛型张量运行，也就是说除了常量初始化阶段，我们并不知道张量的具体形状。这给优化和代码生成都带来了困难。幸运的是，我们可以沿着计算链路逐层传播形状，直到所有形状都被确定。

难点在于如何处理用户定义的泛型函数调用：每个调用点都可能推导出不同的形状。一种思路是基于参数类型做符号推导，但如果语言中引入更多控制流，这种方法就很难通用化。另一种思路是函数特化（function specialization）：每当调用点出现新的参数形状，就复制一份被调用函数并将其特化。

Toy 语言采用的方案是：**先内联所有函数调用，再执行过程内形状传播**。

### 内联（Inlining）

我们完全可以为 Toy 方言专门写一套内联算法，但根据复杂度不同，实现成本会很高。抛开代价模型不谈，光是纯结构变换的从零实现就已经相当复杂。幸运的是，MLIR 提供了通用内联器算法，各方言只需接入即可。对 Toy 来说，我们只需要提供对应的[接口](../../Interfaces.md)，让内联器能够对接。

第一步是定义 Toy 方言中内联操作的约束条件。这类信息通过**方言接口（Dialect Interface）**提供——本质上是一个包含一组虚钩子函数的类，方言可以重写这些方法。这里我们用到的接口是 `DialectInlinerInterface`。

```cpp
/// 该类定义了 Toy 操作的内联处理接口。
/// 我们继承基础接口类，并重写必要的方法。
struct ToyInlinerInterface : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  /// 该钩子判断指定的可调用操作是否可以合法内联到调用点。
  /// 对 Toy 来说可以直接返回 true，因为 Toy 的 Call 操作始终可内联。
  bool isLegalToInline(Operation *call, Operation *callable,
                       bool wouldBeCloned) const final {
    return true;
  }

  /// 该钩子判断指定操作是否可以合法内联到目标区域中。
  /// 对 Toy 来说可以直接返回 true，所有 Toy 操作都可内联。
  bool isLegalToInline(Operation *, Region *, bool,
                       IRMapping &) const final {
    return true;
  }

  /// 该钩子判断源区域是否可以内联到目标区域。
  /// 这里的区域对应可调用函数的函数体。
  /// 对 Toy 来说任意函数都可内联，直接返回 true。
  bool isLegalToInline(Region *dest, Region *src, bool wouldBeCloned,
                       IRMapping &valueMapping) const final {
    return true;
  }

  /// 当终止符操作被内联时会调用该钩子。
  /// Toy 方言中唯一的终止符是 return 操作（toy.return）。
  /// 我们的处理方式是：将调用操作原本返回的值，替换为 return 的操作数。
  void handleTerminator(Operation *op,
                        ValueRange valuesToRepl) const final {
    // 这里只需要处理 "toy.return"
    auto returnOp = cast<ReturnOp>(op);

    // 直接用 return 的操作数替换对应值
    assert(returnOp.getNumOperands() == valuesToRepl.size());
    for (const auto &it : llvm::enumerate(returnOp.getOperands()))
      valuesToRepl[it.index()].replaceAllUsesWith(it.value());
  }
};
```

此外，内联器只会丢弃可见性为私有（private）且未被使用的函数定义。因此我们还需要在 MLIR 生成器中，将 `main` 以外的函数可见性设为私有：

```cpp
/// 生成新函数并添加到 MLIR 模块中。
mlir::toy::FuncOp mlirGen(FunctionAST &funcAST) {
  ...
  // 如果不是 main 函数，将可见性设为私有。
  if (funcAST.getProto()->getName() != "main")
    function.setPrivate();

  return function;
}
```

接下来我们把方言接口直接注册到 Toy 方言上，和注册操作的方式类似：

```cpp
void ToyDialect::initialize() {
  addInterfaces<ToyInlinerInterface>();
}
```

下一步，我们需要让内联器知道 `toy.generic_call` 代表一次调用，`toy.func` 代表一个可调用函数。MLIR 提供了**操作接口（Operation Interface）**，可以将操作标记为「类调用（call-like）」或「类可调用（callable-like）」。与方言接口不同，操作接口的粒度更细，提供单个操作专属的核心信息。这里我们要添加的是 `CallOpInterface` 和 `CallableOpInterface`。

要添加该接口，只需在操作定义文件（`Ops.td`）中引入对应定义：

```tablegen
include "mlir/Interfaces/CallInterfaces.td"
```

然后将其加入 `GenericCallOp` 的特质列表：

```tablegen
def FuncOp : Toy_Op<"func",
    [FunctionOpInterface, IsolatedFromAbove]> {
  ...
}

def GenericCallOp : Toy_Op<"generic_call",
    [DeclareOpInterfaceMethods<CallOpInterface>]> {
  ...
}
```

上面我们还用到了 `DeclareOpInterfaceMethods` 指令，它会在 `GenericCallOp` 的类声明中自动生成所有接口方法的声明。不过，`CallOpInterface` 包含处理参数与结果属性的方法，因此我们需要在 `GenericCallOp` 定义中添加这两个特定命名的属性：

```tablegen
let arguments = (ins
  ...
  OptionalAttr<DictArrayAttr>:$arg_attrs,
  OptionalAttr<DictArrayAttr>:$res_attrs
);
```

我们已经在 `FuncOp` 类的 `extraClassDeclaration` 字段中提供了对应实现：

```cpp
/// 返回函数操作中可被调用的区域。
Region *FuncOp::getCallableRegion() { return &getBody(); }

// ....

/// 返回泛型调用操作的被调用方，这是调用接口的要求。
CallInterfaceCallable GenericCallOp::getCallableForCallee() {
  return (*this)->getAttrOfType<SymbolRefAttr>("callee");
}

/// 设置泛型调用操作的被调用方，这是调用接口的要求。
void GenericCallOp::setCalleeFromCallable(CallInterfaceCallable callee) {
  (*this)->setAttr("callee", callee.get<SymbolRefAttr>());
}

/// 获取被调用函数的参数操作数，这是调用接口的要求。
Operation::operand_range GenericCallOp::getArgOperands() { return getInputs(); }

/// 获取被调用函数的可变参数操作数范围，这是调用接口的要求。
MutableOperandRange GenericCallOp::getArgOperandsMutable() {
  return getInputsMutable();
}
```

现在内联器已经能够识别 Toy 方言，我们把内联 Pass 添加到 Toy 的 Pass 管理器中：

```cpp
  pm.addPass(mlir::createInlinerPass());
```

我们来看一个实际例子：

```mlir
toy.func @multiply_transpose(%arg0: tensor<*xf64>, %arg1: tensor<*xf64>) -> tensor<*xf64> {
  %0 = toy.transpose(%arg0 : tensor<*xf64>) to tensor<*xf64>
  %1 = toy.transpose(%arg1 : tensor<*xf64>) to tensor<*xf64>
  %2 = toy.mul %0, %1 : tensor<*xf64>
  toy.return %2 : tensor<*xf64>
}
toy.func @main() {
  %0 = toy.constant dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
  %1 = toy.reshape(%0 : tensor<2x3xf64>) to tensor<2x3xf64>
  %2 = toy.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00]> : tensor<6xf64>
  %3 = toy.reshape(%2 : tensor<6xf64>) to tensor<2x3xf64>
  %4 = toy.generic_call @multiply_transpose(%1, %3) : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<*xf64>
  %5 = toy.generic_call @multiply_transpose(%3, %1) : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<*xf64>
  toy.print %5 : tensor<*xf64>
  toy.return
}
```

我们希望把两次 `multiply_transpose` 调用都内联到 `main` 中，但实际运行后输出没有任何变化。我们漏掉了一个关键细节：调用边界上存在隐式的类型转换。

观察上面的代码：`generic_call` 的操作数类型是 `tensor<2x3xf64>`，而函数的输入参数期望 `tensor<*xf64>`。为了处理这种类型差异，内联器要求显式插入 cast 操作。为此我们需要给 Toy 方言新增一个操作：`ToyCastOp`（`toy.cast`），用于表示两种不同形状张量之间的类型转换。

```tablegen
def CastOp : Toy_Op<"cast", [
    DeclareOpInterfaceMethods<CastOpInterface>,
    Pure,
    SameOperandsAndResultShape]
  > {
  let summary = "shape cast operation";
  let description = [{
    "cast" 操作将张量从一种类型转换为等价的另一种类型，不改变任何数据元素。
    源类型和目标类型必须是元素类型相同的张量类型。
    若两者都有秩，则形状必须匹配。
    若转换后的常量维度不匹配，则该操作无效。
  }];

  let arguments = (ins F64Tensor:$input);
  let results = (outs F64Tensor:$output);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($output)";
}
```

注意，这个 cast 操作的特质列表中加入了 `CastOpInterface`。该接口为类 cast 操作提供了一系列工具能力，例如恒等 cast 折叠、合法性验证等。我们通过实现 `areCastCompatible` 方法来接入这个接口：

```cpp
/// 返回给定的输入与输出类型集合是否与该 cast 操作兼容。
/// 这是 CastOpInterface 的要求，用于验证操作并提供其他工具能力。
bool CastOp::areCastCompatible(TypeRange inputs, TypeRange outputs) {
  if (inputs.size() != 1 || outputs.size() != 1)
    return false;
  // 输入必须是元素类型相同的张量
  TensorType input = llvm::dyn_cast<TensorType>(inputs.front());
  TensorType output = llvm::dyn_cast<TensorType>(outputs.front());
  if (!input || !output || input.getElementType() != output.getElementType())
    return false;
  // 若两者都有秩，则形状必须匹配
  return !input.hasRank() || !output.hasRank() || input == output;
}
```

有了合法的 cast 操作之后，我们就可以重写 `ToyInlinerInterface` 中的对应钩子，让它在需要时自动插入 cast：

```cpp
struct ToyInlinerInterface : public DialectInlinerInterface {
  ...

  /// 当本方言的调用与被调用区域之间存在类型不匹配时，尝试生成转换操作。
  /// 该方法应生成一个以 input 为唯一操作数、返回 resultType 类型结果的操作。
  /// 若无法生成转换，则返回 nullptr。
  Operation *materializeCallConversion(OpBuilder &builder, Value input,
                                       Type resultType,
                                       Location conversionLoc) const final {
    return CastOp::create(builder, conversionLoc, resultType, input);
  }
};
```

重新运行流水线处理上面的例子，我们得到预期的结果：

```mlir
toy.func @main() {
  %0 = toy.constant dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
  %1 = toy.constant dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
  %2 = toy.cast %1 : tensor<2x3xf64> to tensor<*xf64>
  %3 = toy.cast %0 : tensor<2x3xf64> to tensor<*xf64>
  %4 = toy.transpose(%2 : tensor<*xf64>) to tensor<*xf64>
  %5 = toy.transpose(%3 : tensor<*xf64>) to tensor<*xf64>
  %6 = toy.mul %4, %5 : tensor<*xf64>
  toy.print %6 : tensor<*xf64>
  toy.return
}
```

> 注：通用内联器还会执行一些简化，因此输出可能比预期更简洁。

### 过程内形状推导（Intraprocedural Shape Inference）

完成函数内联后，`main` 函数中混合了静态形状和动态形状的操作。现在我们可以编写一个简单的形状推导 Pass，在单个函数内部传播形状信息。

我们完全可以写一个硬编码 Toy 操作约束的 Pass，但这恰恰是适合改造成通用变换的场景。一条经验法则是：尽可能把变换写得通用，以便未来扩展到其他方言。你永远不知道有多少方言会有类似的需求、遇到同样的问题。

对于形状推导，如果把问题拆解到本质，我们其实只需要：给定一组静态已知的输入，操作能告诉我们输出的预期形状。（更复杂的场景当然存在，但我们的需求保持简单即可。）

由于这个能力是单个操作的核心属性，我们可以定义一个**操作接口**，让需要推导结果形状的操作都实现它。

和操作一样，我们也可以通过操作定义规范（ODS）框架[定义操作接口](../../Interfaces.md/#attributeoperationtype-interfaces)。

接口通过继承 `OpInterface` 来定义，模板参数是生成的 C++ 接口类名称。这里我们将生成的类命名为 `ShapeInference`，同时为接口添加描述：

```tablegen
def ShapeInferenceOpInterface : OpInterface<"ShapeInference"> {
  let description = [{
    该接口用于访问已注册的方法，在类型推导过程中推导操作的返回类型。
  }];
}
```

接下来，我们定义操作需要实现的接口方法。接口方法由以下部分组成：描述、字符串形式的 C++ 返回类型、字符串形式的方法名，以及一些可选配置。更多信息可参考 [ODS 文档](../../Interfaces.md/#attributeoperationtype-interfaces)。

```tablegen
def ShapeInferenceOpInterface : OpInterface<"ShapeInference"> {
  ...

  let methods = [
    InterfaceMethod<"推导并设置当前操作的输出形状。",
                    "void", "inferShapes">
  ];
}
```

接口定义完成后，我们就可以像给 `GenericCallOp` 添加 `CallOpInterface` 一样，把它加到需要的 Toy 操作上：

```tablegen
def MulOp : Toy_Op<"mul",
    [..., DeclareOpInterfaceMethods<ShapeInferenceOpInterface>]> {
  ...
}
```

每个操作都需要提供 `inferShapes()` 方法的实现。以 `mul` 操作为例，结果形状与输入形状一致：

```cpp
/// 推导 MulOp 的输出形状，这是形状推导接口的要求。
void MulOp::inferShapes() { getResult().setType(getLhs().getType()); }
```

至此，所有需要的 Toy 操作都具备了推导输出形状的能力。`ShapeInferencePass` 作用于函数：它逐个处理每个函数。MLIR 也支持通用的 [OperationPass](../../PassManagement.md/#operation-pass)，可以作用于任何隔离的操作，但我们的模块只包含函数，因此无需泛化到所有操作。

实现该 Pass 需要创建一个继承自 `mlir::OperationPass<FuncOp>` 的类，并重写 `runOnOperation()` 方法：

```cpp
class ShapeInferencePass
    : public mlir::PassWrapper<ShapeInferencePass, OperationPass<FuncOp>> {
  void runOnOperation() override {
    FuncOp function = getOperation();
    ...
  }
};
```

顺便我们再写一个创建 Pass 的辅助函数：

```cpp
std::unique_ptr<mlir::Pass> mlir::toy::createShapeInferencePass() {
  return std::make_unique<ShapeInferencePass>();
}
```

形状推导算法的流程如下：

1.  构建一个工作列表（worklist），放入所有返回动态形状张量的操作——这些是需要做形状推导的操作。
2.  循环处理工作列表：
    - 找到一个可处理的操作：该操作的所有参数都已不再是泛型类型
    - 若找不到可处理的操作，跳出循环
    - 将该操作移出工作列表
    - 根据参数类型推导其输出形状
3.  若工作列表被清空，则算法成功。

处理操作时，我们通过类型转换查询它是否注册了 `ShapeInference` 接口，代码片段如下：

```cpp
  // 让操作推导自身的输出形状。
  LDBG() << "Inferring shape for: " << *op;

  /// 通过类型转换判断操作是否具备特定接口。
  if (ShapeInference shapeOp = dyn_cast<ShapeInference>(op)) {
    shapeOp.inferShapes();
  } else {
    op->emitError("unable to infer shape of operation without shape "
                  "inference interface");
    return signalPassFailure();
  }
```

然后把我们的 Pass 加到 Pass 管理器中：

```cpp
  pm.addPass(mlir::toy::createShapeInferencePass());
```

重新运行最初的例子，我们得到：

```mlir
toy.func @main() {
  %0 = toy.constant dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
  %1 = toy.transpose(%0 : tensor<2x3xf64>) to tensor<3x2xf64>
  %2 = toy.mul %1, %1 : tensor<3x2xf64>
  toy.print %2 : tensor<3x2xf64>
  toy.return
}
```

你可以编译 `toyc-ch4` 自行尝试：
`toyc-ch4 test/Examples/Toy/Ch4/codegen.toy -emit=mlir -opt`

在[下一章](Ch-5.md)中，我们将开始代码生成的流程，通过对接一个更低层级的方言，对 Toy 中计算量较大的操作进行优化。