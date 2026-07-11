# 第 2 章：生成基础 MLIR

[TOC]

熟悉了 Toy 语言与抽象语法树（AST）之后，我们来看看 MLIR 如何助力 Toy 语言的编译。

## 引言：多级中间表示（Multi-Level Intermediate Representation）

像 LLVM 这类编译器（参见 [Kaleidoscope 教程](https://llvm.org/docs/tutorial/MyFirstLanguageFrontend/index.html)），通常提供一套固定的预定义类型与（通常是低级、类 RISC 的）指令。语言前端需要自行完成所有语言专属的类型检查、分析与变换，再生成 LLVM IR。例如 Clang 会基于自身的 AST 完成静态分析与变换——比如通过 AST 克隆与重写实现 C++ 模板实例化。最终，抽象层级高于 C/C++ 的语言，往往需要经过复杂的降级（lowering）过程，才能从 AST 生成 LLVM IR。

因此，大量前端不得不重复实现大量基础设施，以支撑这些分析与变换工作。MLIR 以可扩展性为核心设计目标，正是为了解决这一问题。相应地，MLIR 中预定义的指令（MLIR 术语称为**操作（Operation）**）与类型非常少。

## 对接 MLIR

[语言参考手册](../../LangRef.md)

MLIR 是一套完全可扩展的基础设施：属性（可理解为常量元数据）、操作、类型都没有封闭的固定集合。MLIR 通过**方言（Dialect）**的概念支撑这种扩展性。方言在唯一的命名空间下，为各类抽象提供分组机制。

在 MLIR 中，**操作（Operation）**是抽象与计算的核心单元，在很多方面类似于 LLVM 的指令。操作可以具备业务专属的语义，可用来表示 LLVM 中的所有核心 IR 结构：指令、全局量（如函数）、模块等。

以下是 Toy 语言中 `transpose` 操作的 MLIR 文本表示：

```mlir
%t_tensor = "toy.transpose"(%tensor) {inplace = true} : (tensor<2x3xf64>) -> tensor<3x2xf64> loc("example/file/path":12:1)
```

我们来拆解这个 MLIR 操作的组成部分：

-   `%t_tensor`
    *   该操作定义的结果值的名称（名称前带有特殊前缀符号，避免命名冲突，详见 [标识符与关键字](../../LangRef.md/#identifiers-and-keywords)）。一个操作可以定义零个或多个结果（Toy 教程中我们限定为单结果操作），这些结果都是 SSA 值。名称仅在解析时使用，不会持久化存储（例如在 SSA 值的内存表示中不会追踪该名称）。

-   `"toy.transpose"`
    *   操作的名称。这是一个唯一字符串，格式为「方言命名空间 + `.` + 操作名」，可理解为 `toy` 方言下的 `transpose` 操作。

-   `(%tensor)`
    *   零个或多个输入操作数（operand），即参数，它们是由其他操作定义的 SSA 值，或是基本块的参数。

-   `{ inplace = true }`
    *   零个或多个属性组成的字典。属性是一类特殊的操作数，始终为常量。此处定义了一个名为 `inplace` 的布尔属性，常量值为 true。

-   `(tensor<2x3xf64>) -> tensor<3x2xf64>`
    *   以函数形式表示的操作类型，括号内是参数的类型，箭头后是返回值的类型。

-   `loc("example/file/path":12:1)`
    *   该操作对应的源码位置。

以上展示的是操作的通用形式。如前文所述，MLIR 中的操作集合是可扩展的。操作通过少量通用概念进行建模，使得我们可以对操作进行通用的推理与变换。这些概念包括：
-   操作名称
-   SSA 操作数列表
-   [属性](../../LangRef.md/#attributes)列表
-   结果值的[类型](../../LangRef.md/#type-system)列表
-   用于调试的[源码位置](../../Diagnostics.md/#source-locations)
-   后继[基本块](../../LangRef.md/#blocks)列表（主要用于分支操作）
-   [区域](../../LangRef.md/#regions)列表（用于函数等结构化操作）

在 MLIR 中，每个操作都必须关联源码位置。与 LLVM 不同——LLVM 中调试信息位置属于元数据，可以被丢弃；而在 MLIR 中，位置是核心要求，所有 API 都依赖并处理位置信息。因此丢弃位置必须是显式行为，不会意外丢失。

举个例子：如果某个变换将一个操作替换为另一个操作，新操作仍然必须附带位置信息。这样就能追踪到该操作的来源。

值得注意的是，`mlir-opt`（用于测试编译 Pass 的工具）默认输出中不包含位置信息。可以通过 `-mlir-print-debuginfo` 参数指定输出位置（运行 `mlir-opt --help` 可查看更多选项）。

### 不透明 API（Opaque API）

MLIR 的设计允许所有 IR 元素（属性、操作、类型等）被自定义扩展。同时，所有 IR 元素总能被规约为上述基础概念。这使得 MLIR 可以对**任意**操作进行解析、表示与[往返](../../../getting_started/Glossary.md/#round-trip)（round-trip，即解析后重新输出，保持语义与结构一致）。例如，我们可以把上面的 Toy 操作写入 `.mlir` 文件，无需注册任何 `toy` 相关方言，就能通过 `mlir-opt` 完成往返：

```mlir
func.func @toy_func(%tensor: tensor<2x3xf64>) -> tensor<3x2xf64> {
  %t_tensor = "toy.transpose"(%tensor) { inplace = true } : (tensor<2x3xf64>) -> tensor<3x2xf64>
  return %t_tensor : tensor<3x2xf64>
}
```

对于未注册的属性、操作和类型，MLIR 仍会强制执行部分结构约束（如支配性等），但除此之外它们是完全不透明的。例如，MLIR 几乎无法得知一个未注册操作能否作用于特定数据类型、接收多少个操作数、产生多少个结果。这种灵活性在项目初期快速验证时很有用，但在成熟系统中通常不推荐使用。未注册的操作在变换和分析中必须被保守处理，也更难构造与操作。

我们可以构造一段本应无效的 Toy IR，观察它在往返过程中不会被验证器拦截，以此验证上述特性：

```mlir
func.func @main() {
  %0 = "toy.print"() : () -> tensor<2x3xf64>
}
```

这里存在多处问题：`toy.print` 不是终止符（terminator）、它应当接收一个操作数、且不应该返回任何值。下一节我们会向 MLIR 注册我们的方言与操作，接入验证器，并提供更易用的操作 API。

## 定义 Toy 方言

为了高效对接 MLIR，我们将定义一个新的 Toy 方言。该方言将对 Toy 语言的结构进行建模，同时为高层分析与变换提供便捷的途径。

```cpp
/// Toy 方言的定义。方言继承自 mlir::Dialect，
/// 并注册自定义属性、操作与类型。
/// 它还可以重写虚方法以改变通用行为，后续章节会演示这一点。
class ToyDialect : public mlir::Dialect {
public:
  explicit ToyDialect(mlir::MLIRContext *ctx);

  /// 方言命名空间的工具访问函数。
  static llvm::StringRef getDialectNamespace() { return "toy"; }

  /// 在 ToyDialect 构造函数中调用的初始化方法，
  /// 用于在方言内注册属性、操作、类型等组件。
  void initialize();
};
```

以上是方言的 C++ 定义方式，但 MLIR 同样支持通过 [TableGen](https://llvm.org/docs/TableGen/ProgRef.html) 以声明式方式定义方言。声明式规范更加简洁，能省去定义新方言时的大量样板代码，还能方便地生成方言文档——文档可以直接与方言定义写在一起。以声明式格式，Toy 方言可以这样描述：

```tablegen
// 在 ODS 框架中定义 toy 方言，
// 以便后续定义操作。
def Toy_Dialect : Dialect {
  // 方言的命名空间，与 ToyDialect::getDialectNamespace 中
  // 返回的字符串一一对应。
  let name = "toy";

  // 方言的简短单行摘要。
  let summary = "A high-level dialect for analyzing and optimizing the "
                "Toy language";

  // 方言的详细描述。
  let description = [{
    The Toy language is a tensor-based language that allows you to define
    functions, perform some math computation, and print results. This dialect
    provides a representation of the language that is amenable to analysis and
    optimization.
  }];

  // 方言类定义所在的 C++ 命名空间。
  let cppNamespace = "toy";
}
```

执行 `mlir-tblgen` 命令并指定 `gen-dialect-decls` 动作，即可查看生成的代码：

```shell
${build_root}/bin/mlir-tblgen -gen-dialect-decls ${mlir_src_root}/examples/toy/Ch2/include/toy/Ops.td -I ${mlir_src_root}/include/
```

方言定义完成后，就可以加载到 `MLIRContext` 中：

```cpp
  context.loadDialect<ToyDialect>();
```

默认情况下，`MLIRContext` 仅加载[内置方言（Builtin Dialect）](../../Dialects/Builtin.md)，它提供少数核心 IR 组件；其他方言（比如我们的 Toy 方言）都需要显式加载。

## 定义 Toy 操作

有了 Toy 方言之后，我们就可以开始定义操作。这能为系统提供语义信息，供后续流程使用。我们以 `toy.constant` 操作为例，完整走一遍创建流程。该操作用于表示 Toy 语言中的常量值。

```mlir
 %4 = "toy.constant"() {value = dense<1.0> : tensor<2x3xf64>} : () -> tensor<2x3xf64>
```

该操作接收零个操作数，通过名为 `value` 的[密集元素属性](../../Dialects/Builtin.md/#denseintorfpelementsattr)（DenseElementsAttr）表示常量值，并返回一个[有秩张量类型](../../Dialects/Builtin.md/#rankedtensortype)（RankedTensorType）的结果。操作类继承自基于**奇异递归模板模式（Curiously Recurring Template Pattern, CRTP）**的 `mlir::Op` 类，还可以接收可选的**特质（Traits）**来自定义行为。Traits 是一种向操作注入额外行为的机制，比如附加访问器、验证逻辑等。

> 注：原文中 CRTP 对应的维基百科链接为境外站点，当前环境无法访问。

下面是我们描述的常量操作的一种可能定义：

```cpp
class ConstantOp : public mlir::Op<
                     /// mlir::Op 是一个 CRTP 类，即我们将派生类
                     /// 作为模板参数传入。
                     ConstantOp,
                     /// ConstantOp 接收零个输入操作数。
                     mlir::OpTrait::ZeroOperands,
                     /// ConstantOp 返回单个结果。
                     mlir::OpTrait::OneResult,
                     /// 同时提供工具方法 getType，返回单结果的张量类型。
                     mlir::OpTrait::OneTypedResult<TensorType>::Impl> {

 public:
  /// 继承基类 Op 的构造函数。
  using Op::Op;

  /// 返回操作的唯一名称。MLIR 用该名称注册操作，
  /// 并在系统中全局唯一标识。名称必须以父方言命名空间加 `.` 开头。
  static llvm::StringRef getOperationName() { return "toy.constant"; }

  /// 从属性中获取常量的值。
  mlir::DenseElementsAttr getValue();

  /// 操作可以在 Traits 提供的验证之外，补充额外的验证逻辑。
  /// 这里我们会保证常量操作的特定不变量，
  /// 比如结果类型必须是张量类型，且与常量 value 的类型匹配。
  LogicalResult verifyInvariants();

  /// 提供从一组输入值构建该操作的接口。
  /// builder 类会使用该接口，方便地生成操作实例：
  ///   mlir::OpBuilder::create<ConstantOp>(...)
  /// 该方法会填充 MLIR 用于创建操作的 state 对象。
  /// state 包含了操作可能含有的所有离散元素。
  /// 根据返回类型和 value 属性构建常量。
  static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                    mlir::Type result, mlir::DenseElementsAttr value);
  /// 复用 value 的类型构建常量。
  static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                    mlir::DenseElementsAttr value);
  /// 通过广播给定的 value 构建常量。
  static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                    double value);
};
```

我们可以在 `ToyDialect` 的初始化函数中注册这个操作：

```cpp
void ToyDialect::initialize() {
  addOperations<ConstantOp>();
}
```

### Op 与 Operation：使用 MLIR 操作

定义好操作之后，我们就需要访问和变换它们。在 MLIR 中，与操作相关的主要有两个类：`Operation` 和 `Op`。

`Operation` 类用于通用地表示所有操作。它是「不透明」的——不会描述特定操作或某类操作的属性，只提供操作实例的通用 API。

另一方面，每一种具体的操作都由一个 `Op` 派生类表示。例如 `ConstantOp` 就代表「零输入、单输出、值固定」的这类操作。`Op` 派生类相当于 `Operation*` 的智能指针包装，提供操作专属的访问方法，以及类型安全的操作属性。

也就是说，我们定义 Toy 操作的本质，是为 `Operation` 类定义一套清晰、有语义的构建与交互接口。这也是 `ConstantOp` 不定义任何类成员的原因：操作的所有数据都存储在被引用的 `Operation` 中。

这种设计带来一个副作用：我们传递 `Op` 派生类时总是**按值传递**，而非按引用或指针传递（按值传递是 MLIR 中的常见用法，属性、类型等也遵循同样的规则）。

给定一个通用的 `Operation*` 实例，我们总能通过 LLVM 的类型转换基础设施得到具体的 `Op` 实例：

```cpp
void processConstantOp(mlir::Operation *operation) {
  ConstantOp op = llvm::dyn_cast<ConstantOp>(operation);

  // 该操作不是 ConstantOp 实例。
  if (!op)
    return;

  // 获取智能指针包装的内部操作实例。
  mlir::Operation *internalOperation = op.getOperation();
  assert(internalOperation == operation &&
         "these operation instances are the same");
}
```

### 使用操作定义规范（ODS）框架

除了特化 `mlir::Op` C++ 模板，MLIR 还支持以声明式方式定义操作，这通过**操作定义规范（Operation Definition Specification, ODS）**框架实现。我们将操作的相关信息简洁地写入 TableGen 记录，编译时会展开为等价的 `mlir::Op` C++ 模板特化。ODS 框架是 MLIR 中定义操作的推荐方式，因为它简洁、清晰，且在 C++ API 变化时具有良好的稳定性。

我们来看看如何用 ODS 定义等价的 ConstantOp：

ODS 中的操作通过继承 `Op` 类来定义。为了简化操作定义，我们先为 Toy 方言的操作定义一个基类：

```tablegen
// Toy 方言操作的基类。该操作继承自 OpBase.td 中的 Op 类，
// 并提供以下能力：
//   * 操作所属的父方言。
//   * 操作的助记符，即不带方言前缀的名称。
//   * 操作的特质列表。
class Toy_Op<string mnemonic, list<Trait> traits = []> :
    Op<Toy_Dialect, mnemonic, traits>;
```

准备工作完成后，就可以开始定义常量操作了。

我们通过继承上面的 `Toy_Op` 基类来定义 Toy 操作，传入助记符和特质列表。这里的[助记符](../../DefiningDialects/Operations.md/#operation-name)与 `ConstantOp::getOperationName` 中去掉 `toy.` 前缀的部分一致。

与手写 C++ 版本相比，这里没有显式写出 `ZeroOperands` 和 `OneResult` 特质；它们会根据我们后面定义的 `arguments` 和 `results` 字段自动推导。

```tablegen
def ConstantOp : Toy_Op<"constant"> {
}
```

这时你可能想知道 TableGen 生成的 C++ 代码是什么样的。只需运行 `mlir-tblgen` 命令，指定 `gen-op-decls` 或 `gen-op-defs` 动作即可：

```shell
${build_root}/bin/mlir-tblgen -gen-op-defs ${mlir_src_root}/examples/toy/Ch2/include/toy/Ops.td -I ${mlir_src_root}/include/
```

根据选择的动作不同，命令会输出 `ConstantOp` 类的声明或实现。刚开始接触 TableGen 时，对比生成结果与手写实现会非常有帮助。

#### 定义参数与结果

有了操作的外壳之后，我们就可以为它指定[输入](../../DefiningDialects/Operations.md/#operation-arguments)与[输出](../../DefiningDialects/Operations.md/#operation-results)。操作的输入（又称参数）可以是属性，也可以是 SSA 操作数的类型；结果则对应操作产生的值的类型集合：

```tablegen
def ConstantOp : Toy_Op<"constant"> {
  // 常量操作仅接收一个属性作为输入。
  // F64ElementsAttr 对应 64 位浮点型 ElementsAttr。
  let arguments = (ins F64ElementsAttr:$value);

  // 常量操作返回单个张量类型的值。
  // F64Tensor 对应 64 位浮点型 TensorType。
  let results = (outs F64Tensor);
}
```

通过为参数或结果命名（例如 `$value`），ODS 会自动生成对应的访问器：`DenseElementsAttr ConstantOp::value()`。

#### 添加文档

定义操作之后，下一步就是为它编写文档。操作可以提供 [`summary` 和 `description`](../../DefiningDialects/Operations.md/#operation-documentation) 字段来描述自身语义。这些信息对使用者很有帮助，还可以自动生成 Markdown 文档。

```tablegen
def ConstantOp : Toy_Op<"constant"> {
  // 为操作提供摘要与详细描述，可用于自动生成方言内操作的文档。
  let summary = "constant operation";
  let description = [{
    Constant operation turns a literal into an SSA value. The data is attached
    to the operation as an attribute. For example:

      %0 = "toy.constant"()
         { value = dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf64> }
        : () -> tensor<2x3xf64>
  }];

  // 常量操作仅接收一个属性作为输入。
  // F64ElementsAttr 对应 64 位浮点型 ElementsAttr。
  let arguments = (ins F64ElementsAttr:$value);

  // 通用调用操作返回单个张量类型的值。
  // F64Tensor 对应 64 位浮点型 TensorType。
  let results = (outs F64Tensor);
}
```

#### 验证操作语义

到这里，我们已经覆盖了原 C++ 操作定义的大部分内容。剩下的是验证器。幸运的是，和命名访问器一样，ODS 框架会根据我们给出的约束自动生成大量必要的验证逻辑。也就是说，我们无需手动验证返回类型的结构，甚至无需验证输入属性 `value`。在很多场景下，ODS 操作甚至不需要额外的验证逻辑。

若要添加额外验证逻辑，操作可以重写 [`verifier`](../../DefiningDialects/Operations.md/#custom-verifier-code) 字段。`verifier` 字段允许定义一段 C++ 代码，它会作为 `ConstantOp::verify` 的一部分执行。执行这段代码时，可以假定操作的其他所有不变量都已通过验证：

```tablegen
def ConstantOp : Toy_Op<"constant"> {
  // 为操作提供摘要与详细描述，可用于自动生成方言内操作的文档。
  let summary = "constant operation";
  let description = [{
    Constant operation turns a literal into an SSA value. The data is attached
    to the operation as an attribute. For example:

      %0 = "toy.constant"()
         { value = dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf64> }
        : () -> tensor<2x3xf64>
  }];

  // 常量操作仅接收一个属性作为输入。
  // F64ElementsAttr 对应 64 位浮点型 ElementsAttr。
  let arguments = (ins F64ElementsAttr:$value);

  // 通用调用操作返回单个张量类型的值。
  // F64Tensor 对应 64 位浮点型 TensorType。
  let results = (outs F64Tensor);

  // 为常量操作添加额外的验证逻辑。将该位置 1 后，
  // 会在操作类上生成 `::llvm::LogicalResult verify()` 声明，
  // 在 ODS 结构验证完成后调用（例如验证参数与结果类型）。
  // 我们在 C++ 源文件的 verify 方法中实现额外验证。
  let hasVerifier = 1;
}
```

#### 添加 build 方法

原 C++ 示例里最后缺失的是 `build` 方法。ODS 可以自动生成一些简单的 build 方法，在本例中它会为我们生成第一个 build 方法。其余的方法我们通过定义 [`builders`](../../DefiningDialects/Operations.md/#custom-builder-methods) 字段来添加。该字段接收一组 `OpBuilder` 对象，每个对象包含一串 C++ 参数对应的字符串，以及可选的内联实现代码块：

```tablegen
def ConstantOp : Toy_Op<"constant"> {
  ...

  // 为常量操作添加自定义 build 方法。这些方法会填充
  // MLIR 用于创建操作的 state，即调用 ConstantOp::create(builder, ...)
  // 时使用的状态。
  let builders = [
    // 根据给定的常量张量值构建常量。
    OpBuilder<(ins "DenseElementsAttr":$value), [{
      // 调用自动生成的 build 方法。
      build(builder, result, value.getType(), value);
    }]>,

    // 根据给定的浮点常量构建常量。
    // 该构建器会生成对应参数的 ConstantOp::build 声明。
    OpBuilder<(ins "double":$value)>
  ];
}
```

#### 指定自定义汇编格式

现在我们已经可以生成「Toy IR」了。例如，以下 Toy 代码：

```toy
# 用户定义的泛型函数，接收形状未知的参数。
def multiply_transpose(a, b) {
  return transpose(a) * transpose(b);
}

def main() {
  var a<2, 3> = [[1, 2, 3], [4, 5, 6]];
  var b<2, 3> = [1, 2, 3, 4, 5, 6];
  var c = multiply_transpose(a, b);
  var d = multiply_transpose(b, a);
  print(d);
}
```

会生成如下 IR：

```mlir
module {
  "toy.func"() ({
  ^bb0(%arg0: tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":4:1), %arg1: tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":4:1)):
    %0 = "toy.transpose"(%arg0) : (tensor<*xf64>) -> tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":5:10)
    %1 = "toy.transpose"(%arg1) : (tensor<*xf64>) -> tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":5:25)
    %2 = "toy.mul"(%0, %1) : (tensor<*xf64>, tensor<*xf64>) -> tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":5:25)
    "toy.return"(%2) : (tensor<*xf64>) -> () loc("test/Examples/Toy/Ch2/codegen.toy":5:3)
  }) {sym_name = "multiply_transpose", type = (tensor<*xf64>, tensor<*xf64>) -> tensor<*xf64>} : () -> () loc("test/Examples/Toy/Ch2/codegen.toy":4:1)
  "toy.func"() ({
    %0 = "toy.constant"() {value = dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>} : () -> tensor<2x3xf64> loc("test/Examples/Toy/Ch2/codegen.toy":9:17)
    %1 = "toy.reshape"(%0) : (tensor<2x3xf64>) -> tensor<2x3xf64> loc("test/Examples/Toy/Ch2/codegen.toy":9:3)
    %2 = "toy.constant"() {value = dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00]> : tensor<6xf64>} : () -> tensor<6xf64> loc("test/Examples/Toy/Ch2/codegen.toy":10:17)
    %3 = "toy.reshape"(%2) : (tensor<6xf64>) -> tensor<2x3xf64> loc("test/Examples/Toy/Ch2/codegen.toy":10:3)
    %4 = "toy.generic_call"(%1, %3) {callee = @multiply_transpose} : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":11:11)
    %5 = "toy.generic_call"(%3, %1) {callee = @multiply_transpose} : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":12:11)
    "toy.print"(%5) : (tensor<*xf64>) -> () loc("test/Examples/Toy/Ch2/codegen.toy":13:3)
    "toy.return"() : () -> () loc("test/Examples/Toy/Ch2/codegen.toy":8:1)
  }) {sym_name = "main", type = () -> ()} : () -> () loc("test/Examples/Toy/Ch2/codegen.toy":8:1)
} loc(unknown)
```

可以注意到，所有 Toy 操作都以通用汇编格式打印，也就是本章开头拆解 `toy.transpose` 时的格式。MLIR 允许操作定义自己的自定义汇编格式，既可以通过[声明式方式](../../DefiningDialects/Operations.md/#declarative-assembly-format)，也可以通过 C++ 命令式实现。自定义汇编格式能去掉通用格式里的大量冗余符号，让生成的 IR 更易读。

我们以一个简化操作格式的例子来具体说明。

##### `toy.print`

`toy.print` 当前的写法有些冗长，有很多多余字符可以精简。我们先设想一下理想的 `toy.print` 格式，再看如何实现：

```mlir
toy.print %5 : tensor<*xf64> loc(...)
```

我们把格式精简到了最核心的元素，可读性大大提升。要实现自定义汇编格式，操作可以重写 `hasCustomAssemblyFormat` 字段（对应 C++ 实现），或者设置 `assemblyFormat` 字段（对应声明式格式）。我们先看 C++ 版本，因为声明式格式底层最终都会映射到 C++ 逻辑。

```tablegen
/// 这里是 toy.print 的精简定义。
def PrintOp : Toy_Op<"print"> {
  let arguments = (ins F64Tensor:$input);

  // 将打印与解析逻辑转发到操作的 parse 和 print 方法，
  // 由 .cpp 文件实现。方法细节见下文。
  let hasCustomAssemblyFormat = 1;
}
```

对应的打印与解析 C++ 实现如下：

```cpp
/// OpAsmPrinter 类是一个流对象，支持格式化
/// 字符串、属性、操作数、类型等。
void PrintOp::print(mlir::OpAsmPrinter &printer) {
  printer << "toy.print " << op.input();
  printer.printOptionalAttrDict(op.getAttrs());
  printer << " : " << op.input().getType();
}

/// OpAsmParser 类提供一系列方法，用于解析
/// 各类标点、属性、操作数、类型等。每个方法
/// 都返回 ParseResult，它是 LogicalResult 的包装类，
/// 失败时可转为布尔值 true，成功时为 false。
/// 这样可以方便地串联一组解析规则。这些规则用于
/// 填充 mlir::OperationState，与前面介绍的 build 方法类似。
mlir::ParseResult PrintOp::parse(mlir::OpAsmParser &parser,
                                 mlir::OperationState &result) {
  // 解析输入操作数、属性字典，以及输入的类型。
  mlir::OpAsmParser::UnresolvedOperand inputOperand;
  mlir::Type inputType;
  if (parser.parseOperand(inputOperand) ||
      parser.parseOptionalAttrDict(result.attributes) || parser.parseColon() ||
      parser.parseType(inputType))
    return mlir::failure();

  // 将输入操作数解析为对应类型。
  if (parser.resolveOperand(inputOperand, inputType, result.operands))
    return mlir::failure();

  return mlir::success();
}
```

有了 C++ 实现之后，我们再看如何映射到[声明式格式](../../DefiningDialects/Operations.md/#declarative-assembly-format)。声明式格式主要由三部分组成：
*   指令（Directives）
    - 一类内置函数，可以带可选参数。
*   字面量（Literals）
    - 用反引号包裹的关键字或标点符号。
*   变量（Variables）
    - 操作上已注册的实体，比如参数（属性或操作数）、结果、后继块等。在上面的 `PrintOp` 例子中，变量就是 `$input`。

与 C++ 格式直接对应的声明式写法如下：

```tablegen
/// 这里是 toy.print 的精简定义。
def PrintOp : Toy_Op<"print"> {
  let arguments = (ins F64Tensor:$input);

  // 下面的格式包含两个指令：attr-dict 和 type，
  // 分别对应属性字典与指定变量的类型。
  let assemblyFormat = "$input attr-dict `:` type($input)";
}
```

[声明式格式](../../DefiningDialects/Operations.md/#declarative-assembly-format)还有更多实用特性，在实现 C++ 自定义格式之前建议先了解一下。

美化完若干操作的格式之后，我们得到了可读性大幅提升的 IR：

```mlir
module {
  toy.func @multiply_transpose(%arg0: tensor<*xf64>, %arg1: tensor<*xf64>) -> tensor<*xf64> {
    %0 = toy.transpose(%arg0 : tensor<*xf64>) to tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":5:10)
    %1 = toy.transpose(%arg1 : tensor<*xf64>) to tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":5:25)
    %2 = toy.mul %0, %1 : tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":5:25)
    toy.return %2 : tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":5:3)
  } loc("test/Examples/Toy/Ch2/codegen.toy":4:1)
  toy.func @main() {
    %0 = toy.constant dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64> loc("test/Examples/Toy/Ch2/codegen.toy":9:17)
    %1 = toy.reshape(%0 : tensor<2x3xf64>) to tensor<2x3xf64> loc("test/Examples/Toy/Ch2/codegen.toy":9:3)
    %2 = toy.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00]> : tensor<6xf64> loc("test/Examples/Toy/Ch2/codegen.toy":10:17)
    %3 = toy.reshape(%2 : tensor<6xf64>) to tensor<2x3xf64> loc("test/Examples/Toy/Ch2/codegen.toy":10:3)
    %4 = toy.generic_call @multiply_transpose(%1, %3) : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":11:11)
    %5 = toy.generic_call @multiply_transpose(%3, %1) : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":12:11)
    toy.print %5 : tensor<*xf64> loc("test/Examples/Toy/Ch2/codegen.toy":13:3)
    toy.return loc("test/Examples/Toy/Ch2/codegen.toy":8:1)
  } loc("test/Examples/Toy/Ch2/codegen.toy":8:1)
} loc(unknown)
```

以上介绍了 ODS 框架中定义操作的若干概念，还有更多内容（如区域、可变操作数等）未能展开。更多细节可查阅[完整规范](../../DefiningDialects/Operations.md)。

## 完整 Toy 示例

现在我们已经可以生成 Toy IR 了。你可以编译 `toyc-ch2`，在上面的示例上自行尝试：
`toyc-ch2 test/Examples/Toy/Ch2/codegen.toy -emit=mlir -mlir-print-debuginfo`

我们也可以验证往返一致性：先执行
`toyc-ch2 test/Examples/Toy/Ch2/codegen.toy -emit=mlir -mlir-print-debuginfo 2> codegen.mlir`
再运行 `toyc-ch2 codegen.mlir -emit=mlir`，观察输出是否一致。

你还可以对最终的定义文件运行 `mlir-tblgen`，研究生成的 C++ 代码。

至此，MLIR 已经识别了我们的 Toy 方言与操作。在[下一章](Ch-3.md)中，我们将基于这套新方言，为 Toy 语言实现一些高层的语言专属分析与变换。