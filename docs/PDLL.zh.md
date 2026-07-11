# PDLL — PDL 语言

本文详细介绍 **PDL 语言（PDLL）**——一门专为 MLIR 模式重写设计的前端领域语言。

> 注：本文假设读者已熟悉 MLIR 基础概念，尤其是 [MLIR 模式重写](PatternRewriter.md) 与 [操作定义规范（Operation Definition Specification, ODS）](DefiningDialects/Operations.md) 文档中介绍的相关内容。

[TOC]

## 引言
模式匹配是 MLIR 中至关重要的组成部分，贯穿编译器的众多环节：从规范化（canonicalization）、优化到方言转换，所有基于 MLIR 的编译器都会在不同程度上重度依赖模式匹配基础设施。

PDL 语言（PDLL）是一门声明式模式语言，专为表达 MLIR 模式重写从零设计。PDLL 原生支持对 MLIR 所有结构编写匹配规则，提供直观的使用接口，同时支持提前编译（Ahead-of-Time, AOT）与即时编译（Just-in-Time, JIT）两种模式。

## 设计理念
本节详细介绍 PDLL 的各项设计决策、背后的考量，以及设计过程中评估过的替代方案。受软件迭代特性影响，本节可能会提及 MLIR 编译器中已不再存在的模块。

### 为何不改进 TableGen DRR，而是设计一门新语言？
> 注：本节假设读者已熟悉 [TDRR（表驱动声明式重写规则）](DeclarativeRewrites.md)，请先阅读相关文档再继续。

TableGen DRR（简称 TDRR）即 [表驱动声明式重写规则](DeclarativeRewrites.md)，是一套基于 [TableGen](https://llvm.org/docs/TableGen/index.html) 语言的声明式 DSL，用于定义 MLIR 模式重写规则。目前，它是 MLIR 中声明式定义模式的主流方式。TDRR 利用 TableGen 的 `dag` 能力，以 DAG 结构描述 MLIR 模式；这与 TableGen 在 LLVM 后端基础设施（SelectionDAG、GlobalISel 等）中用于定义模式的方式类似。但遗憾的是，TableGen 语言对 MLIR 模式结构的适配性，远不如它对 LLVM 后端的适配性。

TDRR 的问题很大程度上源于将 TableGen 作为 DSL 的宿主语言。这些问题既来自 TableGen 自身结构与 MLIR 结构的不匹配，也源于两者设计目标的差异。我们遇到的 TDRR 问题大多都能通过某种方式解决，但问题在于：这些解决方案往往过于“取巧”。这也是我们没有投入更多精力改进 TDRR 的核心原因——用户需要的是直观易读、易于编写的 API，而不是“巧妙”的黑魔法。

下面通过几个典型问题，展示我们遇到的问题以及“修复”方式。

#### 多结果操作
MLIR 原生支持操作拥有任意数量的结果。但对于 TDRR 基于 DAG 的结构来说，多结果操作会带来麻烦：DAG 要求单一根节点，没有优雅的方式来索引或命名多个结果。我们通过一个简单示例来看具体表现：

```tablegen
// 假设有一个三结果操作，定义如下：
def ThreeResultOp : Op<"three_result_op"> {
    let arguments = (ins ...);

    let results = (outs
      AnyTensor:$output1,
      AnyTensor:$output2,
      AnyTensor:$output3
    );
}

// 在 TDRR 模式中绑定 ThreeResultOp 的结果时，需要将所有结果绑定到单个名称，
// 并使用特殊命名约定 `__N`，其中 N 表示第 N 个结果。
def : Pattern<(ThreeResultOp:$results ...),
              [(... $results__0), ..., (... $results__2), ...]>;
```

在 TDRR 中我们“解决”了访问多结果的问题，但这个接口对用户来说非常不直观。魔法般的命名约定让代码晦涩难懂，还很容易引入 bug 和其他错误。我们可以尝试多种方式改善这一情况，但受限于 TableGen dag 结构本身，能做的优化存在根本上限。

而在 PDLL 中，我们拥有足够的自由度与灵活性，可以为操作提供一套规范的访问接口，不受操作自身结构的限制：

```pdll
// 导入 ThreeResultOp 的定义。
#include "ops.td"

Pattern {
  ...

  // 在 PDLL 中，可以直接引用操作变量的结果。
  // 这更符合用户的心智模型。
  let threeResultOp = op<my_dialect.three_result_op>;
  let userOp = op<my_dialect.user_op>(threeResultOp.output1, ..., threeResultOp.output3);

  ...
}
```

#### 约束
在 TDRR 中，匹配 dag 定义了输入 IR 的整体结构。所有非结构、非类型的输入约束，通常都被放到重写 dag 之后的约束列表中。对于非常简单的模式，这种方式尚可接受；但对于复杂模式，问题就会凸显——约束与它所约束的实体被分隔开，严重影响模式的可读性。

我们通过一个简单示例来看，为输入添加额外约束的模式：

```tablegen
// 假设有一个两结果操作，定义如下：
def TwoResultOp : Op<"two_result_op"> {
    let arguments = (ins ...);

    let results = (outs
      AnyTensor:$output1,
      AnyTensor:$output2
    );
}

// 检查值是否无使用的简单约束。
def HasNoUseOf: Constraint<CPred<"$_self.use_empty()">, "has no use">;

// 检查两个值的 ShapedType 是否具有相同元素类型。
def HasSameElementType : Constraint<
    CPred<"cast<ShapedType>($0.getType()).getElementType() == "
          "cast<ShapedType>($1.getType()).getElementType()">,
    "values have same element type">;

def : Pattern<(TwoResultOp:$results $input),
              [(...), (...)],
              [(HasNoUseOf:$results__1),
               (HasSameElementType $results__0, $input)]>;
```

查看上面的约束时，读者需要在输入 dag 中来回查找对应的实体（还要记住多结果的魔法命名约定）。这个简单模式只隔了几行，尚且还好；但复杂模式往往长达数十行，可读性会急剧下降。

而在 PDLL 中，约束可以直接应用在它所约束的实体上或紧邻实体的位置：

```pdll
// 与上面定义相同的约束：
Constraint HasNoUseOf(value: Value) [{
  return success(value.use_empty());
}];
Constraint HasSameElementType(value1: Value, value2: Value) [{
  return success(cast<ShapedType>(value1.getType()).getElementType() ==
                 cast<ShapedType>(value2.getType()).getElementType());
}];

Pattern {
  // 在 PDLL 中，约束可以按需在任意时机添加。
  // 这让匹配代码的结构更清晰，提升了模式的可读性与可维护性。
  let op = op<my_dialect.two_result_op>(input: Value);
  HasNoUseOf(op.output2);
  HasSameElementType(input, op.output2);

  // ...
}
```

#### 替换多个操作
很多时候，一个模式会将 N 个输入操作转换为 N 个输出操作。在 PDLL 中，替换多个操作只需添加两条 [`replace` 语句](#replace-statement) 即可。但在 TDRR 中，情况要复杂得多。

受限于 TableGen dag 的单根结构，替换非根操作没有良好的原生支持。目前这无法原生实现，只能拆分为多个模式来完成。我们当然可以新增特殊的重写指令，或是扩展 `replaceWithValue`，但这恰恰说明：哪怕是最基础的 IR 变换，也会被宿主语言的复杂度搞得晦涩难懂。

### 为何不基于现有语言 X 构建 DSL？
这个问题的答案是：可以，但也不可以。要理解原因，需要先明确我们服务的用户群体，以及我们对用户施加的约束。

PDLL 的目标是为所有 MLIR 用户提供一套开箱即用、高效的模式语言，不受用户宿主环境的限制。这门语言无需额外依赖，随 MLIR 原生提供。如果我们基于现有宿主语言构建新 DSL，就必须随之做出妥协。不同语言会带来不同的问题：运行环境如何统一（用 Python2 还是 Python3？哪个版本？）、性能考量、集成复杂度等等。

作为 LLVM 项目的一部分，这还意味着给 MLIR 用户引入新的语言依赖（而很多用户可能并不需要、也不想有这个依赖）。

此外，任何嵌入在其他语言中的 DSL，都会面临一个问题：用户对宿主语言的预期，与我们“后端”实际支持的能力之间，存在体验落差。例如，PDL IR 抽象对控制流的支持非常有限。如果我们用 Python 构建 DSL，就必须保证复杂控制流要么被完整支持，要么能清晰地报错。即便错误处理做得再好，预期功能的缺失也会让用户感到挫败。

除了环境约束之外，还有语言工具链的问题。对于 PDLL，我们计划构建一套健壮、现代化的工具集，专门服务于模式开发者的需求，包括代码补全、签名提示，以及众多针对模式开发场景的特性。将自定义语言工具链集成到现有语言中难度很大，有些情况下甚至不可能——因为我们的 DSL 只是现有语言的一个小子集。

综合以上考量，我们得出初步结论：为用户提供的最有效工具，是专为当前问题设计的定制化语言。

尽管如此，我们也明白并非所有用户都有和我们一样的约束。我们绝对鼓励并支持基于不同语言实现各类 PDL 前端。这也是当初构建 PDL IR 抽象的核心初衷之一：为用户（以及用户的用户）提供创新与灵活性。

例如，对于研究领域和机器学习领域的用户，他们的工作流中可能已经深度集成了某门语言（比如 Python）。对这些用户来说，基于对应语言的 PDL DSL 可能更合适，我们也会持续从基础设施层面支持并推广这种方式。

## 语言规范
> 注：PDLL 仍处于活跃开发阶段，下文讨论的设计并非最终版本，可能会发生变动。

PDLL 的设计以 [PDL IR 抽象](https://mlir.llvm.org/docs/Dialects/PDLOps/) 为核心并深受其影响，而 PDL IR 本身又是 MLIR 核心结构的抽象模型。因此，PDLL 的设计与书写风格，和直接编写待匹配 IR 的感觉非常相似。

### 包含指令
PDLL 支持 `include` 指令，用于导入其他源文件中定义的内容。可包含的文件分为两类：`.pdll` 文件与 `.td` 文件。

#### `.pdll` 文件包含
包含 `.pdll` 文件时，该文件的内容会被直接复制到当前正在处理的文件中。也就是说，该文件中定义的所有模式、约束、重写规则等，都会与当前文件中的内容一同处理。

#### `.td` 文件包含
包含 `.td` 文件时，PDLL 会自动导入文件中所有相关的 [ODS](DefiningDialects/Operations.md) 信息，包括已定义的操作、约束、接口等，让它们在 PDLL 中可以隐式访问。

这一点非常重要：ODS 信息能让某些 PDLL 结构（比如 [`operation` 表达式](#operation)）发挥更强大的作用。

### 模式
在任何模式描述语言中，模式定义都是核心。在 PDLL 中，模式以 `Pattern` 关键字开头，后接可选的模式名与一组模式元数据，最后以模式体结尾。以下是几个简单示例：

```pdll
// 这里定义了一个匿名模式：
Pattern {
  // 模式体分为两部分：
  // * 匹配段（Match Section）
  //    - 描述输入 IR 的结构。
  let root = op<toy.reshape>(op<toy.reshape>(arg: Value));

  // * 重写段（Rewrite Section）
  //    - 描述 IR 的变换方式。
  //    - 最后一条语句标志着重写段的开始。
  replace root with op<toy.reshape>(arg);
}

// 这里定义了名为 ReshapeReshapeOptPattern 的模式，收益值为 10：
Pattern ReshapeReshapeOptPattern with benefit(10) {
  replace op<toy.reshape>(op<toy.reshape>(arg: Value))
    with op<toy.reshape>(arg);
}
```

定义完模式元数据后，就需要编写模式体。模式体的结构主要由两大部分组成：**匹配段**与**重写段**。模式的匹配段描述期望的输入 IR 结构，重写段描述如何对 IR 进行变换。

区分这两个段非常重要，因为 PDLL 在不同段中对部分变量和表达式的处理方式不同。下文各小节在涉及相关差异时，会明确指出对应的行为区别。

匹配段与重写段的整体划分规则如下：模式体的**最后一条**语句必须是一条[操作重写语句](#operation-rewrite-statements)，它标志着重写段的开始；在此之前的所有语句都属于匹配段。

#### 模式元数据
MLIR 中的重写模式带有一组元数据，用于控制特定行为，并为执行模式的重写驱动提供信息。在 PDLL 中，可以在模式名称之后为元数据指定非默认值。以下是支持的各类元数据示例：

##### 收益值（Benefit）
模式的收益值是一个整数，代表匹配该模式的“收益程度”。模式驱动会用它来决定模式应用的相对优先级：收益值更高的模式通常会先被应用。

在 PDLL 中，模式的默认收益值等于匹配段中输入操作的数量，即不同 `Op` 表达式/变量的数量。这条规则基于一个观察：更大范围的匹配通常比小范围匹配收益更高；如果先应用了小模式，大模式可能就无法匹配了。

模式可以在元数据段中显式指定收益值，覆盖默认行为：

```pdll
// 这里指定该模式的收益值为 10，覆盖默认行为。
Pattern with benefit(10) {
  ...
}
```

##### 有界重写递归（Bounded Rewrite Recursion）
在模式应用过程中，有时一个模式的输出结果也能被该模式自身匹配。如果模式没有正确处理这种递归应用，模式驱动可能会陷入无限循环。为了避免这种情况，默认情况下系统会假设模式不具备合理的递归边界，不会对其进行递归应用。

如果模式确实能正确处理递归，可以在模式元数据段中指定 `recursion` 标志进行声明：

```pdll
// 这里声明该模式能够安全地进行有界递归应用。
Pattern with recursion {
  ...
}
```

#### 单行 Lambda 式写法
模式通常使用语句块来定义主体，如下所示：

```pdll
Pattern {
  replace op<my_dialect.foo>(operands: ValueRange) with operands;
}
```

模式也支持类 Lambda 的语法，用于编写简单的单行主体。模式的 Lambda 主体只能包含一条操作重写语句：

```pdll
Pattern => replace op<my_dialect.foo>(operands: ValueRange) with operands;
```

### 变量
PDLL 中的变量代表 IR 实体的具体实例，比如 `Value`、`Operation`、`Type` 等。来看下面这个简单的模式：

```pdll
Pattern {
  let value: Value;
  let root = op<mydialect.foo>(value);

  replace root with value;
}
```

在这个模式中，我们用 `let` 语句定义了两个变量：`value` 和 `root`。`let` 语句用于定义变量并施加约束。PDLL 中的每个变量都有对应的类型，代表该变量所表示的 IR 实体类型。变量的类型可以通过约束或初始化表达式来确定。

#### 变量“绑定”
除了类型之外，变量还必须被“绑定”：要么通过初始化表达式绑定，要么在模式的匹配段中绑定到非原生约束或重写用途上。

变量“绑定”的作用是在上下文中标定该变量属于输入 IR（匹配段）还是输出 IR（重写段）。在匹配段中，绑定机制用于从模式的根操作出发构建匹配树；而根操作本身必须被绑定到标志重写段的操作重写语句上。匹配段中所有非根变量，都必须以某种方式绑定到根操作上。

我们通过一个简单示例来理解这个概念。假设有如下 `.mlir` 代码片段：

```mlir
func.func @baz(%arg: i32) {
  %result = my_dialect.foo %arg, %arg -> i32
}
```

假设我们想写一个模式，匹配 `my_dialect.foo` 并将其替换为它的唯一输入参数。在 PDLL 中一种直观的写法如下：

```pdll
Pattern {
  // ** 匹配段 ** //
  let arg: Value;
  let root = op<my_dialect.foo>(arg, arg);

  // ** 重写段 ** //
  replace root with arg;
}
```

在上面的模式中，`arg` 变量被“绑定”到 `root` 操作的第一个和第二个操作数上。`arg` 的每一次使用都被约束为同一个 `Value`，也就是说，`root` 的第一和第二个操作数必须指向同一个输入值。

`root` 操作同理：它被绑定为模式的“根”操作，因为它被用在了重写段顶层 `replace` 语句的输入位置。

如果用 C++ API 编写等价的模式，“绑定”的概念会更加清晰：

```cpp
struct Pattern : public OpRewritePattern<my_dialect::FooOp> {
  LogicalResult matchAndRewrite(my_dialect::FooOp root, PatternRewriter &rewriter) {
    Value arg = root->getOperand(0);
    if (arg != root->getOperand(1))
      return failure();

    rewriter.replaceOp(root, arg);
    return success();
  }
};
```

如果变量没有被正确“绑定”，PDLL 将无法确定它对应 IR 中的哪个值。我们再看一个未绑定变量的反例：

```pdll
Pattern {
  // ** 匹配段 ** //
  let arg: Value;
  let root = op<my_dialect.foo>

  // ** 重写段 ** //
  replace root with arg;
}
```

如果用 C++ 写出完全等价的模式，会是这样：

```cpp
struct Pattern : public OpRewritePattern<my_dialect::FooOp> {
  LogicalResult matchAndRewrite(my_dialect::FooOp root, PatternRewriter &rewriter) {
    // `arg` 从未被绑定，因此我们不知道它对应哪个输入 Value。
    Value arg;

    rewriter.replaceOp(root, arg);
    return success();
  }
};
```

#### 变量约束
```pdll
// 该语句定义了变量 value，其类型被约束为 Value。
let value: Value;

// 该语句定义了变量 value，既约束为 Value 类型，又约束为仅有一次使用。
let value: [Value, HasOneUse];
```

变量声明时，可以直接附加任意数量的单实体约束。在匹配段中，这些约束会为输入 IR 添加额外的检查；在重写段中，约束**仅**用于确定变量的类型。

PDL 内置了一系列与 MLIR 核心结构对应的约束：`Attr`、`Op`、`Type`、`TypeRange`、`Value`、`ValueRange`。除此之外，用户还可以定义自定义约束——既可以在 PDLL 内部实现，也可以用原生代码实现（即 PDLL 外部实现）。更多详细信息请参见 [约束](#constraints) 小节。

#### 内联变量定义
除了 `let` 语句，变量也可以内联定义：在变量首次使用的位置，同时指定约束列表与变量名即可。定义之后，该变量在后续所有位置都可见。示例如下：

```pdll
// value 被用作操作 root 的操作数：
let value: Value;
let root = op<my_dialect.foo>(value);
replace root with value;

// value 也可以“内联”定义：
let root = op<my_dialect.foo>(value: Value);
replace root with value;
```

注意：内联变量的定义点就是引用点，也就是说，内联变量可以在定义它的同一个父表达式中立即使用：

```pdll
let root = op<my_dialect.foo>(value: Value, _: Value, value);
replace root with value;
```

##### 通配符变量定义
很多时候，内联定义的变量在模式的其他地方并不会被用到。比如，你只想给某个变量附加约束，但不需要在别处引用它。这种场景下可以使用“通配符”变量，无需提供变量名——通配符变量在定义点之外不可见。示例如下：

```pdll
Pattern {
  let root = op<my_dialect.foo>(arg: Value, _: Value, _: [Value, I64Value], arg);
  replace root with arg;
}
```

在上面的示例中，第二个操作数对模式逻辑没有影响，但我们需要写出来以表明该操作存在（只是在这个模式中我们不关心它具体是什么）。

### 操作表达式
PDLL 中的操作表达式对应一个 MLIR 操作。在模式的匹配段中，该表达式表示模式要匹配的一个输入操作；在重写段中，该表达式表示一个需要创建的操作。

操作表达式的整体结构，与 MLIR 文本汇编的“通用形式”非常相似：

```pdll
let root = op<my_dialect.foo>(operands: ValueRange) {attr = attr: Attr} -> (resultTypes: TypeRange);
```

下面我们逐一介绍表达式的各个组成部分：

#### 操作名
操作名指定该操作对应的 MLIR Op 类型。
- 在匹配段中，操作名可以省略。此时模式会匹配**所有**满足其余约束的操作类型。
- 在重写段中，操作名是必填项。

```pdll
// root 对应一个 my_dialect.foo 操作实例。
let root = op<my_dialect.foo>;

// root 可以是任意类型的操作实例。
let root = op<>;
```

#### 操作数
操作数部分对应操作的输入操作数。该部分可以省略：
- 在匹配段中省略，表示不对操作数做任何约束。
- 在重写段中省略，表示该操作没有操作数。

当指定操作数时，操作表达式的操作数按以下规则解析：

1) 单个 `ValueRange` 类型实例：
此时，该范围会被当作操作的全部操作数：

```pdll
// 定义一个操作，其所有操作数由单个范围表示。
let root = op<my_dialect.foo>(allOperands: ValueRange);
```

2) 任意数量的 `Value` 或 `ValueRange`：
此时，输入需要与 ODS 中该操作定义的操作数分组一一对应。

假设有如下 ODS 操作定义：

```tablegen
def MyIndirectCallOp {
  let arguments = (ins FunctionType:$call, Variadic<AnyType>:$args);
}
```

我们可以这样匹配其操作数：

```pdll
let root = op<my_dialect.indirect_call>(call: Value, args: ValueRange);
```

#### 结果
结果部分对应操作的结果类型。该部分可以省略：
- 在匹配段中省略，表示不对结果类型做任何约束。
- 在重写段中省略，表示操作的结果类型将被[推导](#inferred-results)。

当指定结果时，操作表达式的结果类型按以下规则解析：

1) 单个 `TypeRange` 类型实例：
此时，该范围会被当作操作的全部结果类型：

```pdll
// 定义一个操作，其所有结果类型由单个范围表示。
let root = op<my_dialect.foo> -> (allResultTypes: TypeRange);
```

2) 任意数量的 `Type` 或 `TypeRange`：
此时，输入需要与 ODS 中该操作定义的结果分组一一对应。

假设有如下 ODS 操作定义：

```tablegen
def MyOp {
  let results = (outs SomeType:$result, Variadic<SomeType>:$otherResults);
}
```

我们可以这样匹配其结果类型：

```pdll
let root = op<my_dialect.op> -> (result: Type, otherResults: TypeRange);
```

#### 推导结果
在模式的重写段中，如果操作的结果类型被省略或未提前绑定，就会被自动推导。上一节[变量“绑定”](#variable-binding) 详细讨论了“绑定”的概念。下面通过多个示例进一步说明结果类型的“绑定”方式：

* 绑定到[常量](#type-expression)：

```pdll
op<my_dialect.op> -> (type<"i32">);
```

* 绑定到匹配段中的类型：

```pdll
Pattern {
  replace op<dialect.inputOp> -> (resultTypes: TypeRange)
    with op<dialect.outputOp> -> (resultTypes);
}
```

* 绑定到已推导的类型：

```pdll
Pattern {
  rewrite root: Op with {
    // 此处 resultTypes 尚未绑定，创建 dialect.op 时会推导其类型。
    // 该表达式之后所有对 resultTypes 的使用，都会采用创建该操作时推导出的类型。
    op<dialect.op> -> (resultTypes: TypeRange);

    // 此处 resultTypes 已绑定为创建 dialect.op 时推导出的类型。
    op<dialect.bar> -> (resultTypes);
  };
}
```

* 绑定到[原生重写](#native-rewriters) 函数的返回值：

```pdll
Rewrite BuildTypes() -> TypeRange;

Pattern {
  rewrite root: Op with {
    op<dialect.op> -> (BuildTypes());
  };
}
```

以下场景支持结果类型推导：

##### 替换操作的结果推导
替换操作有一条不变规则：替换值的类型必须与被替换操作的结果类型一致。这意味着，用一个操作替换另一个操作时，替换操作的结果类型可以从被替换操作的结果类型推导而来。

例如，考虑如下模式：

```pdll
Pattern => replace op<dialect.inputOp> with op<dialect.outputOp>;
```

这个模式也可以写成更显式的形式：

```pdll
Pattern {
  replace op<dialect.inputOp> -> (resultTypes: TypeRange)
    with op<dialect.outputOp> -> (resultTypes);
}
```

##### 通过 InferTypeOpInterface 推导结果
`InferTypeOpInterface` 是一个接口，允许操作根据自身的输入属性、操作数、区域等信息推导结果类型。当无法从其他上下文中推导操作的结果类型时，系统会调用该接口来完成推导。

#### 属性
操作表达式的属性部分对应操作的属性字典。该部分可以省略，省略时表示不对属性做任何约束。该部分的组成结构，与 MLIR 文本汇编格式中的属性字典完全一致：

```pdll
let root = op<my_dialect.foo> {attr1 = attrValue: Attr, attr2 = attrValue2: Attr};
```

在 `{}` 中，每个属性项由标识符或字符串名称（对应属性名）加属性值赋值组成。如果省略属性值，则该属性会被隐式定义为 [`UnitAttr`](https://mlir.llvm.org/docs/Dialects/Builtin/#unitattr)。

```pdll
let unitConstant = op<my_dialect.constant> {value};
```

#### 访问操作结果
在包含多个操作的模式中，一个操作的结果常常作为输入传入另一个操作。可以通过 `.` 运算符，按名称或按索引访问操作的结果分组：

> 注：请记得通过 [include](#`.td`_includes) 导入操作的定义，确保 PDLL 可以识别它。

假设有如下 ODS 操作定义：

```tablegen
def MyResultOp {
  let results = (outs SomeType:$result);
}
def MyInputOp {
  let arguments = (ins SomeType:$input, SomeType:$input);
}
```

我们可以编写模式，让 `MyResultOp` 的结果作为输入传入 `MyInputOp`：

```pdll
// 在本例中，我们同时使用名称 `result` 和索引 `0` 来引用 resultOp 的第一个结果分组。
// 注意：在匹配段中省略结果类型段，仅表示不约束结果类型，不代表操作没有结果。
let resultOp = op<my_dialect.result_op>;
let inputOp = op<my_dialect.input_op>(resultOp.result, resultOp.0);
```

除了按名称访问结果，`Op` 类型的变量还可以隐式转换为 `Value` 或 `ValueRange`。如果该操作已在 ODS 中注册：当它已知仅有一个结果时，会转换为 `Value`；否则转换为 `ValueRange`：

```pdll
// resultOp 可以隐式转换为 Value，直接用作 inputOp 的输入：
let resultOp = op<my_dialect.result_op>;
let inputOp = op<my_dialect.input_op>(resultOp);

// 也可以直接内联 resultOp：
let inputOp = op<my_dialect.input_op>(op<my_dialect.result_op>);
```

#### 未注册操作
对于未注册的操作，仍然可以通过数字索引访问其结果。由于我们不知道它的结果分组信息，数字索引会返回对应下标的单个结果值。

```pdll
// 使用索引 0 引用未注册操作的第一个结果值。
let inputOp = op<my_dialect.input_op>(op<my_dialect.unregistered_op>.0);
```

### 属性表达式（Attribute Expression）
属性表达式表示字面量形式的 MLIR 属性。它允许通过指定属性的文本形式，静态声明待使用的 MLIR 属性。

```pdll
let trueConstant = op<arith.constant> {value = attr<"true">};

let applyResult = op<affine.apply>(args: ValueRange) {map = attr<"affine_map<(d0, d1) -> (d1 - 3)>">}
```

### 类型表达式（Type Expression）
类型表达式表示字面量形式的 MLIR 类型。它允许通过指定类型的文本形式，静态声明待使用的 MLIR 类型。

```pdll
let i32Constant = op<arith.constant> -> (type<"i32">);
```

### 元组（Tuples）
PDLL 原生支持元组，用于将多个元素组合为单个复合值。元组中的值可以是任意类型，无需保持类型一致；元组包含的元素数量也没有限制。可以通过索引访问元组中的元素：

```pdll
let tupleValue = (op<my_dialect.foo>, attr<"10 : i32">, type<"i32">);

let opValue = tupleValue.0;
let attrValue = tupleValue.1;
let typeValue = tupleValue.2;
```

你也可以为元组元素命名，并通过名称引用单个元素的值。元素名称由标识符后紧跟等号（`=`）组成。

```pdll
let tupleValue = (
  opValue = op<my_dialect.foo>,
  attr<"10 : i32">,
  typeValue = type<"i32">
);

let opValue = tupleValue.opValue;
let attrValue = tupleValue.1;
let typeValue = tupleValue.typeValue;
```

元组用于表示[约束](#constraints-with-multiple-results)或[重写](#rewrites-with-multiple-results)的多个返回结果。

### 约束（Constraints）
约束用于在模式的 `match` 匹配段中，为输入 IR 注入额外的检查条件。约束可以在匹配段内的任意位置使用；根据类型不同，约束既可以通过变量的约束列表应用，也可以通过调用运算符使用（例如 `MyConstraint(...)`）。约束主要分为三大类：

#### 核心约束（Core Constraints）
PDLL 定义了若干核心约束，用于限定 IR 实体的类型。这类约束只能通过变量的[约束列表](#variable-constraints)应用。

*   `Attr` (`<` type `>`)?

单实体约束，对应 `mlir::Attribute`。该约束可接受一个可选的类型参数，用于限定属性的结果类型。

```pdll
// 使用 Attr 约束定义一个简单变量。
let attr: Attr;
let constant = op<arith.constant> {value = attr};

// 使用 Attr 约束定义变量，同时限定其类型。
let attrType: Type;
let attr: Attr<attrType>;
let constant = op<arith.constant> {value = attr};
```

*   `Op` (`<` op-name `>`)?

单实体约束，对应 `mlir::Operation *`。

```pdll
// 仅当输入来自另一个操作时匹配。
let inputOp: Op;
let root = op<my_dialect.foo>(inputOp);

// 仅当输入来自另一个 my_dialect.foo 操作时匹配。
let inputOp: Op<my_dialect.foo>;
let root = op<my_dialect.foo>(inputOp);
```

*   `Type`

单实体约束，对应 `mlir::Type`。

```pdll
// 使用 Type 约束定义一个简单变量。
let resultType: Type;
let root = op<my_dialect.foo> -> (resultType);
```

*   `TypeRange`

单实体约束，对应 `mlir::TypeRange`。

```pdll
// 使用 TypeRange 约束定义一个简单变量。
let resultTypes: TypeRange;
let root = op<my_dialect.foo> -> (resultTypes);
```

*   `Value` (`<` type-expr `>`)?

单实体约束，对应 `mlir::Value`。该约束可接受一个可选的类型表达式参数，用于限定值的结果类型。

```pdll
// 使用 Value 约束定义一个简单变量。
let value: Value;
let root = op<my_dialect.foo>(value);

// 使用 Value 约束定义变量，并限定其类型与 root 操作的结果类型一致。
let valueType: Type;
let input: Value<valueType>;
let root = op<my_dialect.foo>(input) -> (valueType);
```

*   `ValueRange` (`<` type-expr `>`)?

单实体约束，对应 `mlir::ValueRange`。该约束可接受一个可选的类型表达式参数，用于限定值范围的结果类型。

```pdll
// 使用 ValueRange 约束定义一个简单变量。
let inputs: ValueRange;
let root = op<my_dialect.foo>(inputs);

// 使用 ValueRange 约束定义变量，并限定其类型与 root 操作的结果类型一致。
let valueTypes: TypeRange;
let inputs: ValueRange<valueTypes>;
let root = op<my_dialect.foo>(inputs) -> (valueTypes);
```

#### 在 PDLL 中定义约束
除了核心约束之外，也可以在 PDLL 内部定义额外的约束。这允许构建可在多个模式中复用的匹配片段。

PDLL 中约束的定义方式与传统编程语言中的函数类似：包含名称、一组输入参数、一组结果类型，以及函数体。约束的结果通过 `return` 语句返回。以下是几个示例：

```pdll
/// 接收一个输入值，约束其使用者为指定类型的操作。
Constraint UsedByFooOp(value: Value) {
  op<my_dialect.foo>(value);
}

/// 返回已有操作的一个结果。
Constraint ExtractResult(op: Op<my_dialect.foo>) -> Value {
  return op.result;
}

Pattern {
  let value = ExtractResult(op<my_dialect.foo>);
  UsedByFooOp(value);
}
```

##### 多结果约束
约束可以通过返回值元组的方式返回多个结果。返回多个结果时，可以为每个结果命名，用于索引元组元素。元组元素既可以通过索引号引用，也可以通过名称引用（如果已命名）。

```pdll
// 返回多个结果的约束，其中部分结果分配了更易读的名称。
Constraint ExtractMultipleResults(op: Op<my_dialect.foo>) -> (Value, result1: Value) {
  return (op.result1, op.result2);
}

Pattern {
  // 返回一个值元组。
  let result = ExtractMultipleResults(op: op<my_dialect.foo>);

  // 通过索引或名称访问元组元素。
  replace op<my_dialect.foo> with (result.0, result.1, result.result1);
}
```

##### 约束结果类型推导
除了通过约束签名显式指定结果之外，PDLL 定义的约束还支持从 `return` 语句中推导结果类型。只要约束定义时没有指定结果约束，就会自动启用结果类型推导：

```pdll
// 该约束返回一个派生操作。
Constraint ReturnSelf(op: Op<my_dialect.foo>) {
  return op;
}
// 该约束返回包含两个 Value 的元组。
Constraint ExtractMultipleResults(op: Op<my_dialect.foo>) {
  return (result1 = op.result1, result2 = op.result2);
}

Pattern {
  let values = ExtractMultipleResults(op<my_dialect.foo>);
  replace op<my_dialect.foo> with (values.result1, values.result2);
}
```

##### 单行 Lambda 式写法
约束通常使用语句块定义主体，如下所示：

```pdll
Constraint ReturnSelf(op: Op<my_dialect.foo>) {
  return op;
}
Constraint ExtractMultipleResults(op: Op<my_dialect.foo>) {
  return (result1 = op.result1, result2 = op.result2);
}
```

约束也支持类 Lambda 的语法来编写简单的单行主体。约束的 Lambda 主体只能包含一个表达式，该表达式会被隐式返回：

```pdll
Constraint ReturnSelf(op: Op<my_dialect.foo>) => op;

Constraint ExtractMultipleResults(op: Op<my_dialect.foo>)
  => (result1 = op.result1, result2 = op.result2);
```

#### 原生约束（Native Constraints）
约束也可以定义在 PDLL 外部，通过 C++ API 原生注册。

##### 导入已有的原生约束
外部定义的约束可以通过声明约束“声明”的方式导入 PDLL。这种写法与 PDLL 中定义约束的形式类似，但省略了函数体。以这种方式导入声明后，PDLL 就能在静态阶段获知预期的输入与输出类型。

```pdll
// 导入一个单实体值原生约束，用于检查值是否仅有一次使用。
// 该约束必须由编译后 PDL 的使用方注册。
Constraint HasOneUse(value: Value);

// 导入一个多实体类型约束，用于检查两个值是否具有相同的元素类型。
Constraint HasSameElementType(value1: Value, value2: Value);

Pattern {
  // 单实体约束可以通过变量参数列表应用。
  let value: HasOneUse;

  // 此外，约束也可以通过调用运算符应用：
  let value: Value = ...;
  let value2: Value = ...;
  HasOneUse(value);
  HasSameElementType(value, value2);
}
```

外部约束是指通过 C++ PDL API 显式注册到 `RewritePatternSet` 中的约束。例如，上面的约束可以这样注册：

```cpp
static LogicalResult hasOneUseImpl(PatternRewriter &rewriter, Value value) {
  return success(value.hasOneUse());
}
static LogicalResult hasSameElementTypeImpl(PatternRewriter &rewriter,
                                            Value value1, Value value2) {
  return success(cast<ShapedType>(value1.getType()).getElementType() ==
                 cast<ShapedType>(value2.getType()).getElementType());
}

void registerNativeConstraints(RewritePatternSet &patterns) {
    patterns.getPDLPatterns().registerConstraintFunction(
        "HasOneUse", hasOneUseImpl);
    patterns.getPDLPatterns().registerConstraintFunction(
        "HasSameElementType", hasSameElementTypeImpl);
}
```

##### 在 PDLL 中定义原生约束
除了导入原生约束，PDLL 还支持在面向 C++ 提前编译（AOT）时直接定义原生约束。这类约束可以在约束声明后紧跟一个字符串代码块来定义：

```pdll
Constraint HasOneUse(value: Value) [{
  return success(value.hasOneUse());
}];
Constraint HasSameElementType(value1: Value, value2: Value) [{
  return success(cast<ShapedType>(value1.getType()).getElementType() ==
                 cast<ShapedType>(value2.getType()).getElementType());
}];

Pattern {
  // 单实体约束可以通过变量参数列表应用。
  let value: HasOneUse;

  // 此外，约束也可以通过调用运算符应用：
  let value: Value = ...;
  let value2: Value = ...;
  HasOneUse(value);
  HasSameElementType(value, value2);
}
```

约束的参数可以在代码块中通过同名变量访问。关于 PDLL 类型如何转换为原生类型的详细说明，请参见下文的[原生约束类型转换](#native-constraint-type-translations)。除了 PDLL 参数之外，代码块还可以通过 `rewriter` 访问当前的 `PatternRewriter`。原生约束函数的返回类型会被隐式定义为 `::llvm::LogicalResult`。

以上面定义的约束为例，这些函数大致会被翻译为：

```cpp
LogicalResult HasOneUse(PatternRewriter &rewriter, Value value) {
  return success(value.hasOneUse());
}
LogicalResult HasSameElementType(Value value1, Value value2) {
  return success(cast<ShapedType>(value1.getType()).getElementType() ==
                 cast<ShapedType>(value2.getType()).getElementType());
}
```

TODO: 原生约束在特定场景下也应当允许返回值。

###### 原生约束类型转换
参数与结果变量的类型，通常会映射到对应约束的 MLIR 类型。下面详细说明不同约束类型下，变量映射类型的确定规则。

* Attr, Op, Type, TypeRange, Value, ValueRange:

这些均为核心约束，会直接映射为名称所对应的 MLIR 等价类型，即：
  * `Attr`       → `::mlir::Attribute`
  * `Op`         → `::mlir::Operation *`
  * `Type`       → `::mlir::Type`
  * `TypeRange`  → `::mlir::TypeRange`
  * `Value`      → `::mlir::Value`
  * `ValueRange` → `::mlir::ValueRange`

* `Op<dialect.name>`

具名操作约束有特殊的转换规则。如果已包含被引用操作的 ODS 注册信息，会使用其限定 C++ 类名；如果 ODS 信息不可用，则该约束会映射为 `::mlir::Operation *`，与无名版本一致。例如：

```pdll
// my_ops.td 提供了 my_dialect 操作的 ODS 定义，例如下面使用的 my_dialect.bar。
#include "my_ops.td"

Constraint Cst(op: Op<my_dialect.bar>) [{
  return success(op ... );
}];
```

`op` 使用的原生类型会是 `my_dialect::BarOp`，而非默认的 `::mlir::Operation *`。以下是上述约束的示例翻译：

```cpp
LogicalResult Cst(my_dialect::BarOp op) {
  return success(op ... );
}
```

* 导入的 ODS 约束

除了核心约束之外，从 ODS 导入的某些约束也可能使用特殊的原生类型。启用该特殊类型的方式取决于所导入的 ODS 约束构造：
  * `Attr` 约束
    - 导入的 `Attr` 约束使用 `storageType` 字段进行原生类型转换。
  * `Type` 约束
    - 导入的 `Type` 约束使用 `cppClassName` 字段进行原生类型转换。
  * `AttrInterface`/`OpInterface`/`TypeInterface` 约束
    - 导入的接口使用 `cppInterfaceName` 字段进行原生类型转换。

#### 内联定义约束
除了全局作用域之外，PDLL 约束与 PDLL 中定义的原生约束也可以在任意嵌套层级**内联**定义。也就是说，它们可以定义在模式、其他约束、重写等内部：

```pdll
Constraint GlobalConstraint() {
  Constraint LocalConstraint(value: Value) {
    ...
  };
  Constraint LocalNativeConstraint(value: Value) [{
    ...
  }];
  let someValue: [LocalConstraint, LocalNativeConstraint] = ...;
}
```

内联定义的约束在直接使用时，也可以省略名称：

```pdll
Constraint GlobalConstraint(inputValue: Value) {
  Constraint(value: Value) { ... }(inputValue);
  Constraint(value: Value) [{ ... }](inputValue);
}
```

内联定义时，PDLL 约束可以引用任何之前定义过的变量：

```pdll
Constraint GlobalConstraint(op: Op<my_dialect.foo>) {
  Constraint LocalConstraint() {
    let results = op.results;
  };
}
```

### 重写器（Rewriters）
重写器定义了模式重写段中要执行的变换集合，更具体地说，定义了模式匹配成功后如何转换输入 IR。所有 PDLL 重写都必须定义在模式的重写段内。重写段由 `Pattern` 主体中的最后一条语句标记，该语句必须是一条[操作重写语句](#operation-rewrite-statements)。

PDLL 中的重写主要分为两类：操作重写语句，以及用户自定义重写。

#### 操作重写语句
操作重写语句是 PDLL 的内置语句，基于根操作执行 IR 变换。这类语句是唯一能够开启模式重写段的语句，因为它们可以正确地["绑定"](#variable-binding)模式的根操作。

##### `erase` 语句

```pdll
// 删除所有 my_dialect.foo 操作的模式。
Pattern => erase op<my_dialect.foo>;
```

`erase` 语句用于删除指定的操作。

##### `replace` 语句

```pdll
// 将根操作替换为其输入值的模式。
Pattern {
  let root = op<my_dialect.foo>(input: Value);
  replace root with input;
}

// 将根操作替换为多个输入值的模式。
Pattern {
  let root = op<my_dialect.foo>(input: Value, _: Value, input2: Value);
  replace root with (input, input2);
}

// 将根操作替换为另一个操作的模式。
// 注意：当使用操作作为替换项时，可以从输入操作推导其结果类型。
// 这种情况下，可以省略替换操作的结果类型。
Pattern {
  // 注意：该模式中我们还内联了 root 表达式。
  replace op<my_dialect.foo> with op<my_dialect.bar>;
}
```

`replace` 语句用于将指定的根操作替换为另一个操作，或是一组 `Value` 和 `ValueRange` 值。

当使用另一个操作作为替换项时，允许从被替换的输入操作推导其结果类型。这种情况下，可以省略替换操作的结果类型。注意：替换过程中，除了结果类型之外，不会从输入操作推导任何其他组件。

##### `rewrite` 语句

```pdll
// 将根操作替换为其输入值的简单模式。
Pattern {
  let root = op<my_dialect.foo>(input: Value);
  rewrite root with {
    ...

    replace root with input;
  };
}
```

`rewrite` 语句允许使用嵌套的重写器块来重写指定的根操作。根操作不会被隐式删除或替换，对它的任何变换都必须在嵌套的重写块中显式表达。内部主体可以包含任意数量的其他重写语句、变量或表达式。

#### 在 PDLL 中定义重写器
也可以在 PDLL 中定义额外的重写器，从而构建可在多个模式中复用的重写片段。

PDLL 中重写器的定义方式与传统编程语言中的函数类似：包含名称、一组输入参数、一组结果类型，以及函数体。重写的结果通过 `return` 语句返回。以下是几个示例：

```pdll
// 接收一个输入值，构造并返回一个新操作的重写。
Rewrite BuildFooOp(value: Value) -> Op {
  return op<my_dialect.foo>(value);
}

Pattern {
  // 调用重写的方式与传统语言中的函数类似。
  replace op<my_dialect.old_op>(input: Value) with BuildFooOp(input);
}
```

##### 多结果重写
重写可以通过返回值元组的方式返回多个结果。返回多个结果时，可以为每个结果命名，用于索引元组元素。元组元素既可以通过索引号引用，也可以通过名称引用（如果已命名）。

```pdll
// 返回多个结果的重写，其中部分结果分配了更易读的名称。
Rewrite CreateRewriteOps() -> (Op, result1: ValueRange) {
  return (op<my_dialect.bar>, op<my_dialect.foo>);
}

Pattern {
  rewrite root: Op<my_dialect.foo> with {
    // 调用重写，返回一个值元组。
    let result = CreateRewriteOps();

    // 通过索引或名称访问元组元素。
    replace root with (result.0, result.1, result.result1);
  }
}
```

##### 重写结果类型推导
除了通过重写签名显式指定结果之外，PDLL 定义的重写还支持从 `return` 语句中推导结果类型。只要重写定义时没有指定结果约束，就会自动启用结果类型推导：

```pdll
// 该重写返回一个派生操作。
Rewrite ReturnSelf(op: Op<my_dialect.foo>) => op;
// 该重写返回包含两个 Value 的元组。
Rewrite ExtractMultipleResults(op: Op<my_dialect.foo>) {
  return (result1 = op.result1, result2 = op.result2);
}

Pattern {
  rewrite root: Op<my_dialect.foo> with {
    let values = ExtractMultipleResults(op<my_dialect.foo>);
    replace root with (values.result1, values.result2);
  }
}
```

##### 单行 Lambda 式写法
重写通常使用语句块定义主体，如下所示：

```pdll
Rewrite ReturnSelf(op: Op<my_dialect.foo>) {
  return op;
}
Rewrite EraseOp(op: Op) {
  erase op;
}
```

重写也支持类 Lambda 的语法来编写简单的单行主体。重写的 Lambda 主体只能包含一个表达式（会被隐式返回），或是一条[操作重写语句](#operation-rewrite-statements)：

```pdll
Rewrite ReturnSelf(op: Op<my_dialect.foo>) => op;
Rewrite EraseOp(op: Op) => erase op;
```

#### 原生重写器（Native Rewriters）
重写器也可以定义在 PDLL 外部，通过 C++ API 原生注册。

##### 导入已有的原生重写
外部定义的重写可以通过声明重写“声明”的方式导入 PDLL。这种写法与 PDLL 中定义重写的形式类似，但省略了函数体。以这种方式导入声明后，PDLL 就能在静态阶段获知预期的输入与输出类型。

```pdll
// 导入一个单输入的原生重写，返回一个新操作。
// 该重写必须由编译后 PDL 的使用方注册。
Rewrite BuildOp(value: Value) -> Op;

Pattern {
  replace op<my_dialect.old_op>(input: Value) with BuildOp(input);
}
```

外部重写是指通过 C++ PDL API 显式注册到 `RewritePatternSet` 中的重写。例如，上面的重写可以这样注册：

```cpp
static Operation *buildOpImpl(PDLResultList &results, Value value) {
  // 在此处插入特殊的重写逻辑。
  Operation *resultOp = ...;
  return resultOp;
}

void registerNativeRewrite(RewritePatternSet &patterns) {
  patterns.getPDLPatterns().registerRewriteFunction("BuildOp", buildOpImpl);
}
```

##### 在 PDLL 中定义原生重写
除了导入原生重写，PDLL 还支持在面向 C++ 提前编译（AOT）时直接定义原生重写。这类重写可以在重写声明后紧跟一个字符串代码块来定义：

```pdll
Rewrite BuildOp(value: Value) -> (foo: Op<my_dialect.foo>, bar: Op<my_dialect.bar>) [{
  return {my_dialect::FooOp::create(rewriter, value), my_dialect::BarOp::create(rewriter)};
}];

Pattern {
  let root = op<my_dialect.foo>(input: Value);
  rewrite root with {
    // 调用原生重写，使用其结果替换根操作。
    let results = BuildOp(input);
    replace root with (results.foo, results.bar);
  }
}
```

重写的参数可以在代码块中通过同名变量访问。关于 PDLL 类型如何转换为原生类型的详细说明，请参见下文的[原生重写类型转换](#native-rewrite-type-translations)。除了 PDLL 参数之外，代码块还可以通过 `rewriter` 访问当前的 `PatternRewriter`。关于原生函数结果类型的确定方式，请参见[原生重写结果转换](#native-rewrite-result-translation)一节。

以上面定义的重写为例，该函数大致会被翻译为：

```cpp
std::tuple<my_dialect::FooOp, my_dialect::BarOp> BuildOp(Value value) {
  return {my_dialect::FooOp::create(rewriter, value), my_dialect::BarOp::create(rewriter)};
}
```

###### 原生重写类型转换
参数与结果变量的类型，通常会映射到对应约束的 MLIR 类型。原生 `Rewrite` 的类型转换规则与原生 `Constraint` 完全一致，详细的变量映射类型确定规则请参见对应的[原生 Constraint 类型转换](#native-constraint-type-translations)一节。

###### 原生重写结果转换
原生重写的结果会直接映射为原生函数的返回值，使用[上文](#native-rewrite-type-translations)描述的类型转换规则。下面说明不同的结果转换场景：

* 零结果

```pdll
Rewrite createOp() [{
  my_dialect::FooOp::create(rewriter);
}];
```

当原生 `Rewrite` 没有结果时，原生函数返回 `void`：

```cpp
void createOp(PatternRewriter &rewriter) {
  my_dialect::FooOp::create(rewriter);
}
```

* 单结果

```pdll
Rewrite createOp() -> Op<my_dialect.foo> [{
  return my_dialect::FooOp::create(rewriter);
}];
```

当原生 `Rewrite` 有单个结果时，原生函数返回该结果对应的原生类型：

```cpp
my_dialect::FooOp createOp(PatternRewriter &rewriter) {
  return my_dialect::FooOp::create(rewriter);
}
```

* 多结果

```pdll
Rewrite complexRewrite(value: Value) -> (Op<my_dialect.foo>, FunctionOpInterface) [{
  ...
}];
```

当原生 `Rewrite` 有多个结果时，原生函数返回一个 `std::tuple<...>`，其中包含每个结果对应的原生类型：

```cpp
std::tuple<my_dialect::FooOp, FunctionOpInterface>
complexRewrite(PatternRewriter &rewriter, Value value) {
  ...
}
```

#### 内联定义重写
除了全局作用域之外，PDLL 重写与 PDLL 中定义的原生重写也可以在任意嵌套层级**内联**定义。也就是说，它们可以定义在模式、其他重写等内部：

```pdll
Rewrite GlobalRewrite(inputValue: Value) {
  Rewrite localRewrite(value: Value) {
    ...
  };
  Rewrite localNativeRewrite(value: Value) [{
    ...
  }];
  localRewrite(inputValue);
  localNativeRewrite(inputValue);
}
```

内联定义的重写在直接使用时，也可以省略名称：

```pdll
Rewrite GlobalRewrite(inputValue: Value) {
  Rewrite(value: Value) { ... }(inputValue);
  Rewrite(value: Value) [{ ... }](inputValue);
}
```

内联定义时，PDLL 重写可以引用任何之前定义过的变量：

```pdll
Rewrite GlobalRewrite(op: Op<my_dialect.foo>) {
  Rewrite localRewrite() {
    let results = op.results;
  };
}
```