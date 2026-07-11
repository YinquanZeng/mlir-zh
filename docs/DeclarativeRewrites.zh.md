# 表驱动声明式重写规则（DRR）

除了通过继承 `mlir::RewritePattern` C++ 类来定义重写规则外，MLIR 还支持以声明式方式定义重写规则。与[操作定义规范（Op Definition Specification, ODS）](DefiningDialects/Operations.md)类似，这一机制通过 [TableGen][TableGen] 实现——TableGen 是一种用于维护领域特定信息记录的语言。重写规则以简洁的形式定义在 TableGen 记录中，在编译器构建时会展开为等价的 `mlir::RewritePattern` 子类。

本手册详细介绍了以声明式方式定义重写规则的所有可用机制。本文定位为规范文档，而非教程。如需入门教程，请参考 [MLIR 图重写快速入门教程](Tutorials/QuickstartRewrites.md)。

由于声明式重写规则依赖操作定义规范，本手册假定读者已了解 [ODS](DefiningDialects/Operations.md) 文档。

[TOC]

## 优势

与手写 C++ 类相比，这种声明式方法具有多项优势，包括但不限于：

*   **声明式编程**：模式编写者只需声明式地描述重写规则，无需关心具体要调用哪些 C++ 方法。
*   **消除样板代码，凸显重写本质**：`mlir::RewritePattern` 已经在隐藏重写规则的样板代码方面做得很好，但我们仍然需要编写 C++ 语言要求的类和函数结构，编写操作匹配的检查逻辑，以及调用操作的 `build()` 方法来构造新操作。这些代码通常简单且高度相似，可以通过自动生成进一步精简。
    由于样板代码被压缩到最少，声明式重写规则只包含重写的核心逻辑，极大降低了模式的理解成本。

## 优势与局限

声明式重写规则是**基于操作** 的：它描述的是匹配操作有向无环图（DAG）并生成操作 DAG 的规则。这既是 DRR 的优势，也带来了局限：它擅长表达操作到操作的转换，但不太适合例如将单个操作转换为循环嵌套这类场景。

就当前实现而言，DRR 对以下特性的支持尚不完善：

*   匹配与生成带区域（region）的操作
*   匹配与生成带基本块参数（block argument）的操作
*   在嵌套模式中匹配多结果操作
*   在嵌套模式中匹配与生成可变参数/结果数的操作
*   生成时对可变参数/结果进行打包与解包
*   [`NativeCodeCall`](#nativecodecall-transforming-the-generated-op) 返回多个结果

## 规则定义

定义重写规则的核心结构在 [`PatternBase.td`][PatternBase] 中定义如下：

```tablegen
class Pattern<
    dag sourcePattern, list<dag> resultPatterns,
    list<dag> additionalConstraints = [],
    list<dag> supplementalPatterns = [],
    dag benefitsAdded = (addBenefit 0)>;
```

一条声明式重写规则包含两个主要部分：

*   **源模式（source pattern）**：用于匹配操作 DAG。
*   一个或多个**结果模式（result pattern）**：用于生成操作 DAG 以替换匹配到的操作 DAG。

支持多个结果模式是为了适配[多结果操作](#supporting-multi-result-ops)与[辅助操作](#supporting-auxiliary-ops)，但通常我们只需将一个操作 DAG 转换为另一个操作 DAG。
为此提供了 `Pattern` 的便捷封装 `Pat`，它仅接受单个结果模式：

```tablegen
class Pat<
    dag sourcePattern, dag resultPattern,
    list<dag> additionalConstraints = [],
    dag benefitsAdded = (addBenefit 0)> :
  Pattern<sourcePattern, [resultPattern], additionalConstraints, benefitAdded>;
```

每个模式都以 TableGen 的 `dag` 对象表示，语法为 `(operator arg0, arg1, ...)`。

`operator` 通常是 MLIR 操作，但也可以是其他[重写指令](#rewrite-directives)。`argN` 用于在源模式中匹配、或在结果模式中生成 `operator` 的第 N 个参数。如果 `operator` 是某个 MLIR 操作，则对应操作定义中 `arguments` 列表里的第 N 个参数。因此我们说，模式中的操作参数是**基于位置** 的：参数出现的位置决定了其含义。

`argN` 本身也可以是 `dag` 对象，因此可以通过嵌套 `dag` 树来建模操作之间的 def-use 关系。

### 源模式

源模式用于匹配操作 DAG。`dag` 对象中的参数用于**捕获** 操作参数，也可用于**进一步约束** 匹配条件。捕获通过指定以 `$` 开头的符号实现，进一步约束则通过指定 `TypeConstraint`（针对操作数）、`AttrConstraint`（针对属性）或 `PropConstraint`（针对属性集）实现。

#### 绑定操作参数与限制匹配条件

例如：

```tablegen
def AOp : Op<"a_op"> {
    let arguments = (ins
      AnyType:$a_input,
      AnyAttr:$a_attr
    );

    let results = (outs
      AnyType:$a_output
    );
}

def : Pat<(AOp $input, F32Attr:$attr), ...>;
```

上例中，我们匹配一个 `AOp` 操作：其 `$input` 可以是操作定义允许的任意有效值，而 `$attr` 必须是浮点型属性。如果匹配成功，我们将 `$input` 符号绑定到操作的唯一输入（`$a_input`），将 `$attr` 绑定到唯一属性（`$a_attr`）；之后就可以在结果模式和附加约束中通过 `$input` 和 `$attr` 引用它们。

模式是基于位置的：此处用于捕获的符号名无需与操作定义中的符号名一致（如上例所示）。
例如，模式也可以写成 `def : Pat<(AOp $a, F32Attr:$b), ...>;`，然后用 `$a` 和 `$b` 引用捕获到的输入和属性。当然，直接在模式中使用 ODS 定义的名称也是允许的。
源模式中的操作数可以使用相同的名称：这会将第一个操作数绑定到该名称，同时校验其余操作数都与之相等。

另外注意：只有在需要进一步限制匹配条件时，才需要添加 `TypeConstraint` 或 `AttributeConstraint`。如果操作的所有合法情况都可以接受，则无需指定约束。

`$_` 是一个特殊符号，表示忽略对该参数的捕获。例如 `def : Pat<(AOp $_, $b), ...>` 表示只有 `$b` 需要捕获并在后续结果模式中引用。
即使不捕获符号，仍然可以附加约束；此时只需直接写类型或属性约束即可，例如 `def : Pat<(AOp $a, F32Attr), ...>`。

#### 匹配操作 DAG

要匹配操作构成的 DAG，使用嵌套的 `dag` 对象：

```tablegen
def BOp : Op<"b_op"> {
    let arguments = (ins);

    let results = (outs
      AnyType:$b_output
    );
}

def : Pat<(AOp (BOp), $attr), ...>;
```

上述模式匹配这样的 MLIR 代码：`AOp` 的唯一操作数由 `BOp` 产生，即：

```mlir
%0 = "b_op"() : () -> (...)
%1 = "a_op"(%0) {attr: ...} : () -> (...)
```

#### 绑定操作结果

要将符号绑定到被匹配操作的结果以供后续引用，只需将符号附加到操作本身：

```tablegen
def : Pat<(AOp (BOp:$b_result), $attr), ...>;
```

上例会将 `$b_result` 绑定到匹配到的 `BOp` 的结果。（关于多结果操作的更多细节，将在[后文](#supporting-multi-result-ops)介绍。）

### 结果模式

结果模式用于生成操作 DAG。`dag` 对象中的参数用于**引用** 源模式中捕获的值，并可对其**应用变换**。

#### 引用已绑定符号

例如：

```tablegen
def COp : Op<"c_op"> {
    let arguments = (ins
      AnyType:$c_input,
      AnyAttr:$c_attr
    );

    let results = (outs
      AnyType:$c_output
    );
}

def : Pat<(AOp $input, $attr), (COp $input, $attr)>;
```

上例中，`AOp` 的唯一操作数和属性分别被绑定为 `$input` 和 `$attr`，然后在结果模式中引用它们，作为参数传入 `COp` 的 `build()` 方法以构造 `COp`。

我们也可以引用绑定到被匹配操作结果的符号：

```tablegen
def : Pat<(AOp (BOp:$b_result) $attr), (COp $b_result $attr)>;
```

上例中，我们使用 `BOp` 的结果来构造 `COp`。

#### 构造操作

由于 `COp` 是通过表驱动的操作定义声明的，系统会为其生成多个 `build()` 方法。其中一个方法的签名聚合了结果类型、操作数和属性参数：
`void COp::build(..., ArrayRef<Type> resultTypes, Array<Value> operands, const COp::Properties& properties)`。
上述模式会调用这个 `build()` 方法来构造 `COp`。

通常，结果模式中的参数会直接传给 `build()` 方法，以利用自动生成的构造方法；在模式中列出参数时，必须与 ODS 中 `arguments` 的定义顺序完全一致。否则，就需要定义一个与参数列表匹配的自定义 `build()` 方法。

目前，所有 ODS 生成的 `build()` 方法都要求显式指定结果类型，除非操作具备 `SameOperandsAndResultType` 等已知 trait，使我们可以自动生成带结果类型推导的 `build()` 方法。
当生成的操作用于替换被匹配根操作的结果时，我们可以复用被匹配根操作的结果类型来调用 ODS 生成的构造器。
在其他情况下（例如生成[辅助操作](#supporting-auxiliary-ops)，或在嵌套结果模式中生成操作），DRR 无法推导结果类型，模式编写者需要通过 ODS 中的 `OpBuilder` 定义一个具备结果类型推导能力的自定义构造器。

例如，在以下模式中：

```tablegen
def : Pat<(AOp $input, $attr), (COp (AOp $input, $attr) $attr)>;
```

`AOp` 是通过嵌套结果模式生成的，DRR 无法推导其结果类型。此时应当为 `AOp` 定义一个自定义构造器，由其内部推导结果类型。构造器应为每个操作数和属性分别设置参数，并在内部推导结果类型。例如，针对上述 `AOp`，一个可行的构造器如下：

```cpp
void AOp::build(OpBuilder &builder, OperationState &state,
                Value input, Attribute attr) {
  state.addOperands({input});
  state.addAttribute("a_attr", attr);
  Type type = ...; // 在此处推导结果类型
  state.addTypes({type});
}
```

如果未定义此类构造器，会在 C++ 编译阶段报错，提示找不到参数数量匹配的 `AOp::build()` 调用。

#### 生成操作 DAG

`dag` 对象可以嵌套，用于生成操作构成的 DAG：

```tablegen
def : Pat<(AOp $input, $attr), (COp (BOp), $attr)>;
```

上例中，我们先生成一个 `BOp`，然后用它的结果生成 `COp`，以替换被匹配的 `AOp`。

#### 绑定操作结果

在结果模式中，可以通过给操作附加符号来绑定新构造操作的结果（但**不能** 绑定操作的参数，因为参数都是引用之前已绑定的符号）。这在需要复用新创建的结果时非常有用。

例如：

```tablegen
def DOp : Op<"d_op"> {
    let arguments = (ins
      AnyType:$d_input1,
      AnyType:$d_input2,
    );

    let results = (outs
      AnyType:$d_output
    );
}

def : Pat<(AOp $input, $ignored_attr), (DOp (BOp:$b_result) $b_result)>;
```

该模式匹配一个 `AOp`，并将其替换为一个 `DOp`，而 `DOp` 的两个操作数都来自同一个 `BOp` 的结果。只有将 `BOp` 的结果绑定到一个名称并复用到 `DOp` 的第二个操作数上，才能实现这一点。

#### `NativeCodeCall`：变换生成的操作

有时捕获到的参数不能直接作为参数传入新操作的构造，需要先做一些变换。这种情况下，可以通过 `NativeCodeCall` 调用 C++ 辅助函数来对参数执行变换。

例如，假设我们要捕获某个操作的多个属性，并将它们组合成一个数组属性来构造新操作：

```tablegen
def TwoAttrOp : Op<"two_attr_op"> {
    let arguments = (ins
      AnyAttr:$op_attr1,
      AnyAttr:$op_attr2
    );

    let results = (outs
      AnyType:$op_output
    );
}

def OneAttrOp : Op<"one_attr_op"> {
    let arguments = (ins
      ArrayAttr:$op_attr
    );

    let results = (outs
      AnyType:$op_output
    );
}
```

我们可以编写一个 C++ 辅助函数：

```cpp
ArrayAttr createArrayAttr(Builder &builder, Attribute a, Attribute b) {
  return builder.getArrayAttr({a, b});
}
```

然后将模式写为：

```tablegen
def createArrayAttr : NativeCodeCall<"createArrayAttr($_builder, $0, $1)">;

def : Pat<(TwoAttrOp $attr1, $attr2),
          (OneAttrOp (createArrayAttr $attr1, $attr2))>;
```

同时要确保模式生成的 C++ 代码能够访问到该辅助函数的定义。

上例中，我们用一个字符串来特化 `NativeCodeCall` 模板。该字符串可以是任意 C++ 表达式，其求值结果应为 `NativeCodeCall` 所在位置期望的 C++ 对象（此处期望的是数组属性）。通常该字符串是一个函数调用。

对于属性集（properties）的场景，`NativeCodeCall` 的返回值应当是属性的**接口** 类型。例如，针对 `StringProp` 的 `NativeCodeCall` 应返回 `StringRef`，它会被拷贝到底层的 `std::string` 中，就像它是操作构造器的参数一样。

##### `NativeCodeCall` 占位符

在 `NativeCodeCall` 中可以使用 `$_builder`、`$N`、`$N...` 等占位符。前者称为**特殊占位符**，后两者分别称为**位置占位符** 和**位置范围占位符**。

`NativeCodeCall` 目前支持三个特殊占位符：`$_builder`、`$_loc` 和 `$_self`：

*   `$_builder` 会被替换为当前的 `mlir::PatternRewriter`。
*   `$_loc` 会被替换为融合位置或自定义位置（由 location 指令决定）。
*   `$_self` 会被替换为源模式中当前所在的定义操作。

前面已经展示过 `$_builder` 的用法；它让我们可以将 `mlir::Builder`（`mlir::PatternRewriter` 是 `mlir::OpBuilder` 的子类，而后者又是 `mlir::Builder` 的子类）传入 C++ 辅助函数，以使用 `mlir::Builder` 上的便捷方法。

以下是在源模式中使用 `$_self` 的示例：

```tablegen
def : Pat<(OneAttrOp (NativeCodeCall<"Foo($_self, &$0)"> I32Attr:$val)),
          (TwoAttrOp $val, $val)>;
```

上例中，`$_self` 会被替换为 `OneAttrOp` 第一个操作数的定义操作。注意：我们不支持在源模式中给 `NativeCodeCall` 绑定名称。

要从辅助函数带回返回值，可以在参数列表中写上变量名（可附带约束），它们会被绑定到对应类型的变量。然后这些名称必须以引用或指针的形式传入函数，以便将匹配到的值返回。
在同一示例中，`$val` 会被绑定为 `Attribute` 类型（因为带了 `I32Attr` 约束），而 `Foo()` 的第二个参数类型可以是 `Attribute&` 或 `Attribute*`。

带属性约束的名称会被捕获为 `Attribute`；带属性集约束（必须是具体的接口类型）的名称会按该接口类型处理；其余情况均按 `Value` 处理。

位置占位符会被替换为 `NativeCodeCall` 使用处 `dag` 对象的对应参数。
例如，如果定义 `SomeCall : NativeCodeCall<"someFn($1, $2, $0)">`，并以 `(SomeCall $in0, $in1, $in2)` 的形式使用，那么最终会生成 C++ 调用 `someFn($in1, $in2, $in0)`。

对于属性集场景，占位符会绑定到属性集的**接口**类型的值。例如，将 `StringProp` 作为参数传入 `NativeCodeCall` 时，传递的是 `StringRef`（就像调用了被匹配操作的 getter 一样），而不是 `std::string`。
关于接口类型与存储类型的更多细节，可参考 `mlir/include/mlir/IR/Properties.td`。

位置范围占位符会被替换为 `NativeCodeCall` 使用处 `dag` 对象的多个连续参数。
例如，如果定义 `SomeCall : NativeCodeCall<"someFn($1...)">`，并以 `(SomeCall $in0, $in1, $in2)` 的形式使用，那么最终会生成 C++ 调用 `someFn($in1, $in2)`。

##### `NativeCodeCall` 绑定多结果

要绑定多个返回值并通过 `$<name>__N` 访问第 N 个结果，需要在模板中指定返回值的数量。注意：多结果绑定仅支持 `Value` 类型。

例如：

```tablegen
def PackAttrs : NativeCodeCall<"packAttrs($0, $1)", 2>;
def : Pattern<(TwoResultOp $attr1, $attr2),
              [(OneResultOp (PackAttr:$res__0, $attr1, $attr2)),
               (OneResultOp $res__1)]>;
```

无返回值的场景请使用 `NativeCodeCallVoid`。

在 `NativeCodeCall` 中正确指定返回值数量非常重要。它会用于校验返回值数量的一致性。此外，`mlir-tblgen` 会在生成的代码中尝试捕获 `NativeCodeCall` 的返回值；如果一个没有返回值的 `NativeCodeCall` 没有标记为 0 个返回值，会在后续编译阶段触发错误。

##### 自定义整个操作的构造过程

`NativeCodeCall` 不仅限于变换构造操作的参数；它也可以用于完整指定一个操作的构造方式。例如：

如果我们有一个用于构造操作的 C++ 函数：

```cpp
Operation *createMyOp(OpBuilder builder, Value input, Attribute attr);
```

可以将其包装并调用：

```tablegen
def createMyOp : NativeCodeCall<"createMyOp($_builder, $0, $1)">;

def : Pat<(... $input, $attr), (createMyOp $input, $attr)>;
```

### 支持辅助操作

声明式重写规则支持多个结果模式，用途之一是允许生成**辅助操作（auxiliary op）**。
辅助操作是用于构造替换操作、但本身不直接用于替换的操作。

对于单结果操作，如果存在多个结果模式，只有最后一个结果模式生成的值会用于替换被匹配根操作的结果；其余所有结果模式都视为生成辅助操作。

通常情况下，如果操作间的 def-use 关系可以表达为“一个操作的结果作为另一个操作的输入”，我们会将操作写成嵌套的 `dag` 对象。但并非所有场景都能这样做。
例如，如果我们想分配内存并存储计算结果（伪代码）：

从：
```mlir
%dst = arith.addi %lhs, %rhs
```
转换为：
```mlir
%shape = shape %lhs
%mem = memref.alloc %shape
%sum = arith.addi %lhs, %rhs
memref.store %mem, %sum
%dst = memref.load %mem
```

由于 `store` 不返回值，我们无法只用一个结果模式来表达。此时可以使用多个结果模式：

```tablegen
def : Pattern<(AddIOp $lhs, $rhs),
              [(StoreOp (AllocOp:$mem (ShapeOp $lhs)), (AddIOp $lhs, $rhs)),
               (LoadOp $mem)];
```

上例中，我们用第一个结果模式生成前四个操作，用最后一个模式生成最后一个操作（即用于替换被匹配操作的那个）。

### 支持多结果操作

多结果操作为声明式重写规则带来了额外的复杂度。我们使用 TableGen 的 `dag` 对象表示模式中的操作，而原生语法无法直接表达一个操作产生多个结果。
为此采用的方案基于**命名约定**：在符号后添加 `__N` 后缀，表示第 N 个结果。

#### `__N` 后缀

`__N` 后缀用于指定第 N 个结果整体（该结果可以是[可变数量的](#supporting-variadic-ops)）。
例如，我们可以将符号绑定到某个多结果操作，然后在后续引用特定的结果：

```tablegen
def ThreeResultOp : Op<"three_result_op"> {
    let arguments = (ins ...);

    let results = (outs
      AnyTensor:$output1,
      AnyTensor:$output2,
      AnyTensor:$output3
    );
}

def : Pattern<(ThreeResultOp:$results ...),
              [(... $results__0), ..., (... $results__2), ...]>;
```

上例中，我们将 `$results` 绑定到 `ThreeResultOp` 生成的所有结果，并在后续结果模式中引用其第 0 个（`$output1`）和第 2 个（`$output3`）结果。

我们也可以在绑定符号的同时引用其特定结果，这在生成多结果操作时尤其有用：

```tablegen
// TwoResultOp 的定义与 ThreeResultOp 类似，只是只有两个结果。

def : Pattern<(TwoResultOp ...),
              [(ThreeResultOp:$results__2, ...),
               (replaceWithValue $results__0)]>;
```

上例中，我们创建了一个 `ThreeResultOp`，将 `results` 绑定到它的所有结果，并用它的最后一个结果（`$output3`）和第一个结果（`$output1`）分别替换 `TwoResultOp` 的两个结果。

#### 替换多结果操作

上例同时展示了如何替换被匹配的多结果操作。

要替换一个有 N 个结果的操作，结果模式必须生成至少 N 个声明值（定义见[声明值与实际值](#declared-vs-actual-value)）。如果生成的声明值多于 N 个，则只有最后 N 个声明值会用于替换被匹配操作。

注意：由于多结果操作的存在，一个结果模式**可能** 生成多个声明值。这意味着我们不一定需要 N 个结果模式来替换一个 N 结果操作。
例如，要替换一个三结果操作，可以有以下几种写法：

```tablegen
// ThreeResultOp/TwoResultOp/OneResultOp 分别生成 3/2/1 个结果。

// 每个结果分别由一个独立操作生成并替换。
def : Pattern<(ThreeResultOp ...),
              [(OneResultOp ...), (OneResultOp ...), (OneResultOp ...)]>;

// 前两个结果由同一个操作生成。
def : Pattern<(ThreeResultOp ...),
              [(TwoResultOp ...), (OneResultOp ...)]>;

// 三个结果全部由同一个操作生成。
def : Pat<(ThreeResultOp ...), (ThreeResultOp ...)>;

def : Pattern<(ThreeResultOp ...),
              [(AuxiliaryOp ...), (ThreeResultOp ...)]>;
```

但禁止将单个操作同时用作辅助操作和替换操作，例如以下写法是不允许的：
第一个 `TwoResultOp` 生成两个结果，但只有第二个结果用于替换被匹配操作的结果。

```tablegen
def : Pattern<(ThreeResultOp ...),
              [(TwoResultOp ...), (TwoResultOp ...)]>;
```

### 支持可变参数操作

#### 声明值与实际值

在详细介绍可变参数操作的支持之前，需要先定义几个与操作值相关的术语：

*   **值（value）**：操作数或结果的统称。
*   **声明操作数/结果/值**：在操作的 ODS 定义中静态声明的操作数/结果/值。
*   **实际操作数/结果/值**：运行时操作实例的操作数/结果/值。

之所以需要这些术语，是因为操作可以有多个结果，且其中部分结果可以是可变数量的。例如：

```tablegen
def MultiVariadicOp : Op<"multi_variadic_op"> {
    let arguments = (ins
      AnyTensor:$input1,
      Variadic<AnyTensor>:$input2,
      AnyTensor:$input3
    );

    let results = (outs
      AnyTensor:$output1,
      Variadic<AnyTensor>:$output2,
      AnyTensor:$output3
    );
}
```

我们称该操作有 3 个声明操作数和 3 个声明结果。但在运行时，一个实例可能对应 `$input2` 有 3 个值、`$output2` 有 2 个值；我们称其有 5 个实际操作数和 4 个实际结果。
一个可变的操作数/结果被视为一个声明值，可对应多个实际值。

[TODO]

#### 匹配可变操作数

使用 `variadic` DAG 节点来匹配包含固定数量实际子操作数的可变操作数。

例如，假设 `ConcatenateOp` 是一个带有可变操作数的操作：

```tablegen
def ConcatenateOp : TEST_Op<"concatenate"> {
  let arguments = (ins
    Variadic<AnyTensor>:$inputs,
    I32Attr:$axis
  );

  let results = (outs
    AnyTensor$output
  );
}
```

我们可以用以下方式匹配恰好包含 2 个实际操作数的 `ConcatenateOp`：

```tablegen
def : Pat<(ConcatenateOp (variadic $input0, $input1), $axis),
          ...>;
```

可变子操作数也可以是待匹配的子 DAG：

```tablegen
def : Pat<(ConcatenateOp (variadic (SomeOp $a), (AnotherOp $b, $c)), $axis),
          (OtherOp $a, $b, $c)>;
```

可以将整个可变 DAG 绑定到一个符号，该符号指向完整的 `operand_range`：

```tablegen
def : Pat<(ConcatenateOp (variadic:$inputs $input0, $input1),
                         ConstantAttr<I32Attr, "0">),
          (VStackOp $inputs)>;
```

### 提供附加约束

匹配时可以对操作参数施加约束。但有时我们还需要对被匹配操作的结果施加约束，或者需要同时覆盖参数和结果的约束。
`Pattern`（及 `Pat`）的第三个参数就是用于此目的。

例如，我们可以写：

```tablegen
def HasNoUseOf: Constraint<CPred<"$_self.use_empty()">, "has no use">;

def HasSameElementType : Constraint<
    CPred<"cast<ShapedType>($0).getElementType() == "
          "cast<ShapedType>($1).getElementType()">,
    "has same element type">;

def : Pattern<(TwoResultOp:$results $input),
              [(...), (...)],
              [(F32Tensor:$results__0), (HasNoUseOf:$results__1),
               (HasSameElementShape $results__0, $input)]>;
```

你可以：

*   对之前绑定的符号使用普通的 `TypeConstraint`（例如 `TwoResultOp` 的第一个结果必须是浮点张量）；
*   为之前绑定的符号定义新的 `Constraint`（例如 `TwoResultOp` 的第二个结果必须没有使用）；
*   对多个绑定符号应用约束（例如 `$input` 与 `TwoResultOp` 的第一个结果必须具有相同的元素类型）。

### 提供补充结果模式

有时我们需要在结果模式之后添加额外的代码，例如将源操作的属性复制到结果操作上。这可以通过 `SupplementalPatterns` 参数指定。与辅助模式类似，它们不是用于替换源模式中的结果。

例如：

```tablegen
def GetOwner: NativeCodeCall<"$0.getOwner()">;

def CopyAttrFoo: NativeCodeCallVoid<
  "$1->setAttr($_builder.getStringAttr(\"foo\"), $0->getInherentAttr(\"foo\"))">;

def CopyAttrBar: NativeCodeCallVoid<
  "$1->setAttr($_builder.getStringAttr(\"bar\"), $0->getInherentAttr(\"bar\"))">;


def : Pattern<
  (ThreeResultOp:$src ...),
  [(ZeroResultOp:$dest1 ...), (ThreeResultOp:$dest2 ...)],
  [(CopyAttrFoo (GetOwner $src), $dest1),
    (CopyAttrBar (GetOwner $src), (GetOwner $dest2))]>;
```

这会将源模式中 `ThreeResultOp` 的 `foo` 和 `bar` 属性分别复制到结果模式中的 `ZeroResultOp` 和 `ThreeResultOp` 上。这些模式按指定顺序执行。

### 调整收益值

`Pattern` 的收益（benefit）是一个整数值，表示匹配该模式的收益高低。它决定了模式重写驱动器中各模式的优先级：收益高的模式会先于收益低的模式被应用。

在 DRR 中，一条规则的默认收益值等于源模式中的操作数量。这一设定基于以下启发式假设：

*   更大范围的匹配比更小范围的匹配更有价值。
*   如果先应用了小范围的模式，大范围的模式可能就无法再应用了。

`Pattern`（及 `Pat`）的第四个参数允许手动调整模式的收益值。只需传入 `(addBenefit N)`，即可在基础收益上增加 N。

## 重写指令

### `location`

默认情况下，从 DRR 模式展开的 C++ 模式会将所有源操作的融合位置作为所有生成操作的位置。这并不总是最佳的位置映射关系。
针对这类场景，DRR 提供了 `location` 指令以实现更精细的控制。

`location` 的语法如下：

```tablegen
(location $symbol0, $symbol1, ...)
```

其中所有 `$symbol` 都应是模式中之前已绑定的符号，还可选择性地指定一个字符串作为属性。它会生成以下几种位置：

*   如果只指定 1 个符号，则使用该符号的位置；
*   如果指定多个符号，则生成融合位置；
*   如果未指定符号，则必须指定字符串，生成命名位置（NamedLoc）。

`location` 必须作为操作创建的尾部参数使用。例如：

```tablegen
def : Pat<(LocSrc1Op:$src1 (LocSrc2Op:$src2 ...),
          (LocDst1Op (LocDst2Op ..., (location $src2)), (location "outer"))>;
```

上例中，生成的 `LocDst2Op` 将使用被匹配的 `LocSrc2Op` 的位置，而根节点 `LocDst1Op` 将使用命名位置 `outer`。

### `replaceWithValue`

`replaceWithValue` 指令用于消除被匹配的操作，将其所有使用处替换为一个已捕获的值。

语法如下：

```tablegen
(replaceWithValue $symbol)
```

其中 `$symbol` 应为模式中之前已绑定的符号。

例如：

```tablegen
def : Pat<(Foo $input), (replaceWithValue $input)>;
```

上述模式会移除 `Foo` 操作，并将所有使用 `Foo` 的地方替换为 `$input`。

### `returnType`

`returnType` 指令允许模式直接指定替换操作的返回类型，适用于那些无法通过操作 trait 推导返回类型、也没有自定义带返回类型推导构造器的操作。

`returnType` 指令必须作为替换操作节点的尾部参数使用。该指令有三种形式：

*   `(returnType $value)`：复制绑定到 `value` 的操作数或结果的类型。
*   `(returnType "$_builder.getI32Type()")`：嵌入 C++ 字符串字面量。嵌入的代码片段应返回一个 `Type` 或 `TypeRange`。
*   `(returnType (NativeCodeCall<"myFunc($0)"> $value))`：一个 DAG 节点，通过原生代码调用实现，可传入任意绑定的变量作为参数。

可混合使用以上形式指定多个返回类型。示例：

```tablegen
def : Pat<(SourceOp $arg0, $arg1),
          (OpA $arg0, (TwoResultOp:$res__1 $arg1,
                         (returnType $arg1, "$_builder.getI64Type()")))>;
```

显式指定的返回类型优先级高于通过操作 trait 或自定义构造器推导的返回类型。**不能**覆盖用于替换根操作结果的值的返回类型。

### `either`

`either` 指令用于指定操作数可以按任意顺序匹配。

```tablegen
def : Pat<(TwoArgOp (either $firstArg, (AnOp $secondArg))),
          (...)>;
```

上述模式既可以匹配 `"test.TwoArgOp"(%I32Arg, %AnOpArg)`，也可以匹配 `"test.TwoArgOp"(%AnOpArg, %I32Arg)`。

`either` 仅支持操作数。请注意：带有 `Commutative` trait 的操作在模式匹配时并不会自动获得与 `either` 相同的行为。

## 调试技巧

### 运行 `mlir-tblgen` 查看生成内容

TableGen 语法有时不够直观；阅读生成的代码是理解和调试问题的有效方法。
要构建 `mlir-tblgen`，在构建目录中执行 `cmake --build . --target mlir-tblgen`，生成的二进制文件位于 `bin/` 子目录下。
所有支持的生成器可通过 `mlir-tblgen --help` 查看。

要查看生成的代码，可通过 `-I` 指定头文件路径，调用 `mlir-tblgen` 和具体的生成器。例如：

```sh
# 查看所有生成的 C++ 模式重写类
mlir-tblgen --gen-rewriters -I /path/to/mlir/include /path/to/input/td/file
```

### 编译错误：no matching member function for call to 'build'

出现该错误是因为 DRR 无法找到一个具备结果类型推导能力的 `build()` 方法。更多细节见[构造操作](#building-operations)。

[TableGen]: https://llvm.org/docs/TableGen/index.html
[OpBase]: https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/OpBase.td
