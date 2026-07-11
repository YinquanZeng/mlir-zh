# 操作定义规范（Operation Definition Specification, ODS）

除了对 `mlir::Op` C++ 模板进行特化之外，MLIR 还支持以**表驱动（table-driven）**的方式定义操作与数据类型。这一能力通过 [TableGen][TableGen] 实现——TableGen 既是一门通用语言，也是用于维护领域特定信息记录的工具集。与操作相关的各类信息会被精简地定义在一条 TableGen 记录（record）中，在编译器构建阶段，这条记录会被展开为等价的 `mlir::Op` C++ 模板特化代码。

本手册详细说明表驱动方式定义操作的所有可用机制，定位为规范文档而非教程。如需教程指引，请参考 [MLIR 图重写快速入门教程](../Tutorials/QuickstartRewrites.md)。

除了逐项讲解各项机制，本文还会总结最佳实践，以引用项目符号的形式呈现。

[TOC]

## 设计动机

MLIR 支持可插拔的方言（dialect），每个方言包含一系列操作等元素。这种开放可扩展的生态带来了“字符串式 IR”问题，例如：优化与分析遍历中频繁的字符串比较、反直觉的访问器方法（比如通用且易错的 `getOperand(3)` 对比自解释的 `getStride()`）且返回类型过于宽泛、冗长的通用构造函数缺少默认参数、冗长的文本 IR 输出等等。此外，操作验证（verification）的现状也参差不齐：
1.  最优情况：存在一张集中的“字符串-验证函数”映射表
2.  中等情况：验证逻辑在代码库中重复出现
3.  最差情况：完全没有验证函数

解决方案就是支持以表驱动的方式定义操作。这样每个方言都有一个集中的位置，包含每个操作的全部必要信息，包括约束、自定义汇编格式等。这份描述还可用于自动生成辅助函数与类，支撑操作的构建、验证、解析、打印、分析等诸多能力。

## 优势

与 C++ 模板方式相比，表驱动方案具备以下优势：

*   **单一事实来源（Single source of truth）**：力求将操作的所有信息都编码到记录中，开发者无需在多段代码间跳转才能完整理解一个操作。
*   **消除样板代码（boilerplate）**：可以从记录中自动生成操作数/属性/结果的访问器、操作构建方法、操作验证函数等大量工具，大幅减少定义新操作所需的样板代码。
*   **支撑自动化生成**：操作信息记录的用途绝不仅限于操作定义本身。它们还可驱动更多组件的自动生成，例如计算图序列化。

## TableGen 语法

我们使用 TableGen 作为描述操作信息的语言。TableGen 本身只提供编写记录的语法；TableGen 文件（通常后缀为 `.td`）支持的语法与结构可参考 [TableGen 语言参考][TableGenProgRef]。

*   TableGen 的 `class` 类似 C++ 类，支持模板化与继承。
*   TableGen 的 `def` 类似 C++ 对象，可以通过特化 TableGen `class` 声明（例如 `def MyDef : MyClass<...>;`），也可以完全独立定义（例如 `def MyDef;`）。`def` 不能再被模板化或继承。
*   TableGen 的 `dag` 是专门用于表示有向无环图（directed acyclic graph）元素的类型。一个 `dag` 包含一个操作符和零个或多个参数，语法为 `(operator arg0, arg1, argN)`。操作符可以是任意 TableGen `def`；参数可以是任意类型，包括 `dag` 本身。可以为操作符和参数附加名称，例如 `(MyOp:$op_name MyArg:$arg_name)`。

如需了解 TableGen 支持的全部类型与表达式，请参考 [语言参考][TableGenProgRef]。

## 操作定义

MLIR 定义了若干通用结构来辅助操作定义，并通过一个专用 [TableGen 后端][TableGenBackend] [`OpDefinitionsGen`][OpDefinitionsGen] 赋予其语义。这些结构定义在 [`OpBase.td`][OpBase] 中，核心包括：

*   `Op` 类：定义操作的核心结构。操作的所有信息都通过特化该类并结合以下结构来指定。
*   `Dialect` 类：属于同一逻辑分组的操作归属于同一个方言。`Dialect` 类包含方言层面的信息。
*   `Trait` 类层级：用于描述操作的特殊性质与约束，例如操作是否有副作用、输出形状是否与输入一致等。
*   `ins`/`outs` 标记：`OpDefinitionsGen` 后端内置的两个特殊标记，分别用于定义操作数/属性与结果。
*   `TypeConstraint` 类层级：用于描述操作数或结果的约束。其中重要的子类层级是 `Type`，对应常见 C++ 类型的约束。
*   `AttrConstraint` 类层级：用于描述属性的约束。其中重要的子类层级是 `Attr`，对应常见取值类型的属性约束。
*   `Property` 类层级：用于定义操作固有的、非 Attribute 承载的**内联属性**。可以通过 `predicate` 字段或 `ConfinedProp` 类为其添加约束。`Property` 的父类 `PropConstraint` 用于在重写模式中描述对内联属性的约束。

定义一个操作，就是用具体内容特化 `Op` 类，填充其所需的全部字段。例如，`tf.AvgPool` 的定义如下：

```tablegen
def TF_AvgPoolOp : TF_Op<"AvgPool", [NoMemoryEffect]> {
  let summary = "Performs average pooling on the input.";

  let description = [{
Each entry in `output` is the mean of the corresponding size `ksize`
window in `value`.
  }];

  let arguments = (ins
    TF_FpTensor:$value,

    ConfinedAttr<I64ArrayAttr, [ArrayMinCount<4>]>:$ksize,
    ConfinedAttr<I64ArrayAttr, [ArrayMinCount<4>]>:$strides,
    TF_AnyStrAttrOf<["SAME", "VALID"]>:$padding,
    DefaultValuedAttr<TF_ConvertDataFormatAttr, "NHWC">:$data_format
  );

  let results = (outs
    TF_FpTensor:$output
  );

  TF_DerivedOperandTypeAttr T = TF_DerivedOperandTypeAttr<0>;
}
```

下文将逐一说明所有字段。完整的支持字段列表可参考 `Op` 类的定义。

### 操作名称

操作名称是操作在 MLIR 中的唯一标识，例如 TensorFlow 方言中的加法操作名为 `tf.Add`。它等价于汇编语言中的助记符（mnemonic），用于文本格式的解析与打印，也用于图重写中的模式匹配。

完整的操作名由方言名和操作名组成，前者通过方言对象提供，后者作为 `Op` 类的第二个模板参数传入。

### 操作文档

包括一行的 `summary`（摘要）和更长的可读 `description`（描述）。二者用于自动生成方言文档。需要在操作定义体中指定：

```tablegen
let summary = "...";

let description = [{
...
}];
```

`description` 应使用 Markdown 语法编写。

建议将文档放在操作定义开头，便于理解操作。

> *   将文档放在操作定义的起始位置。
> *   摘要应简短精炼，单行书写，首字母大写，末尾不加标点。详细说明放入 description 中。

### 操作参数

操作参数分为三类：**操作数（operand）**、**属性（attribute）** 和 **内联属性（property）**。
- 操作数是由其他操作产生的运行时值；
- 属性与内联属性是编译期已知的常量值，又可分为两类：
  1.  **原生属性（natural attribute）**：这类属性会影响操作行为（例如卷积的 padding）；
  2.  **派生属性（derived attribute）**：这类属性并非定义操作所必需，而是从操作的其他信息派生而来，例如输出形状的类型。主要用于便捷接口生成，或与其他框架/翻译系统交互。

    所有派生属性都应当是可物化（materializable）为 Attribute 的。也就是说，即便它们不实际物化，也应当能够被存储为一个属性。

内联属性（Property）与属性（Attribute）类似，区别在于前者不存储在 MLIR 上下文中，而是与操作内联存储。

操作数、属性与内联属性都在 `dag` 类型的 `arguments` 中指定，以 `ins` 开头：

```tablegen
let arguments = (ins
  <type-constraint>:$<operand-name>,
  ...
  <attr-constraint>:$<attr-name>,
  ...
  <property>:$<property-name>,
);
```

其中 `<type-constraint>` 是 `TypeConstraint` 类层级中的 TableGen `def`。相应地，`<attr-constraint>` 是 `AttrConstraint` 类层级中的 TableGen `def`，`<property>` 是 `Property` 的子类（可通过其 `predicate` 字段或 `ConfinedProp` 子类施加约束）。

操作数与属性的相对顺序没有要求，可以自由混合；但操作数自身的相对顺序是有意义的。
对于每个命名参数，都会生成一个命名访问器（getter），返回对应参数（属性的返回类型由存储类型推导，操作数的返回类型为 `Value`）。
每个属性的原始值（即存储形式）也可通过生成的 `<name>Attr` 访问器获取，适合在变换 Pass 中使用——此时更友好的返回类型反而不适用。

所有参数都应当命名，原因如下：
- 提供文档说明；
- 驱动访问器方法的自动生成；
- 为约束等其他场景提供引用句柄。

#### 可变数量操作数

声明可变数量操作数，只需将操作数的 `TypeConstraint` 用 `Variadic<...>` 包裹即可。

通常操作要么没有可变操作数，要么只有一个可变操作数。对于后者，很容易推断出动态操作数对应哪个静态可变操作数定义。但如果操作拥有多个变长操作数（可选或可变），在没有额外信息的情况下，无法将动态操作数对应到正确的静态可变操作数定义。因此需要使用 `SameVariadicOperandSize` 或 `AttrSizedOperandSegments` 特质（trait），表明所有变长操作数的动态值数量相同。

#### 嵌套可变操作数（VariadicOfVariadic）

声明一个包含多段子范围的可变操作数，需将操作数的 `TypeConstraint` 用 `VariadicOfVariadic<..., "<segment-attribute-name>">` 包裹。

`VariadicOfVariadic` 的第二个字段是一个 `DenseI32ArrayAttr` 参数的名称，该属性存储每段子范围的大小，用于确定子范围长度或更新子范围长度。

#### 可选操作数

声明可选操作数，只需将操作数的 `TypeConstraint` 用 `Optional<...>` 包裹即可。

通常操作要么没有可选操作数，要么只有一个可选操作数。对于后者，很容易推断出动态操作数对应哪个静态操作数定义。但如果操作拥有多个变长操作数（可选或可变），在没有额外信息的情况下，无法将动态操作数对应到正确的静态可变操作数定义。因此需要使用 `SameVariadicOperandSize` 或 `AttrSizedOperandSegments` 特质，表明所有变长操作数的动态值数量相同。

#### 可选属性

声明可选属性，只需将属性的 `AttrConstraint` 用 `OptionalAttr<...>` 包裹即可。

#### 带默认值的属性

声明带默认值的属性，需将属性的 `AttrConstraint` 用 `DefaultValuedAttr<..., "...">` 包裹。

`DefaultValuedAttr` 的第二个参数应为包含 C++ 默认值的字符串。例如，浮点默认值写为 `"0.5f"`，整型数组默认值写为 `"{1, 2, 3}"`。

当属性值等于默认值时，生成的操作打印函数不会打印该属性。

对于枚举属性，可使用 `DefaultValuedEnumAttr<EnumAttr, EnumCase>` 替代 `DefaultValuedAttr`，允许用 TableGen `EnumCase` 变量而非原始字符串指定默认值，例如 `DefaultValuedEnumAttr<SomeI64Enum, I64Case5>`。

#### 受限属性

`ConfinedAttr` 是一种通用机制，用于在值类型带来的约束之上，为属性附加更多限制。可以用 `ConfinedAttr` 将多个基础约束组合成复杂约束。例如，一个最小值为 10 的 32 位整型属性可写为 `ConfinedAttr<I32Attr, [IntMinValue<10>]>`。

目前支持以下基础约束：

*   `IntMinValue<N>`：指定整型属性大于等于 `N`
*   `IntMaxValue<N>`：指定整型属性小于等于 `N`
*   `IntNEQValue<N>`：指定整型属性不等于 `N`
*   `IntPositive`：指定整型属性值为正
*   `IntNonNegative`：指定整型属性值非负
*   `IntPowerOf2`：指定整型属性值为大于 0 的 2 的幂
*   `ArrayMinCount<N>`：指定数组属性至少包含 `N` 个元素
*   `ArrayMaxCount<N>`：指定数组属性至多包含 `N` 个元素
*   `ArrayCount<N>`：指定数组属性恰好包含 `N` 个元素
*   `DenseArrayCount<N>`：指定稠密数组属性恰好包含 `N` 个元素
*   `DenseArrayStrictlyPositive<arrayType>`：指定类型为 `arrayType` 的稠密数组所有元素均为正
*   `DenseArrayStrictlyNonNegative<arrayType>`：指定类型为 `arrayType` 的稠密数组所有元素均非负
*   `DenseArraySorted<arrayType>`：指定类型为 `arrayType` 的稠密数组元素非递减
*   `DenseArrayStrictlySorted<arrayType>`：指定类型为 `arrayType` 的稠密数组元素严格递增
*   `IntArrayNthElemEq<I, N>`：指定整型数组属性第 `I` 个元素等于 `N`
*   `IntArrayNthElemMinValue<I, N>`：指定整型数组属性第 `I` 个元素大于等于 `N`
*   `IntArrayNthElemMaxValue<I, N>`：指定整型数组属性第 `I` 个元素小于等于 `N`
*   `IntArrayNthElemInRange<I, M, N>`：指定整型数组属性第 `I` 个元素在 `[M, N]` 区间内
*   `IsNullAttr`：指定可选属性必须为空

TODO：设计并实现更多基础约束

#### 可选与带默认值的内联属性

声明带默认值的内联属性，使用 `DefaultValuedProp<..., "...">`。
如果内联属性的存储数据类型与接口类型不同（例如数组属性存储为 `SmallVector`，接口类型为 `ArrayRef`），需将存储类型对应的默认值作为第三个参数传入。

声明可选内联属性，使用 `OptionalProp<...>`。
它会将底层内联属性包装为 `std::optional`，并赋予默认值 `std::nullopt`。

#### 组合约束

`AllAttrOf` 用于组合多个必须同时成立的约束。

示例：
```tablegen
def OpAllAttrConstraint1 : TEST_Op<"all_attr_constraint_of1"> {
  let arguments = (ins I64ArrayAttr:$attr);
  let results = (outs I32);
}
def OpAllAttrConstraint2 : TEST_Op<"all_attr_constraint_of2"> {
  let arguments = (ins I64ArrayAttr:$attr);
  let results = (outs I32);
}
def Constraint0 : AttrConstraint<
    CPred<"::llvm::cast<::mlir::IntegerAttr>(::llvm::cast<ArrayAttr>($_self)[0]).getInt() == 0">,
    "[0] == 0">;
def Constraint1 : AttrConstraint<
    CPred<"::llvm::cast<::mlir::IntegerAttr>(::llvm::cast<ArrayAttr>($_self)[1]).getInt() == 1">,
    "[1] == 1">;
def : Pat<(OpAllAttrConstraint1
            AllAttrOf<[Constraint0, Constraint1]>:$attr),
          (OpAllAttrConstraint2 $attr)>;
```

### 操作区域

操作的区域（region）在 `dag` 类型的 `regions` 中指定，以 `region` 开头：

```tablegen
let regions = (region
  <region-constraint>:$<region-name>,
  ...
);
```

#### 可变数量区域

与用于可变操作数、结果的 `Variadic` 类类似，`VariadicRegion<...>` 可用于区域。可变区域目前只能作为区域列表的最后一项。

### 操作结果

与操作数类似，结果在 `dag` 类型的 `results` 中指定，以 `outs` 开头：

```tablegen
let results = (outs
  <type-constraint>:$<result-name>,
  ...
);
```

#### 可变数量结果

与可变操作数类似，`Variadic<...>` 也可用于结果。同理，同一操作中存在多个可变结果时需使用 `SameVariadicResultSize`。

### 操作后继块

对于终结符（terminator）操作，后继块（successor）在 `dag` 类型的 `successors` 中指定，以 `successor` 开头：

```tablegen
let successors = (successor
  <successor-constraint>:$<successor-name>,
  ...
);
```

#### 可变数量后继块

与用于可变操作数、结果的 `Variadic` 类类似，`VariadicSuccessor<...>` 可用于后继块。可变后继块目前只能作为后继块列表的最后一项。

### 操作特质与约束

特质（trait）是影响操作语法或语义的性质。MLIR C++ 端在 `mlir::OpTrait` 命名空间中定义了各类特质。

操作特质、[接口](../Interfaces.md/#utilizing-the-ods-framework)以及涉及多个操作数/属性/结果的约束，都作为 `Op` 类的第三个模板参数传入。它们都应当继承自 `Trait` 类。详见[约束](#constraints)一节。

### 构建方法

每个操作都会根据参数和返回类型自动生成若干构建器（builder）。例如，给定如下操作定义：

```tablegen
def MyOp : ... {
  let arguments = (ins
    I32:$i32_operand,
    F32:$f32_operand,
    ...,

    I32Attr:$i32_attr,
    F32Attr:$f32_attr,
    ...
    I32Prop:$i32_prop,
    ...
  );

  let results = (outs
    I32:$i32_result,
    F32:$f32_result,
    ...
  );
}
```

将生成以下构建方法：

```cpp
// 所有结果类型/操作数/内联属性/可丢弃属性各使用一个聚合参数。
// `Properties` 是 `MyOp` 的内联属性结构体。
static void build(OpBuilder &odsBuilder, OperationState &odsState,
                  TypeRange resultTypes,
                  ValueRange operands,
                  Properties properties,
                  ArrayRef<NamedAttribute> discardableAttributes = {});

// 所有结果类型/操作数/属性各使用一个聚合参数。
// 固有内联属性与可丢弃属性混合在 `attributes` 字典中。
static void build(OpBuilder &odsBuilder, OperationState &odsState,
                  TypeRange resultTypes,
                  ValueRange operands,
                  ArrayRef<NamedAttribute> attributes);

// 每个结果类型/操作数/属性各占一个独立参数。属性参数为 mlir::Attribute 类型。
static void build(OpBuilder &odsBuilder, OperationState &odsState,
                  Type i32_result, Type f32_result, ...,
                  Value i32_operand, Value f32_operand, ...,
                  IntegerAttr i32_attr, FloatAttr f32_attr, ...,
                  int32_t i32_prop);

// 每个结果类型/操作数/属性各占一个独立参数。属性参数为拆包后的原始值，
// 不再包裹 mlir::Attribute 实例。
// （注意：该构建器并非始终生成，详见下文说明。）
static void build(OpBuilder &odsBuilder, OperationState &odsState,
                  Type i32_result, Type f32_result, ...,
                  Value i32_operand, Value f32_operand, ...,
                  APInt i32_attr, StringRef f32_attr, ...,
                  int32_t i32_prop, ...);

// 操作数/属性各占独立参数，结果类型为聚合形式。
static void build(OpBuilder &odsBuilder, OperationState &odsState,
                  TypeRange resultTypes,
                  Value i32_operand, Value f32_operand, ...,
                  IntegerAttr i32_attr, FloatAttr f32_attr, ...,
                  int32_t i32_prop, ...);

// 所有操作数/属性使用聚合参数。
// 当返回类型可推导时生成。
static void build(OpBuilder &odsBuilder, OperationState &odsState,
                  ValueRange operands,
                  Properties properties,
                  ArrayRef<NamedAttribute> discardableAttributes);

// 所有操作数/属性使用聚合参数。
// 当返回类型可推导时生成，使用传统的合并属性字典。
static void build(OpBuilder &odsBuilder, OperationState &odsState,
                  ValueRange operands, ArrayRef<NamedAttribute> attributes);

// （以及根据具体操作定义的自定义构建器。）
```

前两种形式提供了基础统一性，使得无论具体操作是什么，都能用同一种形式创建操作。这对于实现声明式模式重写尤为重要。

第三、四种形式适合在手写代码中使用，签名能提供更好的类型保证。

当操作的任意属性满足 `Attr.returnType` 与 `Attr.storageType` 不同，且我们知道如何从拆包值构建属性（即定义了 `Attr.constBuilderCall`）时，会生成第四种形式。

此外，对于第三种形式，如果 `arguments` 列表中靠后的属性带有默认值，声明中会自动带上默认值。目前支持 `BoolAttr`、`StrAttr`、`EnumAttr`，未来可扩展更多类型。因此，如有可能，应将带默认值的属性放在 `arguments` 列表末尾以利用这一特性（该行为本质上源于 C++ 函数参数默认值的位置限制）。否则第三种构建器依然会生成，但列表中位置靠后的非末尾属性不会在签名中附带默认值。

满足以下条件时，ODS 会生成无需显式指定返回类型的构建器：

*   操作实现了 `InferTypeOpInterface` 接口；
*   所有返回类型要么是可构建类型，要么与某个操作数类型一致（例如操作数与结果间的 `AllTypesMatch` 约束）；

根据具体操作不同，还可能存在其他构建器；完整列表请参考[生成的 C++ 文件](#run-mlir-tblgen-to-see-the-generated-content)。

#### 自定义构建方法

如果上述形式仍不能满足需求，可在 `builders` 字段中定义额外的便捷构建方法，如下所示：

```tablegen
def MyOp : Op<"my_op", []> {
  let arguments = (ins F32Attr:$attr);

  let builders = [
    OpBuilder<(ins "float":$val)>
  ];
}
```

`builders` 字段是自定义构建器的列表，会被添加到 Op 类中。本例中我们提供了一个便捷构建器，接受浮点数值而非属性。`ins` 前缀在 ODS 中许多函数声明里通用，它使用 TableGen 的 [`dag`](#tablegen-syntax) 结构，后面跟随逗号分隔的类型（带引号字符串）和以 `$` 开头的参数名。这会生成如下构建器声明：

```cpp
class MyOp : /*...*/ {
  /*...*/
  static void build(::mlir::OpBuilder &builder, ::mlir::OperationState &state,
                    float val);
};
```

注意方法会多出两个前置参数，它们用于构建操作。具体而言，方法必须向 `state` 中填充待构建操作的属性、操作数、区域和结果类型。`builder` 可用于构造属于该 Op 的 IR 对象，例如类型或嵌套操作。由于类型和名称会原样生成到 C++ 代码中，它们必须是合法的 C++ 类型（处于操作所在命名空间内）和标识符（例如 `class` 不是合法标识符）。

构建器的实现可直接写在 ODS 中，使用 TableGen 代码块：

```tablegen
def MyOp : Op<"my_op", []> {
  let arguments = (ins F32Attr:$attr);

  let builders = [
    OpBuilder<(ins "float":$val), [{
      $_state.addAttribute("attr", $_builder.getF32FloatAttr(val));
    }]>
  ];
}
```

`builder` 和 `state` 参数对应特殊变量 `$_builder` 和 `$_state`。`ins` 部分列出的命名参数可直接使用，例如 `val`。构建器体在生成时会替换特殊变量，其余部分必须是合法 C++ 代码。虽然代码长度没有限制，但建议仅在 ODS 中内联定义简短构建器，将较长的构建器实现放在 C++ 文件中。

最后，如果某些参数需要默认值，可用 `CArg` 包裹类型和默认值：

```tablegen
def MyOp : Op<"my_op", []> {
  let arguments = (ins F32Attr:$attr);

  let builders = [
    OpBuilder<(ins CArg<"float", "0.5f">:$val), [{
      $_state.addAttribute("attr", $_builder.getF32FloatAttr(val));
    }]>
  ];
}
```

生成的代码会在声明中使用默认值，定义中则不包含，这符合 C++ 规范。

```cpp
/// 头文件
class MyOp : /*...*/ {
  /*...*/
  static void build(::mlir::OpBuilder &builder, ::mlir::OperationState &state,
                    float val = 0.5f);
};

/// 源文件
MyOp::build(::mlir::OpBuilder &builder, ::mlir::OperationState &state,
            float val) {
  state.addAttribute("attr", builder.getF32FloatAttr(val));
}
```

### 自定义解析与打印方法

用于解析和打印操作自定义汇编形式的函数。

### 自定义验证代码

系统会自动为操作各实体上声明的[约束](#constraints)生成验证代码。如需执行**额外**验证，可使用：

```tablegen
let hasVerifier = 1;
let hasRegionVerifier = 1;
```

这会在操作类上生成 `LogicalResult verify()` / `LogicalResult verifyRegions()` 方法声明，可由用户实现任意附加验证约束。
对于需要访问嵌套操作的验证，应使用 `hasRegionVerifier`，以确保不会访问到非法的操作。除此之外的其他验证可通过 `hasVerifier` 实现。验证方法的执行顺序见下一节。

#### 验证执行顺序

操作的验证分为多个步骤：

1.  `StructuralOpTrait`（结构性特质）最先验证，它们可独立运行。
2.  由 ODS 构建的 `verifyInvariants`，验证类型、属性等内容。
3.  其他标记了 `verifyTrait` 或 `verifyWithRegions=0` 的特质/接口。
4.  操作中定义、标记 `hasVerifier=1` 的自定义验证器。

如果操作包含区域，则可能存在第二阶段验证：

1.  标记了 `verifyRegionTrait` 或 `verifyWithRegions=1` 的特质/接口。这意味着验证器需要访问其区域内的操作。
2.  操作中定义、标记 `hasRegionVerifier=1` 的自定义验证器。

注意第二阶段会在区域内的操作完成验证后执行。靠后的验证器可以依赖前置验证器已确认的不变量，无需重复验证。

#### 自定义验证器中的诊断输出

自定义验证器应避免使用自定义操作打印机打印操作，因为这要求被打印的操作（有时还包括其父操作）先通过验证。特别地，输出诊断信息时应使用 `Error` 严重级别（默认以通用形式打印操作），避免使用更低的严重级别（`Note`、`Remark`、`Warning`）。

### 声明式汇编格式

操作的自定义汇编形式可以通过声明式字符串指定，该字符串与操作的操作数、属性等一一对应，还可表达构建操作所需的附加信息：

```tablegen
def CallOp : Std_Op<"call", ...> {
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$args);
  let results = (outs Variadic<AnyType>);

  let assemblyFormat = [{
    $callee `(` $args `)` attr-dict `:` functional-type($args, results)
  }];
}
```

格式由三部分组成：

#### 指令（Directive）

指令是一类内置函数，可携带可选参数。可用指令如下：

*   `attr-dict`
    -   表示操作的属性字典。
    -   格式中未在其他位置使用的固有属性会作为属性字典的一部分打印，除非存在 `prop-dict`。
    -   可丢弃属性始终包含在 `attr-dict` 中。

*   `attr-dict-with-keyword`
    -   表示操作的属性字典，但会在字典前加上 `attributes` 关键字。

*   `prop-dict`
    -   表示转换为字典形式的操作内联属性。
    -   格式中未在其他位置使用的内联属性或固有属性，会作为该字典的一部分被解析和打印。
    -   若存在该指令，`attr-dict` 将不包含任何固有属性。

*   `custom < UserDirective > ( Params )`
    -   表示由用户在 C++ 中实现的自定义指令。
    -   详见下文[自定义指令](#custom-directives)。

*   `functional-type ( inputs , outputs )`
    -   将 `inputs` 和 `outputs` 参数格式化为[函数类型](../Dialects/Builtin.md/#functiontype)。
    -   `inputs` 和 `outputs` 的约束与 `type` 指令的输入约束一致。

*   ``oilist ( `keyword` elements | `otherKeyword` elements ...)``
    -   表示可选的、顺序无关的子句列表。每个子句有关键字和对应的汇编格式。
    -   每个子句可出现 0 或 1 次（顺序任意）。
    -   子句元素中只能使用字面量、类型和变量。
    -   所有变量必须是可选或可变的。

*   `operands`
    -   表示操作的全部操作数。

*   `ref ( input )`
    -   表示对一个已解析的变量或指令的引用，可作为 `custom` 指令的参数。
    -   用于将已解析的实体传递给自定义指令。
    -   输入可以是除 `functional-type` 和 `custom` 之外的任意指令或变量。

*   `regions`
    -   表示操作的全部区域。

*   `results`
    -   表示操作的全部结果。

*   `successors`
    -   表示操作的全部后继块。

*   `type ( input )`
    -   表示给定输入的类型。
    -   `input` 必须是操作数或结果[变量](#variables)、`operands` 指令或 `results` 指令。

*   `qualified ( type_or_attribute )`
    -   包裹 `type` 指令或属性参数。
    -   用于强制打印类型或属性时带上其方言和助记符前缀。例如 `vector.multi_reduction` 操作有一个 `kind` 属性，默认声明式汇编会打印为 `vector.multi_reduction <minf>, ...`；而在声明式汇编格式中使用 `qualified($kind)` 则会打印为 `vector.multi_reduction #vector.kind<minf>, ...`。

#### 字面量（Literal）

字面量是用反引号 `` ` `` 包裹的关键字或标点符号。

合法的标点符号包括：
`:`, `,`, `=`, `<`, `>`, `(`, `)`, `{`, `}`, `[`, `]`, `->`, `?`, `+`, `*`

合法的空白字面量：
`\n`, ` `

`\n` 字面量会输出换行，并缩进至操作起始位置。示例：

```tablegen
let assemblyFormat = [{
  `{` `\n` ` ` ` ` `this_is_on_a_newline` `\n` `}` attr-dict
}];
```

```mlir
%results = my.operation {
  this_is_on_a_newline
}
```

空字面量 `` `` `` 可用于移除某些字面量元素（如 `)`/`]` 等）后隐式插入的空格。例如单独写 `` `]` `` 可能输出 `] `（若不是最后一个元素），写 `` `]` `` `` `` 则会去掉尾部空格。

#### 变量（Variable）

变量是在操作自身上注册的实体，即参数（属性或操作数）、区域、结果、后继块等。在上述 `CallOp` 示例中，变量为 `$callee` 和 `$args`。

属性变量会按其值类型打印，但若该值类型是可构建的，则会省略类型本身。

#### 自定义指令

声明式汇编格式能够覆盖大多数操作格式化的常见场景。对于那些需要或希望以声明式语法不支持的形式定义操作部分内容的场景，可以使用自定义指令。自定义指令本质上允许用户在声明式格式的框架下，使用 C++ 实现局部的打印与解析逻辑。

自定义指令的语法：
```
custom-directive ::= `custom` `<` UserDirective `>` `(` Params `)`
```

自定义指令包含两部分：`UserDirective`（用户指令名）和 `Params`（参数）。
生成格式对应的 C++ 代码时，自定义指令会转化为对 `print*` 和 `parse*` 方法的调用。`UserDirective` 作为这两个方法的后缀，例如 `custom<MyDirective>(...)` 会分别在解析器和打印机中调用 `parseMyDirective` 和 `printMyDirective`。

`Params` 可以是变量（属性、操作数、后继块等）、类型指令、`attr-dict` 以及 C++ 代码字符串的任意组合。类型指令必须引用某个变量，但该变量无需同时作为自定义指令的参数。

`parse<UserDirective>` 方法的参数依次为：指向 `OpAsmParser` 的引用（`OpAsmParser &`），以及与格式中参数一一对应的输出参数。声明式参数到 `parse` 方法参数的映射如下：

*   属性变量
    -   单值：`<Attribute-Storage-Type>(如 Attribute) &`
    -   可选：`<Attribute-Storage-Type>(如 Attribute) &`
*   操作数变量
    -   单值：`OpAsmParser::UnresolvedOperand &`
    -   可选：`Optional<OpAsmParser::UnresolvedOperand> &`
    -   可变：`SmallVectorImpl<OpAsmParser::UnresolvedOperand> &`
    -   嵌套可变：`SmallVectorImpl<SmallVector<OpAsmParser::UnresolvedOperand>> &`
*   `ref` 指令
    -   引用指令按其输入实体的对应类型传递给解析器，例如单个区域以 `Region &` 传递。
*   区域变量
    -   单值：`Region &`
    -   可变：`SmallVectorImpl<std::unique_ptr<Region>> &`
*   后继块变量
    -   单值：`Block *&`
    -   可变：`SmallVectorImpl<Block *> &`
*   类型指令
    -   单值：`Type &`
    -   可选：`Type &`
    -   可变：`SmallVectorImpl<Type> &`
    -   嵌套可变：`SmallVectorImpl<SmallVector<Type>> &`
*   `attr-dict` 指令：`NamedAttrList &`
*   `prop-dict` 指令：`OperationState &`

当变量为可选时，仅当变量存在时才赋值，否则保持 `None` 或空值。

`print<UserDirective>` 方法的参数依次为：指向 `OpAsmPrinter` 的引用（`OpAsmPrinter &`）、操作对象（例如 `FooOp op`，也可写为 `Operation *op`），以及与格式参数对应的输出参数。声明式参数到 `print` 方法参数的映射如下：

*   属性变量
    -   单值：`<Attribute-Storage-Type>(如 Attribute)`
    -   可选：`<Attribute-Storage-Type>(如 Attribute)`
*   操作数变量
    -   单值：`Value`
    -   可选：`Value`
    -   可变：`OperandRange`
    -   嵌套可变：`OperandRangeRange`
*   `ref` 指令
    -   引用指令按其输入实体的对应类型传递给打印机，例如单个区域以 `Region &` 传递。
*   区域变量
    -   单值：`Region &`
    -   可变：`MutableArrayRef<Region>`
*   后继块变量
    -   单值：`Block *`
    -   可变：`SuccessorRange`
*   类型指令
    -   单值：`Type`
    -   可选：`Type`
    -   可变：`TypeRange`
    -   嵌套可变：`TypeRangeRange`
*   `attr-dict` 指令：`DictionaryAttr`
*   `prop-dict` 指令：`FooOp::Properties`

当变量为可选时，传入的值可能为空。
在自定义指令参数中使用 `ref` 引用变量时，以值传递。绑定变量在 `print<UserDirective>` 中按值传递，在 `parse<UserDirective>` 中则与打印机端一致。

自定义指令可接受 C++ 代码字符串作为参数。代码会被原样粘贴到自定义解析与打印函数的调用中，并替换 `$_builder` 和 `$_ctxt` 占位符。字符串字面量可用于对自定义指令做参数化。

#### 可选组

在某些场景下，操作可能包含“可选”信息，例如属性或空的可变操作数集合。此时可将一段汇编格式标记为 `optional`，由信息的存在与否控制是否显示。可选组的定义如下：

```
optional-group: `(` then-elements `)` (`:` `(` else-elements `)`)? `?`
```

可选组的元素需满足以下要求：

*   `then-elements` 的第一个元素必须是属性、字面量、操作数、内联属性或区域。
    -   这是因为首元素必须支持可选解析。
    -   若使用内联属性，则必须定义 `optionalParser` 且具有默认值。
*   `then-elements` 或 `else-elements` 中必须恰好有一个参数变量或类型指令被标记为组的**锚点（anchor）**。
    -   锚点是决定该组是否打印/解析的核心元素。
    -   元素通过尾部的 `^` 标记为锚点。
    -   第一个元素不要求是组的锚点。
    -   当非可变区域作为锚点时，打印时的判定依据是区域是否为空。
*   组内仅允许字面量、变量、自定义指令和类型指令。
    -   可使用任意属性变量，但只有可选或带默认值的属性可作为锚点。带默认值的锚点，当值不等于默认值时视为存在。
    -   仅可变或可选的结果、操作数参数可用。
    -   所有区域变量都可使用。使用非变长区域时，若组不出现则区域为空。

以 `func.return` 为例，它有可变数量的操作数：

```tablegen
def ReturnOp : ... {
  let arguments = (ins Variadic<AnyType>:$operands);

  // 仅当操作数非零时才打印操作数与类型
  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}
```

##### 单元属性

在 MLIR 中，[`unit` 属性](../Dialects/Builtin.md/#unitattr) 的特殊之处在于它只有一种可能的值，其语义由“是否存在”体现。当单元属性作为可选组的锚点且不是组的第一个元素时，单元属性的存在与否可直接与可选组的显隐对应。因此这种情况下，单元属性本身不会被打印或出现在输出中，而是通过可选组的存在自动推断。

例如以下操作：

```tablegen
def FooOp : ... {
  let arguments = (ins UnitAttr:$is_read_only);

  let assemblyFormat = "attr-dict (`is_read_only` $is_read_only^)?";
}
```

格式化效果如下：

```mlir
// 单元属性存在时：
foo.op is_read_only

// 单元属性不存在时：
foo.op
```

`UnitProp`（单元内联属性）遵循相同逻辑。

##### 可选 else 分组

可选组还支持“else”分支元素：当可选组的锚点元素**不存在**时，解析/打印 else 分支的内容。与主分支不同，else 分支对首元素无限制，且其中任何元素都不能作为锚点。示例：

```tablegen
def FooOp : ... {
  let arguments = (ins UnitAttr:$foo);

  let assemblyFormat = "attr-dict (`foo_is_present` $foo^):(`foo_is_absent`)?";
}
```

格式化效果如下：

```mlir
// `foo` 属性存在时：
foo.op foo_is_present

// `foo` 属性不存在时：
foo.op foo_is_absent
```

#### 格式要求

格式规范必须遵守以下规则：

1.  输出与操作名永远不会显示，因为它们是固定且不可修改的。
1.  操作的所有操作数必须出现在格式中，可逐个列出或通过 `operands` 指令统一表示。
1.  操作的所有区域必须出现在格式中，可逐个列出或通过 `regions` 指令统一表示。
1.  操作的所有后继块必须出现在格式中，可逐个列出或通过 `successors` 指令统一表示。
1.  所有操作数与结果的类型必须通过各类 `type` 指令出现在格式中，可逐个列出或通过 `operands`/`results` 指令统一表示。
1.  除非所有非属性内联属性都出现在格式中，否则必须出现 `prop-dict` 指令。
1.  `attr-dict` 指令必须始终存在。
1.  不得包含重叠信息，例如多次出现 `attr-dict`、类型、操作数等。
    -   注意 `attr-dict` 与单独列出的属性并不重叠。单独列出的属性在打印属性字典时会被自动省略。

##### 类型推导

格式的一项要求是操作数与结果的类型必须始终出现。但在某些场景下，变量的类型可通过类型约束或其他可用信息推导出来，此时该变量的类型可在格式中省略。

*   **可构建类型**

某些类型约束只有一种表示形式，因此可以直接构建；例如 `I32` 或 `Index` 类型。ODS 中的类型可通过设置 `builderCall` 字段或继承 `BuildableType` 类，将自身标记为可构建。

*   **特质相等约束**

许多操作在特质中注册了已知的类型相等约束；例如 `select` 操作的真值、假值与结果通常类型相同。汇编格式可检查这些相等约束来推断缺失变量的类型。目前支持的特质包括：`AllTypesMatch`、`TypesMatchWith`、`SameTypeOperands` 和 `SameOperandsAndResultType`。

*   **InferTypeOpInterface**

实现了 `InferTypeOpInterface` 的操作可在汇编格式中省略结果类型，因为结果类型可从操作数推导得出。

### `hasCanonicalizer`

该布尔字段表示是否为该操作定义了规范化（canonicalization）模式。若值为 `1`，则应当定义 `::getCanonicalizationPatterns()`。

### `hasCanonicalizeMethod`

该布尔字段设为 `true` 时，表示操作实现了 `canonicalize` 方法，用于简单的“匹配并重写”式规范化模式。若 `hasCanonicalizer` 为 0，则会自动生成 `::getCanonicalizationPatterns()` 的实现来调用该函数。

### `hasFolder`

该布尔字段表示是否为该操作定义了通用折叠（fold）规则。若值为 `1`，则应当定义 `::fold()`。

### 额外声明

表驱动操作定义的目标之一，是尽可能自动生成每个操作所需的逻辑与方法。但总会存在一些长尾场景无法覆盖。对于这类情况，可使用 `extraClassDeclaration`。其中的代码会被原样复制到生成的 C++ 操作类中。

注意 `extraClassDeclaration` 是面向高级用户的长尾机制；对于尚未实现但具有普遍适用性的场景，更建议改进基础设施。

### 额外定义

在 TableGen 中定义会被大量不同操作继承的基操作类时，用户可能希望提供工具函数与接口函数的通用实现。但这些实现往往不适合放在 `extraClassDeclaration` 中（后者是追加到操作 C++ 类声明内）。此时可使用 `extraClassDefinition`，其中的代码会被添加到生成的源文件中，位于操作的 C++ 命名空间内。占位符 `$cppClass` 会被替换为操作的 C++ 类名。

### 生成的 C++ 代码

[`OpDefinitionsGen`][OpDefinitionsGen] 处理操作定义说明文件后，会生成两份 C++ 代码：一份是声明，一份是实现。前者通过命令行选项 `-gen-op-decls` 生成，后者通过 `-gen-op-defs` 生成。

实现文件包含所有操作方法的定义，可通过定义 `GET_OP_CLASSES` 来启用包含。对每个操作，OpDefinitionsGen 会生成一个操作类和一个[操作数适配器](#operand-adaptors)类。此外，文件中还包含所有已定义操作的逗号分隔列表，可通过定义 `GET_OP_LIST` 来启用包含。

#### 类名与命名空间

每个操作生成的 C++ 类名，是去掉方言前缀后的 TableGen `def` 符号名。第一个 `_` 作为分隔符。例如 `def TF_AddOp` 对应的 C++ 类名为 `AddOp`。去掉 `TF` 前缀是因为它仅用于区分操作的作用域；其他方言也可以定义自己的 `AddOp`。

生成的 C++ 类所属的命名空间来自方言的 `cppNamespace` 字段。例如，若方言的 `cppNamespace` 为 `A::B`，则该方言的操作会被置于 `namespace A { namespace B { ... } }` 中。若方言未指定 `cppNamespace`，则使用方言名作为命名空间。

这意味着生成的 C++ 类的限定名，不一定与[操作名称](#operation-name)中定义的操作名完全一致。这样设计是为了支持灵活的命名方式，满足代码风格要求。

#### 操作数适配器

每个操作都会自动生成一个**操作数适配器（operand adaptor）**。该类解决了无需“魔法”常量即可访问 `Value` 列表中操作数的问题。操作数适配器接收一个 `Value` 数组引用，并提供与操作类同名的方法来访问它们。例如，对于二元算术操作，可提供 `.lhs()` 访问第一个操作数，`.rhs()` 访问第二个操作数。

操作数适配器类与操作类位于同一命名空间，名称为操作名加 `Adaptor`，同时在操作类内部有一个 `Adaptor` 别名。

操作数适配器可用于同时处理操作的函数模板中：

```cpp
template <typename BinaryOpTy>
std::pair<Value, Value> zip(BinaryOpTy &&op) {
  return std::make_pair(op.lhs(), op.rhs());;
}

void process(AddOp op, ArrayRef<Value> newOperands) {
  zip(op);
  zip(Adaptor<AddOp>(newOperands));
  /*...*/
}
```

#### 分片操作定义

包含大量操作的大方言可能面临生成的操作定义 C++ 编译时间过长的问题（编译单元过大）。`mlir-tblgen` 提供了分片（shard）能力：在 `-gen-op-defs` 和 `-gen-op-decls` 时传入 `-op-shard-count`，可将操作定义平均拆分。工具会生成单一的包含文件，其中的定义按 `GET_OP_DEFS_${N}` 划分，`${N}` 是分片编号。每个分片可单独编译，只需在方言库中添加类似如下文件：

```cpp
#include "mlir/IR/Operation.h"
// 添加其他所需头文件

// 生成的操作定义共享的工具函数：自定义指令解析器、打印机等
#include "OpUtils.h"

#define GET_OP_DEFS_0
#include "MyDialectOps.cpp.inc"
```

注意：这需要重构方言库中的共享工具函数，使其能被多个编译单元共享。也就是说，不应在同一源文件中定义 `static` 方法，而应在共享头文件中声明，并在独立源文件中定义。

操作注册钩子也会被分片，因为模板实例化可能耗费大量编译时间。操作应按如下方式在方言中注册：

```cpp
void MyDialect::initialize() {
  registerMyDialectOperations(this);
}
```

CMake 和 Bazel 中都提供了相应函数来简化方言分片。
假设已将操作工具函数整理到独立头文件中，定义一个如下的源文件（不带 `#define`）：

```cpp
// MyDialectOps.cpp
#include "mlir/IR/Operation.h"

#include "OpUtils.h"

#include "MyDialectOps.cpp.inc"
```

在 CMake 中，移除手动的 `mlir_tablegen` 调用，替换为：

```cmake
set(LLVM_TARGET_DEFINITIONS MyDialectOps.td)
add_sharded_ops(MyDialectOps 8) # 将操作定义拆分为 8 片

add_mlir_library(MyDialect
  MyDialect.cpp
  MyDialectOpDefs.cpp
  ${SHARDED_SRCS}

  DEPENDS
  MLIRTestOpsShardGen
)
```

这会自动复制 `MyDialectOps.cpp` 源文件，并按分片数量添加对应的 `#define`。

建议将所有外联的操作成员函数（如验证器）定义在单独的源文件中。本例中该文件名为 `MyDialectOpDefs.cpp`。

在 Bazel 中，移除 `-gen-op-defs` 和 `-gen-op-decls` 调用，改为：

```bazel
gentbl_sharded_ops(
    name = "MyDialectOpSrcs",
    hdr_out = "MyDialectOps.h.inc",
    shard_count = 8,
    sharder = "//mlir:mlir-src-sharder",
    src_file = "MyDialectOps.cpp",
    src_out = "MyDialectOps.cpp.inc",
    tblgen = "//mlir:mlir-tblgen",
    td_file = "MyDialectOps.td",
    deps = [":MyDialectOpsTdFiles"],
)

cc_library(
    name = "MyDialect",
    srcs = glob(["MyDialect/*.cpp"]) + [":MyDialectOpSrcs"]
)
```

## 约束

约束（constraint）是表驱动操作定义的核心概念：操作验证与图操作匹配都以满足约束为基础。因此，操作定义和重写规则的编写都大量涉及约束的书写。
[`OpBase.td`][OpBase] 中的 `Constraint` 类是所有约束的公共基类。

操作的约束覆盖范围不同：
*   仅涉及单个属性（例如是大于 5 的 32 位整数）；
*   涉及多个操作数与结果（例如第一个结果的形状必须与第一个操作数相同）；
*   是操作本身固有的性质（例如无副作用）。

它们分别称为：单实体约束、多实体约束和特质。

### 单实体约束

作用于单个操作数、属性或结果的约束，在实体声明处指定，详见[操作参数](#operation-arguments)和[操作结果](#operation-results)。

为了便于描述常见类型的约束，系统提供了一组 `TypeConstraint`，即 `Type` 子类层级。包括表示浮点类型约束的 `F32`、表示浮点张量约束的 `TensorOf<[F32]>` 等等。

类似地，也提供了一组 `AttrConstraint` 来描述常见属性类型的约束，即 `Attr` 子类层级。包括表示浮点属性约束的 `F32Attr`、表示浮点数组属性约束的 `F32ArrayAttr` 等等。

### 多实体约束

涉及多个操作数/属性/结果的约束在操作中很常见，例如操作数与结果之间的元素类型、形状关系。这类约束应作为 `Op` 类的模板参数指定，详见[操作特质与约束](#operation-traits-and-constraints)。

多实体约束在 [`OpBase.td`][OpBase] 中建模为 `PredOpTrait`（`Trait` 的子类）。系统提供了大量约束原语以方便编写，完整列表参见 [`OpBase.td`][OpBase]。

### 特质

特质是操作固有的性质，例如是否有副作用、是否满足交换律、是否为终结符等。这类约束应作为 `Op` 类的模板参数指定，详见[操作特质与约束](#operation-traits-and-constraints)。

特质在 [`OpBase.td`][OpBase] 中建模为 `NativeTrait`（`Trait` 的子类）。它们有对应的 C++ 实现，最终会被翻译为相应的 `mlir::OpTrait` 类。

### 如何定义新约束

编写约束需要提供谓词（predicate）并赋予描述性名称。谓词由 `Pred` 类建模，是组合约束的基础。约束的谓词通常以嵌套方式构建，使用两类谓词：

1.  `CPred`：基础的叶子谓词。
2.  复合谓词：通过谓词组合子（合取 `And`、析取 `Or`、否定 `Neg`、替换 `SubstLeaves`、拼接 `Concat`）由子谓词组合而成。

`CPred` 是组合更复杂谓词的基础。从 TableGen 的角度看，它是“原子”谓词；同时也是 TableGen 与 C++ 之间的“接口”。其内部是 C++ 代码，会被当作带特殊占位符的不透明字符串处理，在展开时替换。

可以在 `CPred` 中放入任意返回布尔值的 C++ 代码，包括表达式求值、函数调用、类方法调用等。

为了便于与 C++ 环境交互，系统提供了几个特殊占位符，用于引用谓词所在上下文中的实体。它们充当与外部环境的“挂钩”，包括 `$_builder`、`$_op` 和 `$_self`：

*   `$_builder` 会被替换为一个 `mlir::Builder` 实例，用于访问常用构建方法。
*   `$_op` 会被替换为当前操作，用于访问当前操作的信息。
*   `$_self` 会被替换为该谓词所附着的实体。例如 `BoolAttr` 是一个属性约束，内部包装了 `CPred<"isa<BoolAttr>($_self)">`。那么对于 `BoolAttr:$attr`，`$_self` 会被替换为 `$attr`。
    对于类型约束稍有不同：为了让类型定义上的约束更易读，并且能直接将类型约束附加到操作数/结果上，`$_self` 会被替换为操作数/结果的类型。例如 `F32:$operand` 中的 `$_self` 会展开为 `operand(...).getType()`。

TODO：重新考虑特殊占位符的前缀符号。最终希望支持引用操作数/结果的 `$-name` 形式，而这类名称可能以下划线开头。

例如，要表达属性 `attr` 是一个 `IntegerAttr`，在 C++ 中可直接写 `isa<IntegerAttr>(attr)`。包装为 `CPred` 就是 `isa<IntegerAttr>($_self)`，其中 `$_self` 是展开时会被替换为当前属性 `attr` 的特殊占位符。

对于更复杂的谓词，可以用单个 `CPred` 包裹，也可以用谓词组合子拼接。例如，要约束属性是 32 位或 64 位整数，可写为：

```tablegen
And<[
  CPred<"$isa<IntegerAttr>(_self)()">,
  Or<[
    CPred<"cast<IntegerAttr>($_self).getType().isInteger(32)">,
    CPred<"cast<IntegerAttr>($_self).getType().isInteger(64)">
  ]>
]>
```

（注：以上仅为示例，演示如何使用 `CPred` 和谓词组合子编写复杂谓词。对于整型属性，[`OpBase.td`][OpBase] 中已定义 `I32Attr` 和 `I64Attr`，实际可直接写为 `Or<[I32Attr.predicate, I64Attr.predicate]>`。）

TODO：构建可复用的基础约束库

如果谓词过于复杂，难以用 `CPred` 加组合子表达，也可以写成普通 C++ 函数，再通过 `CPred` “调用”该函数。例如，要验证属性 `attr` 满足某种性质，可先写 C++ 函数：

```cpp
bool HasSomeProperty(Attribute attr) { ... }
```

然后定义操作：

```tablegen
def HasSomeProperty : AttrConstraint<CPred<"HasSomeProperty($_self)">,
                                     "has some property">;

def MyOp : Op<...> {
  let arguments = (ins
    ...
    HasSomeProperty:$attr
  );
}
```

至于应当用单个 `CPred` 包裹整个表达式、用多个 `CPred` 加组合子，还是用单个 `CPred` 调用函数，并没有绝对的标准。
使用 `CPred` 加组合子的方式更理想，因为它能将更多信息暴露在操作定义规范中（而非隐藏在 C++ 函数背后），从而潜在地支持更多自动生成场景。但这需要完善的通用谓词库作为基础，以避免重复，目前相关工作正在进行中。

## 属性定义

属性（attribute）是操作的编译期已知常量。

ODS 为 C++ 属性类提供了 TableGen 包装。MLIR 核心 IR 库中定义了若干通用 C++ [属性类][AttrClasses]，开发者也可自由定义方言特有的属性类。ODS 允许在 TableGen 中使用这些属性来定义操作，并可附加更细粒度的约束。例如 `StrAttr` 直接对应 `StringAttr`；`F32Attr`/`F64Attr` 则要求 `FloatAttr` 必须是指定位宽的浮点值。

ODS 属性包含：存储类型（对应背后实际存储属性的 `mlir::Attribute`）、返回类型（对应生成的辅助访问器的 C++ 返回类型），以及在内部存储与辅助方法之间转换的方法。

### 属性装饰器

有几种重要的属性适配器/装饰器/修饰符，可用于 ODS 属性，描述可选性、默认值等通用附加性质：

*   `DefaultValuedAttr`：指定属性的[默认值](#attributes-with-default-values)。
*   `OptionalAttr`：将属性标记为[可选](#optional-attributes)。
*   `ConfinedAttr`：为属性附加[进一步约束](#confining-attributes)。
*   `AllAttrOf`：为属性附加[多重约束](#combining-constraints)。

## 枚举定义

MLIR 能够生成 C++ 枚举，包括从列表中取值的普通枚举，以及可组合标志位的位枚举，分别通过 `IntEnum` 和 `BitEnum` 类实现。

所有 `IntEnum` 和 `BitEnum` 类都要求通过 `EnumCase` 或 `BitEnumCase` 子类完整声明所有合法取值。基于此，ODS 能生成额外的验证逻辑，确保仅接受合法枚举值。

为了便于 TableGen 枚举与包装它们的属性/内联属性交互，以及在 C++ 中更易用，[`EnumsGen`][EnumsGen] TableGen 后端可生成若干通用工具：C++ 枚举类、针对该枚举类的 `llvm::DenseMapInfo`、字符串互转函数等。该功能通过 `mlir-tblgen` 的 `-gen-enum-decls` 和 `-gen-enum-defs` 命令行选项控制。

例如，给定如下 `EnumAttr` 定义：

```tablegen
def Case15: I32EnumCase<"Case15", 15>;
def Case20: I32EnumCase<"Case20", 20>;

def MyIntEnum: I32Enum<"MyIntEnum", "An example int enum",
                           [Case15, Case20]> {
  let cppNamespace = "Outer::Inner";
  let stringToSymbolFnName = "ConvertToEnum";
  let symbolToStringFnName = "ConvertToString";
}
```

通过 `mlir-tblgen -gen-enum-decls` 将生成：

```cpp
namespace Outer {
namespace Inner {
// An example int enum
enum class MyIntEnum : uint32_t {
  Case15 = 15,
  Case20 = 20,
};

std::optional<MyIntEnum> symbolizeMyIntEnum(uint32_t);
llvm::StringRef ConvertToString(MyIntEnum);
std::optional<MyIntEnum> ConvertToEnum(llvm::StringRef);
inline constexpr unsigned getMaxEnumValForMyIntEnum() {
  return 20;
}

} // namespace Inner
} // namespace Outer

namespace llvm {
template<> struct DenseMapInfo<Outer::Inner::MyIntEnum> {
  using StorageInfo = llvm::DenseMapInfo<uint32_t>;

  static inline Outer::Inner::MyIntEnum getEmptyKey() {
    return static_cast<Outer::Inner::MyIntEnum>(StorageInfo::getEmptyKey());
  }

  static inline Outer::Inner::MyIntEnum getTombstoneKey() {
    return static_cast<Outer::Inner::MyIntEnum>(StorageInfo::getTombstoneKey());
  }

  static unsigned getHashValue(const Outer::Inner::MyIntEnum &val) {
    return StorageInfo::getHashValue(static_cast<uint32_t>(val));
  }

  static bool isEqual(const Outer::Inner::MyIntEnum &lhs, const Outer::Inner::MyIntEnum &rhs) {
    return lhs == rhs;
  }
};
}
```

通过 `mlir-tblgen -gen-enum-defs` 将生成：

```cpp
namespace Outer {
namespace Inner {
llvm::StringRef ConvertToString(MyIntEnum val) {
  switch (val) {
    case MyIntEnum::Case15: return "Case15";
    case MyIntEnum::Case20: return "Case20";
  }
  return "";
}

std::optional<MyIntEnum> ConvertToEnum(llvm::StringRef str) {
  return llvm::StringSwitch<std::optional<MyIntEnum>>(str)
      .Case("Case15", MyIntEnum::Case15)
      .Case("Case20", MyIntEnum::Case20)
      .Default(std::nullopt);
}
std::optional<MyIntEnum> symbolizeMyIntEnum(uint32_t value) {
  switch (value) {
  case 15: return MyIntEnum::Case15;
  case 20: return MyIntEnum::Case20;
  default: return std::nullopt;
  }
}

} // namespace Inner
} // namespace Outer
```

类似地，对于如下 `BitEnumAttr` 定义：

```tablegen
def None: I32BitEnumCaseNone<"None">;
def Bit0: I32BitEnumCaseBit<"Bit0", 0, "tagged">;
def Bit1: I32BitEnumCaseBit<"Bit1", 1>;
def Bit2: I32BitEnumCaseBit<"Bit2", 2>;
def Bit3: I32BitEnumCaseBit<"Bit3", 3>;

def MyBitEnum: I32BitEnum<"MyBitEnum", "An example bit enum",
                           [None, Bit0, Bit1, Bit2, Bit3]> {
  // 注：这是默认值，列出仅作示例
  let separator = "|";
}
```

生成结果如下：

```cpp
// An example bit enum
enum class MyBitEnum : uint32_t {
  None = 0,
  Bit0 = 1,
  Bit1 = 2,
  Bit2 = 4,
  Bit3 = 8,
};

std::optional<MyBitEnum> symbolizeMyBitEnum(uint32_t);
std::string stringifyMyBitEnum(MyBitEnum);
std::optional<MyBitEnum> symbolizeMyBitEnum(llvm::StringRef);

inline constexpr MyBitEnum operator|(MyBitEnum a, MyBitEnum b) {
  return static_cast<MyBitEnum>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline constexpr MyBitEnum operator&(MyBitEnum a, MyBitEnum b) {
  return static_cast<MyBitEnum>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}
inline constexpr MyBitEnum operator^(MyBitEnum a, MyBitEnum b) {
  return static_cast<MyBitEnum>(static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b));
}
inline constexpr MyBitEnum &operator|=(MyBitEnum &a, MyBitEnum b) {
  return a = a | b;
}
inline constexpr MyBitEnum &operator&=(MyBitEnum &a, MyBitEnum b) {
  return a = a & b;
}
inline constexpr MyBitEnum &operator^=(MyBitEnum &a, MyBitEnum b) {
  return a = a ^ b;
}
inline constexpr MyBitEnum operator~(MyBitEnum bits) {
  // 确保仅枚举中定义的位会被置位
  return static_cast<MyBitEnum>(~static_cast<uint32_t>(bits) & static_cast<uint32_t>(15u));
}
inline constexpr bool bitEnumContainsAll(MyBitEnum bits, MyBitEnum bit) {
  return (bits & bit) == bit;
}
inline constexpr bool bitEnumContainsAny(MyBitEnum bits, MyBitEnum bit) {
  return (static_cast<uint32_t>(bits) & static_cast<uint32_t>(bit)) != 0;
}
inline constexpr MyBitEnum bitEnumClear(MyBitEnum bits, MyBitEnum bit) {
  return bits & ~bit;
}

inline std::string stringifyEnum(MyBitEnum enumValue) {
  return stringifyMyBitEnum(enumValue);
}

template <typename EnumType>
::std::optional<EnumType> symbolizeEnum(::llvm::StringRef);

template <>
inline ::std::optional<MyBitEnum> symbolizeEnum<MyBitEnum>(::llvm::StringRef str) {
  return symbolizeMyBitEnum(str);
}

namespace llvm {
template<> struct DenseMapInfo<::MyBitEnum> {
  using StorageInfo = llvm::DenseMapInfo<uint32_t>;

  static inline ::MyBitEnum getEmptyKey() {
    return static_cast<::MyBitEnum>(StorageInfo::getEmptyKey());
  }

  static inline ::MyBitEnum getTombstoneKey() {
    return static_cast<::MyBitEnum>(StorageInfo::getTombstoneKey());
  }

  static unsigned getHashValue(const ::MyBitEnum &val) {
    return StorageInfo::getHashValue(static_cast<uint32_t>(val));
  }

  static bool isEqual(const ::MyBitEnum &lhs, const ::MyBitEnum &rhs) {
    return lhs == rhs;
  }
};
}
```

```cpp
std::string stringifyMyBitEnum(MyBitEnum symbol) {
  auto val = static_cast<uint32_t>(symbol);
  assert(15u == (15u | val) && "invalid bits set in bit enum");
  // 全零位的特殊处理
  if (val == 0) return "None";
  llvm::SmallVector<llvm::StringRef, 2> strs;
  if (1u == (1u & val)) { strs.push_back("tagged"); }
  if (2u == (2u & val)) { strs.push_back("Bit1"); }
  if (4u == (4u & val)) { strs.push_back("Bit2"); }
  if (8u == (8u & val)) { strs.push_back("Bit3"); }

  return llvm::join(strs, "|");
}

std::optional<MyBitEnum> symbolizeMyBitEnum(llvm::StringRef str) {
  // 全零位的特殊处理
  if (str == "None") return MyBitEnum::None;

  llvm::SmallVector<llvm::StringRef, 2> symbols;
  str.split(symbols, "|");

  uint32_t val = 0;
  for (auto symbol : symbols) {
    auto bit = llvm::StringSwitch<std::optional<uint32_t>>(symbol.trim())
      .Case("tagged", 1)
      .Case("Bit1", 2)
      .Case("Bit2", 4)
      .Case("Bit3", 8)
      .Default(std::nullopt);
    if (bit) { val |= *bit; } else { return std::nullopt; }
  }
  return static_cast<MyBitEnum>(val);
}

std::optional<MyBitEnum> symbolizeMyBitEnum(uint32_t value) {
  // 全零位的特殊处理
  if (value == 0) return MyBitEnum::None;

  if (value & ~static_cast<uint32_t>(15u)) return std::nullopt;
  return static_cast<MyBitEnum>(value);
}
```

### 将枚举包装为属性

有多种机制可创建取值来源于 `*Enum` 的 `Attribute`。

最常用的是 `EnumAttr` 类，它接收一个 `EnumInfo`（`IntEnum` 或 `BitEnum`）作为参数，构造一个持有枚举值的属性。该属性定义在方言内部，可自定义汇编格式，例如在枚举值外打印尖括号，或指定助记符。

另一种较老的方式使用 `*IntEnumAttr` 和 `*BitEnumAttr` 类及其对应的 `*EnumAttrCase` 类（可在任何需要 `*EnumCase` 的地方使用）。这类类将值存储为对应位宽的 `SignlessIntegerAttr`，并约束其值在枚举合法范围内。若设置了 `genSpecializedAttr` 参数，它们还会生成一个包装属性类，而非使用裸的无符号整型属性进行存储。

### 枚举内联属性

枚举可被包装为内联属性，从而实现内联存储。这会使枚举的 C++ 类成为操作属性结构体的成员，并由操作验证器检查枚举值是否合法。

基础包装器为 `EnumProp`，直接接收一个 `EnumInfo`。

语法更清晰的形式是使用 `NamedEnumProp`，它会生成带助记符和尖括号的枚举语法，接收 `*EnumInfo` 和助记符字符串，后者会成为属性语法的一部分。

这两类 `EnumProp` 都有对应的 `*EnumPropWithAttrForm` 版本，支持从 `EnumAttr` 透明升级，并可选地在通用形式中保留原有属性。

## 调试技巧

### 运行 `mlir-tblgen` 查看生成内容

TableGen 语法有时较为晦涩，阅读生成的代码是理解和调试问题的非常有效的方式。
构建 `mlir-tblgen`，可在构建目录下执行 `cmake --build . --target mlir-tblgen`，生成的二进制位于 `bin/` 子目录。所有支持的生成器都可通过 `mlir-tblgen --help` 查看，例如前文介绍的 `--gen-op-decls` 和 `--gen-op-defs`。

查看生成代码，需通过 `-I` 指定包含路径，调用对应生成器运行 `mlir-tblgen`。例如：

```sh
# 查看操作 C++ 类声明
mlir-tblgen --gen-op-decls -I /path/to/mlir/include /path/to/input/td/file
# 查看操作 C++ 类实现
mlir-tblgen --gen-op-defs -I /path/to/mlir/include /path/to/input/td/file
# 查看操作文档
mlir-tblgen --gen-dialect-doc -I /path/to/mlir/include /path/to/input/td/file

# 查看操作接口 C++ 类声明
mlir-tblgen --gen-op-interface-decls -I /path/to/mlir/include /path/to/input/td/file
# 查看操作接口 C++ 类实现
mlir-tblgen --gen-op-interface-defs -I /path/to/mlir/include /path/to/input/td/file
# 查看操作接口文档
mlir-tblgen --gen-op-interface-doc -I /path/to/mlir/include /path/to/input/td/file
```

## 附录

### 在 TableGen 中标记弃用

类/定义可通过 `Deprecate` 辅助类标记为已弃用，例如：

```tablegen
def OpTraitA : NativeOpTrait<"OpTraitA">, Deprecated<"use `bar` instead">;
```

这会将 `OpTraitA` 标记为弃用，`mlir-tblgen` 可根据 `-on-deprecated` 标志输出警告（默认）或错误，提示弃用状态。

### 在 C++ 中标记弃用

TableGen 生成的 C++ 实体（类、函数、方法等）可使用 `CppDeprecated` 混入类标记为弃用：

```tablegen
def MyOp : Op<MyDialect, "my.op">, CppDeprecated<"use 'your.op' instead">;
```

这与 TableGen 层面的弃用机制不同：`mlir-tblgen` 不会输出警告，而是在 C++ 编译器编译到该实体时输出带有指定原因的警告。

为了提供更便捷的语法，对于常用作匿名定义的 TableGen 类，提供了对应的辅助类。目前包括：

*   `DeprecatedOpBuilder`：可替代 `OpBuilder`，参数相同，但第一个参数为弃用原因。例如 `DeprecatedOpBuilder<"use 'build' with foo instead", (ins "int":$bar)>`

注意：每个代码生成器都需单独实现对 `CppDeprecated` 机制的支持。

### 需求与现有机制分析

操作描述应尽可能声明式，以便各类工具处理，并支持查询生成的方法。特别地，特质、约束和形状推导信息应当以易于分析的方式描述（例如尽量避免不透明的 C++ 函数调用）。

我们参考了多个同类系统的方案，并聚焦于以下目标：

*   操作通过独立于 C++ 代码的注册机制登记。
    *   MLIR 允许未知操作存在，因此操作并非必须注册。编译器对包含未知操作的图的优化能力会受限，但行为依然正确。
    *   当前方案不包含运行时操作描述，但也不排除后续添加的可能。
    *   操作注册表对于生成 C++ 类至关重要——这些类通过类型化表示与访问器，让 C++ 中操作的操作、构造校验等变得更简便。
*   操作注册表在 [TableGen](https://llvm.org/docs/TableGen/index.html) 中定义，用于生成 C++ 类与工具函数（构建器/验证器/解析器/打印机）。
    *   TableGen 是 LLVM 后端广泛使用的建模规范语言，非常适合基于特质的建模。这是一个实现层面的选择，也存在其他替代方案。但该语言在特质建模上表现出色（从 LLVM 处理器后端的使用可见）且易于扩展，是务实的选择。如有更优方案也会再评估。
*   MLIR 同时支持已定义和未定义的操作。
    *   已定义的操作应当具有固定语义，并可提供对应的参考实现。
    *   方言完全由方言所有者控制，通常随方言的框架一同发布。
*   操作的特质（如交换律）随操作一起在注册表中建模。
*   操作的操作数/返回类型约束随操作一起在注册表中建模（另见[形状推导](../ShapeInference.md)），这支持（例如）在文本输出中使用更精简的语法。
*   操作的行为随摘要与描述一起文档化。描述使用 Markdown 编写，会被提取出来纳入生成的方言语言参考章节。
*   通用汇编形式的打印与解析照常可用，但可通过可选的字符串表示自定义解析器和打印机——该字符串描述“汇编”字符串与操作数/类型的映射关系。
    *   解析层面的重映射（例如 `eq` 对应枚举）将作为解析器生成的一部分被支持。
*   匹配模式与操作定义分开指定。
    *   与 LLVM 不同，不存在一套所有后端都需要感知的“基础”操作集。相反，存在大量不同方言，各方言间的变换/合法化构成了变换图。
*   可随操作定义提供参考实现。
    *   参考实现可基于标准操作，也可基于其他参考实现。

TODO：当依赖操作的定义发生变化时，需明确预期行为。

---

[TableGen]: https://llvm.org/docs/TableGen/index.html
[TableGenProgRef]: https://llvm.org/docs/TableGen/ProgRef.html
[TableGenBackend]: https://llvm.org/docs/TableGen/BackEnds.html#introduction
[OpBase]: https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/OpBase.td
[OpDefinitionsGen]: https://github.com/llvm/llvm-project/blob/main/mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp
[EnumsGen]: https://github.com/llvm/llvm-project/blob/main/mlir/tools/mlir-tblgen/EnumsGen.cpp
[StringAttr]: ../Dialects/Builtin.md/#stringattr
[IntegerAttr]: ../Dialects/Builtin.md/#integertype
[AttrClasses]: https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/Attributes.h