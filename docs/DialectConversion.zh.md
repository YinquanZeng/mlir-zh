# 方言转换（Dialect Conversion）

本文介绍MLIR中的一套框架，用于在不同方言之间以及同一方言内部执行操作转换。该框架通过一组基于模式的操作重写规则，将非法操作转换为指定转换目标所支持的操作。

方言转换框架由以下组件构成：

*   [转换目标（Conversion Target）](#conversion-target)
*   一组[重写模式](#rewrite-pattern-specification)
*   [类型转换器（Type Converter）](#type-conversion)（可选）

[TOC]

## 转换模式（Modes of Conversion）

对一组操作执行转换时，可以选择多种不同的转换模式：

*   部分转换（Partial Conversion）

    - 部分转换会尽可能将操作合法化为目标支持的形式，但允许未被显式标记为“非法”的原有操作保持未转换状态。这种模式支持在存在未知操作的场景下，对输入的部分内容进行降级处理。
    - 可通过`applyPartialConversion`执行部分转换。

*   完全转换（Full Conversion）

    - 完全转换会对所有输入操作执行合法化，且仅当所有操作都成功合法化为指定转换目标支持的形式时，转换才算成功。该模式确保转换完成后仅存在已知操作。
    - 可通过`applyFullConversion`执行完全转换。

*   分析转换（Analysis Conversion）

    - 分析转换用于分析：若执行转换，哪些操作可以被合法化为指定转换目标支持的形式。其实现方式是执行一次“部分”转换，并记录哪些操作本可以被成功转换。注意，该模式不会对输入操作实际执行任何重写或变换。
    - 可通过`applyAnalysisConversion`执行分析转换。

在所有模式下，框架均以**前序**遍历操作，即先处理当前操作，再处理其包含的任意区域内的操作。

## 转换目标（Conversion Target）

转换目标是对转换过程中“合法”操作的正式定义。转换框架生成的最终操作必须在`ConversionTarget`中被标记为合法，重写才算成功。根据转换模式的不同，原有操作并非必须全部合法。操作和方言可被标记为以下任意一种合法性动作：

*   合法（Legal）

    - 该动作表示指定操作的所有实例均为合法，即任意属性、操作数、类型等组合均有效。

*   动态（Dynamic）

    - 该动作表示指定操作仅部分实例为合法。支持定义精细化约束，例如规定`arith.addi`仅在操作32位整数时合法。

*   非法（Illegal）

    - 该动作表示指定操作的所有实例均不合法。被标记为“非法”的操作必须经过转换，整个转换过程才算成功。该动作也支持在整体合法的方言中，选择性地将特定操作标记为非法。

既未被显式标记为合法也未标记为非法的操作和方言，独立于上述分类（称为“未知”操作），其处理方式有所不同，例如前文提到的部分转换场景。

以下是一个转换目标的示例：

```cpp
struct MyTarget : public ConversionTarget {
  MyTarget(MLIRContext &ctx) : ConversionTarget(ctx) {
    //--------------------------------------------------------------------------
    // 将操作标记为合法：

    /// 将LLVM方言中的所有操作标记为合法。
    addLegalDialect<LLVMDialect>();

    /// 标记`arith.constant`操作在此目标上始终合法。
    addLegalOp<arith::ConstantOp>();

    //--------------------------------------------------------------------------
    // 将操作标记为动态合法。

    /// 标记Affine方言中的所有操作都具有动态合法性约束。
    addDynamicallyLegalDialect<affine::AffineDialect>(
        [](Operation *op) { ... });

    /// 标记`func.return`为动态合法，并提供特定的合法性回调函数。
    addDynamicallyLegalOp<func::ReturnOp>([](func::ReturnOp op) { ... });

    /// 将未知操作（即未直接设置合法性动作的操作）视为动态合法。
    markUnknownOpDynamicallyLegal([](Operation *op) { ... });

    //--------------------------------------------------------------------------
    // 将操作标记为非法。

    /// GPU方言中的所有操作均为非法。
    addIllegalDialect<GPUDialect>();

    /// 标记`cf.br`和`cf.cond_br`为非法。
    addIllegalOp<cf::BranchOp, cf::CondBranchOp>();
  }

  /// 实现默认合法性处理函数，用于处理被标记为动态合法、但未提供显式处理函数的操作。
  bool isDynamicallyLegal(Operation *op) override { ... }
};
```

### 递归合法性（Recursive Legality）

在某些场景下，可能需要将整个区域标记为合法。这为“合法”的概念增加了更细粒度的上下文维度。如果一个操作被标记为递归合法（无论是静态还是动态），那么其内部嵌套的所有操作也将被视为合法，即使它们本身可能被标记为“非法”。可通过`markOpRecursivelyLegal<>`标记操作的递归合法性：

```cpp
ConversionTarget &target = ...;

/// 操作必须首先被标记为`合法（Legal）`或`动态（Dynamic）`。
target.addLegalOp<MyOp>(...);
target.addDynamicallyLegalOp<MySecondOp>(...);

/// 将该操作标记为始终递归合法。
target.markOpRecursivelyLegal<MyOp>();
/// 可选择传入回调函数，实现选择性标记。
target.markOpRecursivelyLegal<MyOp, MySecondOp>([](Operation *op) { ... });
/// 可选择传入回调函数，实现选择性标记。
target.markOpRecursivelyLegal<MyOp>([](MyOp op) { ... });
```

## 重写模式规范（Rewrite Pattern Specification）

定义好转换目标后，需要提供一组合法化模式，将非法操作转换为合法操作。此处提供的模式与主[模式（Pattern）](PatternRewriter.md)文档中描述的结构相同，约束也类似。提供的模式无需直接生成目标上合法的操作，框架会自动构建转换图，将非合法操作逐步转换为合法操作集合。

举个例子：假设定义的目标仅支持`foo.add`这一种操作，若提供以下模式：[`bar.add` -> `baz.add`, `baz.add` -> `foo.add`]，框架会自动识别出可以将`bar.add`合法化为`foo.add`，即使不存在直接的转换模式。也就是说，你无需为`bar.add` -> `foo.add`定义直接的合法化模式。

### 转换模式（Conversion Patterns）

除了通用的`RewritePattern`类之外，转换框架还提供了一种特殊的重写模式——`ConversionPattern`，适用于模式需要与转换过程特有的结构交互的场景。

#### 重映射操作数 / 适配器（Remapped Operands / Adaptor）
转换模式的`matchAndRewrite`方法额外带有`operands` / `adaptor`参数。这些操作数对应被匹配操作的各操作数最新的替换值。

```cpp
struct MyConversionPattern : public ConversionPattern {
  /// ConversionPattern的`matchAndRewrite`钩子带有额外的`operands`参数，
  /// 包含原始操作的重映射操作数。
  virtual LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const;
};
```

示例：

```mlir
%0 = "test.foo"() : () -> i1  // 由模式A匹配
"test.bar"(%0) : (i1) -> ()   // 由模式B匹配
```

假设两个模式依次执行：首先，模式A将`"test.foo"`替换为`"test.qux"`，该操作的结果类型不同。方言转换基础设施对这类改变类型的IR修改有特殊支持。

```mlir
%0 = "test.qux"() : () -> i2
%r = builtin.unrealized_conversion_cast %0 : i2 to i1
"test.bar"(%r) : (i1) -> ()
```

在`replaceOp`调用中直接替换`"test.bar"`的操作数是不安全的，因为这会改变操作数的类型，进而可能改变操作的语义。相反，方言转换驱动程序（概念上）会插入一个`builtin.unrealized_conversion_cast`操作，连接新创建的`"test.qux"`操作与`"test.bar"`操作，同时不改变后者的类型。

接下来执行第二个模式B。此时`operands`参数包含的SSA值具有最新的替换类型（即类型为`i2`的`%0`），而从被匹配操作中查询操作数，仍会返回原始操作数类型`i1`的SSA值。

注意：如果转换模式是通过类型转换器实例化的，那么`operands`参数中SSA值的类型将与类型转换器规定的合法化操作数类型一致。详见[类型安全](#type-safety)。

注意：方言转换框架不保证`operands`参数中存在任何特定的值，仅保证`operands`中SSA值的类型符合要求。例如，`operands`可能包含的不是`replaceOp` API调用传入的实际替换值，而是转换驱动插入的临时`builtin.unrealized_conversion_cast`操作的结果，这些临时操作通常会在转换过程中被再次折叠掉。

#### 即时与延迟IR修改（Immediate vs. Delayed IR Modification）

方言转换驱动程序可在两种模式下运行：(a) 回滚模式（默认）和 (b) 非回滚模式。可通过`ConversionConfig::allowPatternRollback`控制该选项。在回滚模式下运行时，若当前合法化路径（模式应用序列）遇到无法合法化的操作而卡住，驱动程序能够回溯并回滚已应用的模式。

在非回滚模式下运行时，所有IR修改（如操作替换、操作删除、操作插入或原地操作修改）均会立即生效。

在回滚模式下运行时，某些IR修改会被延迟到转换过程末尾执行。例如，调用`ConversionPatternRewriter::eraseOp`不会立即删除操作，而只是将其标记为待删除。在整个转换过程中，该操作对模式和IR遍历仍然可见。再比如，`replaceOp`和`replaceAllUsesWith`不会立即更新原始SSA值的使用者，这一步也会延迟到转换过程末尾。

延迟执行部分IR修改有三点好处：(1) 模式回滚更简单，因为需要回滚的IR修改更少；(2) 被删除的操作/块的指针在回滚时得以保留；(3) 模式仍可在一定程度上访问/遍历原始IR。但相应地，需要通过复杂的内部C++数据结构做额外的簿记工作来支持模式回滚。在回滚模式下运行会显著增加编译耗时，容易出错，也会增加转换Pass的调试难度。因此，建议开发者在可行的情况下使用非回滚模式。

下表汇总了回滚模式下哪些IR修改会以延迟方式执行：

| 类型                                                    | 回滚模式     | 非回滚模式 |
| ------------------------------------------------------- | ------------ | ---------- |
| 操作插入/移动（`create`/`insert`）                      | 立即执行     | 立即执行   |
| 操作替换（`replaceOp`）                                 | 延迟执行     | 立即执行   |
| 操作删除（`eraseOp`）                                   | 延迟执行     | 立即执行   |
| 操作修改（`modifyOpInPlace`）                           | 立即执行     | 立即执行   |
| 值替换（`replaceAllUsesWith`）                          | 延迟执行     | 立即执行   |
| 块插入（`createBlock`）                                 | 立即执行     | 立即执行   |
| 块替换                                                  | 不支持       | 不支持     |
| 块删除                                                  | 部分延迟     | 立即执行   |
| 块签名转换（`applySignatureConversion`）                | 部分延迟     | 立即执行   |
| 区域/块内联（`inlineBlockBefore`等）                    | 部分延迟     | 立即执行   |

值替换在回滚模式下是延迟执行的，且语义有所不同：由于实际替换延迟到转换末尾执行，在调用`replaceAllUsesWith`之后仍可以创建被替换值的新使用，这些新使用也会在转换末尾被一并替换。

两种模式均不支持块替换，因为重写器基础设施目前没有替换块的API：不存在接受`Block *`参数的`replaceAllUsesWith`重载。

块删除在回滚模式下为部分延迟：块会从IR图中分离，但块的内存直到转换末尾才会释放。该机制确保回滚块删除操作时，块指针不会发生变化。

块签名转换是块插入、操作插入、值替换和块删除的组合。在回滚模式下，前两步立即执行，后两步延迟执行。

区域/块内联是块/操作插入与（可选的）值替换的组合。在回滚模式下，插入步骤立即执行，替换步骤延迟执行。

注意：在回滚模式下运行时，转换驱动插入的临时`builtin.unrealized_conversion_cast`操作更少。由于部分IR修改被延迟，无需以类型安全的方式连接旧的（尚未重写的）和新的（已重写的）IR，因此这类操作的使用频率降低。但这会对调试体验产生负面影响：在转换过程中打印IR时，用户会看到新旧IR混合的内容，但二者的连接方式并非总能在IR中体现，部分信息存储在内部C++数据结构中，无法通过IR打印查看。

#### 类型安全（Type Safety）

传递给转换模式的重映射操作数（通过适配器或`ArrayRef`操作数）的类型，取决于类型转换规则。

如果模式是通过[类型转换器](#type-conversion)初始化的，转换驱动会传递类型符合类型转换器规定的、被匹配操作数的合法化类型的值。为此，转换驱动可能会插入目标物化操作，将最新映射的值转换为预期的合法化类型。驱动会尽力复用已有的物化操作，但基础设施不保证这一点。如果被匹配操作的操作数类型无法合法化，模式会在调用`matchAndRewrite`钩子之前就匹配失败。

示例：
```cpp
// 将所有浮点类型转换为整数类型的类型转换器。
TypeConverter converter;
converter.addConversion([](FloatType t) {
    return IntegerType::get(t.getContext(), t.getWidth());
});

// 假设`MyConversionPattern`是通过`converter`初始化的。
struct MyConversionPattern : public ConversionPattern {
  virtual LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands, /* ... */) const {
//                                               ^^^^^^^^
//      如果`op`有一个浮点类型的操作数，那么`operands`中对应的值
//      保证为合法化后的整数类型。如果之前另一个模式已经通过
//      "replaceOp"或"applySignatureConversion"将该操作数SSA值
//      替换为合法化类型的SSA值，你将直接得到该SSA值（除非替换值
//      本身又被替换）。否则，你会得到一个指向合法化类型的物化操作。
```

如果模式未通过类型转换器初始化，转换驱动会传递最新的映射值，不包含任何物化操作。如果需要与原始操作数类型相同的值，用户可以直接从被匹配操作中获取对应的操作数。

示例：若以上示例中的模式未使用类型转换器初始化，则`operands`包含最新的替换值，与其类型无关。

注意：在不使用类型转换器运行时，物化操作会被有意排除在查找过程之外，因为它们的存在可能依赖于其他模式。传递物化操作会让转换基础设施变得脆弱且不可预测。此外，可能存在多个指向不同类型的物化操作（当多个模式使用不同的类型转换器运行时可能出现这种情况），此时无法明确应该传递哪一个物化操作。

上述规则确保模式无需显式保证类型安全，也无需对传入的重映射操作数做类型校验。更多类型转换的细节将在下文的[专门章节](#type-conversion)中详述。

## 类型转换（Type Conversion）

在转换过程中，有时需要对操作涉及的类型集合进行转换。这种情况下，可以定义一个`TypeConverter`对象，详细说明与模式交互时类型的转换方式。`TypeConverter`可用于转换块参数和区域的签名、定义模式的预期输入类型，以及总体上协调类型差异。

### 类型转换器（Type Converter）

`TypeConverter`包含多个钩子函数，用于详细说明类型的转换方式，以及在不同场景下如何物化类型之间的转换。`TypeConverter`的两个核心方面是**转换（conversion）**和**物化（materialization）**。

**转换（conversion）**描述了给定的源`Type`应如何转换为N个目标类型。如果源类型转换为自身，则称该类型为“合法”类型。类型转换通过下文介绍的`addConversion`方法指定。

转换函数分为两种：上下文感知型和上下文无关型。上下文无关转换函数将一个`Type`转换为另一个`Type`；上下文感知转换函数基于`Value`进行类型转换，后者允许用户根据IR内容自定义类型转换规则。

注意：上下文感知类型转换函数会影响框架缓存转换结果的能力。如果没有上下文感知转换，所有上下文无关的类型转换都可以被缓存；否则，只有在上下文感知类型转换之后添加的上下文无关转换才能被缓存（转换按逆序执行）。因此，建议在`addConversion`调用序列中尽早添加上下文感知转换（这样它们会最后生效）。

**物化（materialization）**描述了如何将一组值转换为具有特定类型的一组值。与转换的重要区别在于：物化可以生成IR，而转换不能。转换框架使用这些物化操作来确保转换过程中的类型安全。根据场景不同，物化分为多种类型：

*   源物化（Source Materialization）

    - 当一个值被替换为不同类型的值，但仍有使用者在转换过程结束后仍需要原始（“源”）类型时，使用源物化。源物化将替换值转换回源类型。
    - 源物化用于以下场景：
        * 块参数被转换为不同类型，但原始参数在转换过程结束后仍有存活的使用者。
        * 块参数被移除，但该参数在转换过程结束后仍有存活的使用者。
        * 操作的结果类型被转换为不同类型，但原始结果在转换过程结束后仍有存活的使用者。

*   目标物化（Target Materialization）

    - 目标物化将一个值转换为转换模式根据其类型转换器所预期的类型。
    - 当模式期望重映射操作数为特定类型集合，但原始输入操作数尚未被替换，或已被替换为不同类型的值时，使用目标物化。

如果转换后的值被未转换的操作使用，就需要转换回`源`类型，因此需要源物化；如果未转换的值被正在转换的操作使用，就需要转换为`目标`类型，因此需要目标物化。

如上所述，转换过程保证IR的类型约定在转换期间保持不变。这意味着值的使用类型不会在转换过程中隐式改变。当值的定义（无论是块参数还是操作结果）的类型发生改变时，该定义的使用者也必须在转换过程中同步更新。如果未更新，则必须物化一个类型转换，确保IR中仍存在预期类型的值。如果需要物化但无法执行，整个转换过程将失败。

以下详细介绍部分可用的钩子函数：

```cpp
class TypeConverter {
 public:
  /// 注册一个转换函数。转换函数必须可转换为以下任意形式
  /// （其中`T`为`Value`或派生自`Type`的类，包括`Type`本身）：
  ///
  ///   * std::optional<Type>(T)
  ///     - 该形式表示1对1类型转换。返回nullptr或`std::nullopt`表示转换失败。
  ///       若返回`std::nullopt`，转换器允许尝试其他转换函数完成转换。
  ///   * std::optional<LogicalResult>(T, SmallVectorImpl<Type> &)
  ///     - 该形式表示1对N类型转换。返回`failure`或`std::nullopt`表示转换失败。
  ///       若新的类型集合为空，则该类型被移除，且现有值的所有使用都应在转换过程中被删除。
  ///       若返回`std::nullopt`，转换器允许尝试其他转换函数完成转换。
  ///
  /// 首个参数为`Value`的转换函数是上下文感知的，即转换给定值的类型时可以参考IR上下文。
  /// 首个参数为`Type`或其派生类的转换函数是上下文无关的。
  ///
  /// 注意：上下文无关转换会被缓存，而上下文感知转换不会。
  ///
  /// 注意：尝试转换类型时（例如通过'convertType'），将优先调用最近添加的转换函数。
  template <typename FnT,
            typename T = typename llvm::function_traits<FnT>::template arg_t<0>>
  void addConversion(FnT &&callback) {
    registerConversion(wrapCallback<T>(std::forward<FnT>(callback)));
  }

  /// 以下所有物化操作都要求函数对象可转换为以下形式：
  ///   `std::optional<Value>(OpBuilder &, T, ValueRange, Location)`,
  /// 其中`T`是`Type`的任意子类。该函数负责利用提供的OpBuilder和Location，
  /// 创建一个操作，将一组值“强制转换”为给定类型`T`的单个值。
  /// 成功时必须返回转换后类型的Value，失败但可尝试其他物化时返回`std::nullopt`，
  /// 发生不可恢复的失败时返回`nullptr`。该函数仅会针对`T`的（子）类型被调用。
  /// 当类型转换可能在转换结束后仍然存在时，必须提供物化函数。

  /// 该方法注册一个物化函数，在将替换值转换回原始源类型时调用。
  /// 适用于原始值的部分使用在主转换结束后仍然存在的场景。
  template <typename FnT,
            typename T = typename llvm::function_traits<FnT>::template arg_t<1>>
  void addSourceMaterialization(FnT &&callback) {
    sourceMaterializations.emplace_back(
        wrapSourceMaterialization<T>(std::forward<FnT>(callback)));
  }

  /// 该方法注册一个物化函数，在根据模式的类型转换器将值转换为目标类型时调用。
  ///
  /// 注意：目标物化可以选择性地检查“原始”类型，该类型可能与输入值的类型不同。
  /// 例如，假设转换模式"P1"将SSA值"v1"（类型"t1"）替换为"v2"（类型"t2"），
  /// 随后另一个转换模式"P2"匹配了一个以"v1"为操作数的操作。再假设"P2"判定
  /// "t1"的转换目标类型为"t3"，可能与"t2"不同。在这个示例中，目标物化被调用时：
  /// outputType = "t3"，inputs = "v2"，originalType = "t1"。
  /// 注意，仅通过"t3"和"v2"无法还原出原始类型"t1"，这就是originalType参数存在的原因。
  ///
  /// 注意：在1:N转换中，结果类型可以是TypeRange。此时物化操作会生成一个SmallVector<Value>。
  template <typename FnT,
            typename T = typename llvm::function_traits<FnT>::template arg_t<1>>
  void addTargetMaterialization(FnT &&callback) {
    targetMaterializations.emplace_back(
        wrapTargetMaterialization<T>(std::forward<FnT>(callback)));
  }
};
```

通过类型转换器进行的物化是可选的。如果将`ConversionConfig::buildMaterializations`标志设为false，方言转换驱动在需要物化时会创建`unrealized_conversion_cast`操作，而不是调用相应的类型转换器回调。

### 区域签名转换（Region Signature Conversion）

从类型转换的角度来看，块参数的类型比较特殊。在转换过程中，块可能在不同操作的区域之间移动。因此，块的类型转换必须通过转换模式显式执行。

要转换区域内块参数的类型，必须调用`ConversionPatternRewriter`上的自定义钩子：`convertRegionTypes`。该钩子使用提供的类型转换器，对指定区域的所有块应用类型转换。该钩子还接受可选的`TypeConverter::SignatureConversion`参数，用于对区域的入口块应用自定义转换。入口块参数的类型通常在语义上与操作绑定，例如`func::FuncOp`、`AffineForOp`等。

若仅需转换指定单个块的签名，可使用`applySignatureConversion`钩子。

签名转换`TypeConverter::SignatureConversion`可以通过编程方式构建：

```cpp
class SignatureConversion {
public:
    /// 将原始签名中的一个输入重新映射为一组新类型。新类型会追加到新的签名转换中。
    void addInputs(unsigned origInputNo, ArrayRef<Type> types);

    /// 向签名转换追加新的输入类型。仅当新类型不用于重新映射现有输入时使用此方法。
    void addInputs(ArrayRef<Type> types);

    /// 将原始签名中的一个输入重新映射到新签名中的一段类型范围。
    void remapInput(unsigned origInputNo, unsigned newInputNo,
                    unsigned newInputCount = 1);

    /// 将原始签名中的一个输入重新映射为另一个替换值，原参数会被移除。
    void remapInput(unsigned origInputNo, Value replacement);
};
```

`TypeConverter`提供了多个用于签名转换和合法性检查的默认工具：
`convertSignatureArgs`/`convertBlockSignature`/`isLegal(Region *|Type)`。

## 调试（Debugging）

如需调试方言转换框架的执行过程，可使用`-debug-only=dialect-conversion`参数。该命令行标志仅为转换框架激活LLVM的调试日志基础设施。输出采用树形结构，与转换过程的结构相对应，其中包含重写器执行的所有操作、生成的操作如何被合法化以及失败原因。

以下是输出示例：

```
//===-------------------------------------------===//
正在合法化操作 : 'func.return'(0x608000002e20) {
  "func.return"() : () -> ()

  * 折叠尝试 {
  } -> 失败 : 无法折叠

  * 模式 : 'func.return -> ()' {
    ** 插入  : 'spirv.Return'(0x6070000453e0)
    ** 替换 : 'func.return'(0x608000002e20)

    //===-------------------------------------------===//
    正在合法化操作 : 'spirv.Return'(0x6070000453e0) {
      "spirv.Return"() : () -> ()

    } -> 成功 : 操作被目标标记为合法
    //===-------------------------------------------===//
  } -> 成功 : 模式应用成功
} -> 成功
//===-------------------------------------------===//
```

这段输出描述了`func.return`操作的合法化过程。首先尝试通过折叠操作进行合法化，但`func.return`无法折叠。随后应用一个模式，将`func.return`替换为`spirv.Return`。新生成的`spirv.Return`随后进入合法化流程，被判定为目标上的合法操作。