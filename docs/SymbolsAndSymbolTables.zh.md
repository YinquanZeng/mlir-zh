# 符号与符号表（Symbols and Symbol Tables）

[TOC]

借助[区域（Region）](LangRef.md/#regions)机制，MLIR 的层级性体现在 IR 的结构设计之中。编译器内部的大量基础设施都围绕这种嵌套结构构建，包括 [Pass 管理器](PassManagement.md/#pass-manager)中对运算（Operation）的处理。MLIR 设计的一大优势在于可以利用多线程并行处理运算，这一能力的基础是 IR 的一项名为 [`IsolatedFromAbove`（与上层隔离）](Traits/#isolatedfromabove)的特质。

若没有该特质，任意运算都可能修改其上层定义的运算的使用列表（use-list）。要保证这一场景下的线程安全，需要在核心 IR 数据结构中加入开销高昂的锁机制，效率会大幅降低。为了在无锁前提下实现多线程编译，MLIR 对常量值采用本地池（local pool）机制，同时通过 `Symbol`（符号）机制访问全局值与全局变量。本文将详细介绍 `Symbol` 的设计、定义，以及它在整个系统中的定位。

`Symbol` 基础设施本质上提供了一种非 SSA 机制，可通过名称以符号化方式引用运算。借助该机制，可以安全地引用 `IsolatedFromAbove` 区域上层定义的运算，同时也支持以符号方式引用其他区域下层定义的运算。

## 符号（Symbol）

`Symbol` 是一种带名称的运算，直接归属于定义了[符号表（SymbolTable）](#symbol-table)的区域之内。符号名称在其父 `SymbolTable` 中**必须**唯一。该名称在语义上类似于 SSA 结果值，可被其他运算引用，建立到符号的符号化链接（即符号的使用）。

典型的 `Symbol` 运算如 [`func.func`](Dialects/Builtin.md/#func-mlirfuncop)。`func.func` 定义一个符号名，可被 [`func.call`](Dialects/Func.md/#funccall-callop) 等运算[引用](#referencing-a-symbol)。

### 符号的定义与声明

定义 `Symbol` 的运算应当实现 `SymbolOpInterface` 接口，以提供必要的验证与访问方法；该接口同时支持 `builtin.module` 这类有条件地定义符号的运算。`Symbol` 必须满足以下性质：

*   一个名为 `SymbolTable::getSymbolAttrName()`（即 `sym_name`）的 `StringAttr` 属性
    -   该属性定义运算的符号化“名称”。
*   一个可选的 `StringAttr` 属性，名为 `SymbolTable::getVisibilityAttrName()`（即 `sym_visibility`）
    -   该属性定义符号的[可见性](#symbol-visibility)，更具体地说，即符号可在哪些作用域中被访问。
*   无 SSA 结果
    -   若混合使用多种运算“使用”方式，会很快变得难以维护与分析。
*   区分运算属于声明还是定义（`isDeclaration`）
    -   声明不会定义新符号，而是引用可见 IR 之外定义的符号。

## 符号表（Symbol Table）

上文介绍的 `Symbol` 位于定义了 `SymbolTable` 的运算的区域之内。定义 `SymbolTable` 的运算作为所有[符号](#symbol)的容器，负责验证所有符号名称唯一，并提供按名称查找符号的能力。定义 `SymbolTable` 的运算必须使用 `OpTrait::SymbolTable` 特质。

### 引用符号

符号通过 [`SymbolRefAttr`](Dialects/Builtin.md/#symbolrefattr) 属性按名称进行符号化引用。符号引用属性包含对符号表内嵌套运算的命名引用，还可以可选地包含一组嵌套引用，用于进一步解析到另一个符号表中嵌套的符号。解析嵌套引用时，每个非叶子引用都必须指向一个同时是[符号表](#symbol-table)的符号运算。

以下示例展示了运算如何引用符号运算：

```mlir
// 该 `func.func` 运算定义了名为 `symbol` 的符号。
func.func @symbol()

// 此处的 `foo.user` 运算包含一个 SymbolRefAttr，其名称为上述 `symbol` 函数。
"foo.user"() {uses = [@symbol]} : () -> ()

// 符号引用会解析到最近的、定义了符号表的父运算，因此支持任意嵌套层级的引用。
func.func @other_symbol() {
  affine.for %i0 = 0 to 10 {
    // 此处 `foo.user` 运算解析到与上文相同的 `symbol` 函数。
    "foo.user"() {uses = [@symbol]} : () -> ()
  }
  return
}

// 此处定义了一个嵌套符号表。该运算内部的引用无法解析到上层定义的任何符号。
module {
  // 报错。符号引用会相对于最近的、定义符号表的父运算进行解析，因此该引用无法解析。
  "foo.user"() {uses = [@symbol]} : () -> ()
}

// 此处定义另一个嵌套符号表，同时它自身也定义了一个符号。
module @module_symbol {
  // 该 `func.func` 运算定义了名为 `nested_symbol` 的符号。
  func.func @nested_symbol()
}

// `foo.user` 运算可以通过父符号表逐层解析，引用嵌套的符号。
"foo.user"() {uses = [@module_symbol::@nested_symbol]} : () -> ()
```

与使用 SSA 值相比，使用属性进行引用有以下优势：

*   引用的出现位置不限于操作数列表，还包括[嵌套属性字典](Dialects/Builtin.md/dictionaryattr)、[数组属性](Dialects/Builtin.md/#arrayattr)等。
*   SSA 支配性（dominance）的处理逻辑保持不变。
    -   若使用 SSA 值，则需要额外机制来豁免支配性等部分 SSA 特性。而属性允许不受定义顺序限制地引用运算。
    -   属性简化了对嵌套符号表内运算的引用——按传统机制，这些运算在父区域之外是不可见的。

选择用属性而非 SSA 值带来的影响是，现在存在两种引用运算的机制。这意味着部分方言需要同时支持 `SymbolRef` 与 SSA 值两种引用方式，或者提供运算将符号引用物化为（materialize）SSA 值。两种方式在不同场景下各有优劣：函数调用可以直接用 `SymbolRef` 指定被调用方，而全局变量的引用则通常需要物化运算，以便变量可在 `arith.addi` 等其他运算中使用。[`llvm.mlir.addressof`](Dialects/LLVM.md/#llvmmliraddressof-mlirllvmaddressofop) 就是这类物化运算的一个典型例子。

关于该属性的结构，可参考语言参考手册中 [`SymbolRefAttr`](Dialects/Builtin.md/#symbolrefattr) 的定义。

引用符号、且需要对符号进行验证与通用修改的运算，应当实现 `SymbolUserOpInterface` 接口，以保证符号访问的合法性与高效性。

### 符号的操作

如上所述，相对于传统的 SSA 使用列表，`SymbolRef` 提供了另一种定义运算使用关系的方式。因此，必须提供与之对应的工具，用于操作与查看使用列表及使用者。以下是 `SymbolTable` 提供的部分工具：

*   `SymbolTable::getSymbolUses`
    -   获取迭代器范围，遍历指定运算之上及其内部嵌套的所有符号使用。
*   `SymbolTable::symbolKnownUseEmpty`
    -   检查指定符号在 IR 的特定范围内是否确定无使用。
*   `SymbolTable::replaceAllSymbolUses`
    -   在 IR 的指定范围内，将某符号的所有使用替换为新符号。
*   `SymbolTable::lookupNearestSymbolFrom`
    -   从某个锚定运算出发，在最近的符号表中查找符号的定义。

## 符号可见性（Symbol Visibility）

除名称外，每个 `Symbol` 还附带可见性（visibility）属性，定义了它在 IR 中的结构可达范围。符号的可见性分为以下几种：

*   Public（公开，默认值）
    -   该符号可被可见 IR 之外的代码引用。我们无法假定该符号的所有使用都是可见的。若运算仅声明符号（而非定义符号），则不允许使用 Public 可见性，因为符号声明不应被可见 IR 之外的代码使用。
*   Private（私有）
    -   该符号仅能在当前符号表内部被引用。
*   Nested（嵌套）
    -   只要每一层父符号表都定义了非私有符号，该符号就可被当前符号表之外、但可见 IR 之内的运算引用。

对于函数而言，可见性会打印在运算名称之后，不带引号。以下是 IR 中的几个示例：

```mlir
module @public_module {
  // 该函数可被 'live.user' 访问，但无法被外部引用；其所有使用都位于父区域之内。
  func.func nested @nested_function()

  // 该函数无法在 'public_module' 之外被访问。
  func.func private @private_function()
}

// 该函数仅能在顶层模块内部访问。
func.func private @private_function()

// 该函数可被外部引用。
func.func @public_function()

"live.user"() {uses = [
  @public_module::@nested_function,
  @private_function,
  @public_function
]} : () -> ()
```