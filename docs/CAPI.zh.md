# MLIR C API

**当前状态：开发中，API 不稳定，默认构建。**

[TOC]

## 设计（Design）

许多语言都可以与 C 语言互操作，但受名字修饰（name mangling）与内存模型差异的影响，与 C++ 互操作的难度更高。尽管 MLIR 的 C API 可直接在 C 环境中使用，但其核心定位是供更高级的语言或特定库进行上层封装。因此，该 API 在设计上倾向于简洁性与最小功能集。

**注意：** 尽管 C API 的稳定性预期优于 C++ API，但目前暂不提供任何稳定性保证。

### 作用范围（Scope）

该 API 覆盖核心 IR 组件（属性 attribute、基本块 block、操作 operation、区域 region、类型 type、值 value）、Pass 以及部分基础类型与属性种类。核心 IR API 刻意保持底层抽象，例如仅暴露操作数与属性的原始列表，不会为其赋予“语义化”名称。特定方言（dialect）的使用者应基于核心 API 封装方言专属接口，例如通过实现 ODS 后端来完成。

### 对象模型（Object Model）

核心 IR 组件以**不透明句柄（opaque handle）**的形式暴露，指向 C++ 中实际存在的 IR 对象。API 使用者无需（在很多场景下也无法）直接检视句柄内部，而是通过调用对应的操作函数处理对象。

句柄**可能持有也可能不持有**底层对象的所有权。

### 命名约定与所有权模型（Naming Convention and Ownership Model）

所有对象类型均以 `Mlir` 为前缀。它们均为 typedef 定义，使用时无需加 `struct` 关键字。

所有函数均以 `mlir` 为前缀。

以 `MlirX` 实例为主要操作对象的函数，命名前缀为 `mlirX`；除创建函数外，这类函数将被操作的实例作为第一个参数传入。例如 `mlirOperationGetNumOperands` 用于检视 `MlirOperation`，并将其作为第一个参数。

**所有权**模型通过命名约定体现，规则如下：

- 默认情况下，所有权不发生转移。
- 将结果所有权转移给调用方的函数分为两类：
  * 创建新对象的函数命名为 `mlirXCreate<...>`，例如 `mlirOperationCreate`；
  * 将对象从父对象中剥离的函数命名为 `mlirYTake<...>`，例如 `mlirOperationStateTakeRegion`。
- 接管部分参数所有权的函数命名为 `mlirY<...>OwnedX<...>`，其中 `X` 代表被接管所有权的参数类型（或其他唯一标识），所有权由被调用方接管，例如 `mlirRegionAppendOwnedBlock`。
- 默认创建对象的函数不会将所有权转移给调用方，即所有权仍归某个传入的参数对象所有，这类函数命名为 `mlirX<...>Get`，例如 `mlirTypeParseGet`。
- 销毁调用方持有的对象的函数命名为 `mlirXDestroy`。

如果代码持有某个对象的所有权，就有责任在不再需要时销毁该对象。如果销毁了一个持有其他对象所有权的对象，指向那些被持有对象的所有句柄都将失效。注意：类型与属性的所有权归其创建时所在的 `MlirContext` 所有。

### 空值约定（Nullity）

句柄可能指向一个**空（null）**对象。调用方有责任通过 `mlirXIsNull(MlirX)` 检查对象是否为空。除非另有明确说明，否则 API 函数不接受空对象作为参数。API 函数**可能**返回空对象。

### 类型层级（Type Hierarchies）

MLIR 对象在 C++ 中可形成类型层级。例如，所有表示类型的 IR 类都派生自 `mlir::Type`，其中部分还派生自公共基类（如 `mlir::ShapedType`）或方言专属基类。类型层级在 C API 中通过命名约定暴露，规则如下：

- 每个层级仅暴露最顶层的类。例如定义了 `MlirType` 类型，但不定义 `MlirShapedType`。这样在将派生类对象传入接受基类的函数时，无需显式向上转型（这在核心/标准 API 中很常见；而向下转型通常本就需要额外检查）。
- 若类型 `Y` 派生自 `X`，则提供函数 `int mlirXIsAY(MlirX)`，当给定的 `X` 动态实例同时也是 `Y` 的实例时返回非零值。例如 `int MlirTypeIsAInteger(MlirType)`。
- 期望接收派生类型作为首个参数的函数，实际参数类型为基类型，并通过函数名中的 `Y` 标识预期类型（形如 `MlirY<...>(MlirX, ...)`）。该函数会断言首个参数的动态类型为 `Y`，调用方有责任确保这一点。

### 辅助类型（Auxiliary Types）

#### `StringRef`

MLIR 中大量函数返回 `StringRef` 实例，用于指代非持有式的字符串片段。该片段不一定以空字符结尾。在 C API 中，它们以 `MlirStringRef` 结构体表示，包含指向字符串片段首字符的指针（`str`）与片段长度（`length`）。

注意：该片段**不一定**以空字符结尾，必须通过 `length` 字段确定末尾位置。`MlirStringRef` 是非持有指针，调用方负责执行拷贝，或保证其指向内容的生命周期长于所有对 `MlirStringRef` 的使用。

### 打印（Printing）

IR 对象可通过 `mlirXPrint(MlirX, MlirStringCallback, void *)` 系列函数打印。这些函数接收一个签名为 `void (*)(const char *, intptr_t, void *)` 的回调函数，以及一个指向用户自定义数据的指针。函数会调用回调，分批传入字符串表示（以首字符指针 + 长度的形式），并原样透传用户自定义数据。

如果需要存储完整的字符串表示，调用方需自行分配内存并执行拷贝。传入回调的指针不保证指向以空字符结尾的字符串，必须通过长度参数确定字符串末尾。回调可能被多次调用，依次返回字符串的连续片段（打印内部带有缓冲）。

*设计理由*：该方式让调用方完全掌控内存分配，避免打印器内部产生不必要的分配与拷贝。

为方便使用，还提供了 `mlirXDump(MlirX)` 函数，用于将给定对象打印到标准错误流。

## 通用模式（Common Patterns）

该 API 针对 MLIR 中的重复功能采用了以下设计模式。

### 索引式组件（Indexed Components）

如果对象的字段可通过从零开始的连续整数索引访问（通常是数组结构），则称该对象包含**索引式组件**。例如 `MlirBlock` 的参数就是索引式组件。一个对象可能包含多个这类组件，例如 `MlirOperation` 包含属性、操作数、区域、结果与后继块。

对于索引式组件，提供以下一对函数：

- `intptr_t mlirXGetNum<Y>s(MlirX)`：返回索引的上界（即元素总数）。
- `MlirY mlirXGet<Y>(MlirX, intptr_t pos)`：返回第 `pos` 个子对象。

大小均以带符号指针宽度整数 `intptr_t` 类型传入与返回，该类型定义于 C99 标准。

注意：函数中子对象的名称不一定与子对象的类型名完全对应。例如 `mlirOperationGetOperand` 返回的是 `MlirValue`。

### 可迭代组件（Iterable Components）

如果对象的字段需要通过迭代器按特定顺序访问（而非整数索引，通常是链表结构），则称该对象包含**可迭代组件**。例如 `MlirBlock` 包含的操作列表就是可迭代组件。一个对象可能包含多个可迭代组件。

对于可迭代组件，提供以下三个函数：

- `MlirY mlirXGetFirst<Y>(MlirX)`：返回列表中的第一个子对象。
- `MlirY mlirYGetNextIn<X>(MlirY)`：返回包含该对象的列表中的下一个子对象；若当前已是列表最后一个对象，则返回空对象。
- `int mlirYIsNull(MlirY)`：若给定对象为空则返回 1。

注意：函数中子对象的名称与其类型名可能一致，也可能不一致。

通过该模式可按如下方式迭代：

```cpp
MlirY iter;
for (iter = mlirXGetFirst<Y>(x); !mlirYIsNull(iter);
     iter = mlirYGetNextIn<X>(iter)) {
  /* 使用 iter */
}
```

## 扩展 API（Extending the API）

### 方言属性与类型的扩展

方言属性与类型可参照内置属性与类型的示例进行扩展，实现代码需放在独立目录中，即 `include/mlir-c/<...>Dialect/` 与 `lib/CAPI/<...>Dialect/`。

核心 API 在 `include/mlir/CAPI/IR` 中提供了实现私有头文件，可用于在核心 IR 组件的不透明 C 结构体与其 C++ 对应物之间转换。`wrap` 函数将 C++ 类转为 C 结构体，`unwrap` 则执行反向转换。

拿到 C++ 对象后，API 实现应借助 `isa` 实现 `mlirXIsAY` 类函数，并在其他 API 调用内部使用 `cast`。

### 接口的扩展

接口可参照 IR 接口的示例实现，并放置在对应的库中（例如通用接口放在 `mlir-c/Interfaces`，方言专属接口放在对应方言库中）。与其他类型层级类似，接口不需要定义自身的对象类型，而是直接操作顶层对象：`MlirAttribute`、`MlirOperation` 与 `MlirType`。

静态接口方法的首个参数应为类的规范标识符：操作用 `MlirStringRef` 传递名称，属性与类型用 `MlirTypeID`，其后跟随接口注册所在的 `MlirContext`。

每个接口都应提供 `mlir<InterfaceName>TypeID()` 函数，可通过 `mlir<Attribute/Operation/Type>ImplementsInterface` 或 `mlir<Attribute/Operation/Type>ImplementsInterfaceStatic` 函数，分别检查对象或类是否实现了该接口。

设计理由：C++ 的 `isa` 仅在对象存在时生效，静态方法通常通过模板分发；而在 `MLIRContext` 中按 `TypeID` 查找的方式即使没有对象也可工作。
