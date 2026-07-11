# 数据布局建模（Data Layout Modeling）

数据布局信息使编译器能够解答与特定类型的值在内存中的存储方式相关的问题，例如值的大小或其地址对齐要求。除此之外，它还支持为抽象类型的容器生成各类线性内存寻址方案，以及对向量进行更深入的推导。

数据布局子系统的设计可适配 MLIR 开放的类型与操作体系。在顶层，它由以下部分组成：

*   可由具体数据布局规范实现的**属性接口（attribute interface）**；
*   需由受数据布局约束的类型实现的**类型接口（type interface）**；
*   必须由可作为数据布局作用域（data layout scope，例如模块）的操作实现的**操作接口（operation interface）**；
*   以及用于处理与特定类型无关的数据布局属性的**方言接口（dialect interface）**。

内置类型会经过特殊处理，以降低整体查询开销。同样，内置的 `ModuleOp` 无需通过接口即可支持数据布局。

[TOC]

## 使用方式（Usage）

### 作用域（Scoping）

遵循 MLIR 的嵌套结构，数据布局属性的**作用域**限定在实现了 `DataLayoutOpInterface` 的操作或 `ModuleOp` 操作所属的区域（region）内。这类作用域操作可部分控制数据布局属性，且可携带影响布局的属性，这些属性通常组织在一个数据布局规范（data layout specification）中。

同一类型在不同作用域中可能具有不同的数据布局，包括嵌套在其他作用域内的作用域（例如嵌套在其他模块中的模块）。与此同时，在不包含任何嵌套作用域的给定作用域内，指定类型的数据布局属性是固定的。类型还应具备默认的“原生”数据布局，以应对类型在未提供数据布局作用域的操作之外使用的场景，确保数据布局查询始终能得到有效结果。

### 兼容性与变换（Compatibility and Transformations）

计算布局属性所需的信息可从嵌套作用域中合并而来。例如，外层作用域可为一部分类型定义布局属性，内层作用域为另一部分不相交的类型定义；或者各层作用域可逐步放宽类型的对齐要求。该机制通过数据布局**兼容性（compatibility）**的概念支撑：嵌套作用域中定义的布局应与外层作用域的布局兼容。

MLIR 并不规定特定操作与类型的兼容性定义，而是提供钩子供其实现面向目标与类型的专属检查。例如，可以设定仅允许在嵌套模块中放宽对齐约束（即使用更小的对齐），也可以要求嵌套模块必须完整重定义外层作用域的所有约束。

数据布局兼容性在 IR 变换过程中同样重要。任何会影响数据布局作用域操作的变换，都应维持数据布局的兼容性。确保这一点是变换本身的责任。

### 查询（Queries）

可通过特殊对象 `DataLayout` 执行数据布局属性查询，该对象可针对指定的作用域操作创建。通过这些对象可以与数据布局基础设施交互，并查询对象作用域内指定类型的属性。`DataLayout` 类的签名如下：

```cpp
class DataLayout {
public:
  explicit DataLayout(DataLayoutOpInterface scope);

  llvm::TypeSize getTypeSize(Type type) const;
  llvm::TypeSize getTypeSizeInBits(Type type) const;
  uint64_t getTypeABIAlignment(Type type) const;
  uint64_t getTypePreferredAlignment(Type type) const;
  std::optional<uint64_t> getTypeIndexBitwidth(Type type) const;
};
```

用户可为感兴趣的作用域构造 `DataLayout` 对象。由于数据布局属性在作用域内是固定的，它们仅会在首次请求时计算一次，并缓存起来供后续使用。因此，`DataLayout(op.getParentOfType<DataLayoutOpInterface>()).getTypeSize(type)` 被视为反模式，因为它在使用后便丢弃了缓存。

得益于缓存机制，只要外层作用域的数据布局属性保持不变（即所有祖先操作都未以影响数据布局的方式被修改），`DataLayout` 对象就始终返回有效结果。发生此类修改后，用户应重新创建 `DataLayout` 对象。为辅助验证这一点，在启用断言编译的 MLIR 版本中，`DataLayout` 会断言作用域保持不变。

## 自定义实现（Custom Implementations）

数据布局建模的可扩展性通过一组 MLIR [接口（Interface）](Interfaces.md) 提供。

### 数据布局规范（Data Layout Specifications）

数据布局规范（data layout specification）是一种[属性](LangRef.md/#attributes)，概念上是一组键值对，称为数据布局规范**条目（entry）**。数据布局规范属性实现了下文所述的 `DataLayoutSpecInterface`。每个条目本身也是一个实现了 `DataLayoutEntryInterface` 的属性。

条目包含一个键（可以是 `Type` 或 `StringAttr`）和一个值。键用于将条目与特定类型或方言关联：在处理数据布局属性请求时，某个类型或方言只能看到与其相关的规范条目，且必须通过传入的 `DataLayout` 对象执行任何递归查询。这一设计支持并强化了良好的可组合性，因为各类型无需（也不应）理解其他类型的布局细节。条目的值是任意属性，由具体类型决定。

例如，一个数据布局规范可以是实际的键值对列表，采用类似如下的简单自定义语法：

```mlir
#my_dialect.layout_spec<
  #my_dialect.layout_entry<!my_dialect.type, size=42>,
  #my_dialect.layout_entry<"my_dialect.endianness", "little">,
  #my_dialect.layout_entry<!my_dialect.vector, prefer_large_alignment>>
```

规范与条目属性的具体细节及其语法均由实现决定。

在整个数据布局子系统中，我们使用**类型类（type class）**的概念。它对应给定类型的 C++ 类，例如内置整数对应的 `IntegerType`。MLIR 没有在 IR 中表示类型类的机制。相应地，数据布局条目包含类型类的具体**实例**，例如 `IntegerType{signedness=signless, bitwidth=8}`（IR 中写作 `i8`）或 `IntegerType{signedness=unsigned, bitwidth=32}`（IR 中写作 `ui32`）。

在处理数据布局属性查询时，类型类会收到所有键属于该类型类的条目。例如，`IntegerType` 能看到 `i8`、`si16` 和 `ui32` 的条目，但**不会**看到 `f32` 或 `memref<?xi32>` 的条目（`MemRefType` 同样不会看到 `i32` 的条目）。

这支持了类型专属的“插值”行为：类型类可以根据其他实例的属性，计算**任意**特定类型实例的数据布局属性。仍以整数为例，其对齐方式可通过向上取最接近的、位宽为 2 的幂的整数类型的对齐值来计算。

[include "Interfaces/DataLayoutAttrInterface.md"]

### 数据布局作用域操作（Data Layout Scoping Operations）

为数据布局查询定义作用域、且可用于创建 `DataLayout` 对象的操作，应实现 `DataLayoutOpInterface`。这类操作必须至少提供获取数据布局规范的方式。规范不一定必须作为属性附加在操作上，也可以动态构造；每个 `DataLayout` 对象只会获取一次并缓存。

这类操作还可为数据布局查询提供自定义处理器，无需将查询下传到具体类型即可返回结果，或以面向目标或作用域的方式对类型返回的结果做后处理。借助这些自定义处理器，作用域操作可以（重）定义类型的数据布局属性，而无需修改类型本身——例如当类型定义在其他方言中时。

[include "Interfaces/DataLayoutOpInterface.md"]

### 具备数据布局的类型（Types with Data Layout）

打算自行处理数据布局查询的类型类应实现 `DataLayoutTypeInterface`。该接口为每种数据布局查询提供可重写的钩子。每个钩子都会接收到类型实例、可用于递归查询的 `DataLayout` 对象，以及与该类型类相关的数据布局查询条目列表。即使条目列表为空，钩子也应返回有效结果。这些钩子无法访问查询所在作用域的操作，只能使用传入的条目。

[include "Interfaces/DataLayoutTypeInterface.md"]

### 带数据布局标识符的方言（Dialects with Data Layout Identifiers）

对于与特定类型类无关的数据布局条目，其键是归属于某个方言的标识符（Identifier）。这种情况下，该方言应实现 `DataLayoutDialectInterface`。该方言接口提供钩子，用于验证条目值属性的合法性，以及检查嵌套条目的兼容性。

### 位与字节（Bits and Bytes）

大小相关的钩子提供两个版本：以位（bit）为单位和以字节（byte）为单位。字节版本有默认实现：将位大小除以 8 后向上取整，得到字节大小。专门面向具有不同假设架构的类型可重写该行为。操作可以为所有类型重定义此行为，无需修改类型（包括内置类型）即可为非 8 位字节的场景提供作用域级别的实现。

### 查询分发（Query Dispatch）

数据布局属性查询的整体流程如下：

1.  用户在指定作用域构造 `DataLayout` 对象。构造函数会获取数据布局规范，并将其与外层作用域的规范合并（各层布局应相互兼容）。
2.  用户调用 `DataLayout::query(Type ty)`。
3.  若 `DataLayout` 已有缓存结果，则直接返回。
4.  否则，查询由 `DataLayout` 下传到最近的布局作用域操作。若该操作实现了 `DataLayoutOpInterface`，则查询被转发到 `DataLayoutOpInterface::query(ty, *this, relevantEntries)`，其中相关条目按上述方式计算。若未实现该接口，则它必然是 `ModuleOp`，查询会在将 `ty` 转换为类型接口后，转发到 `DataLayoutTypeInterface::query(dataLayout, relevantEntries)`。
5.  除非操作接口重写了 `query` 钩子，否则查询会继续下传，在将 `ty` 转换为类型接口后交由 `DataLayoutTypeInterface::query(dataLayout, relevantEntries)` 处理。若类型未实现该接口，则会产生不可恢复的致命错误。
6.  类型应始终返回结果，结果沿调用栈向上返回，并由 `DataLayout` 缓存。

## 默认实现（Default Implementation）

数据布局接口的默认实现可直接处理一部分内置类型的查询。

### 内置模块（Built-in Modules）

内置的 `ModuleOp` 最多允许携带一个实现了 `DataLayoutSpecInterface` 的属性。出于效率与分层设计考虑，它并未实现完整的接口。相应地，`DataLayout` 可针对 `ModuleOp` 构造，并与其他实现了该接口的操作一样，以透明的方式处理模块。

### 内置类型（Built-in Types）

以下描述内置类型的默认属性。

内置整数与浮点类型的字节大小按 `ceildiv(bitwidth, 8)`（位宽除以 8 后向上取整）计算。位宽小于 64 的整数类型以及浮点类型的 ABI 对齐值，为向上取最接近的 2 的幂字节数。位宽大于等于 64 的整数类型，其 ABI 对齐值为 4 字节（32 位）。

内置向量的大小计算方式为：首先将**最内层**维度的元素数向上取最接近的 2 的幂，再计算总元素数，最后乘以元素大小。例如，`vector<3xi32>` 与 `vector<4xi32>` 大小相同；`vector<2x3xf32>` 与 `vector<2x4xf32>` 大小相同，但 `vector<3x4xf32>` 与 `vector<4x4xf32>` 大小不同。

向量类型的 ABI 对齐与首选对齐计算方式为：取向量最内层维度，向上取最接近的 2 的幂，乘以字节为单位的元素大小，再将结果向上取最接近的 2 的幂。

> 注意：选择这些值是为了与 [LLVM 的默认数据布局](https://llvm.org/docs/LangRef.html#data-layout)（在引入正式的数据布局建模之前，MLIR 一直沿用该设定）以及 [n 维向量建模](https://mlir.llvm.org/docs/Dialects/Vector/#deeperdive)保持一致。这些值**未来可能发生变化**。

#### `index` 类型

index 类型是一种整数类型，用于例如 `memref` 操作中与目标相关的尺寸信息。其数据布局由单个整数数据布局条目参数化，该条目指定其位宽。例如：

```mlir
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<index, 32>
>} {}
```

指定了 `index` 为 32 位，且 index 相关计算也应使用 32 位精度执行。`index` 的所有其他布局属性与上述同位宽的整数类型一致。

在没有对应条目的情况下，`index` 被假定为 64 位整数。

#### `complex` 类型

默认情况下，复数类型被视为由其元素类型组成的两元素结构体。也就是说，每个元素按其首选对齐值对齐，整个复数类型也按该首选值对齐，且复数类型的大小包含为保证对齐而在元素间添加的可能填充。

### 字节大小（Byte Size）

默认数据布局假定字节为 8 位。

### DLTI 方言（DLTI Dialect）

[DLTI](../Dialects/DLTIDialect/) 方言提供了实现 `DataLayoutSpecInterface` 与 `DataLayoutEntryInterface` 的属性，以及可用于将规范附加到指定操作的方言属性。该属性的验证器会触发规范的验证，并检查嵌套规范之间的兼容性。