# 特征（Trait）
[目录]

MLIR 构建了完全开放的生态：任意方言都可以自定义适配自身抽象层级的属性、算子与类型。**Trait（特征）** 是一套抽象机制，用于封装大量属性/算子/类型等对象共有的实现细节与固有属性。通过 Trait 可以定义对象的特殊属性与约束，例如算子是否存在副作用、输出类型是否与输入完全一致等。
算子特征的典型示例包括 `Commutative`（可交换）、`Terminator`（终止符）等。下文提供完整的[算子特征清单](#算子特征清单)，包含更多可用特征示例。

## 定义特征
在 C++ 中定义特征时，需要继承对应 IR 类型的 `TraitBase<具体类型, 特征类型>` 基类：
- 属性使用 `AttributeTrait::TraitBase`
- 算子使用 `OpTrait::TraitBase`
- 类型使用 `TypeTrait::TraitBase`

该基类接收两个模板参数：
1.  **ConcreteType（具体类型）**
    挂载该特征的实际派生类类型。
2.  **TraitType（特征类型）**
    正在定义的特征类本身，用于实现**奇异递归模板模式（CRTP）**。

派生特征类仅需接收一个模板参数，对应上面的 `ConcreteType`。特征定义示例如下：
```cpp
template <typename ConcreteType>
class MyTrait : public TraitBase<ConcreteType, MyTrait> {
};
```

算子特征可以提供 `verifyTrait` 或 `verifyRegionTrait` 校验钩子函数，在校验算子时自动调用。两者区别在于校验逻辑是否需要访问区域：若使用后者，会先校验区域内所有算子，再执行该特征的校验。校验执行顺序参考文档：[校验执行顺序](../DefiningDialects/Operations.md/#verification-ordering)。
```cpp
template <typename ConcreteType>
class MyTrait : public OpTrait::TraitBase<ConcreteType, MyTrait> {
public:
  /// 重写 verifyTrait 钩子，为算子增加自定义校验逻辑
  static LogicalResult verifyTrait(Operation *op) {
    // 自定义校验逻辑
  }
};
```

> 注：最佳实践是将 `verifyTrait` / `verifyRegionTrait` 的实现抽离为全局自由函数，避免为每一种算子类型重复实例化模板实现。

算子特征还可提供 `foldTrait` 折叠钩子，算子常量折叠时会调用。仅当算子自身未实现折叠、原生折叠失败或执行原地折叠时，才会执行特征的折叠逻辑。

若算子仅有单个输出结果，会调用如下签名的折叠函数（实现后生效）：
```cpp
template <typename ConcreteType>
class MyTrait : public OpTrait::TraitBase<ConcreteType, MyTrait> {
public:
  /// 重写 foldTrait 钩子，基于特征实现算子常量折叠
  static OpFoldResult foldTrait(Operation *op, ArrayRef<Attribute> operands) {
    // 折叠逻辑
  }
};
```

若算子多输出，或单输出但未实现上面的签名，则会使用以下重载（实现后生效）：
```cpp
template <typename ConcreteType>
class MyTrait : public OpTrait::TraitBase<ConcreteType, MyTrait> {
public:
  /// 重写 foldTrait 钩子，基于特征实现算子常量折叠
  static LogicalResult foldTrait(Operation *op, ArrayRef<Attribute> operands,
                                 SmallVectorImpl<OpFoldResult> &results) {
    // 折叠逻辑
  }
};
```

> 注：最佳实践是将 `foldTrait` 的实现抽离为全局自由函数，避免为每一种算子类型重复实例化模板实现。

### 额外声明与定义
特征可以为挂载它的算子/属性/类型补充成员声明与实现代码。`NativeTrait` 类提供两个字段用于向自动生成的 C++ 类注入代码：
- `extraConcreteClassDeclaration`：填充到生成类的类体内（声明段）；
- `extraConcreteClassDefinition`：填充到生成文件的对应命名空间内（实现段）。

占位符 `$cppClass` 会自动替换为当前生成的 C++ 类名。

该机制的设计目的是将特征专属逻辑统一收拢，避免在每个派生对象上重复编写冗余的声明与实现。

### 带参数的特征
上文演示的是无外部参数、逻辑自包含的基础特征。很多场景下需要传入静态参数控制特征行为。
由于特征派生类仅允许一个模板参数（绑定具体对象类型），参数模板需要做嵌套拆分，示例如下：
```cpp
template <int Parameter>
class MyParametricTrait {
public:
  template <typename ConcreteType>
  class Impl : public TraitBase<ConcreteType, Impl> {
    // Impl 内部可以直接访问外层传入的模板参数 Parameter
  };
};
```

## 挂载特征
定义派生对象（属性/算子/类型）时，只需在基类模板参数末尾追加特征类名，即可完成挂载：
```cpp
// 定义属性 MyAttr，挂载前文的 MyTrait、带参数特征 MyParametricTrait<10>
class MyAttr : public Attribute::AttrBase<MyAttr, ..., MyTrait, MyParametricTrait<10>::Impl> {};

// 定义算子 MyOp，挂载前文的 MyTrait、带参数特征 MyParametricTrait<10>
class MyOp : public Op<MyOp, MyTrait, MyParametricTrait<10>::Impl> {};

// 定义类型 MyType，挂载前文的 MyTrait、带参数特征 MyParametricTrait<10>
class MyType : public Type::TypeBase<MyType, ..., MyParametricTrait<10>::Impl> {};
```

### 在 ODS 框架中挂载算子特征
在 ODS（算子声明框架）中使用算子特征，需要先通过 `NativeOpTrait` / `ParamNativeOpTrait` 声明特征：
- `NativeOpTrait`：普通无参特征；
- `ParamNativeOpTrait`：带参数特征，用于封装内部嵌套 `Impl` 的参数化特征。

TableGen 示例：
```tablegen
// 参数为特征对应的 C++ 类名
def MyTrait : NativeOpTrait<"MyTrait">;

// 第一个参数为外层 C++ 特征类名；第二个参数是字符串形式的参数列表
class MyParametricTrait<int prop>
  : NativeOpTrait<"MyParametricTrait", !cast<string>(!head(parameters))>;
```

随后在算子定义的 `traits` 列表中引用：
```tablegen
def OpWithInferTypeInterfaceOp : Op<...[MyTrait, MyParametricTrait<10>]> { ... }
```

更多细节参考文档：[算子定义](../DefiningDialects/Operations.md)。

## 使用特征
特征会作为派生算子/属性/类型的父类，直接为对象拓展成员方法、静态常量与附加元信息。这些拓展接口可直接调用。
若需要在转换、分析逻辑中不感知具体类型地访问这些能力，则配套使用**接口（Interface）**机制。

通过 `hasTrait<>` 模板方法可查询对象是否挂载指定特征，模板参数传入挂载时使用的特征类：
```cpp
Operation *op = ...;
if (op->hasTrait<MyTrait>() || op->hasTrait<MyParametricTrait<10>::Impl>())
  // 存在对应特征时执行逻辑
  ...;
```

# 算子特征清单
MLIR 内置一套通用特征，提供各类算子通用能力。下面列出所有方言均可直接使用的核心特征，每个特征标题格式说明：
`C++ 特征类名` — `ODS 声明名`（若无 ODS 绑定则省略）

## AffineScope（仿射作用域）
`OpTrait::AffineScope` — `AffineScope`

该特征用于持有区域的算子，标记其区域为多面体优化、仿射方言专用的符号作用域。
满足以下条件的 index 类型 SSA 值，会自动成为该作用域内合法符号：
1. 支配该算子；
2. 定义于算子区域顶层；
3. 作为算子区域参数。

这类符号可作为 `affine.for`、`affine.load`、`affine.store` 等仿射算子的输入或索引参数。
带有该特征的算子所划定的多面体作用域包含其区域内所有算子，但**排除**内部嵌套的、同样标记了 `AffineScope` 的算子。

## AutomaticAllocationScope（自动内存分配作用域）
`OpTrait::AutomaticAllocationScope` — `AutomaticAllocationScope`

标记带区域的算子，其区域为自动内存分配作用域。当程序执行流离开该算子区域时，区域内所有自动分配内存会自动释放。
典型示例：`memref.alloca` 分配的内存，在执行流离开最近一层标记 `AutomaticAllocationScope` 的算子区域时自动回收。
参考文档：[memref.alloca](../Dialects/MemRef.md/#memrefalloca-memrefallocaop)

## Broadcastable（广播兼容）
`OpTrait::ResultsBroadcastableShape` — `ResultsBroadcastableShape`

标记算子输入支持 NumPy 风格广播机制，输出类型会根据广播规则自动推导适配。详情参考文档：[Broadcastable 特征](Broadcastable.md)

## Commutative（可交换）
`OpTrait::IsCommutative` — `Commutative`

标记算子满足交换律：`X op Y` 等价于 `Y op X`。

## ElementwiseMappable（逐元素映射兼容）
`OpTrait::ElementwiseMappable` — `ElementwiseMappable`

用于标量算子，标记该算子可直接作用于向量/张量，向量/张量场景下语义为逐元素计算。
该特征定义一套统一约束，用于标量、向量、张量代码间的相互推导与转换；同时允许为所有符合条件的算子统一实现各类分析、转换逻辑。

> 注：并非所有“逐元素”算子都能使用该特征，**禁止自带广播行为**。精确约束见 `OpTrait::ElementwiseMappable` 源码注释。

## HasParent（限定父算子）
`OpTrait::HasParent<typename ParentOpType>` — `HasParent<string op>` / `ParentOneOf<list<string> opList>`

为算子提供校验接口与查询 API，限制该算子仅能嵌套在 `ParentOpType` 类型算子的区域内。
ODS 支持两种声明：指定单一父算子，或通过 `ParentOneOf` 支持多种可选父算子。

## IsolatedFromAbove（与上层隔离）
`OpTrait::IsIsolatedFromAbove` — `IsolatedFromAbove`

标记算子区域与上层 IR 完全隔离：区域内部**不能捕获、引用**作用域之外定义的 SSA 值。
示例：若 `foo.region_op` 标记该特征，以下代码非法：
```mlir
%result = arith.constant 10 : i32
foo.region_op {
  foo.yield %result : i32
}
```

该特征是 IR 核心结构属性，允许在该算子下调度独立 Pass 流水线。参考：[Pass 管理](../PassManagement)

## MemRefsNormalizable（MemRef 可标准化）
`OpTrait::MemRefsNormalizable` — `MemRefsNormalizable`

标记读写 MemRef 的算子，支持对内存布局做标准化转换。
若关联 MemRef 带有非单位内存布局，可改写算子逻辑，将 MemRef 转为单位标准布局；实现方式是为算子绑定等价的索引表达式，还原原布局逻辑。对应 Pass：`-normalize-memrefs`，参考文档：[Pass 列表](../Passes.md/#-normalize-memrefs)

## Single Block Region（单基本块区域）
`OpTrait::SingleBlock` — `SingleBlock`

提供校验与工具接口，限制算子所有区域仅包含一个基本块。

## Single Block with Implicit Terminator（含隐式终止符的单块区域）
`OpTrait::SingleBlockImplicitTerminator<typename TerminatorOpType>` — `SingleBlockImplicitTerminator<string op>`

继承 `SingleBlock` 约束，额外强制单基本块末尾必须是指定类型的终止算子。

## SymbolTable（符号表）
`OpTrait::SymbolTable` — `SymbolTable`

标记算子内置符号表，用于存放全局符号。参考文档：[符号与符号表](../SymbolsAndSymbolTables.md/#symbol-table)

## Terminator（终止符算子）
`OpTrait::IsTerminator` — `Terminator`

为控制流终止算子提供校验逻辑与配套工具方法。参考文档：[控制流与 SSA CFG 区域](../LangRef.md/#control-flow-and-ssacfg-regions)

## NoTerminator（无需终止符）
`OpTrait::NoTerminator` — `NoTerminator`

取消“区域末尾必须存在终止算子”的约束，要求算子所有区域只能有单个基本块。
典型示例：顶层 `ModuleOp` 模块算子。