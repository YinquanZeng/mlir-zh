# 第 7 章：为 Toy 语言添加复合类型

[TOC]

在[上一章](Ch-6.md)中，我们实现了从 Toy 前端到 LLVM IR 的端到端编译流程。本章我们将扩展 Toy 语言，支持一种新的复合 `struct`（结构体）类型。

## 在 Toy 源码中定义结构体

第一步是定义该类型在 Toy 源语言中的语法。Toy 中结构体类型的通用语法如下：

```toy
# 使用 struct 关键字加名称定义一个结构体
struct MyStruct {
  # 结构体内部是一组变量声明，不带初始化值和形状
  # 成员类型也可以是其他已定义的结构体
  var a;
  var b;
}
```

在函数中，结构体可以像普通变量一样作为变量或参数使用，只需将 `var` 替换为结构体名称即可。结构体的成员通过 `.` 访问运算符访问。结构体类型的值可以通过复合初始化器赋值，即用 `{}` 包裹逗号分隔的多个初始化表达式。示例如下：

```toy
struct Struct {
  var a;
  var b;
}

# 用户定义的泛型函数也可以操作结构体类型
def multiply_transpose(Struct value) {
  # 通过 . 运算符访问结构体的成员
  return transpose(value.a) * transpose(value.b);
}

def main() {
  # 使用复合初始化器创建结构体值
  Struct value = {[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]};

  # 和普通变量一样作为参数传入函数
  var c = multiply_transpose(value);
  print(c);
}
```

## 在 MLIR 中定义结构体类型

相应地，我们也需要在 MLIR 中为结构体类型提供表示。MLIR 没有完全符合需求的内置类型，因此需要自定义类型。我们将结构体简单定义为一组元素类型的匿名容器——结构体的名称和成员名称仅在 Toy 编译器的 AST 层有意义，无需编码到 MLIR 表示中。

### 定义类型类

如[第 2 章](Ch-2.md)所述，MLIR 中的 [`Type`](../../LangRef.md/#type-system) 对象是**值语义类型**，其实际数据存储在内部的存储对象中。`Type` 类本身只是内部 `TypeStorage` 对象的一层简单包装，每个 `TypeStorage` 实例在 `MLIRContext` 中全局唯一化（uniqued）。构造一个 `Type` 的本质，就是构造并唯一化一个存储类实例。

如果新类型包含参数化数据（比如结构体类型需要保存元素类型信息），就需要提供派生的存储类。而没有额外数据的「单例」类型（比如 [`index` 类型](../../Dialects/Builtin.md/#indextype)）不需要自定义存储类，直接使用默认的 `TypeStorage` 即可。

#### 定义存储类

类型存储对象包含了构造和唯一化一个类型实例所需的全部数据。派生存储类必须继承自基类 `mlir::TypeStorage`，并提供一组别名与钩子方法，供 `MLIRContext` 用于唯一化。

下面是结构体类型的存储类定义，每一项必要的要求都在注释中说明：

```cpp
/// Toy 结构体类型的内部存储类
struct StructTypeStorage : public mlir::TypeStorage {
  /// KeyTy 是必须定义的类型，作为存储实例的查询键。
  /// 在唯一化类型存储实例时会使用该类型。
  /// 对于结构体类型，我们按元素类型做结构上的唯一化。
  using KeyTy = llvm::ArrayRef<mlir::Type>;

  /// 类型存储实例的构造函数
  StructTypeStorage(llvm::ArrayRef<mlir::Type> elementTypes)
      : elementTypes(elementTypes) {}

  /// 定义键类型与当前存储实例的比较方法。
  /// 构造新实例时调用，用于检查是否已存在相同键的唯一化实例。
  bool operator==(const KeyTy &key) const { return key == elementTypes; }

  /// 定义键类型的哈希函数，用于存储实例的唯一化。
  /// 注：因为 llvm::ArrayRef 和 mlir::Type 都自带哈希函数，
  /// 该方法其实可以省略，这里仅作演示。
  static llvm::hash_code hashKey(const KeyTy &key) {
    return llvm::hash_value(key);
  }

  /// 从参数集合构造键类型。
  /// 这些参数会在构造存储实例本身时传入，参见下方的 StructType::get 方法。
  /// 注：因为 KeyTy 可以直接由参数构造，该方法也不是必须的。
  static KeyTy getKey(llvm::ArrayRef<mlir::Type> elementTypes) {
    return KeyTy(elementTypes);
  }

  /// 定义构造新存储实例的方法。
  /// 该方法接收一个存储分配器和一个 KeyTy 实例。
  /// 所有动态内存分配都必须使用传入的分配器完成。
  static StructTypeStorage *construct(mlir::TypeStorageAllocator &allocator,
                                      const KeyTy &key) {
    // 将 KeyTy 中的元素拷贝到分配器管理的内存中
    llvm::ArrayRef<mlir::Type> elementTypes = allocator.copyInto(key);

    // 分配存储实例并构造
    return new (allocator.allocate<StructTypeStorage>())
        StructTypeStorage(elementTypes);
  }

  /// 保存结构体的元素类型
  llvm::ArrayRef<mlir::Type> elementTypes;
};
```

#### 定义类型类

存储类定义完成后，就可以定义对外可见的 `StructType` 类——这是我们实际交互的类型接口。

```cpp
/// Toy 结构体类型。表示一组元素类型的集合。
/// MLIR 中所有派生类型都必须继承 CRTP 类 Type::TypeBase。
/// 模板参数依次为：具体类型（StructType）、基类（Type）、存储类（StructTypeStorage）。
class StructType : public mlir::Type::TypeBase<StructType, mlir::Type,
                                               StructTypeStorage> {
public:
  /// 继承 TypeBase 中的必要构造函数
  using Base::Base;

  /// 创建包含指定元素类型的 StructType 实例。
  /// 元素类型数量至少为 1。
  static StructType get(llvm::ArrayRef<mlir::Type> elementTypes) {
    assert(!elementTypes.empty() && "expected at least 1 element type");

    // 调用 TypeBase 中的辅助 get 方法，获取唯一化后的类型实例。
    // 第一个参数是执行唯一化的上下文，后续参数会转发给存储实例。
    mlir::MLIRContext *ctx = elementTypes.front().getContext();
    return Base::get(ctx, elementTypes);
  }

  /// 返回该结构体类型的所有元素类型
  llvm::ArrayRef<mlir::Type> getElementTypes() {
    // getImpl 返回内部存储实例的指针
    return getImpl()->elementTypes;
  }

  /// 返回该结构体包含的元素类型数量
  size_t getNumElementTypes() { return getElementTypes().size(); }
};
```

我们把该类型注册到 `ToyDialect` 的初始化函数中，和注册操作的方式类似：

```cpp
void ToyDialect::initialize() {
  addTypes<StructType>();
}
```

> 重要提示：注册类型时，存储类的完整定义必须可见。

这样我们就可以在从 Toy 生成 MLIR 时使用 `StructType` 了。详见 `examples/toy/Ch7/mlir/MLIRGen.cpp`。

### 在 ODS 中暴露类型

定义新类型后，应当让 ODS 框架感知到它，这样就可以在操作定义中使用该类型，并让方言自动生成相关工具代码。简单示例如下：

```tablegen
// 在 ODS 中定义 Toy 结构体类型，使其可以像 Tensor、MemRef 一样使用。
// 通过 DialectType 标记该类型属于 Toy 方言。
def Toy_StructType :
    DialectType<Toy_Dialect, CPred<"isa<StructType>($_self)">,
                "Toy struct type">;

// 定义 Toy 方言中支持的所有类型集合
def Toy_Type : AnyTypeOf<[F64Tensor, Toy_StructType]>;
```

### 解析与打印

到这里，我们已经可以在 MLIR 生成和变换中使用 `StructType`，但还不能输出或解析 `.mlir` 文件。为此需要添加 `StructType` 的解析与打印支持，方法是重写 `ToyDialect` 上的 `parseType` 和 `printType` 方法。
当类型按上一节的方式在 ODS 中暴露后，这两个方法的声明会自动生成。

```cpp
class ToyDialect : public mlir::Dialect {
public:
  /// 解析一个注册到 Toy 方言的类型
  mlir::Type parseType(mlir::DialectAsmParser &parser) const override;

  /// 打印一个注册到 Toy 方言的类型
  void printType(mlir::Type type,
                 mlir::DialectAsmPrinter &printer) const override;
};
```

这两个方法接收高层的解析器或打印机对象，可以很方便地实现所需功能。在写实现之前，我们先确定结构体类型在 IR 中的打印语法。

根据 [MLIR 语言参考](../../LangRef.md/#dialect-types)，方言类型的通用形式为：`! 方言命名空间 < 类型数据 >`，在满足条件时可以使用更简洁的形式。Toy 的解析器和打印机负责提供 `类型数据` 部分。我们将 `StructType` 定义为如下形式：

```
  struct-type ::= `struct` `<` type (`,` type)* `>`
```

#### 解析实现

解析器的实现如下：

```cpp
/// 解析一个注册到 Toy 方言的类型
mlir::Type ToyDialect::parseType(mlir::DialectAsmParser &parser) const {
  // 按以下格式解析结构体类型：
  //   struct-type ::= `struct` `<` type (`,` type)* `>`

  // 注：所有 MLIR 解析函数都返回 ParseResult。
  // 它是 LogicalResult 的特化，失败时自动转换为布尔值 true，便于链式调用；
  // 也可以显式使用 mlir::failed/mlir::succeeded 进行判断。

  // 解析关键字 struct 和 <
  if (parser.parseKeyword("struct") || parser.parseLess())
    return Type();

  // 解析结构体的元素类型
  SmallVector<mlir::Type, 1> elementTypes;
  do {
    SMLoc typeLoc = parser.getCurrentLocation();
    mlir::Type elementType;
    if (parser.parseType(elementType))
      return nullptr;

    // 校验元素类型必须是张量类型或另一个结构体类型
    if (!isa<mlir::TensorType, StructType>(elementType)) {
      parser.emitError(typeLoc, "element type for a struct must either "
                                "be a TensorType or a StructType, got: ")
          << elementType;
      return Type();
    }
    elementTypes.push_back(elementType);

    // 解析可选的逗号
  } while (succeeded(parser.parseOptionalComma()));

  // 解析 >
  if (parser.parseGreater())
    return Type();
  return StructType::get(elementTypes);
}
```

#### 打印实现

打印机的实现如下：

```cpp
/// 打印一个注册到 Toy 方言的类型
void ToyDialect::printType(mlir::Type type,
                           mlir::DialectAsmPrinter &printer) const {
  // 当前 Toy 方言只有结构体一种自定义类型
  StructType structType = type.cast<StructType>();

  // 按解析器对应的格式打印结构体类型
  printer << "struct<";
  llvm::interleaveComma(structType.getElementTypes(), printer);
  printer << '>';
}
```

继续之前，先看一个简单示例，展示目前已有的功能：

输入 Toy 代码：
```toy
struct Struct {
  var a;
  var b;
}

def multiply_transpose(Struct value) {
}
```

生成的 MLIR：
```mlir
module {
  toy.func @multiply_transpose(%arg0: !toy.struct<tensor<*xf64>, tensor<*xf64>>) {
    toy.return
  }
}
```

### 操作结构体类型

结构体类型定义完成、且支持 IR 往返解析打印后，下一步就是让现有的操作支持结构体类型，并添加必要的新操作。

#### 更新现有操作

部分现有操作（比如 `ReturnOp`）需要更新以支持 `Toy_StructType`：

```tablegen
def ReturnOp : Toy_Op<"return", [Terminator, HasParent<"FuncOp">]> {
  ...
  let arguments = (ins Variadic<Toy_Type>:$input);
  ...
}
```

#### 添加新的 Toy 操作

除了更新现有操作，我们还需要添加几个新操作来提供结构体的具体操作能力。

##### `toy.struct_constant`

该操作用于实例化一个结构体常量。在当前建模中，我们使用一个[数组属性](../../Dialects/Builtin.md/#arrayattr)来保存结构体每个元素对应的常量值。

```mlir
  %0 = toy.struct_constant [
    dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf64>
  ] : !toy.struct<tensor<*xf64>>
```

##### `toy.struct_access`

该操作用于取出结构体值的第 N 个元素。

```mlir
  // 沿用上文的 %0
  %1 = toy.struct_access %0[0] : !toy.struct<tensor<*xf64>> -> tensor<*xf64>
```

有了这些操作，我们再回头看最初的示例：

```toy
struct Struct {
  var a;
  var b;
}

# 用户定义的泛型函数也可以操作结构体类型
def multiply_transpose(Struct value) {
  # 通过 . 运算符访问结构体的成员
  return transpose(value.a) * transpose(value.b);
}

def main() {
  # 使用复合初始化器创建结构体值
  Struct value = {[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]]};

  # 和普通变量一样作为参数传入函数
  var c = multiply_transpose(value);
  print(c);
}
```

最终可以生成完整的 MLIR 模块：

```mlir
module {
  toy.func @multiply_transpose(%arg0: !toy.struct<tensor<*xf64>, tensor<*xf64>>) -> tensor<*xf64> {
    %0 = toy.struct_access %arg0[0] : !toy.struct<tensor<*xf64>, tensor<*xf64>> -> tensor<*xf64>
    %1 = toy.transpose(%0 : tensor<*xf64>) to tensor<*xf64>
    %2 = toy.struct_access %arg0[1] : !toy.struct<tensor<*xf64>, tensor<*xf64>> -> tensor<*xf64>
    %3 = toy.transpose(%2 : tensor<*xf64>) to tensor<*xf64>
    %4 = toy.mul %1, %3 : tensor<*xf64>
    toy.return %4 : tensor<*xf64>
  }
  toy.func @main() {
    %0 = toy.struct_constant [
      dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>,
      dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
    ] : !toy.struct<tensor<*xf64>, tensor<*xf64>>
    %1 = toy.generic_call @multiply_transpose(%0) : (!toy.struct<tensor<*xf64>, tensor<*xf64>>) -> tensor<*xf64>
    toy.print %1 : tensor<*xf64>
    toy.return
  }
}
```

#### 结构体操作的优化

有了操作结构体类型的基本操作后，也随之出现了大量新的常量折叠机会。

内联之后，上一节的 MLIR 模块大致变成这样：

```mlir
module {
  toy.func @main() {
    %0 = toy.struct_constant [
      dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>,
      dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
    ] : !toy.struct<tensor<*xf64>, tensor<*xf64>>
    %1 = toy.struct_access %0[0] : !toy.struct<tensor<*xf64>, tensor<*xf64>> -> tensor<*xf64>
    %2 = toy.transpose(%1 : tensor<*xf64>) to tensor<*xf64>
    %3 = toy.struct_access %0[1] : !toy.struct<tensor<*xf64>, tensor<*xf64>> -> tensor<*xf64>
    %4 = toy.transpose(%3 : tensor<*xf64>) to tensor<*xf64>
    %5 = toy.mul %2, %4 : tensor<*xf64>
    toy.print %5 : tensor<*xf64>
    toy.return
  }
}
```

可以看到多个 `toy.struct_access` 操作直接访问 `toy.struct_constant`。
如[第 3 章](Ch-3.md)的 FoldConstantReshape 优化所述，我们可以为这些 Toy 操作添加折叠器：在操作定义中开启 `hasFolder` 标志，并实现 `*Op::fold` 方法。

```cpp
/// 常量折叠：ConstantOp
OpFoldResult ConstantOp::fold(FoldAdaptor adaptor) { return value(); }

/// 常量折叠：StructConstantOp
OpFoldResult StructConstantOp::fold(FoldAdaptor adaptor) {
  return value();
}

/// 常量折叠：访问常量结构体的 StructAccessOp
OpFoldResult StructAccessOp::fold(FoldAdaptor adaptor) {
  auto structAttr = dyn_cast_or_null<mlir::ArrayAttr>(adaptor.getInput());
  if (!structAttr)
    return nullptr;

  size_t elementIndex = index().getZExtValue();
  return structAttr[elementIndex];
}
```

为了让 MLIR 在折叠 Toy 操作时能生成正确的常量操作（张量类型生成 `ConstantOp`，结构体类型生成 `StructConstant`），我们还需要重写方言钩子 `materializeConstant`。它让通用的 MLIR 基础设施可以在需要时为 Toy 方言创建常量。

```cpp
mlir::Operation *ToyDialect::materializeConstant(mlir::OpBuilder &builder,
                                                 mlir::Attribute value,
                                                 mlir::Type type,
                                                 mlir::Location loc) {
  if (isa<StructType>(type))
    return StructConstantOp::create(builder, loc, type,
                                            cast<mlir::ArrayAttr>(value));
  return ConstantOp::create(builder, loc, type,
                                    cast<mlir::DenseElementsAttr>(value));
}
```

完成以上工作后，无需修改任何编译流水线，就可以直接将结构体代码降级到 LLVM。优化后的最终 IR 如下：

```mlir
module {
  toy.func @main() {
    %0 = toy.constant dense<[[1.000000e+00, 2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf64>
    %1 = toy.transpose(%0 : tensor<2x3xf64>) to tensor<3x2xf64>
    %2 = toy.mul %1, %1 : tensor<3x2xf64>
    toy.print %2 : tensor<3x2xf64>
    toy.return
  }
}
```

你可以编译 `toyc-ch7` 自行验证：
`toyc-ch7 test/Examples/Toy/Ch7/struct-codegen.toy -emit=mlir`

关于自定义类型定义的更多细节，可参考 [定义属性与类型](../../DefiningDialects/AttributesAndTypes.md)。