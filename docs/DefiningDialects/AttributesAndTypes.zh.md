# 定义方言属性与类型
本文档讲解如何定义方言的[属性](../LangRef.md/#attributes)与[类型](../LangRef.md/#type-system)。

[目录]

## MLIR语言参考速览
在正式讲解属性、类型的定义方法前，先快速回顾《MLIR语言参考手册》中的核心概念。

### 属性（Attribute）
属性用于在算子上存储常量数据，作用场景不允许使用变量。
例如 `arith.cmpi` 比较算子的判断谓词、`arith.constant` 常量算子的底层数值。
每个算子都自带属性字典，将一组属性名与对应属性值一一绑定。

### 类型（Type）
MLIR中所有SSA值（算子输出结果、基本块参数）都由类型系统赋予类型。
MLIR采用开放类型系统，没有固定类型清单，对类型表达的抽象概念不设限制。
以算术加法算子 `arith.addi` 为例：
```mlir
  %result = arith.addi %lhs, %rhs : i64
```
该算子接收两个SSA输入值 `%lhs`、`%rhs`，输出单个SSA值 `%result`；输入输出均为 `i64` 类型，属于内置整数类型 `Builtin IntegerType`。

## 属性与类型基础概念
MLIR中的C++属性、类型类（和算子等其他核心对象一致）均为**值语义类型**。
这意味着 `Attribute`、`Type` 实例以值拷贝方式传递，而非指针/引用传递。
`Attribute`/`Type` 本质是一层包装器，内部封装存储对象；所有存储对象会在同一个 `MLIRContext` 内全局唯一化（去重）。

属性和类型的定义框架几乎完全一致，仅少量场景存在差异。
因此本文会同步讲解二者的定义流程，并配套对应示例；存在明显区分的地方会单独标注说明。

一处关键差异：通过声明式TableGen定义生成C++类时，**属性**需要在`CMakeLists.txt`额外添加编译目标；自定义类型无需额外配置，下文会详述。

### 新增属性/类型定义
前文提到，MLIR的属性、类型对象为值语义，包装存放真实数据的内部存储结构。
和算子一样，属性、类型通过 **TableGen** 声明式定义。TableGen是一套通用描述语言，配套工具用于维护领域专用记录。
建议先阅读 [TableGen程序员参考手册](https://llvm.org/docs/TableGen/ProgRef.html)，熟悉其语法与基础构造。

定义新属性/类型，只需分别实例化 `AttrDef`（属性定义）或 `TypeDef`（类型定义）模板类；每一个实例对应唯一的属性/类型C++类。

下面分别给出类型、属性示例。工程上建议将属性、类型拆分至不同`.td`文件，实现代码解耦与分层；该规范同样适用于接口、算子等所有MLIR构造。

#### 类型示例 TableGen
```tablegen
// 引入定义类型所需的基础TableGen组件
include "mlir/IR/AttrTypeBase.td"

// 为当前方言统一定义类型基类
// 无需每次定义类型时重复传入方言，也可预定义通用特征
class MyDialect_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<My_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

// 自定义整数类型，带位宽参数
def My_IntegerType : MyDialect_Type<"Integer", "int"> {
  let summary = "任意精度、上限固定的整数类型";
  let description = [{
    整数类型携带指定位宽参数。
  }];
  /// 定义单个参数：无符号整数位宽
  let parameters = (ins "unsigned":$width);

  /// 声明文本打印格式，自动生成解析器与打印器逻辑
  /// 最终IR打印效果示例：!my.int<10> 代表10位整数
  let assemblyFormat = "`<` $width `>`";

  /// 开启参数合法性校验函数生成
  let genVerifyDecl = 1;

  /// 启用助记符别名，汇编打印时自动生成类型别名
  let genMnemonicAlias = 1;
}
```

#### 属性示例 TableGen
```tablegen
// 引入定义属性所需的基础TableGen组件
include "mlir/IR/AttrTypeBase.td"

// 为当前方言统一定义属性基类
class MyDialect_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<My_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

// 自定义整数属性，携带类型、数值两个参数
def My_IntegerAttr : MyDialect_Attr<"Integer", "int"> {
  let summary = "存储整数值的属性";
  let description = [{
    整数字面量属性，承载指定整型的数值。
  }];
  /// 两个参数：属性自带类型参数、APInt数值
  /// 自带类型参数会被汇编格式特殊处理
  let parameters = (ins AttributeSelfTypeParameter<"">:$type, APIntParameter<"">:$value);

  /// 自定义构造器：可从传入的Type自动推导MLIRContext，无需手动传入
  let builders = [
    AttrBuilderWithInferredContext<(ins "Type":$type,
                                        "const APInt &":$value), [{
      return $_get(type.getContext(), type, value);
    }]>
  ];

  /// 汇编文本格式，自动生成解析/打印逻辑
  /// 示例：#my.int<50> : !my.int<32> 代表32位整型、值为50
  /// 自带类型参数不写在格式内，由属性末尾可选冒号类型自动推导
  let assemblyFormat = "`<` $value `>`";

  /// 生成参数校验函数声明
  let genVerifyDecl = 1;

  /// 不自动生成默认构造器，使用自定义构造逻辑
  let skipDefaultBuilders = 1;

  /// 开启助记符别名生成
  let genMnemonicAlias = 1;
}
```

### C++类名
TableGen自动生成的C++类名默认规则：
- 属性：`<类名参数>Attr`
- 类型：`<类名参数>Type`

以上示例中，传入基类的`name`模板参数即为类名前缀，最终生成 `IntegerType`、`IntegerAttr`。
可通过 `cppClassName` 字段手动覆盖生成类名。

### CMake编译目标
若在`CMakeLists.txt`使用 `add_mlir_dialect()` 注册方言，**自定义类型**的代码会自动生成，输出文件为 `<方言名>Types.h.inc`。

而**自定义属性**需要额外添加两组TableGen编译目标：
```cmake
mlir_tablegen(<Your Dialect>AttrDefs.h.inc -gen-attrdef-decls 
              -attrdefs-dialect=<Your Dialect>)
mlir_tablegen(<Your Dialect>AttrDefs.cpp.inc -gen-attrdef-defs 
              -attrdefs-dialect=<Your Dialect>)
add_public_tablegen_target(<Your Dialect>AttrDefsIncGen)
```
代码中使用自定义属性时，必须引入生成的 `<方言名>AttrDefs.h.inc` 文件。

### 文档注释
`summary`、`description` 字段用于给属性/类型提供用户文档：
- `summary`：单行简短概述
- `description`：完整详细说明

该文档可自动导出为方言Markdown文档，LLVM官方MLIR内置方言均采用该机制。

### 助记符 mnemonic
前文示例传入的 `attrMnemonic` / `typeMnemonic` 即为助记符，用于IR解析时快速分发匹配对应属性/类型类。
该字段为可选；不定义时可手动手写完整解析、打印逻辑，但绝大多数场景都会借助助记符简化开发。

### 参数 parameters
`parameters` 字段是可变长列表，存放属性/类型的全部参数。
若不声明任何参数，该类型/属性为**单例**（全局仅存在唯一实例）。

参数书写格式：`"C++类型":$参数名`。
若参数底层C++类型在存储构造时需要堆内存分配，需满足以下任意一条：
1. 不直接写原生C++字符串，改用 `AttrParameter` / `TypeParameter` 模板类，可自定义内存分配逻辑；典型例子：`StringRefParameter`、`ArrayRefParameter`。
2. `genAccessors` 设为1（默认开启），自动生成每个参数的取值接口（例如上文类型示例的 `int getWidth() const`）。
3. `hasCustomStorageConstructor` 设为1，存储类仅生成构造函数声明，开发者自行实现内存分配逻辑。

#### AttrParameter / TypeParameter / AttrOrTypeParameter
这类模板类为参数附加扩展能力，适用于复杂参数、带约束校验的场景，可配置：
- 文档描述、语法说明
- 底层C++类型
- 存储构造器自定义分配逻辑
- 两参数实例相等性比较函数

区分：
- `AttrParameter`：仅用于属性参数
- `TypeParameter`：仅用于类型参数
- `AttrOrTypeParameter`：属性、类型通用参数模板

##### 典型踩坑示例
```tablegen
let parameters = (ins "ArrayRef<int>":$dims);
```
这段代码看似正常，但极易引发野指针错误。
默认存储构造函数只会浅拷贝参数值，不会处理引用类型生命周期。
如果 `ArrayRef` 底层数据生命周期短于 `MLIRContext`，使用该属性/类型时会触发释放后使用（use-after-free）。
无法保证生命周期时，必须分配内存将数据拷贝进上下文，例如 `dims = allocator.copyInto(dims)`。

正确写法，自定义数组整型参数模板：
```tablegen
def ArrayRefIntParam : TypeParameter<"::llvm::ArrayRef<int>", "整数数组"> {
  let allocator = "$_dst = $_allocator.copyInto($_self);";
}
// 使用方式
let parameters = (ins ArrayRefIntParam:$dims);
```

参数模板支持两个自定义代码块，内置替换变量：
1. `allocator` 内存分配块
   - `$_allocator`：存储分配器
   - `$_dst`：存放分配后数据的变量
2. `comparator` 相等比较块
   - `$_lhs`：左参数实例
   - `$_rhs`：右参数实例

MLIR内置常用专用参数模板：
- `APFloatParameter`：浮点数值
- `StringRefParameter<描述>`：字符串引用
- `ArrayRefParameter<元素类型, 描述>`：值类型数组
- `SelfAllocationParameter<描述>`：自带`allocateInto`分配接口的C++类
- `ArrayRefOfSelfAllocationParameter<元素类型, 描述>`：自分配对象数组
- `AttributeSelfTypeParameter`：特殊属性参数，取自属性末尾冒号后的类型

### 特征 Traits
和算子一样，属性、类型可挂载 `Trait` 混入类，附加通用成员方法与数据。
通过基类末尾 `traits` 列表传入；更多特征定义与使用见《特征文档》。

### 接口 Interfaces
属性、类型可挂载自定义接口，提供虚函数调用入口。添加方式与Traits完全一致，填入 `AttrDef` / `TypeDef` 的 `traits` 参数列表；详情参考《接口文档》。

### 构造器 Builders
TableGen会根据参数列表自动生成两类构造器 `get` / `getChecked`，用于创建属性/类型实例。
示例定义：
```tablegen
def MyAttrOrType : ... {
  let parameters = (ins "int":$intParam);
}
```
自动生成代码：
```cpp
// get：直接创建实例，参数非法会断言崩溃
static MyAttrOrType get(MLIRContext *context, int intParam);

// genVerifyDecl开启后额外生成
// getChecked：失败返回空，不会触发断言，可用于容错解析
static MyAttrOrType getChecked(function_ref<InFlightDiagnostic()> emitError,
                               MLIRContext *context, int intParam);
```
若自动生成构造器与自定义逻辑冲突，设置 `skipDefaultBuilders = 1` 关闭默认构造器生成。

#### 自定义构造器
默认构造器仅覆盖简单场景，复杂需求可通过 `builders` 字段自定义构造函数列表：
- 类型使用 `TypeBuilder`
- 属性使用 `AttrBuilder`

自定义类型构造器完整示例（属性逻辑完全一致，仅替换为AttrBuilder）：
```tablegen
def MyType : ... {
  let parameters = (ins "int":$intParam);

  let builders = [
    TypeBuilder<(ins "int":$intParam)>,
    TypeBuilder<(ins CArg<"int", "0">:$intParam)>,
    TypeBuilder<(ins CArg<"int", "0">:$intParam), [{
      // 内联编写get函数实现体
      return Base::get($_ctxt, intParam);
    }]>,
    TypeBuilderWithInferredContext<(ins "Type":$typeParam), [{
      // 自动从入参推导MLIRContext，无需手动传入
      return Base::get(typeParam.getContext(), ...);
    }]>,
    TypeBuilder<(ins "int":$intParam), [{}], "IntegerType">,
  ];
}
```
ODS中 `ins` 是TableGen dag语法，描述函数入参，支持普通类型字符串与 `CArg`（带默认值参数）。

1. 基础构造器
```tablegen
TypeBuilder<(ins "int":$intParam)>
```
```cpp
static MyType get(::mlir::MLIRContext *context, int intParam);
```
仅生成声明，实现需要开发者手写。

2. 带默认参数
```tablegen
TypeBuilder<(ins CArg<"int", "0">:$intParam)>
```
```cpp
static MyType get(::mlir::MLIRContext *context, int intParam = 0);
```

3. 内联实现构造函数
```tablegen
TypeBuilder<(ins CArg<"int", "0">:$intParam), [{
  return Base::get($_ctxt, intParam);
}]>
```
自动生成函数定义，`$_ctxt` 代指MLIRContext入参。

4. 自动推导上下文
```tablegen
TypeBuilderWithInferredContext<(ins "Type":$typeParam), [{
  return Base::get(typeParam.getContext(), ...);
}]>
```
生成接口不再携带 `MLIRContext*` 参数，自动从入参提取上下文。
```cpp
static MyType get(Type typeParam);
```

5. 自定义返回类型
```tablegen
TypeBuilder<(ins "int":$intParam), [{}], "IntegerType">
```
构造函数返回值不再是自身类型，用于折叠、规范化场景：
```cpp
static IntegerType get(::mlir::MLIRContext *context, int intParam);
```

### 解析与打印逻辑
定义`mnemonic`助记符后，可通过 `hasCustomAssemblyFormat`、`assemblyFormat` 配置IR打印语法。
无参数的属性/类型无需配置，直接使用助记符作为文本。

每个方言会自动生成两组分发函数，分别负责解析、打印：
```cpp
// 属性分发接口
static ParseResult generatedAttributeParser(DialectAsmParser& parser, StringRef *mnemonic, Type attrType, Attribute &result);
static LogicalResult generatedAttributePrinter(Attribute attr, DialectAsmPrinter& printer);

// 类型分发接口
static ParseResult generatedTypeParser(DialectAsmParser& parser, StringRef *mnemonic, Type &result);
static LogicalResult generatedTypePrinter(Type type, DialectAsmPrinter& printer);
```
需要在方言 `printType` / `parseType` 中调用上述分发函数；若所有属性、类型都配置了助记符，可开启ODS方言选项 `useDefaultAttributePrinterParser` / `useDefaultTypePrinterParser` 自动绑定。

若不配置助记符、打印格式相关字段，不会生成解析打印代码，开发者必须手动实现方言的 `parseAttribute`/`printAttribute`、`parseType`/`printType`。

#### hasCustomAssemblyFormat 手动自定义打印解析
助记符配合 `hasCustomAssemblyFormat = 1`，代表完全手写C++解析、打印函数。
自动在类内生成对应声明，由开发者填充实现：

**类型接口**
```cpp
static Type MyType::parse(AsmParser &parser)
void MyType::print(AsmPrinter &p) const
```
**属性接口**
```cpp
static Attribute MyAttr::parse(AsmParser &parser, Type attrType)
void MyAttr::print(AsmPrinter &p) const
```
自定义打印函数支持换行缩进，但官方MLIR内置方言不推荐多行格式；自定义方言可用于多层嵌套提升可读性。

#### assemblyFormat 声明式打印格式
通过文本模板自动生成解析、打印逻辑，模板由三类元素组成：
1. 字面量：反引号包裹关键字、符号 `` `<` `` `` `=` ``
2. 参数变量：`$参数名`，绑定定义的参数
3. 指令：关键字+可选参数，控制特殊打印/解析行为

示例：
```tablegen
def MyType : TypeDef<My_Dialect, "MyType"> {
  let mnemonic = "my_type";
  let parameters = (ins "int":$count, "AffineMap":$map);
  let assemblyFormat = "`<` $count `,` `map` `=` $map `>`";
}
```
IR打印结果：
```mlir
!my_dialect.my_type<42, map = affine_map<(i, j) -> (j, i)>>
```

##### 参数打印与解析规则
绝大多数基础C++类型自带默认打印、解析逻辑，无需额外配置：
- 默认打印：`$_printer << $_self`，`$_printer` 为打印器，`$_self` 为参数值
- 默认解析：`FieldParser<$C++类型>::parse($_parser)`，`$_parser` 为解析器

两种方式扩展自定义类型的解析打印逻辑：
1. C++重载运算符/FieldParser特化
```cpp
using MyParameter = std::pair<int, int>;

AsmPrinter &operator<<(AsmPrinter &printer, MyParameter param) {
  printer << param.first << " * " << param.second;
}

template <> struct FieldParser<MyParameter> {
  static FailureOr<MyParameter> parse(AsmParser &parser) {
    int a, b;
    if (parser.parseInteger(a) || parser.parseStar() || parser.parseInteger(b))
      return failure();
    return MyParameter(a, b);
  }
};
```
2. ODS参数模板内定义printer/parser
```tablegen
def MyParameter : TypeParameter<"std::pair<int, int>", "整数二元组"> {
  let printer = [{ $_printer << $_self.first << " * " << $_self.second }];
  let parser = [{ [&] -> FailureOr<std::pair<int, int>> {
    int a, b;
    if ($_parser.parseInteger(a) || $_parser.parseStar() || $_parser.parseInteger(b))
      return failure();
    return std::make_pair(a, b);
  }() }];
}
```
使用该参数的类型，IR展示效果：
```mlir
!my_dialect.my_type<42 * 24>
```

###### 非POD参数
非平凡数据类型（引用、容器）需要配置 `cppStorageType` 作为临时存储载体，拷贝至分配器。
例如：
- `StringRefParameter` 底层存储类型：`std::string`
- `ArrayRefParameter` 底层存储类型：`SmallVector`

解析器返回值必须是 `FailureOr<存储类型>`。
可重写 `convertFromStorage` 自定义存储类型到业务类型的转换逻辑，默认直接隐式转换 `$_self`。

###### 可选参数与默认值参数
参数可配置默认值，等于默认值时IR中省略打印。
- `DefaultValuedParameter<类型, 默认值代码>`：固定默认常量
- `OptionalParameter<类型>`：默认空值（`std::nullopt` / nullptr）

可选组语法：`(模板内容^)?`，`^`标记锚点参数，锚点存在则打印括号内内容，否则打印替代分支。
示例：
```tablegen
let parameters = (ins DefaultValuedParameter<"Optional<int>", "5">:$a)
let mnemonic = "default_valued";
let assemblyFormat = "(`<` $a^ `>`)?";
```
IR效果：
```mlir
!test.default_valued     // a=5，省略
!test.default_valued<10> // a=10，展示
```
默认值可引用前文参数、上下文 `$_ctxt`：
```tablegen
// 引用上下文
DefaultValuedParameter<"IntegerType", "IntegerType::get($_ctxt, 32)">
// 引用前置参数
let parameters = (ins
  "IntegerAttr":$value,
  DefaultValuedParameter<"Type", "$value.getType()">:$type
);
```

###### 属性自带类型参数 AttributeSelfTypeParameter
属性语法允许在末尾通过 `:` 附加类型，该类型会自动存入 `AttributeSelfTypeParameter` 参数，全局仅能定义一个。
默认值为 `NoneType::get($_ctxt)`。
若要自动打印末尾类型，属性必须挂载 `TypedAttrInterface`。

示例定义：
```tablegen
def MyExternAttr : AttrDef<MyDialect, "MyExtern", [TypedAttrInterface]> {
  let parameters = (AttributeSelfTypeParameter<"">:$type);
  let mnemonic = "extern";
  let assemblyFormat = "";
}
```
IR效果：
```mlir
#my_dialect.extern
#my_dialect.extern : i32
#my_dialect.extern : tensor<4xi32>
#my_dialect.extern : !my_dialect.my_type
```

##### 汇编格式内置指令
1. `params`：代指全部普通参数（不含属性自带类型），逗号分隔打印
```tablegen
def MyPairType : TypeDef<My_Dialect, "MyPairType"> {
  let parameters = (ins "int":$a, "int":$b);
  let mnemonic = "pair";
  let assemblyFormat = "`<` params `>`";
}
// IR：!my_dialect.pair<42, 24>
```
2. `qualified($变量)`：完整限定打印，附带方言+助记符前缀
```mlir
!my_dialect.outer<pair : <42, 24>>
!my_dialect.outer_qual<pair : !mydialect.pair<42, 24>>
```
3. `struct(参数列表)`：键值对无序解析、按声明顺序打印
```tablegen
let assemblyFormat = "`<` $sym_name `->` struct($a, $b, $c) `>`";
```
IR中参数顺序任意，打印固定按定义顺序：
```mlir
!my_dialect.struct<"foo" -> a = 1, b = 2, c = 3>
!my_dialect.struct<"foo" -> b = 2, c = 3, a = 1>
```
`struct(params)` 代表全部参数生成键值对。
4. `custom<函数名>(参数)`：调用用户手写解析/打印函数
5. `ref($变量)`：在custom指令内引用前面绑定的参数

###### custom与ref指令
`custom<Foo>($foo)` 自动生成函数调用签名：
```cpp
ParseResult parseFoo(AsmParser &parser, int &foo);
void printFoo(AsmPrinter &printer, int foo);
```
若参数类型无默认构造，解析函数入参为 `FailureOr<T>&`。
通过 `ref($变量)` 传递前置参数至自定义函数：
```tablegen
custom<Bar>($bar, ref($foo))
```
对应签名：
```cpp
ParseResult parseBar(AsmParser &parser, int &bar, int foo);
void printBar(AsmPrinter &printer, int bar, int foo);
```
custom指令支持传入常量代码字符串作为参数。

### 合法性校验 Verification
开启 `genVerifyDecl = 1` 自动生成校验接口：
1. 静态校验函数
```cpp
static LogicalResult verify(function_ref<InFlightDiagnostic()> emitError, 参数列表...)
```
构造器 `getChecked` 内部自动调用该函数；校验失败返回空实例，不会崩溃断言。

### 存储类 Storage Classes
存储类存放属性/类型所有唯一化所需数据，在MLIRContext全局唯一常驻；`Attribute`/`Type` 仅为轻量包装器，通过 `getImpl()` 获取底层存储指针。

绝大多数场景存储类自动生成；如需手动实现，设置 `genStorageClass = 0`，可通过 `storageClass`、`storageNamespace` 自定义类名与命名空间（默认detail）。

#### 手动定义存储类规范
1. 继承基类：`AttributeStorage` / `TypeStorage`
2. 别名 `KeyTy`：唯一标识实例的键类型（tuple/结构体）
3. `construct` 静态分配函数：分配存储实例
4. `operator==(const KeyTy&)`：键相等判断
5. `getKey`（可选）：入参转为键对象
6. `hashKey`（可选）：键哈希函数
7. `getAsKey`：从存储实例提取键

完整存储类示例：
```cpp
struct ComplexTypeStorage : public TypeStorage {
  ComplexTypeStorage(unsigned nonZeroParam, Type integerType)
      : nonZeroParam(nonZeroParam), integerType(integerType) {}

  using KeyTy = std::pair<unsigned, Type>;
  bool operator==(const KeyTy &key) const {
    return key == KeyTy(nonZeroParam, integerType);
  }
  static llvm::hash_code hashKey(const KeyTy &key) {
    return llvm::hash_combine(key.first, key.second);
  }
  static KeyTy getKey(unsigned nonZeroParam, Type integerType) {
    return KeyTy(nonZeroParam, integerType);
  }
  static ComplexTypeStorage *construct(StorageAllocator &allocator, const KeyTy &key) {
    return new (allocator.allocate<ComplexTypeStorage>())
        ComplexTypeStorage(key.first, key.second);
  }
  KeyTy getAsKey() const {
    return KeyTy(nonZeroParam, integerType);
  }
  unsigned nonZeroParam;
  Type integerType;
};
```

### 可变属性与类型
属性、类型本身全局唯一、不可修改。但支持**可变参数**，创建后可修改；可变参数不参与全局唯一化键KeyTy。

> 备注：当前声明式TableGen暂不支持可变参数，需完全手写C++存储与类型类。

#### 可变存储类规范
在基础存储要求外，额外实现：
1. 可变成员不放入 `KeyTy` 键
2. `mutate` 成员函数：修改可变字段，使用分配器处理动态内存，返回成功/失败状态
```cpp
LogicalResult mutate(StorageAllocator &allocator, Args ...&& args)
```

递归类型可变存储示例：
```cpp
struct RecursiveTypeStorage : public TypeStorage {
  using KeyTy = StringRef;
  RecursiveTypeStorage(StringRef name) : name(name), containedType(nullptr) {}
  bool operator==(const KeyTy &key) const { return key == name; }
  static RecursiveTypeStorage *construct(StorageAllocator &allocator, const KeyTy &key) {
    return new (allocator.allocate<RecursiveTypeStorage>())
        RecursiveTypeStorage(allocator.copyInto(key));
  }
  LogicalResult mutate(StorageAllocator &, Type body) {
    if (containedType && containedType != body)
      return failure();
    containedType = body;
    return success();
  }
  StringRef name;
  Type containedType;
};
```

#### 可变类型外层封装类
`Type::TypeBase` 内置 `mutate` 方法，转发至底层存储mutate接口：
```cpp
class RecursiveType : public Type::TypeBase<RecursiveType, Type, RecursiveTypeStorage> {
public:
  using Base::Base;
  static RecursiveType get(MLIRContext *ctx, StringRef name) {
    return Base::get(ctx, name);
  }
  void setBody(Type body) {
    LogicalResult result = Base::mutate(body);
    assert(succeeded(result) && "重复修改已初始化递归类型");
    (void) result;
  }
  Type getBody() { return getImpl()->containedType; }
  StringRef getName() { return getImpl()->name; }
};
```

### 额外类代码扩展 extraClassDeclaration / extraClassDefinition
TableGen自动生成大部分逻辑，但复杂场景需要手写自定义成员：
- `extraClassDeclaration`：插入到生成类的头文件声明区
- `extraClassDefinition`：插入到`.cpp`实现文件命名空间内
内置替换变量 `$cppClass` 代指当前属性/类型类名。

该机制面向高阶自定义场景；通用需求建议完善MLIR基础设施而非手写扩展。

### 汇编助记符别名
属性、类型可启用别名简化IR书写，通过 `OpAsmAttrInterface` / `OpAsmTypeInterface` 实现。
最简单方式：开启 `genMnemonicAlias = 1`，自动以助记符作为打印别名。

### 向方言注册属性与类型
定义完成后，必须在方言 `initialize()` 中注册，且注册时存储类完整定义必须可见。
```cpp
void MyDialect::initialize() {
  // 注册属性
  addAttributes<
#define GET_ATTRDEF_LIST
#include "MyDialect/Attributes.cpp.inc"
  >();
  // 注册类型
  addTypes<
#define GET_TYPEDEF_LIST
#include "MyDialect/Types.cpp.inc"
  >();
}
```