# 定义方言（Dialects）
本文档讲解如何定义[方言](../LangRef.md/#dialects)

[TOC]

## MLIR语言参考快速回顾
在正式讲解各类构造定义前，先快速回顾《MLIR语言参考手册》的核心内容。

方言是对接、拓展MLIR生态的核心机制，用户可以通过方言自定义全新的[属性](../LangRef.md/#attributes)、[算子](../LangRef.md/#operations)与[类型](../LangRef.md/#type-system)。
方言可用于建模各类抽象层级：从基础算术运算[arith方言](../Dialects/ArithOps.md)，到模式重写专用[PDL方言](../Dialects/PDLOps.md)，是MLIR最核心的基础组件之一。

## 定义一个方言
从最底层实现来讲，在MLIR中定义方言只需要对C++ `Dialect`基类做派生特化即可，头文件地址：
[C++ Dialect 基类头文件](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/Dialect.h)

但MLIR提供了一套基于[TableGen](https://llvm.org/docs/TableGen/index.html)的强大声明式定义工具链。TableGen是一种通用领域专用语言，配套工具可统一管理领域内各类记录。
通过声明式定义，工具会自动生成所有重复的样板C++代码；后续修改方言配置时维护成本大幅降低，同时还附带文档自动生成等拓展能力。
因此，官方推荐使用声明式TableGen方案新建方言，也是本文档重点讲解的方式。
阅读下文前，强烈建议先阅读[TableGen程序员参考手册](https://llvm.org/docs/TableGen/ProgRef.html)，熟悉其语法与基础构造。

下面给出最简方言定义示例。**最佳实践**：将方言主类定义放在独立`.td`文件中，与方言下属属性、算子、类型等子组件拆分存放。
好处：
1. 分层清晰，解耦各组件；
2. 避免工具重复生成同类构造的重复定义。
该分层规范适用于所有MLIR构造，包括[接口（Interface）](../Interfaces.md)。

```tablegen
// 引入定义方言所需的基础TableGen模板
include "mlir/IR/DialectBase.td"

// 最简方言定义示例
def MyDialect : Dialect {
  let summary = "我方言的单行简短介绍。";
  let description = [{
    我方言是一套十分重要的方言。本段落为详细完整说明，记录该方言所有关键信息。
  }];

  /// 方言命名空间，用于隔离方言内所有子组件，例如算子 `my_dialect.foo`
  let name = "my_dialect";

  /// 方言及其所有子组件生成代码所在的C++命名空间
  let cppNamespace = "::my_dialect";
}
```

上面仅展示极简方言配置，方言还支持大量拓展能力，按需选用即可。

### 初始化逻辑 Initialization
每个方言必须实现初始化钩子函数，作用是在方言实例构造时完成：注册属性、算子、类型、挂载自定义接口，以及其他所有初始化逻辑。
TableGen会自动声明该钩子，用户自行实现函数体，固定函数格式如下：
```cpp
void MyDialect::initialize() {
  // 方言所有初始化逻辑写在此处
}
```

### 文档配置 Documentation
`summary`与`description`字段用于方言对外说明文档：
- `summary`：单行简短概述；
- `description`：长文本详细完整说明。

这套文档可自动生成Markdown格式方言文档，LLVM官方MLIR官网的[方言文档](https://mlir.llvm.org/docs/Dialects/)均基于该机制生成。

### 生成的C++类名 Class Name
TableGen生成的C++方言类名，取自TableGen中方言定义名，并自动删除所有下划线`_`。
例：TableGen定义`Foo_Dialect`，生成C++类`FooDialect`；上文示例定义`MyDialect`，对应生成`MyDialect`类。

### C++命名空间 C++ Namespace
`cppNamespace`字段指定方言C++类、所有子组件存放的命名空间：
- 默认值：方言名称作为单层命名空间；
- 设为空字符串`""`：不包裹任何命名空间；
- 多层命名空间：使用`::`作为分隔符，如`"A::B"`，生成代码结构：
```cpp
namespace A {
namespace B {
  // 方言及组件代码
}
}
```

注意该字段需要和手写C++代码配合使用。根据生成头文件的引入方式，可填写完整命名空间路径或局部路径。
官方推荐尽可能使用完整命名空间，方便跨项目、跨命名空间的方言互相调用。

### C++访问器自动生成 C++ Accessor Generation
TableGen会自动为方言、属性、算子、类型生成读写访问接口：读接口前缀`get`，写接口前缀`set`；下划线命名（snake_style）自动转为驼峰命名：
- 函数前缀后使用大驼峰 UpperCamel；
- 变量名使用小驼峰 lowerCamel。

示例TableGen算子定义：
```tablegen
def MyOp : MyDialect<"op"> {
  let arguments = (ins StrAttr:$value, StrAttr:$other_value);
}
```

自动生成C++访问器：
```cpp
StringAttr MyOp::getValue();
void MyOp::setValue(StringAttr newValue);

StringAttr MyOp::getOtherValue();
void MyOp::setOtherValue(StringAttr newValue);
```

### 依赖方言 Dependent Dialects
MLIR生态庞大，各类方言各司其职。很多场景下，一个方言需要复用其他方言的组件：例如规范化过程生成其他方言算子、复用外部属性/类型等。

若方言依赖其他方言组件（构造、运行时强依赖），必须显式声明依赖关系。声明后，加载本方言时会自动一并加载所有依赖方言。
通过`dependentDialects`字段配置依赖列表：
```tablegen
def MyDialect : Dialect {
  // 注册arith算术方言、func函数方言为当前方言依赖
  let dependentDialects = [
    "arith::ArithDialect",
    "func::FuncDialect"
  ];
}
```

### 额外类声明 Extra declarations
声明式方言定义会尽可能自动生成全部逻辑与成员函数，但总有小众特殊场景无法覆盖。
此时使用`extraClassDeclaration`字段，字段内的代码会原封不动拷贝到生成的C++方言类内部。

> 注意：该机制面向高阶用户，仅用于小众边缘场景；如果是具备通用性、尚未实现的通用能力，优先完善底层TableGen工具链，而非使用该字段硬编码。

### `hasConstantMaterializer`：从属性生成常量算子
该字段用于实现**常量具象化**逻辑：通过`Attribute`属性与目标`Type`类型生成常量算子。
典型使用场景：当前方言算子执行常量折叠（fold）后，需要生成常量算子承载折叠结果。

开启该字段后，TableGen会自动在方言类声明`materializeConstant`钩子函数。该钩子接收折叠返回的属性值，生成等价的常量类算子。
MLIR常量折叠完整机制参考文档：[规范化与折叠](../Canonicalization.md)。

用户在源文件中实现钩子逻辑：
```cpp
/// 钩子：根据属性值、目标类型生成单个常量算子
/// 入参builder用于构造算子，不能修改插入位置；生成算子必须是常量类算子
/// 成功返回生成的常量算子，失败返回nullptr
Operation *MyDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                          Type type, Location loc) {
  ...
}
```

### `hasNonDefaultDestructor`：自定义析构函数
若方言类需要自定义析构逻辑（`~MyDialect`内有特殊清理代码），开启此字段。开启后，TableGen仅生成析构函数声明，函数体由用户自行实现。

### 可丢弃属性校验 Discardable Attribute Verification
根据《MLIR语言参考手册》定义：**可丢弃属性（discardable attribute）** 是一类前缀绑定方言命名空间的属性，其语义、合法约束完全由前缀对应的方言定义。

举例：算子属性`gpu.contained_module`，前缀`gpu`对应GPU方言，GPU方言定义该属性的使用场景、合法性约束。

方言可通过三组钩子，校验所有以本方言为前缀的可丢弃属性，对应三个TableGen开关：

#### `hasOperationAttrVerify`
开启后生成钩子，校验算子属性字典中出现的本方言前缀属性，函数签名：
```cpp
/// 校验算子属性字典内、以本方言为前缀的属性
LogicalResult MyDialect::verifyOperationAttribute(Operation *op, NamedAttribute attribute);
```

#### `hasRegionArgAttrVerify`
开启后生成钩子，校验区域入口块参数关联的本方言前缀属性。
补充说明：区域块参数本身不自带属性字典，但部分算子（如实现`FunctionOpInterface`的函数算子）会在算子属性字典中存放对应函数参数的属性，此时会调用该钩子校验。
函数签名：
```cpp
/// 校验区域入口块参数绑定、以本方言为前缀的属性
/// 注：区域块是否存在属性字典由具体算子自行定义
LogicalResult MyDialect::verifyRegionArgAttribute(Operation *op, unsigned regionIndex,
                                                  unsigned argIndex, NamedAttribute attribute);
```

#### `hasRegionResultAttrVerify`
开启后生成钩子，校验区域返回值关联的本方言前缀属性。
补充说明：区域返回值本身不自带属性字典，函数算子等会将返回值属性存放在算子顶层字典，此时触发该校验钩子。
函数签名：
```cpp
/// 校验区域返回值绑定、以本方言为前缀的属性
/// 注：区域块是否存在属性字典由具体算子自行定义
LogicalResult MyDialect::verifyRegionResultAttribute(Operation *op, unsigned regionIndex,
                                                     unsigned argIndex, NamedAttribute attribute);
```

### 算子接口兜底分发 Operation Interface Fallback
部分开放生态方言不会预先注册全部算子，此时仍需要为未注册算子提供接口（OpInterface）实现支持。
当算子未注册、或未提供接口实现时，接口查询会兜底调用方言自身的分发函数。
开启`hasOperationInterfaceFallback`字段生成对应分发钩子：
```cpp
/// 根据算子名与接口TypeID，返回对应接口实现模型
void *MyDialect::getRegisteredInterfaceForOp(TypeID typeID, StringAttr opName);
```

钩子详细使用场景参考文档：[接口-方言兜底接口分发](../Interfaces.md/#dialect-fallback-for-opinterface)。

### 属性/类型默认打印解析器 Default Attribute/Type Parsers and Printers
方言注册自定义属性、类型时，默认需要重写四组虚函数：
`Dialect::parseAttribute` / `Dialect::printAttribute`、`Dialect::parseType` / `Dialect::printType`，手动处理每一种属性、类型的文本打印与解析。

若方言内所有属性、类型都定义了助记符（mnemonic），可开启自动生成打印/解析逻辑：
- `useDefaultAttributePrinterParser`：属性默认打印解析器，默认值`1`（开启）；
- `useDefaultTypePrinterParser`：类型默认打印解析器，默认值`1`（开启）。

若需要手动接管打印、解析逻辑，将对应字段设为`0`关闭自动生成。

### 方言全局规范化模式 Dialect-wide Canonicalization Patterns
规范化模式一般绑定单个算子，但部分场景需要在方言层面注册全局重写规则。
典型场景：针对接口/特征（Trait）编写统一规范化模式，仅需注册一次，无需每个实现该接口的算子重复注册。

开启`hasCanonicalizer`字段，自动在方言类生成`getCanonicalizationPatterns`函数，用于批量注入全局重写规则：
```cpp
/// 获取方言全局规范化重写模式
void MyDialect::getCanonicalizationPatterns(RewritePatternSet &results) const;
```

规范化完整机制参考文档：[MLIR规范化](../Canonicalization.md)。

### 方言属性、类型字节码序列化格式 Defining bytecode format for dialect attributes and types
默认情况下，方言属性、类型的字节码序列化复用文本IR完整格式。
方言可自定义更紧凑的二进制字节码存储格式：实现并挂载`BytecodeDialectInterface`字节码方言接口。
TableGen提供`-gen-bytecode`生成器，自动生成字节码读写逻辑，下文给出完整示例。

以Foo方言自定义MemRef相关类型字节码编码为例：
```tablegen
include "mlir/IR/BytecodeBase.td"

let cType = "MemRefType" in {
// 伪代码描述内存布局编码结构：
// MemRefType {
//   shape: 有符号变长整数数组,
//   elementType: 类型,
//   layout: 属性
// }
// 对应枚举编号：kMemRefType = 1

def MemRefType : DialectType<(type
  Array<SignedVarInt>:$shape,
  Type:$elementType,
  MemRefLayout:$layout
)> {
  // 打印分支判断条件：内存空间为默认值时使用该编码
  let printerPredicate = "!$_val.getMemorySpace()";
}

// MemRefTypeWithMemSpace {
//   memorySpace: 属性,
//   shape: 有符号变长整数数组,
//   elementType: 类型,
//   layout: 属性
// }
// 带自定义内存空间的MemRef变体，枚举编号kMemRefTypeWithMemSpace = 2
def MemRefTypeWithMemSpace : DialectType<(type
  Attribute:$memorySpace,
  Array<SignedVarInt>:$shape,
  Type:$elementType,
  MemRefLayout:$layout
)> {
  // 内存空间非默认时走该编码分支
  let printerPredicate = "!!$_val.getMemorySpace()";
  // 注：磁盘序列化字段顺序与C++构造函数参数顺序不一致，手动指定构造调用代码
  let cBuilder = "get<$_resultType>(context, shape, elementType, layout, memorySpace)";
}
}

// 汇总Foo方言所有自定义类型字节码定义
def FooDialectTypes : DialectTypes<"Foo"> {
  let elems = [
    ReservedOrDead,         // 枚举下标0：预留/废弃编号，不生成读写代码
    MemRefType,             // 下标1
    MemRefTypeWithMemSpace, // 下标2
    ...
  ];
}
```

关键语法说明：
1. 外层`cType`：表示多个DialectType变体对应同一个底层C++类型；
2. `printerPredicate`：打印时分支判断表达式，区分不同变体；解析时通过枚举编号自动分发对应构造器；
3. `cBuilder`：自定义构造调用代码，适配序列化字段顺序与构造参数顺序不一致场景；
4. 基础字节码原子：`VarInt`变长无符号整数、`SVarInt`变长有符号整数、`Blob`二进制块，全部定义在`BytecodeBase.td`；也可通过`CompositeBytecode`组合自定义编码；
5. `ReservedOrDead`：预留废弃枚举标识，不会生成对应读写、分发代码；
6. `Array`数组容器：序列化时先写入元素个数变长整数，再依次序列化所有子元素；解析时反向读取。

TableGen会生成4组独立读写函数，用户封装`BytecodeDialectInterface`接口调用生成代码，示例封装：
```cpp
#include "mlir/Dialect/Foo/FooDialectBytecode.cpp.inc"

struct FooDialectBytecodeInterface : public BytecodeDialectInterface {
  FooDialectBytecodeInterface(Dialect *dialect)
      : BytecodeDialectInterface(dialect) {}

  //===== 属性字节码读写 =====
  Attribute readAttribute(DialectBytecodeReader &reader) const override {
    return ::readAttribute(getContext(), reader);
  }

  LogicalResult writeAttribute(Attribute attr,
                               DialectBytecodeWriter &writer) const override {
    return ::writeAttribute(attr, writer);
  }

  //===== 类型字节码读写 =====
  Type readType(DialectBytecodeReader &reader) const override {
    return ::readType(getContext(), reader);
  }

  LogicalResult writeType(Type type,
                          DialectBytecodeWriter &writer) const override {
    return ::writeType(type, writer);
  }
};
```

配套构建规则需要添加TableGen生成指令：`-gen-bytecode -bytecode-dialect="Foo"`（示例为Foo方言）。

# 可拓展方言 Extensible dialect
本节讲解可拓展方言的设计与API。
可拓展方言支持**运行时动态注册**新算子、类型，用户可通过元编程、外部语言动态构建方言，无需重新编译C++源码。

## 定义可拓展方言
### C++ 原生定义
C++方言类不继承基础`mlir::Dialect`，改为派生`mlir::ExtensibleDialect`（`ExtensibleDialect`本身继承`Dialect`），内置运行时拓展所需成员与接口：
```cpp
class MyDialect : public mlir::ExtensibleDialect {
    ...
};
```

### TableGen 声明式定义
TableGen方言定义开启`isExtensible = 1`标记：
```tablegen
def Test_Dialect : Dialect {
  let isExtensible = 1;
  ...
}
```

### 类型转换
普通`Dialect`指针可通过`llvm::dyn_cast`/`llvm::cast`强转为`ExtensibleDialect`：
```cpp
if (auto extensibleDialect = llvm::dyn_cast<ExtensibleDialect>(dialect)) {
    // 动态拓展相关逻辑
}
```

## 动态方言 Dynamic dialect
动态方言是特殊的可拓展方言，全部算子、类型、属性均在运行时动态创建，无编译期静态定义组件。
通过`DialectRegistry::insertDynamic`注册动态方言加载回调：
```cpp
// 方言加载回调：创建、注册所有动态算子/类型/属性
auto populateDialect = [](MLIRContext *ctx, DynamicDialect* dialect) {
  // 动态组件注册逻辑
  ...
};

// 注册动态方言，第一个参数为方言命名空间字符串
registry.insertDynamic("dialectName", populateDialect);
```

注册完成后，通过`MLIRContext::getOrLoadDialect`获取方言实例：
```cpp
Dialect *dialect = ctx->getOrLoadDialect("dialectName");
```

## 运行时定义算子 Defining an operation at runtime
`DynamicOpDefinition`类承载动态算子完整定义，通过`DynamicOpDefinition::get`构造实例。
动态算子必填项：算子短名、归属方言、校验函数；可选自定义解析器、打印器、折叠钩子、规范化模式。

完整构造示例：
```cpp
// 算子短名（不含方言前缀）
StringRef name = "my_operation_name";

// 获取归属可拓展方言实例
Dialect* dialect = ctx->getOrLoadDialect<MyDialect>();

// 算子校验回调
AbstractOperation::VerifyInvariantsFn verifyFn = [](Operation* op) {
    // 算子合法性校验逻辑
    ...
};

// 文本IR解析回调（算子名已提前读取完成）
AbstractOperation::ParseAssemblyFn parseFn =
    [](OpAsmParser &parser, OperationState &state) {
        ...    
};

// 文本IR打印回调（算子名已提前打印完成）
auto printFn = [](Operation *op, OpAsmPrinter &printer) {
        printer << op->getName();
        ...
};

// 常量折叠回调
auto foldHookFn = [](Operation * op, ArrayRef<Attribute> operands, 
                                   SmallVectorImpl<OpFoldResult> &result) {
    ...
};

// 规范化重写模式回调
auto getCanonicalizationPatterns = 
        [](RewritePatternSet &results, MLIRContext *context) {
    ...
};

// 构造动态算子定义对象
std::unique_ptr<DynamicOpDefinition> opDef =
    DynamicOpDefinition::get(name, dialect, std::move(verifyFn),
        std::move(parseFn), std::move(printFn), std::move(foldHookFn),
        std::move(getCanonicalizationPatterns));
```

将算子注册至可拓展方言：
```cpp
extensibleDialect->registerDynamicOperation(std::move(opDef));
```

> 注意：传入的方言实例必须是算子最终注册的目标方言。

### 使用运行时动态算子
1. 匹配判断：通过完整算子名字符串比对识别动态算子：
```cpp
if (op->getName().getStringRef() == "my_dialect.my_dynamic_op") {
    ...
}
```

2. 构造创建：填充`OperationState`，通过重写器创建算子：
```cpp
OperationState state(location, "my_dialect.my_dynamic_op",
                     operands, resultTypes, attributes);

rewriter.createOperation(state);
```

## 运行时定义类型 Defining a type at runtime
与C++/TableGen静态类型不同，**动态类型仅支持Attribute数组作为参数**。
`DynamicTypeDefinition`承载动态类型定义，通过`DynamicTypeDefinition::get`构造。必填：短名、归属方言、参数校验函数；可选自定义参数打印/解析器。

```cpp
// 类型短名（不含方言前缀）
StringRef name = "my_type_name";
Dialect* dialect = ctx->getOrLoadDialect<MyDialect>();

// 类型参数校验回调
auto verifier = [](function_ref<InFlightDiagnostic()> emitError,
                   ArrayRef<Attribute> args) {
    ...
};

// 参数解析回调
auto parser = [](DialectAsmParser &parser,
                 llvm::SmallVectorImpl<Attribute> &parsedParams) {
    ...
};

// 参数打印回调
auto printer =[](DialectAsmPrinter &printer, ArrayRef<Attribute> params) {
    ...
};

std::unique_ptr<DynamicTypeDefinition> typeDef =
    DynamicTypeDefinition::get(std::move(name), std::move(dialect),
                               std::move(verifier), std::move(printer),
                               std::move(parser));
```

若省略打印、解析回调，自动生成默认文本格式：`!dialect.typename<arg1, arg2, ..., argN>`。

注册至可拓展方言：
```cpp
dialect->registerDynamicType(std::move(typeDef));
```

### 可拓展方言解析动态类型
TableGen自动生成的`parseType`原生支持动态类型；若手动重写`parseType`，需手动增加动态类型分支逻辑：
```cpp
Type MyDialect::parseType(DialectAsmParser &parser) const {
    ...
    StringRef typeTag;
    if (failed(parser.parseKeyword(&typeTag)))
        return Type();

    // 尝试解析动态类型
    Type dynType;
    auto parseResult = parseOptionalDynamicType(typeTag, parser, dynType);
    if (parseResult.has_value()) {
        if (succeeded(parseResult.getValue()))
            return dynType;
         return Type();
    }
    ...
}
```

### 使用动态类型
动态类型运行时实例为`DynamicType`：
1. 通过方言查找类型定义、构造实例：
```cpp
auto typeDef = extensibleDialect->lookupTypeDefinition("my_dynamic_type");
ArrayRef<Attribute> params = ...;
auto type = DynamicType::get(typeDef, params);
```

2. 普通Type强转为动态类型，读取参数与定义：
```cpp
auto dynType = cast<DynamicType>(type);
auto typeDef = dynType.getTypeDef();
auto args = dynType.getParams();
```

## 运行时定义属性 Defining an attribute at runtime
动态属性与动态类型设计一致，**仅支持Attribute数组作为参数**。
`DynamicAttrDefinition`承载动态属性定义，必填短名、方言、参数校验；可选参数打印解析器。

```cpp
StringRef name = "my_attribute_name";
Dialect* dialect = ctx->getOrLoadDialect<MyDialect>();

auto verifier = [](function_ref<InFlightDiagnostic()> emitError,
                   ArrayRef<Attribute> args) {
    ...
};

auto parser = [](DialectAsmParser &parser,
                 llvm::SmallVectorImpl<Attribute> &parsedParams) {
    ...
};

auto printer =[](DialectAsmPrinter &printer, ArrayRef<Attribute> params) {
    ...
};

std::unique_ptr<DynamicAttrDefinition> attrDef =
    DynamicAttrDefinition::get(std::move(name), std::move(dialect),
                               std::move(verifier), std::move(printer),
                               std::move(parser));
```

省略打印解析器时，默认格式：`!dialect.attrname<arg1, arg2, ..., argN>`。

注册至可拓展方言：
```cpp
dialect->registerDynamicAttr(std::move(attrDef));
```

### 可拓展方言解析动态属性
手动重写`parseAttribute`时，增加动态属性解析分支：
```cpp
Attribute MyDialect::parseAttribute(DialectAsmParser &parser,
                                    Type type) const override {
    ...
    StringRef attrTag;
    if (failed(parser.parseKeyword(&attrTag)))
        return Attribute();

    Attribute dynAttr;
    auto parseResult = parseOptionalDynamicAttr(attrTag, parser, dynAttr);
    if (parseResult.has_value()) {
        if (succeeded(*parseResult))
            return dynAttr;
         return Attribute();
    }
}
```

### 使用动态属性
动态属性运行时实例为`DynamicAttr`：
```cpp
// 查找定义并构造
auto attrDef = extensibleDialect->lookupAttrDefinition("my_dynamic_attr");
ArrayRef<Attribute> params = ...;
auto attr = DynamicAttr::get(attrDef, params);

// 普通Attribute强转读取内部信息
auto dynAttr = cast<DynamicAttr>(attr);
auto attrDef = dynAttr.getAttrDef();
auto args = dynAttr.getParams();
```

# 可拓展方言底层实现细节
## 可拓展方言本体
可拓展方言负责持有所有动态算子、类型的全局元数据，并提供统一查询接口。
所有`ExtensibleDialect`自动实现`IsExtensibleDialect`接口，`dyn_cast`转换时通过判断该接口识别。

## 算子存储与注册
算子底层统一用`AbstractOperation`表示，注册流程与静态C++算子完全一致，调用`AbstractOperation::insert`完成注册。
唯一区别：动态算子无专属C++类，需要通过`TypeIDAllocator`运行时分配全新唯一`TypeID`标识每种动态算子。

## 类型存储与注册
类型必须配套C++存储类承载参数，同时提供访问封装类：
- `DynamicTypeStorage`：动态类型底层存储载体，存放参数Attribute数组、对应类型定义指针；
- `DynamicType`：对外封装类，提供各类工具接口。

类型通过`Dialect::addType`注册，入参为`TypeIDAllocator`分配的唯一TypeID；类型唯一化器（Type Uniquer）会绑定TypeID。
因此全局仅需一套`DynamicType`封装类，配合不同TypeID区分各类动态类型。

由于不同动态类型拥有独立TypeID，无法依靠TypeID判断是否为动态类型。因此所有动态类型自动挂载`IsDynamicTypeTrait`特征，普通`Type`转`DynamicType`时，通过检测该特征完成类型判断。
