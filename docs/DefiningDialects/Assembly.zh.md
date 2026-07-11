# 自定义汇编打印行为
[目录]

## 生成别名
`AsmPrinter`（汇编打印器）在不以通用格式打印类型与属性时，可以为高频使用的类型、属性生成别名。
例如：`!my_dialect.type<a=3,b=4,c=5,d=tuple,e=another_type>` 与 `#my_dialect.attr<a=3>` 可分别简写为 `!my_dialect_type`、`#my_dialect_attr`。

接入 `AsmPrinter` 主要有两种方式：**属性/类型接口**、**方言接口**。
系统会优先检查属性/类型接口；若未找到对应接口，或接口返回 `OverridableAlias`（可覆盖别名，定义见下文），则会调用方言接口。

特定方言的方言接口可为所有类型/属性生成别名，即便该类型/属性并非此方言自有。`AsmPrinter` 会按照方言注册顺序依次遍历所有方言接口。
举个例子：内置方言 `builtin` 的 `AffineMapAttr` 属性默认别名为 `map`；若自定义方言在 `builtin` 之后注册，则自定义方言的接口可以覆盖该默认别名。

```cpp
/// 存储 OpAsm{Dialect,Attr,Type}Interface::getAlias 钩子函数的返回结果
enum class OpAsmAliasResult {
  /// 当前类型/属性不支持该钩子，未生成别名
  NoAlias,
  /// 已生成别名，但允许被其他钩子覆盖
  OverridableAlias,
  /// 已生成别名并强制使用，不再检查其余钩子
  FinalAlias
};
```

若多个类型/属性通过 `getAlias` 钩子生成了相同别名，打印器会在别名末尾追加数字以避免命名冲突。

### `OpAsmDialectInterface`（汇编方言接口）
```cpp
#include "mlir/IR/OpImplementation.h"

// 自定义方言汇编方言接口实现
struct MyDialectOpAsmDialectInterface : public OpAsmDialectInterface {
 public:
  // 继承父类构造函数
  using OpAsmDialectInterface::OpAsmDialectInterface;

  // 为类型生成别名
  AliasResult getAlias(Type type, raw_ostream& os) const override {
    if (mlir::isa<MyType>(type)) {
      os << "my_dialect_type";
      return AliasResult::FinalAlias;
    }
    return AliasResult::NoAlias;
  }

  // 为属性生成别名
  AliasResult getAlias(Attribute attr, raw_ostream& os) const override {
    if (mlir::isa<MyAttribute>(attr)) {
      os << "my_dialect_attr";
      return AliasResult::FinalAlias;
    }
    return AliasResult::NoAlias;
  }
};

// 在方言初始化时注册该接口
void MyDialect::initialize() {
  addInterface<MyDialectOpAsmDialectInterface>();
}
```

### `OpAsmAttrInterface`（汇编属性接口）与 `OpAsmTypeInterface`（汇编类型接口）
最简使用方式：在属性/类型的TableGen定义中开启 `genMnemonicAlias`，会直接使用助记符作为别名。
详情参考文档：[定义方言属性与类型](/docs/DefiningDialects/AttributesAndTypes)。

如需自定义别名逻辑，需对属性/类型做如下修改：
1. 在特征列表中添加 `OpAsmAttrInterface` 或 `OpAsmTypeInterface`；
2. 在TableGen或C++源码中实现 `getAlias` 方法。

```tablegen
include "mlir/IR/OpAsmInterface.td"

// 为属性添加汇编属性接口特征
def MyAttr : MyDialect_Attr<"MyAttr",
         [ OpAsmAttrInterface ] > {

  // 该方法也可写在C++源文件中
  let extraClassDeclaration = [{
    ::mlir::OpAsmAliasResult getAlias(::llvm::raw_ostream &os) const {
      os << "alias_name";
      return ::mlir::OpAsmAliasResult::OverridableAlias;
    }
  }];
}
```

## 自定义SSA值、基本块名称
算子（`Operation`）可通过 `OpAsmOpInterface`（算子汇编接口）指定SSA结果值的名称前缀。
例如 `arith.constant` 常量算子会为输出值生成形如 `%c42_i32` 的名称：

```tablegen
include "mlir/IR/OpAsmInterface.td"

def Arith_ConstantOp : Op<Arith_Dialect, "constant",
    [ConstantLike, Pure,
     DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>]> {
...
}
```

对应的C++实现代码：
```cpp
// 源码地址：https://github.com/llvm/llvm-project/blob/5ce271ef74dd3325993c827f496e460ced41af11/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L184
void arith::ConstantOp::getAsmResultNames(
    function_ref<void(Value, StringRef)> setNameFn) {
  auto type = getType();
  if (auto intCst = llvm::dyn_cast<IntegerAttr>(getValue())) {
    auto intType = llvm::dyn_cast<IntegerType>(type);

    // 对1位整型常量简化命名为 true / false
    if (intType && intType.getWidth() == 1)
      return setNameFn(getResult(), (intCst.getInt() ? "true" : "false"));

    // 其余整型常量拼接数值+类型生成专属名称
    SmallString<32> specialNameBuffer;
    llvm::raw_svector_ostream specialName(specialNameBuffer);
    specialName << 'c' << intCst.getValue();
    if (intType)
      specialName << '_' << type;
    setNameFn(getResult(), specialName.str());
  } else {
    // 非整型常量统一命名为 cst
    setNameFn(getResult(), "cst");
  }
}
```

同理，算子可通过 `OpAsmOpInterface` 的 `getAsmBlockArgumentNames` 方法，为基本块参数自定义名称。

如需自定义基本块标识名，`OpAsmOpInterface` 提供 `getAsmBlockNames` 方法，算子可自定义前缀，替代默认的 `^bb0` 这类通用块名。

另外，`OpAsmTypeInterface` 提供 `getAsmName` 方法，适用于可从类型推导变量名的场景。

## 设置默认方言前缀
算子可以声明其内部嵌套区域使用**默认方言**，区域内的算子打印时可省略方言前缀。

以 `func.func` 函数算子为例：区域内所有func系列算子均可省略`func.`前缀：
```tablegen
include "mlir/IR/OpAsmInterface.td"

def FuncOp : Func_Op<"func", [
  OpAsmOpInterface
  ...
]> {
  let extraClassDeclaration = [{
    /// 允许省略区域内算子的方言前缀
    static StringRef getDefaultDialect() { return "func"; }
  }];
}
```

打印效果示例（标准MLIR文本）：
```mlir
func.func @main() {
  // 实际完整算子为 func.call，省略前缀后直接写 call
  call @another()
}
```