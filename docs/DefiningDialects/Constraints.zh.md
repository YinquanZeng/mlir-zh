# 约束条件
[目录]

## 属性/类型约束
在 TableGen 中定义算子入参时，开发者既可以直接指定原生属性/类型，也能使用**属性约束**或**类型约束**，对属性取值、操作数类型附加额外校验规则。

```tablegen
def My_Type1 : MyDialect_Type<"Type1", "type1"> { ... }
def My_Type2 : MyDialect_Type<"Type2", "type2"> { ... }

// 原生基础类型
let arguments = (ins MyType1:$val);
// 带类型约束
let arguments = (ins AnyTypeOf<[MyType1, MyType2]>:$val);
```

`AnyTypeOf` 是类型约束的其中一例。大量常用类型约束定义在文件 `mlir/IR/CommonTypeConstraints.td` 中。
TableGen 会为所有类型、属性约束自动生成配套校验代码。
类型约束不仅能用于算子入参定义，还可用于类型参数的定义场景。

可选配置：可以生成配套 C++ 校验函数，方便在 C++ 代码中主动校验约束条件。
需要通过 `cppFunctionName` 字段指定生成函数名；若不填写该字段，则不会输出对应的 C++ 函数。

```tablegen
// 示例：VectorType 的元素类型约束
def Builtin_VectorTypeElementType : AnyTypeOf<[AnyInteger, Index, AnyFloat]> {
  let cppFunctionName = "isValidVectorTypeElementType";
}
```

上述 TableGen 定义会被翻译成如下 C++ 代码：
```cpp
bool isValidVectorTypeElementType(::mlir::Type type) {
  return (((::llvm::isa<::mlir::IntegerType>(type))) || ((::llvm::isa<::mlir::IndexType>(type))) || ((::llvm::isa<::mlir::FloatType>(type))));
}
```

想要生成约束对应的 C++ 代码，需要额外添加 TableGen 编译规则。
该规则仅会生成当前 `.td` 文件内定义的约束的声明/实现，不会处理通过 `include` 引入的其他 `.td` 文件中的约束。

```cmake
mlir_tablegen(<Your Dialect>TypeConstraints.h.inc -gen-type-constraint-decls)
mlir_tablegen(<Your Dialect>TypeConstraints.cpp.inc -gen-type-constraint-defs)
mlir_tablegen(<Your Dialect>AttrConstraints.h.inc -gen-attr-constraint-decls)
mlir_tablegen(<Your Dialect>AttrConstraints.cpp.inc -gen-attr-constraint-defs)
```

在 C++ 代码中使用类型/属性约束时，需要引入生成的头文件：`<你的方言名>TypeConstraints.h.inc` 与 `<你的方言名>AttrConstraints.h.inc`。
注意：代码生成器不会自动添加 C++ 命名空间，开发者需要手动将 `.h.inc`/`.cpp.inc` 的引入语句包裹在自定义命名空间中。
