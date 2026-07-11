# 创建方言（Dialect）

[TOC]

公共方言通常至少划分为以下 5 个目录：
* `mlir/include/mlir/Dialect/Foo`   （存放公共头文件）
* `mlir/lib/Dialect/Foo`            （存放源文件）
* `mlir/lib/Dialect/Foo/IR`         （存放操作实现）
* `mlir/lib/Dialect/Foo/Transforms` （存放变换实现）
* `mlir/test/Dialect/Foo`           （存放测试用例）

除其他公共头文件外，`include` 目录中包含一份采用 [ODS 格式](../DefiningDialects/Operations.md) 的 TableGen 文件，用于描述方言内的所有操作。该文件用于生成操作声明（`FooOps.h.inc`）、操作定义（`FooOps.cpp.inc`）、操作接口声明（`FooOpsInterfaces.h.inc`）以及操作接口定义（`FooOpsInterfaces.cpp.inc`）。

`IR` 目录通常存放方言中无法由 ODS 自动生成的函数实现，这些实现一般定义在 `FooDialect.cpp` 中，该文件会引入 `FooOps.cpp.inc` 与 `FooOpsInterfaces.h.inc`。

`Transforms` 目录存放方言的重写规则，通常以 [DRR 格式](../DeclarativeRewrites.md) 编写在 TableGen 文件中。

注意：方言名称本身通常不应加 `Ops` 后缀，但仅包含方言操作的专属文件（例如 `FooOps.cpp`）可以使用该后缀。

## CMake 最佳实践

### TableGen 构建目标

方言中的操作通常以 ODS 格式在 `FooOps.td` 中通过 TableGen 声明。该文件是方言的核心，通过 `add_mlir_dialect()` 注册：

```cmake
add_mlir_dialect(FooOps foo)
add_mlir_doc(FooOps FooDialect Dialects/ -gen-dialect-doc)
```

上述命令会生成运行 `mlir-tblgen` 的构建规则，同时产出一个 `MLIRFooOpsIncGen` 目标，可用于声明编译依赖。

方言的变换规则通常在 `FooTransforms.td` 文件中声明，TableGen 目标按照标准 LLVM 方式定义：

```cmake
set(LLVM_TARGET_DEFINITIONS FooTransforms.td)
mlir_tablegen(FooTransforms.h.inc -gen-rewriters)
add_public_tablegen_target(MLIRFooTransformIncGen)
```

执行后会生成另一个 `IncGen` 目标，负责调用 `mlir-tblgen` 生成重写器代码。

### 库目标

一个方言可以包含多个库，每个库通常通过 `add_mlir_dialect_library()` 声明。方言库通常依赖 TableGen 生成的头文件（通过 `DEPENDS` 关键字指定），也可以依赖其他方言库，依赖关系通过 `target_link_libraries()` 配合 `PUBLIC` 关键字声明。示例如下：

```cmake
add_mlir_dialect_library(MLIRFoo
  DEPENDS
  MLIRFooOpsIncGen
  MLIRFooTransformsIncGen

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  MLIRBar
  <some-other-library>
  )
```

`add_mlir_dialect_library()` 是对 `add_llvm_library()` 的轻量封装，同时会全局维护所有方言库的列表。该列表在链接需要接入所有方言的工具（例如 `mlir-opt`）时非常有用，列表中的库也会被统一链接到 `libMLIR.so` 中。可以通过全局属性 `MLIR_DIALECT_LIBS` 获取该列表：

```cmake
get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
```

注意：尽管 Bar 方言同样使用 TableGen 声明其操作，但无需显式依赖对应的 `IncGen` 目标，仅通过 `PUBLIC` 链接依赖即可满足编译要求。同时应避免显式使用 `add_dependencies`，因为依赖关系需要对底层的 `add_llvm_library()` 调用可见，以确保它能基于相同源码正确创建新目标。但依赖 LLVM IR 的方言可能需要额外依赖 LLVM 的 `intrinsics_gen` 目标，以保证 TableGen 生成的 LLVM 头文件在编译前已就绪。

此外，MLIR 库的链接通过 `LINK_LIBS` 字段指定，LLVM 组件的链接通过 `LINK_COMPONENTS` 字段指定。该约定保证 CMake 构建系统在开启 `BUILD_SHARED_LIBS=on` 或 `LLVM_LINK_LLVM_DYLIB=on` 时，仍能生成正确的库链接关系。

---

# 方言转换（Dialect Conversion）

从方言 X 到方言 Y 的转换代码，按职责分别存放在以下目录：
- 头文件：`mlir/include/mlir/Conversion/XToY`
- 源文件：`mlir/lib/Conversion/XToY`
- 测试：`mlir/test/Conversion/XToY`

转换模块的默认文件名不应包含 `Convert` 字样，例如 `lib/VectorToLLVM/VectorToLLVM.cpp`。

转换 Pass 应与转换实现分开放置，方便仅需使用 Pass、而不关心其模式匹配或底层实现的用户直接调用，例如 Pass 头文件放在 `include/mlir/VectorToLLVM/VectorToLLVMPass.h`。

不属于方言定义本身、面向方言 X 的通用转换能力，可以放在 `mlir/lib/Conversion/XCommon` 目录下，例如 `mlir/lib/Conversion/GPUCommon`。

## CMake 最佳实践

每个转换模块通常对应一个独立的库，通过 `add_mlir_conversion_library()` 声明。转换库通常依赖其源方言与目标方言，也可能依赖其他公共方言（例如 `MLIRFunc`），依赖关系通过 `target_link_libraries()` 配合 `PUBLIC` 关键字声明。示例如下：

```cmake
add_mlir_conversion_library(MLIRBarToFoo
  BarToFoo.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Conversion/BarToFoo

  LINK_LIBS PUBLIC
  MLIRBar
  MLIRFoo
  )
```

`add_mlir_conversion_library()` 是对 `add_llvm_library()` 的轻量封装，同时会全局维护所有转换库的列表。该列表在链接需要接入所有方言的工具（例如 `mlir-opt`）时非常有用，列表中的库也会被统一链接到 `libMLIR.so` 中。可以通过全局属性 `MLIR_CONVERSION_LIBS` 获取该列表：

```cmake
get_property(dialect_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
```

注意：只需对依赖的方言声明 `PUBLIC` 链接，即可生成编译期与链接期依赖，无需显式依赖方言的 `IncGen` 目标。但直接包含 LLVM IR 头文件的转换模块可能需要额外依赖 LLVM 的 `intrinsics_gen` 目标，以保证 TableGen 生成的 LLVM 头文件在编译前已就绪。