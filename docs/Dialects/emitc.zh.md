# EmitC 方言（Dialect）
EmitC 方言能够将其他 MLIR 方言的运算转换为 EmitC 专属运算。这些 EmitC 运算可通过 C++ 代码生成器（Cpp emitter）翻译成标准 C/C++ 源码。

## 代码生成版本与依赖约定
代码生成遵循以下规则：
1. 若向 `emitc.call_opaque` 运算传入模板参数，则生成 C++ 代码；
2. 若程序中使用 `tensor` 张量类型，则生成 C++ 代码；
3. 若函数内部或 `emitc.call_opaque` 运算存在多返回值场景，则目标代码最低要求 C++11；
4. 若向 `emitc.call_opaque` 运算传入浮点型模板参数，则目标代码最低要求 C++20；
5. 若使用 `ssize_t` 类型，生成代码需要引入 POSIX 头文件 `sys/types.h`，或是任意定义该类型的 C++ 标准头文件；
6. 若使用 `_Float16` 类型，编译器必须支持 C 语言扩展浮点类型；
7. 若使用 `__bf16` 类型，编译器需原生支持该类型（例如 GCC、Clang）；
8. 若使用维度长度为 0 的 `emitc.array`，生成代码依赖 [GCC 零长度数组扩展](https://gcc.gnu.org/onlinedocs/gcc/Zero-Length.html)；
9. 若 `emitc.call_opaque` 调用 `aligned_alloc` 函数，目标代码最低要求 C++17 或 C11；
10. 其余场景下，生成代码兼容 C99 标准。

上述限制并非 EmitC 方言或 C++ 代码生成器本身固有的约束，开发者在实现各类方言转换逻辑时必须充分考虑这些前置条件。

## index 类型转换规则
方言提供 MLIR `index` 类型到无符号 `size_t`、有符号 `ptrdiff_t` 的双向类型转换。
仅当 `index` 类型数值落在区间 `[PTRDIFF_MIN, PTRDIFF_MAX]` 范围内时，两类类型间的转换才合法有效。

## 代码生成工具 mlir-translate
完成方言转换后，可通过 `mlir-translate` 工具导出 C/C++ 源码：
- 传入参数 `-mlir-to-cpp`：将 MLIR 完整翻译为 C/C++；
- 附加参数 `-declare-variables-at-top`：将所有变量声明统一放到代码块头部生成。

## C++ 生成器原生支持的外部方言运算
除 EmitC 方言自身运算外，C++ 代码生成目标还可直接翻译以下其他方言运算：
1. `cf` 控制流方言
    - `cf.br`：无条件跳转
    - `cf.cond_br`：条件跳转
2. `func` 函数方言
    - `func.call`：函数调用
    - `func.func`：函数定义
    - `func.return`：函数返回