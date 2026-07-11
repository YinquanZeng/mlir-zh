# MLIR 图重写快速入门教程
本文档将快速讲解如何新增图重写规则。我们会先定义一个算子，展示通过多种 Pattern 定义重写规则的方式，同时也会介绍使用图遍历器实现重写（注：官方更推荐使用 Pattern 与重写引擎，图遍历器仅作演示用途）。

如需了解 MLIR、IR 结构、算子等更多基础信息，请查阅 [MLIR 规范文档](../LangRef.md)。
关于基于表格驱动的算子定义、声明式重写规则的完整细节，可参考：
[表格驱动算子定义](../DefiningDialects/Operations.md)、[声明式重写规则](../DeclarativeRewrites.md)

## 新增算子
MLIR 中的算子通过 [TableGen](https://llvm.org/docs/TableGen/index.html) 文件定义。TableGen 是一套建模工具，用于描述算子结构，并自动生成与之交互的 C++ 代码。定义一个算子需要指明以下内容：
1. **算子名称**：作为 MLIR 内唯一标识。绝大多数算子归属某个方言，例如 `tfl.add` 代表 TensorFlow Lite 方言下的加法算子。
   为避免在每个算子定义中重复书写方言前缀，通常会为该方言创建基础父类，自动拼接方言命名空间。
2. **算子特征（traits）**：用于描述算子属性，例如是否存在副作用、是否要求输入输出类型一致等。底层由对应 C++ Trait 实现校验逻辑。
3. **算子入参**：分为两类：
   - 操作数（operand）：运行时由其他算子产出的值，可自定义命名；
   - 属性（attribute）：编译期已知的常量配置，会影响算子行为，**必须指定名称**。
4. **算子结果（result）**：算子输出值，可命名也可省略命名。
5. **算子文档**：包含一行简短摘要，以及面向开发者的详细功能描述。
6. **方言专属配置**：仅方言配套工具链会读取的扩展信息。算子生成器、文档生成器会忽略该字段，但可用于方言之间的转换逻辑（如导出 FlatBuffer）。

```tablegen
def TFL_LeakyReluOp: TFL_Op<TFL_Dialect, "leaky_relu",
                            [NoMemoryEffect, SameValueType]>,
                     Results<(outs Tensor)> {
  let arguments = (ins
    F32Tensor:$x,
    // 激活函数在 x < 0 区间的斜率
    F32Attr:$alpha
  );

  let summary = "Leaky ReLU 算子";
  let description = [{
    逐元素 Leaky ReLU 激活函数
      x -> x >= 0 ? x : (alpha * x)
  }];

  // TFLite 专属属性，导出 flatbuffer 时使用
  let hasOptions = 1;
}
```

上述示例中，输入输出类型约束分别通过 Trait 和 `let` 字段两种方式指定。两种方式可混用，也可全部使用其中一种。
<!-- TODO: 统一编码风格规范 -->

算子还可自定义解析器、打印器、构建器、校验器、常量折叠函数、规范化函数。这类功能需要额外实现对应的 C++ 回调方法。
例如为算子开启常量折叠功能时，需要补充 `fold` 接口实现：
```cpp
OpFoldResult SpecificOp::fold(ArrayRef<Attribute> constOperands) {
  if (unable_to_fold)
    return {};
  ....
  return val;
}
```

## 新增重写 Pattern
MLIR 支持多种图重写变换，最常用的是 DAG 片段到 DAG 片段的匹配替换。Pattern 提供简洁语法描述变换逻辑：分为**待匹配源 Pattern** 和**替换目标 Pattern**。
既可以使用原生 C++ 类手写 Pattern，也能通过 TableGen 描述并自动生成对应 C++ 代码。

### TableGen 声明式 Pattern
我们沿用 LeakyRelu 算子举例，实现 TF 方言 `LeakyRelu` 向 TFLite 方言 `LeakyRelu` 的转换：
```tablegen
def : Pat<(TF_LeakyReluOp $arg, F32Attr:$a), (TFL_LeakyReluOp $arg, $a)>
```

Pattern 通过 `Pat` 关键字定义，内部包含源 DAG、目标 DAG。源 Pattern 捕获的变量可直接在目标 Pattern 中复用。
本例是简单一对一映射，属性无需额外转换（两者均使用浮点类型 alpha 属性）。
Pattern 中定义的属性名仅用于匹配与变量绑定，无需和算子定义内属性原名一致，但 DAG 内操作数、属性的**顺序必须严格对应**。

使用 Pattern 的前提：源算子、目标算子均已通过 TableGen 完成定义。

若变换逻辑复杂，无法用内置 DAG 语法完整表达，可采用原生代码回调方案：定义 Pattern 时绑定 C++ 生成函数，由函数完成自定义替换逻辑。
TableGen 代码：
```tablegen
def createTFLLeakyRelu : NativeCodeCall<
    "createTFLLeakyRelu($_builder, $0.getDefiningOp(), $1, $2)">;

def : Pat<(TF_LeakyReluOp:$old_value, $arg, F32Attr:$a),
          (createTFLLeakyRelu $old_value, $arg, $a)>;
```

配套 C++ 实现：
```cpp
static Value createTFLLeakyRelu(PatternRewriter &rewriter, Operation *op,
                                Value operand, Attribute attr) {
  return mlir::TFL::LeakyReluOp::create(rewriter,
      op->getLoc(), operand.getType(), /*arg=*/operand,
      /*alpha=*/cast<FloatAttr>(attr));
}
```

该方式支持任意复杂的算子构建逻辑。源 Pattern 一侧可描述多算子匹配、操作数/属性约束；当前框架暂不支持跨多个操作数/属性的联合约束判断。

### 注册 TableGen Pattern
编译阶段需使用 `mlir-tblgen -gen-rewriters` 处理包含 Pattern 的 TableGen 文件，CMake 配置示例：
```cmake
set(LLVM_TARGET_DEFINITIONS 你的td文件名.td)
mlir_tablegen(生成的头文件.inc -gen-rewriters)
add_public_tablegen_target(自定义cmake目标名)
```

随后在任意 C++ 源码中 `#include` 自动生成的头文件（同时需保证当前库依赖上述 CMake 目标）。
生成文件中会导出函数 `populateWithGenerated(RewritePatternSet &patterns)`，调用后所有 TableGen 定义的 Pattern 会被加载至 Pattern 集合，供任意 Pass 使用。

### 简洁 C++ matchAndRewrite 函数式 Pattern
大量轻量化重写逻辑可直接采用 `matchAndRewrite` 函数式写法，例如将乘以 2 的幂次优化为移位运算。
示例：TF LeakyRelu 转 TFL LeakyRelu
```cpp
static LogicalResult
convertTFLeakyRelu(TFLeakyReluOp op, PatternRewriter &rewriter) {
  rewriter.replaceOpWithNewOp<TFL::LeakyReluOp>(
      op, op->getResult(0).getType(), op->getOperand(0),
      /*alpha=*/op->getAttrOfType<FloatAttr>("alpha"));
  return success();
}

void populateRewrites(RewritePatternSet &patternSet) {
  // 将Pattern加入集合
  patternSet.add(convertTFLeakyRelu);
}
```

ODS（算子表格定义）支持为算子声明专属规范化函数：在算子 TableGen 定义中添加 `let hasCanonicalizeMethod = 1;`，随后在 `.cpp` 文件实现 `canonicalize` 接口。
下方为 CIRCT 项目可变参数整数乘法优化示例：
```cpp
// CIRCT 可变整数乘算子优化示例
LogicalResult circt::MulOp::canonicalize(MulOp op, PatternRewriter &rewriter) {
  auto inputs = op.inputs();
  APInt value;

  // mul(x, c) -> shl(x, log2(c))，其中 c 是2的整数次幂
  if (inputs.size() == 2 && matchPattern(inputs.back(), m_RConstant(value)) &&
      value.isPowerOf2()) {
    auto shift = rtl::ConstantOp::create(rewriter, op.getLoc(), op.getType(),
                                                  value.exactLogBase2());
    auto shlOp =
        comb::ShlOp::create(rewriter, op.getLoc(), inputs[0], shift);
    rewriter.replaceOp(op, shlOp);
    return success();
  }

  return failure();
}
```

若需要完整、灵活的规范化规则体系，可自定义一组 `RewritePattern` 集合。

### 通用完整版 C++ RewritePattern 定义
当 ODS 声明式 Pattern、函数式 `matchAndRewrite` 无法满足需求时，可直接继承 `RewritePattern` 实现完整重写规则：
```cpp
struct ConvertTFLeakyRelu : public RewritePattern {
  ConvertTFLeakyRelu(MLIRContext *context)
      : RewritePattern("tf.LeakyRelu", 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<TFL::LeakyReluOp>(
        op, op->getResult(0).getType(), op->getOperand(0),
        /*alpha=*/op->getAttrOfType<FloatAttr>("alpha"));
    return success();
  }
};
```

C++ 原生 Pattern 在构造时会指定静态收益值（benefit）；TableGen 自动生成的 Pattern 则通过匹配、替换算子数量采用启发式自动计算收益。

上述示例未做复杂匹配取值；多阶段拆分的重写逻辑中，`match` 阶段可填充并返回 `PatternState`（或其子类），将匹配阶段提取的数据传递给替换阶段。
单阶段 `matchAndRewrite` 无需 `PatternState`，可直接复用匹配过程中产生的所有值，写法更简洁。

## 单元测试
MLIR 使用 [lit](https://llvm.org/docs/CommandGuide/lit.html)（LLVM 集成测试工具）完成自动化测试。测试流程：编写输入 IR 文件 → 执行变换 Pass → 校验输出 IR。
C++ 单元测试仅作为补充，**IR 变换文件是核心测试载体**。该方案可大幅减少需要编译链接的二进制文件，同时强制开发者聚焦 IR 中间表示本身。

以上算子合法化变换对应的测试用例（一般归入 TFLite TF 合法化 Pass 测试集）：
```mlir
// RUN: mlir-opt -tfl-legalize-tf %s | FileCheck %s

func.func @LeakyRelu(%arg0: tensor<1xf32>) -> tensor<1xf32> {
  %2 = "tf.LeakyRelu"(%arg0) {alpha: 0.1} : (tensor<1xf32>) -> tensor<1xf32>
  return %2: tensor<1xf32>

// CHECK-LABEL: LeakyRelu
// CHECK:  %0 = "tfl.leaky_relu"(%arg0) {alpha: 1.000000e-01} : (tensor<1xf32>) -> tensor<1xf32>
}
```

文件顶部 `RUN` 指令会调用 `mlir-opt`（编译器开发工具，用于加载注册好的各类 Pass），对当前 IR 文件执行目标优化 Pass，并通过 `FileCheck` 校验输出。`FileCheck` 是文本校验工具，依靠 `CHECK` 系列断言验证输出内容。

单个文件内可写多条 `RUN` 指令，搭配不同前缀的 `CHECK` 断言；同时支持用 `// -----` 分隔多组独立测试用例，并配合 `mlir-opt -split-input-file` 参数运行，非常适合错误场景测试。

这种测试方式简洁、针对性强，不会受常量传播等无关优化 Pass 干扰。

## 新增优化 Pass
若优化逻辑不适合、难以通过上述 Pattern 体系描述，可实现通用 Pass，遍历 Module/Function 逐层处理。
关于 Pass 的完整开发教程，请查阅 [编写 Pass](../PassManagement.md)。
