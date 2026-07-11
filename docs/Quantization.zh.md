# 量化（Quantization）

本文概述 MLIR 量化系统的设计。尽管“量化”一词的含义非常宽泛，但本文所指的是范围较窄的一类技术：将浮点计算转换为可用于推理的整数运算等价形式。这类技术历来被 TFLite、各类加速硬件以及众多 DSP 等低位宽推理引擎所支持。

该体系很大程度上受[这篇论文](https://arxiv.org/abs/1712.05877)中方法的启发，并在此基础上进行了大量扩展与适配。本文专门记录 MLIR 在该主题上的技术选型，并非通用参考文档。

[TOC]

## 均匀量化（Uniform quantization）

MLIR 支持的核心量化机制，是通过在[实数](https://en.wikipedia.org/wiki/Real_number)轴上均匀间隔的采样点，来表达定点（fixed point）与仿射（affine）变换。

此外，该方案支持两种应用粒度：
- **逐层（per-layer）**：对目标类型内的所有值应用同一套量化参数。
- **逐轴（per-axis，也称为 per-channel 逐通道）**：沿张量类型的指定轴，对每个索引独立应用量化参数。

### 定点值（Fixed point values）

[定点](https://en.wikipedia.org/wiki/Fixed-point_arithmetic)值是实数除以一个**缩放因子（scale）**得到的结果。我们将实数相除后的结果称为**缩放值（scaled value）**。

$$ real\_value = scaled\_value * scale $$

缩放因子可以理解为：相邻两个缩放值之间，以实值单位计量的距离。例如，若缩放因子为 $ \pi $，则使用该缩放因子的定点值只能表示 $ \pi $ 的整数倍，无法表示中间值。将任意实数转换为给定缩放因子下的定点值时，最大舍入误差为 $ \frac{scale}{2} $。承接上例，当 $ scale = \pi $ 时，最大舍入误差为 $ \frac{\pi}{2} $。

对于不同缩放因子的缩放值，可以沿用实数乘法的算法完成乘法运算（注意，乘积的缩放因子满足：$ scale_{product} = scale_{left\ operand} * scale_{right\ operand} $）。对于缩放值的加法，要求参与运算的值必须具有相同缩放因子，之后同样可以沿用实数加法的算法。

这一特性使得在计算机中用有符号整数表示缩放值、并基于这些有符号整数执行算术运算非常便捷——因为运算结果仍然是正确的缩放值。

### 仿射值（Affine values）

从数学上讲，仿射值是在缩放值上[加上一个实数值的零点（zero point）](https://en.wikipedia.org/wiki/Affine_transformation#Representation)得到的结果。反过来（等价地），从仿射值中减去零点即可得到缩放值：

$$ real\_value = scaled\_value * scale = (affine\_value - zero\_point) * scale $$

本质上，仿射值是缩放值经过一个常量偏移后的结果。一般而言，算术运算（加、减、乘、除）不能直接在仿射值上执行；必须先将其[转换](#affine-to-fixed-point)为等价的缩放值。

如上所述，使用仿射值的动机，是为了更高效地表示计算过程中实际会出现的实数值。实际计算中的实值往往并不关于实数零点对称。同时我们假设，计算过程中会出现实数零，因此零必须是可精确表示的。

在这种场景下，用有符号整数存储缩放值是低效的，因为部分有符号整数的取值永远不会被用到，对应这些取值的比特位就被浪费了。

为了让整数形式的仿射值能精确表示实数零，零点必须是一个介于仿射值最小值与最大值之间（含两端）的整数。例如，对于用 8 位无符号整数表示的仿射值，有 $ 0 \leq zero\_point \leq 255 $。这一点非常重要：在深度神经网络的卷积类运算中，我们经常需要对输入和输出做零填充，因此零必须可以被精确表示，否则结果会产生偏差。

### 三者关系

实数值、定点值、仿射值通过以下公式关联，该公式也体现了不同数值类型之间的转换方式：

$$ real\_value = scaled\_value * scale = (affine\_value - zero\_point) * scale $$

注意：计算机通常用有限比特存储数值。因此，尽管上述转换在数学上是精确的，但要将结果存入有限比特中，通常就需要对转换结果进行舍入（无论是用浮点存储还是定点存储都适用）。关于舍入行为的完整讨论超出了本文范围；除非另有说明，默认遵循 IEEE754 默认的就近舍入偶数模式（RNE，硬件支持时）。

### 实数与定点/仿射值的相互转换

将实数值转换为定点值，需要已知缩放因子。将实数值转换为仿射值，则需要已知缩放因子和零点。

#### 实数转仿射

将实值元素组成的输入张量（通常以浮点格式表示，最常见的是[单精度浮点](https://en.wikipedia.org/wiki/Single-precision_floating-point_format)）转换为整数类型（例如 8 位无符号整数）表示的仿射元素张量，可以执行如下转换（注意：并不要求用完整数类型的所有可表示值）：

$$
\begin{align*}
af&fine\_value \\\\
  &= clampToTargetSize(roundToNearestInteger( \frac{real\_value}{scale}) + zero\_point) \\\\
\end{align*}
$$

其中各参数的类型假设如下：
- `real_value`：单精度浮点
- `scale`：单精度浮点
- `roundToNearestInteger`：返回 32 位整数
- `zero_point`：8 位或 16 位整数
- `affine_value`：8 位或 16 位整数

注意：位宽与定点值的数量仅代表典型硬件上的常见类型，并不限定于特定位宽，也不要求必须占满 N 位整数的全部取值范围。

#### 仿射转实数

将 uint8 或 uint16 表示的仿射元素输出张量，转换为实值元素张量（通常以浮点格式表示，最常见的是单精度浮点），可以执行如下转换：

$$
\begin{align*}
re&al\_value \\\\
      &= roundToNearestFloat(affine\_value - zero\_point) * scale
\end{align*}
$$

其中各参数的类型假设如下：
- `real_value`：单精度浮点
- `scale`：单精度浮点
- `affine_value`：8 位或 16 位整数
- `zero_point`：8 位或 16 位整数
- `roundToNearestFloat`：返回单精度浮点
- `-`（减法运算）：返回 32 位有符号整数

#### 仿射转定点

当仿射值与定点值的缩放因子相同时，将仿射值减去零点，即可得到等价的定点值。

$$
\begin{align*}
  scaled\_value = affine\_value_{non-negative} - zero\_point_{non-negative}
\end{align*}
$$

#### 定点转仿射

当仿射值与定点值的缩放因子相同时，将定点值加上零点，即可得到等价的仿射值。

$$
\begin{align*}
  affine\_value_{non-negative} = scaled\_value + zero\_point_{non-negative}
\end{align*}
$$

## MLIR 中的使用方式

MLIR 中正在开发的量化系统包含以下几个组成部分：

- **量化（Quantization）方言**，包含：
  - 一组[量化类型（QuantizedTypes）](#quantized-type)：用于表示**表达值（expressed value，通常为浮点计算机类型）**与**存储值（storage value，通常为整数计算机类型）**之间的映射关系。
  - [类型转换操作](#quantized-type-conversion-operations)：基于量化类型及其表达子类型、存储子类型，在不同类型之间进行转换。
  - [插桩操作](#instrumentation-and-constraint-operations)：在计算中指定插桩点，通过运行时统计信息辅助量化过程。

- [与训练期模拟量化的集成](#integration-with-simulated-quantization-at-training-time)

- [TFLite 原生量化](#tflite-native-quantization)
  - TFLite 算子集原生支持均匀量化的变体。
  - 提供了相关 Pass 与工具，可直接从 TensorFlow 方言转换为 TFLite 量化算子集。

并非所有量化场景都会用到全部这些功能。具体来说，TensorFlow 到 TensorFlow Lite 的转换会使用量化类型，但拥有自己的类型转换操作与配套数学运算表达。

## 量化方言（Quantization Dialect）

### 量化类型

TODO：完善本节内容
- QuantizedType 基类
- UniformQuantizedType

### 量化类型转换操作

- `qcast`：从表达类型转换为量化类型（QuantizedType）
- `dcast`：从量化类型转换回其表达类型
- `scast`：在量化类型与其存储类型之间进行转换

### 插桩与约束操作

- `const_fake_quant`：模拟传统 TensorFlow 中 `fake_quant_with_min_max_args` 操作的逻辑。
- `stats_ref`：声明在此处需要收集统计信息，通过唯一键标识，供后续求解器 Pass 使用。
- `stats`：声明计算中该点的内联统计信息（支持逐层与逐轴）。`stats_ref` 操作通常在试运行完成后会被转换为统计操作。
- `coupled_ref`：基于唯一键，声明计算中的多个点在类型推导层面是耦合关联的。

## 与训练期模拟量化的集成

TensorFlow 历来使用 [tf.quantization.fake_quant_*](https://www.tensorflow.org/api_docs/python/tf/quantization/fake_quant_with_min_max_args) 系列操作，在训练阶段模拟量化的效果。

在最初的实现中，TensorFlow Lite 是这类操作在推理阶段的主要使用者。当启用量化推理时，如果每个符合条件的张量都经过了对应的 fake_quant 节点（哪些张量可以应用 fake_quant 的规则相对复杂），TensorFlow Lite 就会根据 fake_quant 操作的属性来判断如何转换，以调用其量化算子集中的内核。

在基于 MLIR 的量化体系中，`fake_quant_*` 操作会被处理为一串“`qcast`（量化）+ `dcast`（反量化）”的序列，其中 `qcast` 的目标类型为对应的 `UniformQuantizedType`。

这样一来，后续编译器 Pass 既可以保留“量化曾以某种方式被模拟”的信息，又能在简化计算、将其转换为整数运算形式的过程中，灵活地移动这些类型转换操作。

该方案也天然支持“部分量化”的计算：那些无法被规约为整数运算的部分，仍然以浮点执行，并在边界处做相应的类型转换。

## TFLite 原生量化

TODO：完善本节内容

### 通用算法

1.  读取输入的 min/max 信息，设置 ArrayInfo（实际是 InputOrOutputArrayInfo）。
2.  在 LegalizeTF 阶段，将 ArrayInfo 的 min/max 转换为 `tf.Quantize` 与 `tf.Dequantize` 节点（或 `tf.FakeQuant`）。将所有常量 FakeQuant 转换为 `(tf.FQ -> tfl.Q -> tfl.DQ)` 的形式。
3.  在此阶段执行硬编码逻辑与参数传播。
4.  运行 TF 常量折叠。
5.  在 PrepareTFL 阶段，将所有 `tf.FQ` 转换为 `(tfl.Q -> tfl.DQ)`。
6.  运行量化 Pass：将 `(tfl.DQ（输入与权重均适用） -> op -> tfl.Q)` 的结构替换为直接的量化 op；同时将 `(constant_float -> tfl.Q)` 替换为 `(constant_quant)`。