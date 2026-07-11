# MLIR 字节码格式（MLIR Bytecode Format）

本文档介绍 MLIR 字节码格式及其编码规则。该格式具备版本控制且保持稳定：我们计划始终维持兼容性，即任一方言（Dialect）都应能够反序列化任何旧版本的字节码。同时，我们支持向后部署，可指定生成旧版本格式的字节码。

需要明确的是，字节码格式的兼容性承诺建立在方言定义不变的前提之上：仅当方言中的所有元素（操作、类型、属性定义）均未发生变更时，该格式才能实现向前与向后兼容。

方言可通过 `BytecodeDialectInterface` 接口自主实现版本管理。该接口向方言暴露了若干钩子（Hook），用于管理编码在字节码文件中的版本信息。版本信息采用惰性加载机制，可在解码输入中间表示（IR）时读取；对于包含版本信息的方言，可在解析完成后通过 `upgradeFromVersion` 方法对 IR 进行升级。方言用于描述自身版本的编码内容不受任何限制。

[TOC]

## 魔数（Magic Number）

MLIR 使用以下 4 字节魔数标识字节码文件：

`['M'₈, 'L'₈, 'ï'₈, 'R'₈]`

十六进制表示为：

`['4D'₈, '4C'₈, 'EF'₈, '52'₈]`

## 格式概述

MLIR 字节码文件由字节流构成，在此基础上叠加了若干简单的结构概念。

### 基础原语（Primitives）

#### 定宽整数（Fixed-Width Integers）

```
  byte ::= `0x00`...`0xFF`
```

定宽整数是指字节长度已知的无符号整数，数值以小端（little-endian）字节序存储。
TODO：按需补充更大宽度的定宽整数定义。

#### 变长整数（Variable-Width Integers）

变长整数（Variable-Width Integer，简称 `VarInt`）提供了一种紧凑的整数表示方式。每个编码后的 VarInt 由 1 到 9 个字节组成，共同表示一个 64 位数值。MLIR 字节码采用 "PrefixVarInt" 作为 VarInt 的编码方案，该编码是 [LEB128（小端基128编码）](https://en.wikipedia.org/wiki/LEB128) 的一种变体：编码的每个字节最多提供 7 位有效数值位，剩余 1 位用作标记位，标识编码占用的总字节数。这意味着小于 2⁷ 的无符号整数可仅用 1 字节存储，不超过 2¹⁴ 的无符号整数可用 2 字节存储，以此类推。

编码的首字节在低位包含长度前缀。该前缀是一段由若干个 `0` 后跟一个终止 `1` 组成的位序列，若到达字节末尾则终止。前缀中 `0` 的个数表示除首字节外，用于编码数值的**额外**字节数量。首字节中剩余的所有位，加上额外字节的全部位，共同组成整数的有效数值。前缀字节的各种可能编码形式如下：

```
xxxxxxx1:  7 位有效数值位，编码共占用 1 字节
xxxxxx10: 14 位有效数值位，编码共占用 2 字节
xxxxx100: 21 位有效数值位，编码共占用 3 字节
xxxx1000: 28 位有效数值位，编码共占用 4 字节
xxx10000: 35 位有效数值位，编码共占用 5 字节
xx100000: 42 位有效数值位，编码共占用 6 字节
x1000000: 49 位有效数值位，编码共占用 7 字节
10000000: 56 位有效数值位，编码共占用 8 字节
00000000: 64 位有效数值位，编码共占用 9 字节
```

##### 有符号变长整数（Signed Variable-Width Integers）

有符号变长整数的编码方式与 [变长整数](#variable-width-integers) 类似，但采用了 [锯齿编码（Zigzag Encoding）](https://en.wikipedia.org/wiki/Variable-length_quantity#Zigzag_encoding)。该编码使用数值的最低位标识符号，可更高效地对负数进行编码。若直接使用普通变长整数编码负数，该数值会被当作一个极大的无符号数处理。采用锯齿编码后，数值的有效位数更少，编码体积也更小。锯齿编码的基本计算公式如下：

```
(value << 1) ^ (value >> 63)
```

#### 字符串（Strings）

字符串是附带长度信息的字符二进制块。

### 段（Sections）

```
section {
  idAndIsAligned: byte // 段ID | (是否对齐标识 << 7)
  length: varint,      // 段长度

  alignment: varint?,  // 对齐要求（可选）
  padding: byte[],     // 填充字节固定为 `0xCB`

  data: byte[]         // 段数据
}
```

段是字节码中用于对数据进行分组的机制，支持延迟处理，可用于数据乱序处理、惰性加载等场景。每个段包含一个段ID（其最高位标识该段是否有对齐要求）、段长度（可用于跳过整个段），以及可选的对齐参数。若指定了对齐要求，段数据前会出现数量不定的填充字节（值为 `0xCB`）。段的对齐值必须是 2 的幂。输入的字节码缓冲区必须满足所有段的对齐要求。

## MLIR 编码规则

基于 MLIR 的通用结构，其字节码编码方式实际上相当简洁，与 MLIR 的核心组件一一对应。

### 顶层结构（Top Level Structure）

字节码的顶层结构包含 4 字节魔数、版本号、以空字符结尾的生成者字符串，以及段列表。目前每个段在单个字节码文件中仅出现一次。

```
bytecode {
  magic: "MLïR",
  version: varint,
  producer: string,
  sections: section[]
}
```

### 字符串段（String Section）

```
strings {
  numStrings: varint,
  reverseStringLengths: varint[],
  stringData: byte[]
}
```

字符串段存储字节码中引用的所有字符串表，便于实现字符串复用。该段首先编码字符串总数量，随后按逆序编码每个字符串的长度，剩余部分为所有字符串拼接而成的连续二进制块。

### 方言段（Dialect Section）

字节码的方言段包含编码后 IR 中引用的所有方言，以及这些方言中被引用组件的相关信息。

```
dialect_section {
  numDialects: varint,          // 方言总数
  dialectNames: dialect_name_group[],
  opNames: dialect_ops_group[]  // 操作按方言分组
}

dialect_name_group {
  nameAndIsVersioned: varint     // (方言ID << 1) | 是否带版本标识
  version: dialect_version_section  // 仅带版本的方言存在该字段
}

dialect_version_section {
  size: varint,  // 版本信息长度
  version: byte[] // 版本数据
}

dialect_ops_group {
  dialect: varint,     // 所属方言
  numOpNames: varint,  // 操作名数量
  opNames: op_name_group[]
}

op_name_group {
  nameAndIsRegistered: varint  // (名称ID << 1) | 是否为已注册操作
}
```

方言被编码为一个 `varint`，其中包含该方言名称在字符串段中的索引，以及标识该方言是否带版本信息的标志位。操作名按方言分组编码，每组包含所属方言、操作名数量，以及每个操作名在字符串段中的索引数组。每个方言的版本信息被编码为一个嵌套段。

### 属性/类型段（Attribute/Type Sections）

属性与类型通过两个 [段](#sections) 编码：一个段（`attr_type_section`）存储实际的编码内容，另一个段（`attr_type_offset_section`）存储每个编码后属性/类型在前一个段中的偏移量。这种结构支持属性与类型始终按需惰性加载。

```
attr_type_section {
  attrs: attribute[],  // 属性列表
  types: type[]        // 类型列表
}
attr_type_offset_section {
  numAttrs: varint,    // 属性总数
  numTypes: varint,    // 类型总数
  offsets: attr_type_offset_group[]
}

attr_type_offset_group {
  dialect: varint,     // 所属方言
  numElements: varint, // 元素数量
  offsets: varint[]    // (偏移量 << 1) | 是否使用自定义编码标识
}

attribute {
  encoding: ...  // 属性编码
}
type {
  encoding: ...  // 类型编码
}
```

上述 `attr_type_offset_section` 中的每个 `offset` 字段存储属性或类型的编码长度，以及一个标识位，用于区分编码采用文本汇编格式还是自定义字节码格式。我们没有使用指向 `attr_type_section` 的绝对偏移量，因为更小的相对偏移量能获得更好的压缩效果。属性与类型按方言分组，偏移段中的每个 `attr_type_offset_group` 包含对应父方言、组内元素数量，以及组内每个元素的偏移量。

#### 属性/类型编码方式（Attribute/Type Encodings）

抽象而言，属性/类型有两种可选编码方式：通过其汇编格式编码，或通过方言自定义的编码格式编码。

##### 汇编格式兜底方案（Assembly Format Fallback）

若方言未定义属性或类型的编码方法，则采用其文本汇编格式作为兜底编码。例如，类型 `!bytecode.type<42>` 会被编码为以空字符结尾的字符串 `"!bytecode.type<42>"`。这确保了所有属性与类型都能被编码，即便其所属方言尚未采用更高效的序列化方案。

TODO：此处不应重复编码方言名称，应改为引用父方言。

##### 方言自定义编码（Dialect Defined Encoding）

作为汇编格式兜底方案的替代，方言也可为自身的属性与类型提供自定义编码。自定义编码的优势十分显著：编码体积大幅缩小，读写速度显著提升。

方言可通过实现 `BytecodeDialectInterface` 接口来提供自定义编码。该接口提供了 `readAttribute`/`readType` 与 `writeAttribute`/`writeType` 等钩子，供字节码读写器调用。这些钩子会接收读写器实现实例，可用于对底层字节码格式中的各种结构进行编码。该接口的一个独特特性是：方言可以选择仅对部分属性和类型使用自定义字节码格式，从而简化尚未成熟的新增或实验性组件的接入流程。

实现字节码接口时，方言需要负责编码的所有细节，包括标识当前编码的是哪一种属性或类型。字节码读取器仅能识别出当前遇到了某个方言的属性或类型，不会包含更多信息。因此，一种常见的编码范式是使用开头的 `varint` 编码来标识属性或类型的具体编码方式。

### 资源段（Resource Section）

资源通过两个 [段](#sections) 编码：一个段（`resource_section`）存储实际的编码内容，另一个段（`resource_offset_section`）存储每个编码后资源在前一个段中的偏移量。

```
resource_section {
  resources: resource[]  // 资源列表
}
resource {
  value: resource_bool | resource_string | resource_blob  // 资源值（三选一）
}
resource_bool {
  value: byte  // 布尔型资源值
}
resource_string {
  value: varint  // 字符串型资源值（字符串表索引）
}
resource_blob {
  alignment: varint,  // 对齐要求
  size: varint,       // 二进制块大小
  padding: byte[],    // 填充字节
  blob: byte[]        // 二进制数据
}

resource_offset_section {
  numExternalResourceGroups: varint,  // 外部资源组数量
  resourceGroups: resource_group[]
}
resource_group {
  key: varint,        // 资源提供方标识
  numResources: varint, // 组内资源数量
  resources: resource_info[]
}
resource_info {
  key: varint,   // 资源键
  size: varint,  // 编码后大小
  kind: byte,    // 资源类型
}
```

资源按提供方（外部实体或方言）分组，偏移段中的每个 `resource_group` 包含对应提供方、组内元素数量，以及组内每个元素的信息。对于每个元素，我们记录其键、值类型和编码后的大小。我们没有使用指向 `resource_section` 的绝对偏移量，因为更小的相对偏移量能获得更好的压缩效果。

### IR 段（IR Section）

IR 段包含字节码中编码后的操作序列。

```
ir_section {
  block: block; // 单个无参数基本块
}
```

#### 操作编码（Operation Encoding）

```
op {
  name: varint,        // 操作名索引
  encodingMask: byte,  // 编码掩码
  location: varint,    // 位置信息索引

  attrDict: varint?,   // 属性字典索引（可选）

  numResults: varint?,   // 结果数量（可选）
  resultTypes: varint[], // 结果类型索引列表

  numOperands: varint?, // 操作数数量（可选）
  operands: varint[],   // 操作数索引列表

  numSuccessors: varint?, // 后继块数量（可选）
  successors: varint[],   // 后继块索引列表

  numUseListOrders: varint?, // 使用列表顺序数量（可选）
  useListOrders: uselist[],  // 使用列表顺序编码

  regionEncoding: varint?, // (区域数量 << 1) | 是否与上层隔离标识

  // 若区域与上层隔离，则存储为独立段
  regions: (region | region_section)[]
}

uselist {
  indexInRange: varint?,
  useListEncoding: varint, // (索引数量 << 1) | 是否为索引对编码标识
  indices: varint[]        // 索引列表
}
```

操作的编码设计至关重要，因为它通常是字节码中出现频率最高的结构。所有类型的操作都采用统一的编码格式。由于使用频率极高，操作的许多字段都是可选的。`encodingMask` 字段是一个位掩码，用于标识操作包含哪些组件。

##### 位置信息（Location）

位置信息被编码为其在属性表中的索引。

##### 属性（Attributes）

若操作包含属性，则编码操作属性字典在属性表中的索引。

##### 结果（Results）

若操作包含结果，则编码结果数量以及各结果类型在类型表中的索引。

##### 操作数（Operands）

若操作包含操作数，则编码操作数数量以及每个操作数的值索引。该值索引表示对应值的定义位置，相对于首个祖先隔离区域起始处的相对顺序。

##### 后继块（Successors）

若操作包含后继块，则编码后继块数量以及各后继块在父区域中的索引。

##### 使用列表顺序（Use-list orders）

默认的参考使用列表顺序，是对 IR 进行前序遍历时所有操作数全局枚举顺序的逆序。逐操作构建基本块时会自然得到该顺序。但部分转换操作可能会打乱使用列表，使其偏离参考顺序。若操作的任一结果的使用列表顺序与参考顺序不一致，则会写入一段编码，用于在解析字节码后重建原始顺序。该编码是一个从参考操作数顺序到当前使用列表顺序的索引映射。

通过一个位标志可区分编码是否为索引对模式：
- 当标志位为 0 时，第 `i` 个元素表示参考列表中第 `i` 个使用项在当前使用列表中的位置。
- 当标志位为 1 时，编码由多组索引对 `(i, j)` 组成，表示参考列表中位置 `i` 的使用项映射到当前使用列表的位置 `j`。

当当前使用列表中仅有不到一半的元素偏离参考顺序时，采用索引对编码可降低字节码的内存占用。

##### 区域（Regions）

若操作包含区域，则区域数量与区域是否与上层隔离的标识会被合并编码为单个 varint。随后，每个区域以内联方式编码。

#### 区域编码（Region Encoding）

```
region {
  numBlocks: varint,  // 基本块数量

  numValues: varint?, // 区域内定义的值数量（可选）
  blocks: block[]     // 基本块列表
}
```

区域首先编码其包含的基本块数量。若区域非空，则编码区域内直接定义的值数量，随后编码区域内的所有基本块。

#### 基本块编码（Block Encoding）

```
block {
  encoding: varint,     // (操作数量 << 1) | 是否带块参数标识
  arguments: block_arguments?, // 块参数（根据编码标识可选）
  ops : op[]            // 操作列表
}

block_arguments {
  numArgs: varint?,       // 参数数量（可选）
  args: block_argument[]  // 块参数列表
  numUseListOrders: varint?, // 使用列表顺序数量（可选）
  useListOrders: uselist[],  // 使用列表顺序编码
}

block_argument {
  typeAndLocation: varint, // (类型索引 << 1) | 是否带位置标识
  location: varint?        // 位置信息（可选，无则为未知位置）
}
```

基本块编码包含操作数组与块参数。首字段是一个合并编码，包含块内操作的数量，以及标识该块是否带有参数的标志位。

块参数的使用列表顺序编码方式与操作结果的使用列表顺序一致。