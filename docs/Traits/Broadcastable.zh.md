# `Broadcastable`（可广播）特征
[目录]

## 一、说明
带有 `Broadcastable` 特征的算子必须满足以下全部约束：
1. 算子至少拥有一个输入操作数；
2. 算子有且仅有一个输出结果；
3. 所有输入操作数与输出结果的类型均为 `tensor`（张量）或 `vector`（向量）；
4. 存在形状推导逻辑，仅依靠输入操作数的维度就能计算出输出结果的形状；
5. 各输入操作数的形状满足广播兼容规则（校验规则见下文）；
6. 算子输出结果的形状必须和根据输入推导得到的形状兼容（二者不必完全一致，兼容规则见下文校验逻辑）。

## 二、维度推导规则
假设有一个算子包含两个输入操作数，输出第 `i` 维的长度可根据两个输入的第 `i` 维查表推导。
下表中 `dim0`、`dim1` 代表两个输入的第 `i` 维（二者顺序可互换），`inferredDim` 代表推导得出的输出第 `i` 维长度。
维度分为三类：动态维度（`?`）、静态长度为1（`1`）、静态长度大于1（`>1`）。

| dim0 | dim1 | inferredDim（推导维度） | 补充说明 |
| ---- | ---- | ----------------------- | -------- |
| ?    | ?    | ?                       | 若运行时 dim0 长度为1，则 dim0 广播适配 dim1；若运行时 dim1 长度为1，则 dim1 广播适配 dim0。若二者运行时长度均大于1且不相等，算子行为未定义。 |
| ?    | 1    | ?                       | dim1 广播适配 dim0 的运行时长度。 |
| ?    | >1   | dim1                    | 若运行时 dim0 长度为1，则 dim0 广播适配 dim1；若运行时 dim0 长度大于1且与 dim1 不等，算子行为未定义。 |
| 1    | 1    | 1                       | 无 |
| 1    | >1   | dim1                    | dim0 广播适配 dim1。 |
| >1   | >1   | dim0                    | 若 dim0 与 dim1 静态长度不相等，算子校验器会报编译期错误。 |

下面伪代码是维度推导逻辑的形式化表达：
```python
def InferDim(dim0, dim1):
    match (dim0, dim1):
        case (?, ?) | (?, 1) | (1, 1) | (>1, ?) | (>1, 1):
            return dim0
        case (?, >1) | (1, ?) | (1, >1):
            return dim1
        case (>1, >1):
            # 两个静态大于1的维度必须相等，否则报错
            if dim0 != dim1:
                ERROR()
            return dim0
```

## 三、形状推导流程
形状推导第一步先补齐各输入操作数的秩（维度数量）：在形状最左侧补长度为1的维度，直到秩与目标值一致，伪代码如下：
```python
def ExpandRank(shape, target_rank):
    # 秩不足则在头部补1维
    while len(shape) < target_rank:
        shape.prepend(1)
```

给定两个定秩输入的形状，推导输出形状的流程为：先对齐二者秩，再逐维调用维度推导函数，完整逻辑：
```python
def InferShape(shape0, shape1):
    # 1. 对齐两个形状的秩
    max_rank = max(GetRank(shape0), GetRank(shape1))
    ExpandRank(shape0, max_rank)
    ExpandRank(shape1, max_rank)

    # 2. 逐维推导输出形状
    inferredShape = []
    for dim0, dim1 in zip(shape0, shape1):
        inferredDim = InferDim(dim0, dim1)
        inferredShape.append(inferredDim)
    return inferredShape
```

对于输入操作数数量任意的算子，输出形状推导规则：
1. 过滤掉无秩操作数，仅保留定秩操作数；
2. 若无定秩操作数，则无法推导输出形状；
3. 若仅有一个定秩操作数，直接将该操作数的形状作为推导形状；
4. 若存在多个定秩操作数，先用前两个定秩操作数推导基础形状，再依次和剩余每个定秩操作数迭代更新推导形状。

形式化伪代码：
```python
def InferResultShape(op):
    # 筛选所有定秩输入
    ranked_operands = [op for op in op.operands if IsRanked(op)]
    if len(ranked_operands) == 0:
        return None

    # 迭代推导最终输出形状
    inferredShape = GetShape(ranked_operands[0])
    for operand in ranked_operands[1:]:
        inferredShape = InferShape(inferredShape, GetShape(operand))
    return inferredShape
```

## 四、校验规则
校验带有 `Broadcastable` 特征的算子合法性步骤：
1. 执行完整形状推导流程，推导失败则说明输入形状不满足广播兼容，校验直接不通过；
2. 若推导成功，进入后续校验：
   - 若输出是无秩类型，或所有输入均为无秩类型，无需后续校验，直接判定合法；
   - 若输出与至少一个输入都是定秩类型，则继续校验。

先校验推导形状与实际输出形状的秩必须完全一致；秩匹配后，逐维对比推导维度与实际输出维度，校验规则如下表：

| inferredDim（推导维度） | actualDim（实际输出维度） | 校验结果 |
| ----------------------- | ------------------------- | -------- |
| ?（动态）               | ?（动态）                 | 合法 |
| ?（动态）               | 静态数值                  | 合法<br>若运行时无法保证输出维度等于该静态值，算子行为未定义。这种隐式动态转静态写法虽不常用，但在形状推导Pass的中间阶段十分便捷。从设计角度，输出静态维度意味着所有输入维度长度在编译期均可确定，最优写法应全部改为静态维度。 |
| 静态数值                | ?（动态）                 | 合法<br>即便编译期能推导出固定长度，输出维度仍可声明为动态。开发者可放宽输出维度约束，提升类型向前兼容性。 |
| 静态数值                | 静态数值                  | 仅二者相等才合法<br>推导与实际均为静态维度时，长度必须完全一致。 |

完整校验逻辑形式化伪代码：
```python
def Verify(op):
    # 执行形状推导
    inferredShape = InferResultShape(op)

    # 输出无秩 / 全部输入无秩：直接通过校验
    if not IsRanked(op.result) or inferredShape is None:
        return

    # 推导形状与实际输出形状秩必须相同
    actualShape = GetShape(op.result)
    if len(inferredShape) != len(actualShape):
        ERROR()

    # 逐维度校验静态约束
    for inferredDim, actualDim in zip(inferredShape, actualShape):
        # 实际维度是静态、且与推导维度不等则报错
        if IsStatic(actualDim) and inferredDim != actualDim:
            ERROR()
```

## 五、合法示例（符合 Broadcastable 约束）
```mlir
// 例1：静态维度完全匹配
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<1x2xi32>, tensor<1x2xi32>) -> tensor<1x2xi32>

// 例2：动态维度匹配，开发者需自行保证运行时两个动态长度相等
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<?xi32>, tensor<?xi32>) -> tensor<?xi32>

// 例3：%arg0 形状 tensor<1xi32> 广播适配 tensor<4xi32>
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<1xi32>, tensor<4xi32>) -> tensor<4xi32>

// 例4：推导形状为 tensor<4xi32>，实际输出为动态维度 tensor<?xi32>，二者兼容
%result = "test.broadcastable"(%arg0) : (tensor<4xi32>) -> tensor<?xi32>

// 例5：%arg0 先补秩为 tensor<1x1x4xi32>，再广播适配 tensor<2x3x4xi32>
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<4xi32>, tensor<2x3x4xi32>) -> tensor<2x3x4xi32>

// 例6：输入、输出元素类型可不同，Broadcastable 不限制元素类型
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<2xi1>, tensor<2xi32>) -> tensor<2xi64>

// 例7：输出为无秩张量，无需校验形状
%result = "test.broadcastable"(%arg0) : (tensor<2xi32>) -> tensor<*xi32>

// 例8：全部输入均为无秩张量，无需校验形状
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<*xi32>, tensor<*xi32>) -> tensor<2xi32>
```

非法示例（违反 Broadcastable 约束）

```mlir
// 例1：输入第0维均为静态但数值不相等
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<3xi32>, tensor<2xi32>) -> tensor<?xi32>

// 例2：推导形状秩为1，实际输出秩为2，秩不匹配
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<3xi32>, tensor<3xi32>) -> tensor<1x3xi32>

// 例3：推导维度为动态，实际输出固定静态4，静态与动态不兼容
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<?xi32>, tensor<?xi32>) -> tensor<4xi32>

// 例4：推导静态维度2，实际输出静态维度4，静态数值不等
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<2xi32>, tensor<2xi32>) -> tensor<4xi32>

// 例5：输入推导维度为1，但输出固定为4；广播规则仅作用于输入，输出不支持广播
%result = "test.broadcastable"(%arg0, %arg1) : (tensor<1xi32>, tensor<1xi32>) -> tensor<4xi32>
```