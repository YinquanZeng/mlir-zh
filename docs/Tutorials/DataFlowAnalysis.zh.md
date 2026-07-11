# 在 MLIR 中编写数据流分析

在 MLIR（乃至任何编译器）中编写数据流分析，往往会让人觉得门槛高、逻辑复杂。数据流分析的核心通常是将 IR 中的信息沿着各类控制流结构进行传播——MLIR 中存在多种控制流形式（基于基本块的分支、基于区域的分支、调用图 CallGraph 等），而最优的传播方式并不总是一目了然。为了简化 MLIR 中这类分析的编写，本文将介绍一系列实用工具，降低数据流分析的实现难度。

## 前向数据流分析
数据流分析的其中一类是**前向传播分析**。顾名思义，这类分析沿着程序执行的正向传播信息（例如从定义端流向使用端）。为了给出具体的实现上下文，我们以一个简单的前向数据流分析为例进行讲解：我们需要传播一种名为 `metadata` 的特殊字典属性，该属性是一组描述特定值的元数据，例如 `metadata = { likes_pizza = true }`。我们会收集 IR 中操作的 `metadata`，并将其在 IR 中传播。

### 格（Lattice）
在搭建分析逻辑之前，首先需要理解**格**的概念，以及它在分析中的作用。格表示针对某个值的所有可能分析结果；格元素则保存了分析为某个值计算出的信息集合，也是在 IR 中传播的载体。在本例中，格元素就对应 `metadata` 字典属性。

无论格中存储的具体值是什么，所有格都包含两种特殊的元素状态：

*   `uninitialized`（未初始化）
    - 该元素尚未被赋值。
*   `top` / `overdefined` / `unknown`（顶态 / 过定义 / 未知态）
    - 该元素覆盖了所有可能的取值。
    - 这是一种最保守的状态，本质含义是：“我无法对该值做任何假设，它可以是任意值”。

这两种状态在信息**合并（join）**（本文后续统一用 join 指代格的合并操作）时非常关键。当存在多个信息来源时（例如一个基本块参数对应多个前驱基本块），就需要对格元素执行 join 操作。

需要注意：join 操作必须满足**单调性**（详见下文示例中的 join 方法说明），以保证合并结果的一致性。上述两种特殊状态在 join 中有明确的运算规则：

*   `uninitialized`
    - 若参与合并的其中一个元素是未初始化状态，则直接取另一个元素的结果。
    - 在 join 语境下，未初始化等价于“直接采用另一个值”。
*   `top` / `overdefined` / `unknown`
    - 若参与合并的任意一个元素是过定义状态，合并结果也为过定义状态。

在 MLIR 中实现分析时，我们需要定义一个类，用来表示数据流分析的格元素所承载的值：

```cpp
/// 格值的内部结构对应 metadata 的 DictionaryAttr 内容
struct MetadataLatticeValue {
  MetadataLatticeValue() = default;
  /// 根据传入的字典属性构造格值
  MetadataLatticeValue(DictionaryAttr attr)
      : metadata(attr.begin(), attr.end()) {}

  /// 返回当前值类型的保守状态，即 top/overdefined/unknown 态
  /// 该状态不对 IR 的实际信息做任何假设
  static MetadataLatticeValue getPessimisticValueState(MLIRContext *context) {
    // 当我们对元数据一无所知时，对应空字典，即过定义状态
    return MetadataLatticeValue();
  }
  /// 基于给定 IR 值的已有信息，返回保守值状态
  /// 与上面的方法类似，但可以利用 IR 中已有的事实生成更精确的结果
  static MetadataLatticeValue getPessimisticValueState(Value value) {
    // 检查值的定义操作是否携带 metadata
    if (Operation *parentOp = value.getDefiningOp()) {
      if (auto metadata = parentOp->getAttrOfType<DictionaryAttr>("metadata"))
        return MetadataLatticeValue(metadata);

      // 若不存在 metadata，则回退到 top/overdefined/unknown 状态
    }
    return MetadataLatticeValue();
  }

  /// 将 lhs 与 rhs 中的信息保守地合并为新值
  /// 该方法必须满足单调性，单调性由以下公理保证：
  ///   * 幂等性：   join(x,x) == x
  ///   * 交换律： join(x,y) == join(y,x)
  ///   * 结合律： join(x,join(y,z)) == join(join(x,y),z)
  ///
  /// 满足以上公理时，自然满足单调性：
  ///   * 单调性： join(x, join(x,y)) == join(x,y)
  static MetadataLatticeValue join(const MetadataLatticeValue &lhs,
                                   const MetadataLatticeValue &rhs) {
    // 合并策略：仅保留两边一致的信息，即同时在两侧都成立的事实
    MetadataLatticeValue result;
    for (const auto &lhsIt : lhs.metadata) {
      // 仅当两边值相同时才保留
      auto it = rhs.metadata.find(lhsIt.first);
      if (it == rhs.metadata.end() || it->second != lhsIt.second)
        continue;
      result.insert(lhsIt);
    }
    return result;
  }

  /// 等值比较运算符
  bool operator==(const MetadataLatticeValue &rhs) const {
    if (metadata.size() != rhs.metadata.size())
      return false;
    // 校验 rhs 是否包含完全一致的元数据
    for (const auto &it : metadata) {
      auto rhsIt = rhs.metadata.find(it.first);
      if (rhsIt == rhs.metadata.end() || it->second != rhsIt->second)
        return false;
    }
    return true;
  }

  /// 格值对应合并后的元数据，底层用映射存储（原始类型为 DictionaryAttr）
  DenseMap<StringAttr, Attribute> metadata;
};
```

值得注意的是，上面的代码中并没有显式定义 `uninitialized` 状态的处理方法——该状态由 `LatticeElement` 类统一管理，该类负责为每个 IR 实体维护对应的格值。下面简要介绍该类，以及编写分析时会用到的核心 API：

```cpp
/// 该类表示一个格元素，存储类型为 ValueT 的具体格值
template <typename ValueT>
class LatticeElement ... {
public:
  /// 返回元素存储的值，要求元素必须已初始化（非 uninitialized 状态）
  ValueT &getValue();
  const ValueT &getValue() const;

  /// 将 rhs 元素中的信息合并到当前元素
  /// 返回当前元素的状态是否发生了变化
  ChangeResult join(const LatticeElement<ValueT> &rhs);

  /// 将 rhs 格值合并到当前格中
  /// 返回当前格的状态是否发生了变化
  ChangeResult join(const ValueT &rhs);

  /// 将该格元素标记为已达到保守不动点
  /// 意味着该格可能存在冲突的取值状态，只能信任保守的已知结果
  ChangeResult markPessimisticFixPoint();
};
```

定义好格结构之后，我们就可以实现分析驱动器，负责在整个 IR 上计算并传播格值。

### ForwardDataflowAnalysis 分析驱动器
`ForwardDataFlowAnalysis` 类是数据流分析的驱动器，负责执行所有分析计算。实现自定义分析时，我们继承该类并重写相应的钩子方法。先快速了解该类的核心 API：

```cpp
/// 前向数据流分析的主驱动器类
/// 模板参数为待计算的格值类型
template <typename ValueT>
class ForwardDataflowAnalysis : ... {
public:
  ForwardDataflowAnalysis(MLIRContext *context);

  /// 对指定顶层操作之下的所有操作执行分析
  /// 注意：顶层操作本身不会被遍历
  void run(Operation *topLevelOp);

  /// 返回指定值对应的格元素
  /// 若该值尚未创建格元素，则插入一个新的 uninitialized 元素并返回
  LatticeElement<ValueT> &getLatticeElement(Value value);

  /// 返回指定值对应的格元素；若尚未创建，则返回 nullptr
  LatticeElement<ValueT> *lookupLatticeElement(Value value);

  /// 将指定值范围内所有格元素标记为已达到保守不动点
  ChangeResult markAllPessimisticFixPoint(ValueRange values);

protected:
  /// 遍历指定操作，基于操作数对应的格元素状态
  /// 将分析结果合并到该操作的结果值与块参数的格元素中
  /// 传入的操作数格元素指针保证非空
  /// 返回遍历过程中是否有结果值或块参数的格元素状态发生了变化
  /// 可通过 getLatticeElement 获取结果值/块参数对应的格元素并执行合并
  virtual ChangeResult visitOperation(
      Operation *op, ArrayRef<LatticeElement<ValueT> *> operands) = 0;
};
```

> 注：为简化示例，部分 API 已省略。`ForwardDataflowAnalysis` 还提供其他钩子，可按需注入自定义行为。

我们需要自定义实现的核心方法是 `visitOperation`。该方法负责为当前操作的所有结果值与块参数计算新的格元素状态，也就是注入针对当前分析的**操作传递函数（transfer function）**逻辑。下面是本例的简单实现：

```cpp
class MetadataAnalysis : public ForwardDataFlowAnalysis<MetadataLatticeValue> {
public:
  using ForwardDataFlowAnalysis<MetadataLatticeValue>::ForwardDataFlowAnalysis;

  ChangeResult visitOperation(
      Operation *op, ArrayRef<LatticeElement<ValueT> *> operands) override {
    DictionaryAttr metadata = op->getAttrOfType<DictionaryAttr>("metadata");

    // 若当前操作没有 metadata，则保守地将所有结果标记为保守不动点
    if (!metadata)
      return markAllPessimisticFixPoint(op->getResults());

    // 否则，基于 metadata 计算格值，并合并到所有结果的当前格元素中
    MetadataLatticeValue latticeValue(metadata);
    ChangeResult result = ChangeResult::NoChange;
    for (Value value : op->getResults()) {
      // 通过 getLatticeElement 获取值对应的格元素，再与当前操作的元数据格值合并
      // 分析阶段可以自由为值创建新格元素，因此这里不使用 lookupLatticeElement
      result |= getLatticeElement(value).join(latticeValue);
    }
    return result;
  }
};
```

至此，我们就完成了分析所需的全部组件。分析执行完成后，可以通过 `lookupLatticeElement` 查询任意值的分析结果。之所以不用 `getLatticeElement`，是因为分析无法保证遍历到所有值（例如处于不可达基本块中的值），我们不希望为这类值额外创建一个未初始化的格元素。简单使用示例如下：

```cpp
void MyPass::runOnOperation() {
  MetadataAnalysis analysis(&getContext());
  analysis.run(getOperation());
  ...
}

void MyPass::useAnalysisOn(MetadataAnalysis &analysis, Value value) {
  LatticeElement<MetadataLatticeValue> *latticeElement = analysis.lookupLatticeElement(value);

  // 若找不到对应格元素，说明该值在分析中未被遍历到，可能是死代码
  // 需要做保守处理
  if (!lattice)
    return;

  // 格元素已赋值，可以使用分析结果
  MetadataLatticeValue &value = lattice->getValue();
  ...
}
```