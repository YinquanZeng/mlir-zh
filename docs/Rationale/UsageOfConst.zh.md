# MLIR 核心 IR 类型中 `const` 的使用
也即：`const` 去哪了？

MLIR 中用于表示中间表示本身的数据结构（如 `Instruction`、`Block` 等）构成了一张基于图的数据结构，编译器的分析过程与 Pass 会频繁遍历这张图（例如从定义端遍历到使用端）。MLIR 早期设计沿用了 LLVM 的 `const` 模型——该模型为开发者所熟悉，也被广泛理解（尽管 LLVM 的实现在很多方面存在缺陷）。

设计团队后续决定改用另一种模型：**核心 IR 类型完全弃用 `const`**。你永远不会在 `Operation` 上看到带 `const` 修饰的方法，也不会出现 `const Value` 这样的类型，并且不必对此感到不妥。当然，对于非 IR 类型（例如 `SmallVector` 等众多类型），你仍然应当使用 `const`。

下文将从「为何做出这一变更」的角度解释该设计决策，阐述其背后的设计考量与利弊权衡，以说明这一看似颇具争议的设计选择的由来。

Bjarke Roune 对此总结如下：
> 在我看来，`const` 正确性（const correctness）具备很高的价值，它能捕获大量 Bug，也能清晰标识代码库中发生修改的位置。但我认为，**对于 IR 元素而言，追求 const 正确性得不偿失**——这是由 IR 的特殊用途与特性决定的：一个很常见的模式是，分析模块将指令的指针/引用传递给优化模块，而优化模块需要修改这条指令。分析模块应当使用 const，优化模块却需要非 const 指针。
>
> 最终的结果要么是所有分析都得写成模板（倘若它们从未在 const 上下文中被实例化，那 const 正确性的意义也就荡然无存）；要么就得通过某种方式安全地「洗掉」const 限定符；再不然就是到处使用 `const_cast`。这些选项都很糟糕，其弊端甚至可能超过 const 正确性带来的收益。

# 重新审视 MLIR 中的 `const`

本文认为，现有设计正在给 MLIR 代码库引入大量次优问题，该设计的成本收益比很差；因此提议转向一种更简洁的方案——**彻底消除 IR 类型对 const 的使用**。

> **注意**：本文仅讨论 `const Value`、`const Operation*` 这类场景。对于其他类型（例如 `SmallVector` 引用、`Attribute` 这类不可变类型），不做任何变更。

## 背景：LLVM 的 const 模型

LLVM 与 MLIR 的数据结构将 IR 单元（如 `mlir::Operation` 及其使用端）组织为结构化的有环图数据结构。IR 的使用者通常会上下遍历整张图，执行各类动态向下转型以匹配模式，并借助高层抽象的模式匹配与绑定能力完成工作。

LLVM 设计的核心思想是：**IR 遍历操作应当保持指针的 const 属性**——如果你持有一条指令的 const 指针，调用方法获取其父节点（或操作数、使用端等）时，返回的也应当是 const 指针（分别对应包含该指令的基本块、定义操作数的值、使用该指令的指令等）。指令类的实现大致如下：

```cpp
namespace llvm {
class Instruction : ...  {
  BasicBlock *Parent;
public:
  // const 指令返回 const 父节点指针
  inline const BasicBlock *getParent() const { return Parent; }
  // 非 const 指令返回非 const 父节点指针
  inline       BasicBlock *getParent()       { return Parent; }
...
};
}
```

这一设计的逻辑在于：如果 `getParent` 从 const 指针返回非 const 指针，就会破坏 const 正确性——你可以通过遍历基本块重新找到这条指令，从而拿到同一个指令的非 const 引用，全程不需要任何 `const_cast`。

这种 `const` 模型原理简单，C++ 类型系统通常也能通过方法重复定义来支持它。但实际上，LLVM 在这一点上既不一致，也存在不少 Bug。即便核心类也存在缺陷：例如 `llvm::Instruction::getOperand()` 目前就不满足 const 正确性；在其他子系统中（例如 `llvm/IR/PatternMatch.h` 的 API），你可以对一个 const IR 对象执行模式匹配，却绑定到一个非 const IR 对象上。

LLVM 是一项成熟的技术，有数百名开发者参与维护。它至今仍未能正确贯彻自己设定的 const 模型，这强烈暗示了以下三种可能之一：
1. 该设计过于复杂，不具备实用性；
2. 该模型带来的收益抵不上其复杂度成本；
3. 上述两者兼而有之。

## MLIR 中 const 正确性的优势

尽管本文主张从 MLIR 中移除 const，但我们仍需权衡 const 模型带来的优势，以完成完整的成本收益分析。const 模型的收益主要包括：

允许在 MLIR 类型上使用 const 的最大价值，是作为 API 上的标记，表明函数不会修改传入的对应值。例如支配器（dominator）API 中的 `dominates(const Block*, const Block*)` 方法，const 限定符就标识了该调用不会修改传入的基本块；同理，`Instruction::isTerminator() const` 这类谓词方法也不会修改接收者对象。

另一项优势是，MLIR 遵循了 C++ 代码的通用惯例。与社区规范保持一致具有重要意义。

## MLIR 中 const 正确性的成本

如前文所述，MLIR 早期沿用了 LLVM 设想的设计，支持通过 API 进行 const 正确的遍历。下面我们通过若干示例讨论这一做法的各类成本，问题严重程度大致递增。

### 遍地重复的访问器
正如前文 `getParent()` 的示例所示，要实现这种 const 模型，所有图遍历访问器（accessor）都必须提供 const 与非 const 两个版本。这会造成 API 膨胀、拖慢编译速度，但这些都属于次要问题。

更严重的问题在于，这种重复会严重到让有效信息淹没在冗余代码中。例如 `mlir::Operation` 最终会出现如下定义——仅仅为了满足 const 要求，API 表面积就翻了一倍：

```cpp
  operand_iterator operand_begin();
  operand_iterator operand_end();

  /// 返回底层 Value 的迭代器
  operand_range getOperands();

  // 支持 const 操作数迭代
  using const_operand_iterator =
      OperandIterator<const Operation, const Value>;
  using const_operand_range = llvm::iterator_range<const_operand_iterator>;

  const_operand_iterator operand_begin() const;
  const_operand_iterator operand_end() const;

  /// 返回底层 Value 的 const 迭代器
  llvm::iterator_range<const_operand_iterator> getOperands() const;

  ArrayRef<OpOperand> getOpOperands() const {
    return getOperandStorage().getOperands();
  }
  MutableArrayRef<OpOperand> getOpOperands() {
    return getOperandStorage().getOperands();
  }

  OpOperand &getOpOperand(unsigned idx) { return getOpOperands()[idx]; }
  const OpOperand &getOpOperand(unsigned idx) const {
    return getOpOperands()[idx];
  }

```

### 模板化的访问器
与之相关的一个问题是：由于必须同时提供 const 与非 const 版本的访问器，我们不得不将更多代码改为模板实现，超出了原本必要的程度。例如 `ResultIterator` 和 `ResultTypeIterator` 之所以是模板，**仅仅**是因为它们需要适配类型的 const 与非 const 版本。这导致它们只能内联定义在头文件中（而非放在 .cpp 文件里）。

因此，这套 const 模型导致头文件中代码量增加，也提升了实现的复杂度。

### 实际中 const 并不正确
对于某些场景，const 带来的麻烦超过了其价值，因此相关代码从未更新。

这就导致部分 API 实际上并不提供 const 变体，使得代码中到处使用 `const_cast` 来移除 const 限定符。例如 `Matchers.h` 中的逻辑完全不支持 const 指针——尽管匹配与绑定值的操作本身对 const 和非 const 值都完全合理。但真正修复这个问题会引发大规模代码膨胀与复杂度上升。

代码库的其他部分则直接存在正确性错误。例如，`Operation` 上的操作克隆方法定义如下：

```cpp
Operation *clone(IRMapping &mapper, MLIRContext *context) const;

Operation *clone(MLIRContext *context) const;
```

虽然从概念上讲，克隆方法设为 `const` 是合理的（原操作不会被修改），但这违反了图模型的 const 规则——返回的新操作必须是可变的，并且它能像原操作一样访问完整的操作数图，这与我们追求的「基于图的 const 模型」相矛盾。

### `OpPointer` 与 `ConstOpPointer` 类
已注册操作的「类型化操作」类（例如 memref 方言中对应 `memref.dim` 操作的 `DimOp`）内部持有一个指向操作的指针，并提供处理该操作的类型化 API。

但这在我们当前的 `const` 设计中会引发问题：`const DimOp` 表示的是**指针本身不可变**，而非指针指向的对象不可变。此前的解决方案是 `OpPointer<>` 和 `ConstOpPointer<>` 类——它们存在的唯一目的，就是在引用类型化操作时保证 const 正确性。我们不直接使用 `DimOp`，而是通过 `OpPointer<DimOp>` 和 `ConstOpPointer<DimOp>` 来维持 const 属性。

尽管 `auto` 能隐藏大量 `OpPointer` 类的使用，但它们的存在让 API 变得极其晦涩，也掩盖了用户并未持有直接 `DimOp` 对象的事实，很容易造成语义错误的陷阱：

```cpp
// OpPointer 给 API 引入了不必要的冗余信息
SmallVector<OpPointer<AffineForOp>, 8> stripmineSink(
  OpPointer<AffineForOp> forOp, uint64_t factor,
  ArrayRef<OpPointer<AffineForOp>> targets);
// 相比之下，下面的写法清晰易读得多……
SmallVector<AffineForOp, 8> stripmineSink(AffineForOp forOp, uint64_t factor,
                                          ArrayRef<AffineForOp> targets);

// OpPointer 很容易被错误使用
if (auto *dimOp = inst->dyn_cast<DimOp>()) {
  // 这实际上是未定义行为（UB），因为 dyn_cast 返回的是 OpPointer<DimOp>
  // OpPointer<DimOp> 会隐式转换为 DimOp *，产生未定义行为
  // 但大多数情况下都能正常运行，问题难以发现
}
```

彻底移除这些类、直接传递 `DimOp` 对象要好得多。例如，相比：

```cpp
LogicalResult mlir::getIndexSet(MutableArrayRef<OpPointer<AffineForOp>> forOps,
                                FlatAffineValueConstraints *domain) {
```

下面的写法要友好得多：

```cpp
LogicalResult mlir::getIndexSet(MutableArrayRef<AffineForOp> forOps,
                                FlatAffineValueConstraints *domain) {
```

更何况所有 `FooOp` 类在语义上本就相当于其底层操作的智能指针。

## （已采纳）方案：从 IR 对象中移除 `const`

综上可见，我们的 const 设计收益甚微，却带来了显著成本；而 IR 的核心用途是表示代码的变换过程，const 能提供的价值非常有限。

因此，我们提议在 MLIR 中取消对 IR 对象 const 引用的支持。这意味着代码库将发生以下变更：

1.  移除所有因 const 而重复的访问器，例如删除 `Operation::getParent() const`。仅 `Operation.h` 一个文件预计就能减少约 130 行代码。
2.  仅带 const 的谓词方法改为非 const，例如移除 `Operation::isTerminator() const` 中的 const 限定符。
3.  为支持 `const` 而模板化的迭代器及其他类型、函数，可以移除对应的模板参数。
4.  仅为传播 const 而存在的 `OpPointer`、`ConstOpPointer` 等类型，可以从代码库中完全移除。
5.  我们可以关闭那些反馈 IR 中 const 正确性问题的 Bug 工单。
