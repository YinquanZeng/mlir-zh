# 通用DAG重写基础设施设计原理

本文详细阐述MLIR中通用DAG到DAG重写基础设施的设计理念与原理。有关面向用户API的最新文档，请参阅主[模式重写文档](../PatternRewriter.md)。

## 引言与设计动机
编译器中间表示（IR）的核心作用是在不同抽象层级上表达代码，不同层级在表达能力与变换易用性之间存在不同的权衡。但仅仅能够表达代码本身价值有限——还需要具备实现各类代码变换的能力。

编译器变换的种类繁多，但本文聚焦于一类在大规模工程中反复出现、对MLIR核心目标至关重要的变换：匹配由运算构成的DAG，并将其替换为另一组运算构成的DAG。这是众多编译器的核心组成部分，既是实现“消去恒等节点”“将x+0替换为x”这类窥孔优化的基础，也是构建通用规范化框架（例如LLVM中的Instruction Combiner）的关键，同时还可作为一种通用抽象，用于实现多个IR层级的优化算法。

MLIR的一大核心优势（也是它与LLVM、GCC、XLA、TensorFlow等其他编译器基础设施的核心区别）在于，它使用统一的编译器IR来表达不同抽象层级的代码：一个MLIR运算既可以是“TensorFlow运算”“XLA HLO运算”，也可以是仿射循环嵌套、LLVM IR指令（进而覆盖X86、Lanai、PTX等各类目标特定指令），或是MLIR运算体系能够合理表达的任何其他形式。由于MLIR覆盖了如此广泛的问题领域，一套统一的图到图重写基础设施可以支撑众多不同领域的优化需求。

MLIR这类基于静态单赋值（SSA）的表示天然便于访问运算的操作数与“使用者”。因此，DAG模式匹配是实现这类图到图重写的自然抽象：使用者定义DAG图块模式（图块指定义了DAG子图的一组运算序列），每个模式对应一个输出DAG，以及该替换的代价（或反过来，替换带来的收益）。通用基础设施负责高效地发现并执行这些重写。

这一概念看似简单，但实现细节却十分复杂。本文定义并探讨一系列可解决各类不同问题的抽象，这些抽象能够适配MLIR当前及未来面临的各类场景。我们将模式应用算法与计算循环的“驱动逻辑”解耦，并为模式的声明式定义预留空间。

### 常量折叠
DAG到DAG模式匹配的一种特殊但无处不在的形式是常量折叠：当一个运算的所有操作数都是常量时，通常可以将其折叠为最终的常量结果。

MLIR的运算可以重写`fold`方法（详见[规范化文档](../Canonicalization.md/#canonicalizing-with-the-fold-method)）。与通用的DAG到DAG模式匹配器相比，该方法提供了更简洁的API，适用场景也更广。例如，DAG重写可能删除当前函数中的任意节点，进而导致迭代器失效；而常量折叠作为API不会删除任何节点，仅返回一组常量值，由调用方自行更新数据结构。

## 相关工作
几乎所有编译器都需要反复解决这类问题，因此相关研究与工程实践非常丰富。这些系统的一个共性问题是：它们大多针对某一个特定、通常很狭窄的问题设计；而MLIR希望在一套基础设施内解决多类问题。下文介绍几类典型的图重写系统，分析其设计的优劣（其中与MLIR当前基础设施最相似的，是LLVM的DAG到DAG指令选择算法）。

### AST层级模式匹配器
现有大量源码到源码的翻译器通过变换恒等式来提升性能（例如将`X*0`转换为`0`）。典型代表是GCC的`fold`函数，它在抽象语法树（AST）上执行[大量优化](https://github.com/gcc-mirror/gcc/blob/master/gcc/fold-const.c)。Clang也具备[类似的机制](https://clang.llvm.org/docs/InternalsManual.html#constant-folding-in-the-clang-ast)，用于实现C++标准要求的简单表达式常量折叠，但不会在AST上执行通用优化。

AST优化器的主要局限在于无法跨越多重使用的运算。已有文献[明确指出](https://llvm.org/pubs/2008-06-LCTES-ISelUsingSSAGraphs.pdf)，DAG模式匹配的能力强于树模式匹配；但另一方面，DAG模式匹配可能导致计算重复，需要额外校验。

### “合并器”与其他窥孔优化器
编译器中通常存在大量针对不同场景的窥孔优化器，例如GCC的[combine例程](https://github.com/gcc-mirror/gcc/blob/master/gcc/combine.c)（尝试将两条机器指令合并为一条）、LLVM的[InstCombine](https://github.com/llvm/llvm-project/tree/main/llvm/lib/Transforms/InstCombine)[Pass](https://llvm.org/docs/Passes.html#instcombine-combine-redundant-instructions)、LLVM的[DAG Combiner](https://github.com/llvm-mirror/llvm/blob/master/lib/CodeGen/SelectionDAG/DAGCombiner.cpp)、Swift编译器的[SIL Combiner](https://github.com/apple/swift/tree/main/lib/SILOptimizer/SILCombiner)等。这类优化器通常匹配一到多个运算，输出零到多个运算。LLVM的[合法化（Legalization）](https://github.com/llvm/llvm-project/tree/main/llvm/lib/CodeGen/SelectionDAG)基础设施外层循环逻辑不同，但核心机制与上述优化器一致。

这类Pass形式各异，但拥有统一的结构：大多采用工作列表驱动的外层循环遍历运算，随后通过访问者模式（或等效机制）按运算类型分发到对应处理方法。方法内部是大量手写C++代码，逐一匹配各类特殊模式。LLVM引入了“match”函数，借助模板元编程以更具声明式的风格编写模式（MLIR也具备类似能力）。下面是一个简单示例：

```cpp
  // Y - (X + 1) --> ~X + Y
  if (match(Op1, m_OneUse(m_Add(m_Value(X), m_One()))))
    return BinaryOperator::CreateAdd(Builder.CreateNot(X), Op0);
```

再看一个更复杂的例子（这还不算最复杂的模式 :)

```cpp
  // C2 is ODD
  // LHS = XOR(Y,C1), Y = AND(Z,C2), C1==(C2+1) => LHS == NEG(OR(Z, ~C2))
  // ADD(LHS, RHS) == SUB(RHS, OR(Z, ~C2))
  if (match(LHS, m_Xor(m_Value(Y), m_APInt(C1))))
    if (C1->countTrailingZeros() == 0)
      if (match(Y, m_And(m_Value(Z), m_APInt(C2))) && *C1 == (*C2 + 1)) {
        Value NewOr = Builder.CreateOr(Z, ~(*C2));
        return Builder.CreateSub(RHS, NewOr, "sub");
      }
```

这类系统搭建门槛低，模板化的模式匹配也具备一定优势——支持扩展新型子模式，调用处代码简洁。但与此同时，它们也存在诸多公认的问题，例如：
* 模式编写极易出错，且存在大量冗余逻辑。
* 待匹配的IR本身具备运算恒等性（例如交换律），需要C++代码手动处理——可参考定义上述第二个模式的`checkForNegativeOperand`[完整代码](https://github.com/llvm/llvm-project/blob/c0b5000bd848303320c03f80fbf84d71e74518c9/llvm/lib/Transforms/InstCombine/InstCombineAddSub.cpp#L767)。
* 匹配代码编译速度慢，一方面是生成的代码体量大，另一方面是模板实例化过程耗时。
* 新增模式（例如前导零计数相关优化）的实现方式笨拙，迭代更新频率低。
* 模式的代价模型没有明确定义——优化效果完全取决于代码中模式的匹配顺序。
* 不重新编译编译器就无法扩展新的模式。
* 难以将定理证明器等工具应用于这类模式，模式也无法复用于其他场景。

除了这类结构化的“合并器”之外，还有大量专项系统与之相关，例如[LLVM机器码窥孔优化器](http://llvm.org/viewvc/llvm-project/llvm/trunk/lib/CodeGen/PeepholeOptimizer.cpp?view=markup)。

### LLVM的DAG到DAG指令选择基础设施
LLVM的指令选择子系统是多年迭代与探索的成果：既要支撑多目标代码生成的需求，又要适配X86等现代复杂指令集的代码生成器，同时始终追求跨目标的代码复用。Eli Bendersky撰写过一篇[简明介绍](https://eli.thegreenplace.net/2013/02/25/a-deeper-look-into-the-llvm-code-generator-part-1)讲解其工作原理，[LLVM官方文档](https://llvm.org/docs/CodeGenerator.html#select-instructions-from-dag)则有更详尽的描述，包括其优势与局限。在该体系中可以编写如下模式：

```
def : Pat<(or GR64:$src, (not (add GR64:$src, 1))),
          (BLCI64rr GR64:$src)>;
```

该示例为X86目标描述中的[“blci”指令](https://en.wikipedia.org/wiki/Bit_Manipulation_Instruction_Sets#TBM_\(Trailing_Bit_Manipulation\))定义了匹配规则，同类模式在[X86目标描述文件](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/X86/X86InstrInfo.td)中还有很多（可查找`Pat<>`模式，这类模式不会混杂汇编器/反汇编器生成逻辑等编译器细节）。

对MLIR而言，这套系统有诸多值得借鉴的优点，例如：
* 采用声明式格式定义。
* 可扩展支持目标自定义运算。
* 自动处理交换律等运算恒等性的匹配。
* 支持自定义抽象，可对目标相关的共性逻辑做深度抽象复用。
* 生成的代码紧凑：最终编译为状态机，通过解释执行完成匹配。
* 模式定义可复用于多种场景。
* 模式在编译期做“类型检查”，能提前发现大量错误，消除模式描述中的冗余。
* 支持通过通用C++代码处理特殊/复杂场景。

这套设计固然优秀，但也存在一些不足：
* 该表示是专为指令选择设计的，也仅适用于指令选择场景——相邻的DAGCombiner、合法化器等模块都无法复用。
* 无法在编译器运行时扩展，必须重新编译编译器才能新增模式。
* 模式匹配失败的错误提示[体验不佳](https://www.google.com/search?q=llvm+cannot+select)。
* 受限于SelectionDAG的表示缺陷与按需迭代的开发方式，存在大量实现问题与能力局限（例如无法为多结果运算编写模式）。
* 长期的有机增长留下了不少粗糙的设计边界。

### 小结
MLIR面临着广泛的模式匹配与图重写问题。而MLIR的一大核心优势，就是用统一表示承载多层级代码，因此可以投入资源建设一套通用基础设施，并在各类场景中充分复用其能力。

## 设计目标
我们希望这套基础设施能够覆盖MLIR中的多类问题，包括1对N的展开（例如指令选择中的类型合法化：将某一位宽的加法拆分为多个更窄位宽的加法）、M对1的模式匹配（例如将乘法+加法合并为单条乘加运算），以及通用的M对N模式（例如目标指令的指令选择）。每个模式都对应一个收益值，通用基础设施负责为给定场景选出收益最高的匹配方案。

我们将三个层面的职责解耦：从根节点出发选取最优模式的逻辑、基于给定目标对整张图执行重写的算法、模式本身的定义。这样拆分的原因是：DAG图块模式匹配问题本身是NP完全的。

此外，我们希望支持迭代式重写算法，通过多步逐步变换输入程序。同时，MLIR技术栈中存在各类不同的使用方，它们对编译时间开销的容忍度不同、对最优性的要求不同，也可能有各自的算法目标或约束。

我们的目标是降低MLIR变换的实现门槛，减少编译器bug。我们预计未来会定义数量极多的模式，且这类模式往往包含大量合法性/有效性约束——其中很多约束难以统一推理，可能与目标相关，实现过程也极易出错。因此，我们将模式定义API设计得简洁、不易出错，并将“生成节点的合法性”与“模式本身的定义”做关注点分离。

最后，错误处理是我们的核心关注点之一。我们希望模式匹配失败的原因能够被合理诊断。这在整体上是个难题，因为错误的可能性太多，无法完全枚举并最优处理。但MLIR本身的设计就具备良好的运算来源追溯能力，模式重写基础设施的目标就是精准传递这些溯源信息，并对模式匹配失败给出明确的原因解释，说明一组模式未生效的理由。

### 非目标
这套模式基础设施并不试图解决所有编译器问题，它仅仅是一个DAG到DAG的模式匹配系统。依赖全局数据流分析的编译器算法（例如公共子表达式消除、条件常量传播等等）无法直接通过该基础设施实现。

本基础设施仅支持DAG模式，根据定义，DAG模式无法跨越图中的环。在MLIR这类基于SSA的IR中，这意味着模式无法跨越基本块参数。考虑到我们要解决的问题范围，我们认为这一限制是可接受的——目前没有其他系统尝试突破这一限制，且投入精力解决该问题的收益较低。

本设计支持为DAG模式关联收益值，但这些收益值以“魔术数”的形式定义（通常等于被替换的节点数量）。对于任意具体应用场景，收益值的具体量级需要由使用方自行定义。