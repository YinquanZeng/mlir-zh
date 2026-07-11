# MLIR Python Bindings
**当前状态**：开发中，默认不启用

[TOC]

## 构建

### 前置条件
*   安装处于非终止支持（non-EOL）状态的 Python3 版本
*   安装 `mlir/python/requirements.txt` 中指定的 Python 依赖项

### CMake 变量
*   **`MLIR_ENABLE_BINDINGS_PYTHON`**`:BOOL`

    启用 Python 绑定的构建，默认值为 `OFF`。

*   **`Python3_EXECUTABLE`**:`STRING`

    指定 LLVM 构建流程使用的 `python` 可执行文件，包括用于推导 Python 绑定的头文件与链接参数。在存在多个 Python 版本的系统上，强烈建议显式将该变量设为首选的 `python3` 可执行文件。

*   **`CMAKE_C_VISIBILITY_PRESET`**: `STRING`
*   **`CMAKE_CXX_VISIBILITY_PRESET`**: `STRING`
*   **`CMAKE_VISIBILITY_INLINES_HIDDEN`**: `BOOL`

    若构建出的包计划用于**同时加载多个绑定包**的场景（即同一个 Python 解释器会话中加载多套绑定），**强烈建议**将这三个变量分别设为 `hidden`、`hidden` 和 `ON`。未按此配置可能导致符号解析错误或歧义，典型症状是出现如下 `LLVM ERROR`：
    ```
    LLVM ERROR: ... unregistered/uninitialized dialect/type/pass ...`
    ```

*   **`MLIR_BINDINGS_PYTHON_NB_DOMAIN`**: `STRING`

    nanobind（及 MLIR）的域标识，所有扩展模块都在此域内编译。
    该变量决定当前包是否会与其他绑定包共享 nanobind 类型。
    要求每个项目（以及项目内的每组绑定）使用唯一标识。
    也可以显式传递给 `add_mlir_python_modules` 函数。

### 推荐开发实践
推荐使用 Python 虚拟环境。实现方式有多种，通常推荐以下两种之一：

```shell
# 确认 python 指向预期的版本。注意在多 Python 系统上，
# 可执行文件可能带版本后缀；许多 Linux 与 MacOS 系统
# 上 python2 与 python3 共存，也可直接使用 python3。
which python
python -m venv ~/.venv/mlirdev
source ~/.venv/mlirdev/bin/activate
```

如果系统已安装 uv，也可以使用以下命令创建相同环境（本例以 Python 3.12 工具链为例）：

```shell
uv venv ~/.venv/mlirdev --seed -p 3.12
source ~/.venv/mlirdev/bin/activate
```

可按需修改 Python 版本（`-p` 参数）。如果请求的解释器不在系统中，uv 会尝试自动下载，除非指定 `--no-python-downloads` 选项。
uv 的安装方法可参考官方文档：
https://docs.astral.sh/uv/getting-started/installation/

```shell
# 注意：许多 LTS 发行版自带的 pip 版本过旧，
# 无法下载部分平台的最新二进制包。
# 可通过 python -m pip --version 查看 pip 版本；
# 针对 Linux 系统，建议对照以下地址核对最低版本要求：
# https://github.com/pypa/manylinux
# 推荐升级 pip：
python -m pip install --upgrade pip

# 此后 python 命令将指向虚拟环境中的解释器，
# 包也会安装到该环境内。
python -m pip install -r mlir/python/requirements.txt

# 在 uv 创建的虚拟环境中，可改为执行：
uv pip install -r mlir/python/requirements.txt

# 随后使用 cmake、ninja 等工具执行构建命令。

# 运行 MLIR 测试。例如，仅使用 ninja 运行 Python 绑定测试：
ninja check-mlir-python
```

如需交互式使用，只需将构建目录下的
`tools/mlir/python_packages/mlir_core/` 目录加入 `PYTHONPATH` 即可。典型命令如下：

```shell
export PYTHONPATH=$(cd build && pwd)/tools/mlir/python_packages/mlir_core
```

注意：如果已通过 `ninja install` 等方式完成安装，所有启用项目的 Python 包都会位于安装树的 `python_packages/` 目录下（即 `python_packages/mlir_core`）。官方发行版会采用更专门的构建配置。

## 设计

### 使用场景
MLIR Python 绑定主要面向两类核心场景：

1.  面向普通用户：安装 LLVM/MLIR 后，可直接通过 `import mlir` 使用 API，开箱即用。

2.  面向下游集成方：下游项目通常希望将部分 API 纳入自有私有命名空间，或打包到特制库中，可能与其他 Python 原生代码混合使用。

### 可组合模块
为支持第 2 类场景，Python 绑定被组织为多个可组合的模块，下游集成方可以按需引入，并重新导出到自己的命名空间中。这一设计带来了几点核心要求：

*   将 `nb::module` 的构建/填充逻辑与 `NB_MODULE` 全局构造函数分离。
*   为纯 C++ 包装类提供头文件，以便其他相关 C++ 模块与之交互。
*   将依赖可选组件的初始化例程拆分到独立模块/依赖项中（目前 `registerAllDialects` 这类功能属于此类）。

共享库链接、分发方式等诸多相关问题都会影响上述设计。将代码组织为可组合模块（而非单一巨型 `cpp` 文件），可以灵活地逐步解决这些问题。此外，pybind 中大量模板元编程的编译耗时与翻译单元内定义的实体数量正相关；拆分为多个翻译单元，可以显著缩短大型 API 的编译时间。

### 子模块
通常 C++ 代码库会将绝大多数内容放在 `mlir` 命名空间下。但为了实现模块化、让 Python 绑定更易理解，我们定义了若干子包，大致对应 MLIR 中各功能单元的目录结构。

示例：
*   `mlir.ir`
*   `mlir.passes`（`pass` 是 Python 保留词）
*   `mlir.dialect`
*   `mlir.execution_engine`（除命名空间考量外，将这类“体积大”且可选的组件独立出来也很重要）

此外，隐含可选依赖的初始化函数应放在带下划线的（名义上的私有）模块中，例如 `_init`，并单独链接。这样下游集成方可以完全自定义“开箱即用”的内容，包括方言注册、Pass 注册等。

### 加载器
LLVM/MLIR 是体量较大的 Python 原生项目，且很可能与其他大型原生扩展共存。因此，原生扩展（即 `.so`/`.pyd`/`.dylib` 文件）被导出为顶层私有符号 `_mlir`；同时在 `mlir/_cext_loader.py` 及相关文件中提供了少量 Python 代码，负责加载并重新导出该扩展。

这种拆分有两个作用：一是可以在共享库载入 Python 运行时之前，先完成环境准备工作；二是可以将一次性初始化代码与模块构造函数分开执行。

建议尽量避免使用 `__init__.py` 文件，直到到达代表独立组件的叶子包为止。核心原则是：`__init__.py` 的存在会限制将该层级及以下的命名空间拆分为不同目录、部署包、wheel 包等的能力。

更多信息与建议可参考：
https://packaging.python.org/guides/packaging-namespace-packages/

### 基于 C-API 构建
Python API 应尽可能基于 C-API 分层构建。尤其是核心的、与方言无关的部分，采用 C-API 绑定可以实现很多跨 C++ ABI 边界难以实现的打包方案。此外，这种分层方式也规避了将基于 RTTI 的模块（pybind 派生的产物）与非 RTTI 的多态 C++ 代码（LLVM 默认编译模式）结合时会出现的若干棘手问题。

### 核心 IR 中的所有权模型
核心 IR 中有若干顶层类型，其生命周期由 Python 侧的引用强持有：

*   `PyContext`（`mlir.ir.Context`）
*   `PyModule`（`mlir.ir.Module`）
*   `PyOperation`（`mlir.ir.Operation`）——但有附加说明

所有其他对象都是从属对象。所有对象都维护着对其最近的顶层容器对象的反向引用（保活引用）。
进一步来说，从属对象分为两类：a) 去重（uniqued）对象，生命周期与上下文一致；b) 可变对象。可变对象需要额外机制，用于追踪其 Python 对象对应的 C++ 实例何时失效（通常由 IR 的特定修改、删除或批量操作导致）。

### 核心 IR 中的可选参数与参数顺序
以下类型支持作为上下文管理器绑定到当前线程：

*   `PyLocation`（`loc: mlir.ir.Location = None`）
*   `PyInsertionPoint`（`ip: mlir.ir.InsertionPoint = None`）
*   `PyMlirContext`（`context: mlir.ir.Context = None`）

为保证函数参数的可组合性，当这些类型作为参数出现时，应始终放在参数列表末尾，按上述顺序排列并使用指定的参数名（通常仅在特殊场景下需要显式传入）。每个参数都应带有默认值 `py::none()`，并通过手动或自动转换机制，优先使用显式传入的值，否则从线程上下文管理器中取值（例如 `DefaultingPyMlirContext` 或 `DefaultingPyLocation`）。

这样设计的理由是：在 Python 中，位于右侧的尾部关键字参数最具可组合性，支持关键字透传、默认值等多种用法。保持函数签名的可组合性，有助于在无需大量样板代码的情况下，构建出丰富的 DSL 与高层 API。

坚持该规范可以实现一种 IR 构建风格：通常无需显式传入上下文、位置或插入点，在需要额外控制时又可以自由指定。

#### 操作的层级结构
如前所述，`PyOperation` 比较特殊，因为它既可以处于顶层状态，也可以处于从属状态。其生命周期是单向的：操作可以以分离（detached）状态（顶层）创建，一旦被添加到另一个操作中，在剩余生命周期内就变为从属状态。

考虑到构建场景中，操作可能被添加到仍处于分离状态的间接父节点，在这种转换点需要做额外的账目处理：即所有被添加的子节点最初都以最外层的分离操作为父节点；一旦该外层操作被添加到一个已挂载的操作中，所有子节点都需要重新挂靠到所属的模块上。

由于有效性与父节点的账目管理需求，`PyOperation` 是区域（region）与块（block）的所有者。同时，操作也是唯一允许处于分离状态的实体。

**注意**：多个 `PyOperation` 对象（即 Python 对象本身）可以指向同一个 `mlir::Operation`。
也就是说，例如 `py_op1` 和 `py_op2` 都包装了同一个 `mlir::Operation op`，如果你以某种方式变换了 `op`（比如对 `op` 运行了 Pass），那么通过 `py_op1` 或 `py_op2` 遍历 MLIR AST 都会反映相同的变更。这是安全且受支持的。

不受支持的做法是：当存在多个 Python 对象包装同一个操作时，先使该操作失效，再去操作这些包装对象。
例如，如果 `py_op1` 和 `py_op2` 包装了根节点 `py_op3` 下的同一个操作，而后 `py_op3` 被变换，导致 `py_op1`、`py_op2` 引用的操作被删除，那么 `py_op1`、`py_op2` 在某种意义上就变成“未定义”的；以任何方式操作它们都是“正式禁止”的。

注意：这一点同样适用于 `SymbolTable` 的修改——就本讨论而言，符号表的修改被视为对根符号表操作的变换。
打个比方，这类似于 STL 容器的迭代器：容器本身被修改后，迭代器就会失效。

“最佳实践”建议按如下方式组织代码：
1.  首先查询/操作各个 Python 包装对象 `py_op1`、`py_op2`、`py_op3` 等；
2.  然后通过单个根对象变换 AST、删除操作等；
3.  使所有查询得到的节点失效（例如使用 `op._set_invalid()`）。

理想情况下，这些操作应放在一个函数体内，这样第 3 步对应函数结束，不会出现 Python 包装对象泄漏或存活过久的风险。总而言之，应该按嵌套层级来限定修改范围：先修改叶子节点，再向上层修改；仅在极少数情况下，修改父节点后再去查询嵌套的操作。

C/C++ API 允许 Region/Block 处于分离状态，但在本 API 中消除了这种可能，从而大幅简化了所有权模型——Region/Block 的账目管理完全依赖于其所属的操作。
Python 的 `Region`/`Block` 实例与底层 `MlirRegion`/`MlirBlock` 的别名被认为是无害的，且这些对象不会在上下文中被驻留（interned）（与操作不同）。

如果未来需要重新引入分离的区域/块，可以新增“DetachedRegion”之类的类，同时避免账目管理的复杂度。按照目前的设计，我们不需要为区域和块维护全局存活列表。后续是否需要在操作本地维护这样的列表，取决于保证修改操作与其 Python 对等对象的交互有多困难，届时再处理即可。

## 用户级 API

### 上下文管理
绑定借助 Python
[上下文管理器](https://docs.python.org/3/reference/datamodel.html#context-managers)
（`with` 语句）来简化 IR 对象的创建与处理，避免重复传入 MLIR 上下文、操作插入点、位置等参数。
上下文管理器会设置默认对象，供同一线程、后续上下文中的所有绑定调用使用；也可以通过专门的关键字参数显式覆盖默认值。

#### MLIR Context
MLIR Context 是顶层实体，它拥有所有属性与类型，几乎所有 IR 结构都会引用它。Context 在 C++ 层面也提供了线程安全保障。
在 Python 绑定中，MLIR Context 同时也是一个 Python 上下文管理器，可以这样编写：

```python
from mlir.ir import Context, Module

with Context() as ctx:
  # 在 ctx 上下文中构建 IR

  # 例如，从字符串解析 MLIR 模块需要上下文。
  Module.parse("builtin.module {}")
```

引用某个上下文的 IR 对象通常可以通过 `.context` 属性访问该上下文。
大多数 IR 构建函数都要求以某种形式提供上下文。
对于属性和类型，上下文可以从包含的属性或类型中提取。
对于操作，上下文统一从 Location（位置）中提取（见下文）。
当无法从任何参数中提取上下文时，绑定 API 要求传入（关键字）参数 `context`。
如果未提供该参数，或设为 `None`（默认值），则会从绑定在当前线程维护的上下文栈中查找；如果没有外层上下文，则会抛出错误。

注意：在 `with` 语句内外都可以手动指定 MLIR Context：

```python
from mlir.ir import Context, Module

standalone_ctx = Context()
with Context() as managed_ctx:
  # 在 managed_ctx 中解析模块。
  Module.parse("...")

  # 在 standalone_ctx 中解析模块（覆盖上下文管理器）。
  Module.parse("...", context=standalone_ctx)

# 不使用上下文管理器，直接解析模块。
Module.parse("...", context=standalone_ctx)
```

只要还有 IR 对象引用，Context 对象就会保持存活。

#### InsertionPoint 与 Location
构建 MLIR 操作时，需要两项核心信息：

-   **插入点（insertion point）**：指明操作要创建在 IR 的 region/block/operation 结构中的哪个位置（通常是在另一个操作之前或之后，或某个块的末尾）；可以缺失，此时操作会以**分离（detached）**状态创建。
-   **位置（location）**：包含操作来源的用户可读信息（例如文件名、行号、列号），必须始终提供，且它携带了对 MLIR Context 的引用。

两者都可以通过上下文管理器提供，也可以作为关键字参数显式传入操作构造函数。关键字参数名为 `ip` 和 `loc`，在上下文管理器内外均可使用。

```python
from mlir.ir import Context, InsertionPoint, Location, Module, Operation

with Context() as ctx:
  module = Module.create()

  # 准备将操作插入模块体，并标记这些操作
  # 来源于文件 f.mlir 的指定行列。
  with InsertionPoint(module.body), Location.file("f.mlir", line=42, col=1):
    # 该操作会被插入模块体末尾，并使用上下文管理器设置的位置。
    Operation(<...>)

    # 该操作同样插入模块末尾（在上一个操作之后），
    # 但使用关键字参数传入位置。
    Operation(<...>, loc=Location.file("g.mlir", line=1, col=10))

    # 该操作会插入块的开头，而非末尾。
    Operation(<...>, ip=InsertionPoint.at_block_begin(module.body))
```

注意：`Location` 的创建需要 MLIR Context。它可以使用当前线程中外层上下文管理器设置的上下文，也可以接受显式参数：

```python
from mlir.ir import Context, Location

# 在同一个 with 语句中创建上下文和该上下文中的位置。
with Context() as ctx, Location.file("f.mlir", line=42, col=1, context=ctx):
  pass
```

Location 由 Context 拥有，只要 Python 代码中存在（间接）引用，Location 就会保持存活。

与 Location 不同，构建操作时可以不指定 InsertionPoint（等价于设为 `None` 或假值）。此时操作会以**分离**状态创建，即不会被添加到另一个操作的区域中，由调用者拥有。顶层的、承载 IR 的操作（例如模块）通常属于这种情况。
操作包含的区域、块、值都会反向引用它，维持其存活。

### 检查 IR 对象
检查 IR 是 Python 绑定的核心用途之一。用户可以遍历操作/区域/块的层级结构，查看它们的属性，例如操作属性、值类型等。

#### Operation、Region 与 Block
操作有两种表示形式：

-   通用的 `Operation` 类，尤其适用于对未注册操作进行通用处理；
-   `OpView` 的具体子类，提供更具语义的操作属性访问器。

通过 `OpView` 子类的 `.operation` 属性可以获得对应的 `Operation`；
反过来，只要对应的类已注册，通过 `Operation` 的 `.opview` 属性就能得到相应的 `OpView`。
注册通常意味着已加载该方言的 Python 模块。默认情况下，遍历 IR 树时返回的是 `OpView` 版本。

可以使用 Python 的 `isinstance` 函数检查操作是否属于特定类型：

```python
operation = <...>
opview = <...>
if isinstance(operation.opview, mydialect.MyOp):
  pass
if isinstance(opview, mydialect.MyOp):
  pass
```

操作的各个组成部分可通过其属性访问：

-   `attributes`：操作属性的集合。既可以像字典一样下标访问，也可以像序列一样访问，例如 `operation.attributes["value"]` 和 `operation.attributes[0]` 都有效。但遍历 `attributes` 属性时，属性的顺序没有保证。
-   `operands`：操作数的序列集合。
-   `results`：操作结果的序列集合。
-   `regions`：操作附带的区域的序列集合。

`operands` 和 `results` 返回的对象都有 `.types` 属性，包含对应值的类型序列。

```python
from mlir.ir import Operation

operation1 = <...>
operation2 = <...>
if operation1.results.types == operation2.operand.types:
  pass
```

具体操作的 `OpView` 子类可能提供更简洁的属性访问方式。例如，命名属性、操作数和结果通常可以直接作为 `OpView` 子类的属性访问，名称与属性名一致，比如用 `operation.const_value` 代替 `operation.attributes["const_value"]`。如果名称是 Python 保留字，则会追加一个下划线后缀。

操作本身是可迭代的，可按顺序访问其附带的区域：

```python
from mlir.ir import Operation

operation = <...>
for region in operation:
  do_something_with_region(region)
```

区域在概念上是块的序列。`Region` 类的对象因此是可迭代的，可访问其中的块；也可以使用 `.blocks` 属性。

```python
# 区域可直接迭代，产出块。
for block1, block2 in zip(operation.regions[0], operation.regions[0].blocks)
  assert block1 == block2
```

块包含一系列操作，并有若干附加属性。`Block` 类的对象可迭代，访问其中的操作；`.operations` 属性同理。块的参数列表可通过 `.arguments` 属性以序列集合的形式访问。

在 Python 绑定中，块和区域从属于父操作，并保持父操作存活。可以通过 `.owner` 属性访问该父操作。

#### Attribute 与 Type
属性和类型（大多）是不可变的、由上下文拥有的对象。它们有两种表示形式：

-   不透明的 `Attribute` 或 `Type` 对象，支持打印与比较；
-   具体的子类，提供对属性或类型内部属性的访问。

给定一个 `Attribute` 或 `Type` 对象，可以通过子类的构造函数得到具体子类。如果属性或类型不属于预期的子类，会抛出 `ValueError`：

```python
from mlir.ir import Attribute, Type
from mlir.<dialect> import ConcreteAttr, ConcreteType

attribute = <...>
type = <...>
try:
  concrete_attr = ConcreteAttr(attribute)
  concrete_type = ConcreteType(type)
except ValueError as e:
  # 处理子类不匹配的情况。
```

此外，具体的属性和类型类提供了静态 `isinstance` 方法，用于检查不透明的 `Attribute` 或 `Type` 对象是否可以向下转型：

```python
from mlir.ir import Attribute, Type
from mlir.<dialect> import ConcreteAttr, ConcreteType

attribute = <...>
type = <...>

# 此处无需处理异常。
if isinstance(attribute, ConcreteAttr):
  concrete_attr = ConcreteAttr(attribute)
if isinstance(type, ConcreteType):
  concrete_type = ConcreteType(type)
```

默认情况下，与操作不同，属性和类型在 IR 遍历中以不透明的 `Attribute` 或 `Type` 形式返回，需要手动向下转型。

具体的属性和类型类通常将其内部属性暴露为 Python 只读属性。例如，张量类型的元素类型可通过 `.element_type` 属性访问。

#### Value
MLIR 中有两类值，取决于其定义实体：块参数（block argument）和操作结果（operation result）。
值的处理方式与属性和类型类似，也有两种表示：

-   通用的 `Value` 对象；
-   具体的 `BlockArgument` 或 `OpResult` 对象。

前者提供所有通用功能，如比较、获取类型、打印等；后者提供对定义块或操作的访问，以及值在其中的位置。
默认情况下，IR 遍历返回通用的 `Value` 对象。向下转型通过具体子类的构造函数完成，与属性和类型类似：

```python
from mlir.ir import BlockArgument, OpResult, Value

value = ...

# 将 concrete 设为具体的值子类。
try:
  concrete = BlockArgument(value)
except ValueError:
  # 值要么是块参数要么是操作结果，因此这里不会再抛异常。
  concrete = OpResult(value)
```

#### Interface
MLIR 接口是一种与 IR 交互的机制：无需知道操作的具体类型，只需了解其某些特性。
操作接口在 Python 中以类的形式提供，类名与 C++ 中的对应接口名一致。
接口类的对象可以通过两种方式构造：

-   从 `Operation` 类或任意 `OpView` 子类的对象构造；此时所有接口方法都可用。
-   从 `OpView` 子类和一个上下文构造；此时只有**静态**接口方法可用，因为没有关联的操作实例。

两种情况下，如果操作类在给定上下文中未实现该接口（对于操作实例，则是操作定义所在的上下文），构造接口都会抛出 `ValueError`。
与属性和类型类似，MLIR 上下文可以由外层的上下文管理器提供。

```python
from mlir.ir import Context, InferTypeOpInterface

with Context():
  op = <...>

  # 尝试将操作转型为接口。
  try:
    iface = InferTypeOpInterface(op)
  except ValueError:
    print("Operation does not implement InferTypeOpInterface.")
    raise

  # 从 Operation 或 OpView 构造的接口对象，所有方法都可用。
  iface.someInstanceMethod()

  # 也可以给定 OpView 子类来构造接口对象。
  # 它还需要一个用于查找接口的上下文。
  # 上下文可以显式传入，也可由外层上下文管理器提供。
  try:
    iface = InferTypeOpInterface(some_dialect.SomeOp)
  except ValueError:
    print("SomeOp does not implement InferTypeOpInterface.")
    raise

  # 从类构造的接口对象调用实例方法会抛出 TypeError。
  try:
    iface.someInstanceMethod()
  except TypeError:
    pass

  # 但仍可调用静态接口方法。
  iface.inferOpReturnTypes(<...>)
```

如果接口对象是从 `Operation` 或 `OpView` 构造的，可以分别通过 `.operation` 和 `.opview` 属性获取对应的原对象。

目前 Python 绑定仅提供了一部分操作接口。属性接口与类型接口暂未提供。

### 创建 IR 对象
Python 绑定同样支持 IR 的创建与修改。

#### Operation、Region 与 Block
可以通过给定的 `Location` 和可选的 `InsertionPoint` 创建操作。
通常使用上下文管理器为连续创建的多个操作指定位置和插入点，如前文所述。

具体的操作可以通过对应 `OpView` 子类的构造函数创建。
构造函数的通用默认形式接受以下参数：

-   可选的操作结果类型序列（`results`）；
-   可选的操作数的值序列，或产生这些值的其他操作（`operands`）；
-   可选的操作属性字典（`attributes`）；
-   可选的后继块序列（`successors`）；
-   操作附带的区域数量（`regions`，默认为 `0`）；
-   关键字参数 `loc`：该操作的 `Location`；若为 `None`，则使用最近的上下文管理器创建的位置，若没有上下文管理器则抛异常；
-   关键字参数 `ip`：操作在 IR 中的插入位置；若为 `None`，则使用最近的上下文管理器创建的插入点；若没有外层上下文管理器，则操作以分离状态创建。

大多数操作会定制构造函数，只接收与该操作相关的精简参数列表。
例如，无结果的操作可以省略 `results` 参数；结果类型可由操作数类型唯一推导的操作也可以省略该参数。
举个具体例子，内置函数操作可以通过传入函数字符串名、参数与结果类型的元组序列来构造：

```python
from mlir.ir import Context, Module
from mlir.dialects import builtin

with Context():
  module = Module.create()
  with InsertionPoint(module.body), Location.unknown():
    func = func.FuncOp("main", ([], []))
```

更多由 ODS 生成的构造函数见下文。

也可以使用通用类，基于操作的标准字符串名称通过 `Operation.create` 构造操作。
它接受操作名字符串（必须与 C++ 或 ODS 中的规范名称完全一致），其后是与 `OpView` 默认构造函数相同的参数列表。
**不推荐**使用这种形式，它主要用于通用操作处理。

```python
from mlir.ir import Context, Module
from mlir.dialects import builtin

with Context():
  module = Module.create()
  with InsertionPoint(module.body), Location.unknown():
    # 可以以通用方式创建操作。
    func = Operation.create(
        "func.func", results=[], operands=[],
        attributes={"function_type":TypeAttr.get(FunctionType.get([], []))},
        successors=None, regions=1)
    # 如果可用，结果会向下转型为具体的 OpView 子类。
    assert isinstance(func, func.FuncOp)
```

区域在构造操作时由 C++ 侧创建，无法在 Python 中构造，也不应该存在于操作之外（这与 C++ 中支持分离区域不同）。

块可以在指定区域内创建，并通过 `Block` 类的 `create_before()`、`create_after()` 方法插入到同区域的另一个块之前或之后，也可以使用该类的静态方法 `create_at_start()` 创建。
块不应存在于区域之外（这与 C++ 中支持分离块不同）。

```python
from mlir.ir import Block, Context, Operation

with Context():
  op = Operation.create("generic.op", regions=1)

  # 在区域中创建第一个块。
  entry_block = Block.create_at_start(op.regions[0])

  # 创建更多块。
  other_block = entry_block.create_after()
```

块可用于创建 `InsertionPoint`，插入点可以指向块的开头、末尾，或刚好在终止符之前。
通常 `OpView` 子类会提供 `.body` 属性，用于构造插入点。
例如，内置的 `Module` 和 `FuncOp` 分别提供了 `.body` 和 `.add_entry_block()`。

#### Attribute 与 Type
属性和类型的创建需要一个 `Context`，或者另一个已引用上下文的属性或类型对象。
为表明它们由上下文拥有，具体的属性或类型类通过静态 `get` 方法获取。
这些方法接受构造属性/类型所需的数据，以及关键字参数 `context`（当无法从其他参数推导上下文时传入）。

```python
from mlir.ir import Context, F32Type, FloatAttr

# 属性和类型都需要访问 MLIR 上下文，可以直接访问，
# 也可以通过另一个上下文拥有的对象间接访问。
ctx = Context()
f32 = F32Type.get(context=ctx)
pi = FloatAttr.get(f32, 3.14)

# 它们可以使用外层上下文管理器定义的上下文。
with Context():
  f32 = F32Type.get()
  pi = FloatAttr.get(f32, 3.14)
```

部分属性为清晰起见提供了额外的构造方法。

```python
from mlir.ir import Context, IntegerAttr, IntegerType

with Context():
  i8 = IntegerType.get_signless(8)
  IntegerAttr.get(i8, 42)
```

内置属性通常可以从结构相似的 Python 类型构造。例如，`ArrayAttr` 可从属性的序列集合构造，`DictAttr` 可从字典构造：

```python
from mlir.ir import ArrayAttr, Context, DictAttr, UnitAttr

with Context():
  array = ArrayAttr.get([UnitAttr.get(), UnitAttr.get()])
  dictionary = DictAttr.get({"array": array, "unit": UnitAttr.get()})
```

可以通过 `register_attribute_builder` 注册自定义属性构建器，供操作创建时使用。
例如，为 `I32Attr` 注册自定义构建器的方式如下：

```python
@register_attribute_builder("I32Attr")
def _i32Attr(x: int, context: Context):
  return IntegerAttr.get(
        IntegerType.get_signless(32, context=context), x)
```

这样就可以在创建操作时直接传入整数值来构造 `I32Attr`：

```python
foo.Op(30)
```

注册基于 ODS 名称，但注册本身是纯 Python 方法。
每个 ODS 属性类型只能注册一个自定义构建器（例如 `I32Attr` 只能有一个，尽管它可能对应底层 `IntegerAttr` 类型的多种形式）。

而无需这样写：

```python
foo.Op(IntegerAttr.get(IndexType.get_signless(32, context=context), 30))
```

## 风格规范
总体而言，MLIR 核心部分的 Python 绑定应大体与底层 C++ 结构同构。但出于实用性考虑，或为了让库更具“Python 风格”，会做一些适当的妥协。

### 属性 vs get*() 方法
通常倾向于将 `getContext()`、`getName()`、`isEntryBlock()` 这类简单方法转换为 Python 只读属性（即 `context`）。
在绑定代码中主要是调用 `def_prop_ro` 还是 `def` 的区别，但对 Python 侧的使用体验提升很大。

例如，推荐：

```cpp
m.def_prop_ro("context", ...)
```

优于：

```cpp
m.def("getContext", ...)
```

### __repr__ 方法
拥有良好打印形式的对象使用起来会非常友好。如果存在合理的打印表示，将其接入 `__repr__` 方法能极大提升开发效率（并可用 doctest 验证）。

### CamelCase vs snake_case
函数/方法/属性使用 `snake_case`（蛇形命名，下划线分隔小写），类使用 `CamelCase`（大驼峰）。
这是为贴合 Python 风格而做的机械性调整，能显著提升 API 在 Python 生态中的适配感。

如有疑问，选择的名称应符合
[PEP 8 命名风格](https://pep8.org/#descriptive-naming-styles)。

### 优先使用伪容器
许多核心 IR 结构直接在实例上提供计数方法和首尾迭代器。建议将它们提升为专门的伪容器。

例如，区域内块的直接映射可以这样写：

```python
region = ...

for block in region:
  pass
```

但更推荐这种方式：

```python
region = ...

for block in region.blocks:
  pass

print(len(region.blocks))
print(region.blocks[0])
print(region.blocks[-1])
```

不要直接暴露 STL 派生的标识符（`front`、`back` 等），而是在绑定中将其转换为合适的双下划线方法（`__dunder__`）和迭代器包装。

注意要把握好度，合理判断。例如，块参数看似像容器，但它有专门的查找和修改方法，很难在不复杂化语义的前提下正确建模。遇到这种情况，直接镜像 C/C++ API 即可。

### 为常见场景提供一站式辅助方法
对多个底层实体进行聚合的一站式辅助方法非常实用，在合理范围内鼓励使用。
例如，让 `Context` 提供 `parse_asm` 或等效方法，省去手动构造 SourceMgr 的步骤，会非常方便。
一站式辅助方法不必与更完整的底层结构映射互斥，可以并存。

## 测试
测试文件应放在 `mlir/test/python` 目录下，通常为 `.py` 文件，并带有 lit 运行指令行。

我们使用基于 `lit` 和 `FileCheck` 的测试方案：

*   对于生成式测试（产出 IR 的测试）：定义一个 Python 模块来构建/打印 IR，然后将输出管道传给 `FileCheck`。
*   解析相关的测试应通过原始常量和相应的 `parse_asm` 调用自包含在被测模块中，不依赖外部文件。
*   所有文件 I/O 代码都应通过临时文件进行，而不依赖测试模块外的文件产物/路径。
*   为方便起见，非生成式的 API 交互也用同样的机制测试，按需打印并做 CHECK 校验。

### FileCheck 测试示例

```python
# RUN: %PYTHON %s | mlir-opt -split-input-file | FileCheck

# TODO: 等相关基础设施就绪后迁移到测试工具类。
def print_module(f):
  m = f()
  print("// -----")
  print("// TEST_FUNCTION:", f.__name__)
  print(m.to_asm())
  return f

# CHECK-LABEL: TEST_FUNCTION: create_my_op
@print_module
def create_my_op():
  m = mlir.ir.Module()
  builder = m.new_op_builder()
  # CHECK: mydialect.my_operation ...
  builder.my_op()
  return m
```

## 与 ODS 的集成
MLIR Python 绑定与基于 TableGen 的 ODS 系统集成，为 MLIR 方言和操作提供用户友好的包装层。
集成包含多个部分，概述如下。更多细节可参考构建规则与 `mlir.dialects` 下的 Python 源码，这是使用该功能的标准方式。

用户需要提供一个 `{DIALECT_NAMESPACE}.py`（或等效的带 `__init__.py` 的目录）作为入口。

### 生成 `_{DIALECT_NAMESPACE}_ops_gen.py` 包装模块
每个映射到 Python 的方言，都需要生成对应的 `_{DIALECT_NAMESPACE}_ops_gen.py` 包装模块。
生成方式是：针对一个 Python 绑定专用的 TableGen 包装文件运行 `mlir-tblgen`，该文件包含样板代码和具体的方言 .td 文件。
以 `Func` 方言（作为特例被分配命名空间 `func`）为例：

```tablegen
#ifndef PYTHON_BINDINGS_FUNC_OPS
#define PYTHON_BINDINGS_FUNC_OPS

include "mlir/Dialect/Func/IR/FuncOps.td"

#endif // PYTHON_BINDINGS_FUNC_OPS
```

在主仓库中，通过 CMake 函数 `declare_mlir_dialect_python_bindings` 构建包装器，它会执行：

```
mlir-tblgen -gen-python-op-bindings -bind-dialect={DIALECT_NAMESPACE} \
    {PYTHON_BINDING_TD_FILE}
```

生成的操作类必须被包含在 `{DIALECT_NAMESPACE}.py` 文件中，方式与 C++ 生成代码包含生成头文件类似：

```python
from ._my_dialect_ops_gen import *
```

### 扩展包装模块的搜索路径
当 Python 绑定需要查找包装模块时，会查询 `dialect_search_path`，并在其中寻找对应名称的模块。
对于主仓库，该搜索路径硬编码为包含 `mlir.dialects` 模块，也就是上述构建规则输出包装器的位置。
树外方言可以通过调用以下方法将自己的模块加入搜索路径：

```python
from mlir.dialects._ods_common import _cext
_cext.globals.append_dialect_search_prefix("myproject.mlir.dialects")
```

### 包装模块的代码组织
包装模块的 TableGen 生成器会输出：

*   一个 `_Dialect` 类（继承自 `mlir.ir.Dialect`），带有 `DIALECT_NAMESPACE` 属性。
*   每个操作对应一个 `{OpName}` 类（继承自 `mlir.ir.OpView`）。
*   上述两者的装饰器，用于向系统注册。

注意：为避免命名冲突，包装模块使用的所有内部名称都以 `_ods_` 为前缀。

每个具体的 `OpView` 子类还定义了若干面向公开的属性：

*   `OPERATION_NAME` 属性：字符串形式的完整操作名（例如 `math.absf`）。
*   如果为操作定义或推导了默认构建器，则会有一个 `__init__` 方法作为*默认构建器*。
*   每个操作数或结果对应一个 `@property` 读取器（未命名的操作数/结果使用自动生成的名称）。
*   每个声明的属性对应 `@property` 的读取、写入和删除方法。

此外还会生成一些供子类化和定制用的私有属性（默认情况下 `OpView` 上没有这些属性，使用默认行为）：

*   `_ODS_REGIONS`：区域数量与类型的说明。目前是一个元组 `(最小区域数, 是否无可变区域)`。
    注意 API 会对此做轻量校验，但其主要用途是记录足够信息，以支持默认构建与区域访问器生成。
*   `_ODS_OPERAND_SEGMENTS` 与 `_ODS_RESULT_SEGMENTS`：黑盒值，描述操作数或结果中可变长部分的结构。
    由 `OpView._ods_build_default` 用于解码包含嵌套列表的操作数与结果列表。

#### 默认构建器
目前，`__init__` 方法只映射了单个默认构建器。
设计上，这个 `__init__` 方法应代表 C++ 中通常生成的构建器里最具针对性的那一个；但目前它只是下面的通用形式。

*   每个声明的结果对应一个参数：
    *   单值结果：每个参数接受一个 `mlir.ir.Type`。
    *   可变长（variadic）结果：每个参数接受一个 `List[mlir.ir.Type]`。
*   每个声明的操作数或属性对应一个参数：
    *   单值操作数：每个参数接受一个 `mlir.ir.Value`。
    *   可变长操作数：每个参数接受一个 `List[mlir.ir.Value]`。
    *   属性参数接受一个 `mlir.ir.Attribute`。
*   尾部是与使用相关的可选关键字参数：
    *   `loc`：显式指定使用的 `mlir.ir.Location`。默认为绑定到线程的位置（即 `with Location.unknown():` 的上下文），若未绑定也未指定则抛错。
    *   `ip`：显式指定使用的 `mlir.ir.InsertionPoint`。默认为绑定到线程的插入点；如果没有外层上下文管理器，则操作以分离状态创建。

此外，每个 `OpView` 都继承了 `build_generic` 方法，支持通过（可变长情况下嵌套的）`results` 和 `operands` 序列进行构造。
对于 Python 中暂不支持的操作，可以用该方法获得基础的构造能力，代价是签名非常通用。

#### 扩展生成的操作类
如上所述，构建系统为每个带 Python 绑定的方言生成类似 `_{DIALECT_NAMESPACE}_ops_gen.py` 的 Python 源码。
通常我们希望以这些生成类为基础做进一步定制，因此提供了扩展机制来简化这一过程。
该机制结合了常规继承与 `OpView` 注册。

例如，`arith.constant` 的默认构建器：

```python
class ConstantOp(_ods_ir.OpView):
  OPERATION_NAME = "arith.constant"

  _ODS_REGIONS = (0, True)

  def __init__(self, value, *, loc=None, ip=None):
    ...
```

要求 `value` 是一个 `TypedAttr`（例如 `IntegerAttr` 或 `FloatAttr`）。
因此，一个自然的扩展是：构建器接受 MLIR 类型和 Python 值，并自动实例化对应的 `TypedAttr`：

```python
from typing import Union

from mlir.ir import Type, IntegerAttr, FloatAttr
from mlir.dialects._arith_ops_gen import _Dialect, ConstantOp
from mlir.dialects._ods_common import _cext

@_cext.register_operation(_Dialect, replace=True)
class ConstantOpExt(ConstantOp):
    def __init__(
        self, result: Type, value: Union[int, float], *, loc=None, ip=None
    ):
        if isinstance(value, int):
            super().__init__(IntegerAttr.get(result, value), loc=loc, ip=ip)
        elif isinstance(value, float):
            super().__init__(FloatAttr.get(result, value), loc=loc, ip=ip)
        else:
            raise NotImplementedError(f"Building `arith.constant` not supported for {result=} {value=}")
```

这样就可以像下面这样构建 `arith.constant` 实例：

```python
from mlir.ir import F32Type

a = ConstantOpExt(F32Type.get(), 42.42)
b = ConstantOpExt(IntegerType.get_signless(32), 42)
```

注意本例中扩展机制的三个关键点：

1.  `ConstantOpExt` 直接继承自生成的 `ConstantOp`；
2.  在最简单的情况下，只需调用父类的初始化方法 `super().__init__(...)`；
3.  为了将 `ConstantOpExt` 注册为 `mlir.ir.Operation.opview` 返回的首选 `OpView`，我们用 `@_cext.register_operation(_Dialect, replace=True)` 装饰该类，**其中必须使用 `replace=True`**。

在更复杂的场景中，可能需要通过 `OpView.build_generic` 显式构建 `OpView`，就像生成的构建器做的那样。
也就是说，必须先调用 `OpView.build_generic`，**再将结果传给 `OpView.__init__`**——但问题在于后者已经被生成的构建器重写了。
因此需要调用父类的父类（“祖父类”）的方法；例如：

```python
from mlir.dialects._scf_ops_gen import _Dialect, ForOp
from mlir.dialects._ods_common import _cext

@_cext.register_operation(_Dialect, replace=True)
class ForOpExt(ForOp):
    def __init__(self, lower_bound, upper_bound, step, iter_args, *, loc=None, ip=None):
        ...
        super(ForOp, self).__init__(self.build_generic(...))
```

这里通过 `super(ForOp, self).__init__` 调用 `OpView.__init__`。
注意也可以用其他方式实现（例如直接写 `OpView.__init__`）；相关方法可参考 Python 继承的相关讨论。

## 为方言提供 Python 绑定
Python 绑定的设计支持 MLIR 开放的方言生态。一个方言可以作为 `mlir.dialects` 的子模块暴露给 Python，并与其余绑定互操作。
对于只包含操作的方言，只需为操作提供 Python API 即可，因为绝大多数样板 API 都可以从 ODS 生成。
对于包含属性和类型的方言，则需要通过 C API 打通，因为目前没有通用机制来创建属性和类型。
Pass 需要先在上下文中注册，才能在文本形式的 Pass 管理器中使用；注册可以在 Python 模块加载时完成。
其他功能（类似属性和类型）可以通过暴露相关 C API 并在其上构建 Python API 来提供。

### Operations
方言操作在 Python 中的实现方式是：用操作专属的构建函数与属性包装通用的 `mlir.ir.Operation` 类。
因此不需要为操作单独实现 C API。
对于在 ODS 中定义的操作，通过 `mlir-tblgen -gen-python-op-bindings -bind-dialect=<dialect-namespace>` 可以从声明式描述生成 Python API。

只需新建一个 `.td` 文件，包含原始的 ODS 定义，然后将其作为 `mlir-tblgen` 的输入源即可。
这类 `.td` 文件位于
[`python/mlir/dialects/`](https://github.com/llvm/llvm-project/tree/main/mlir/python/mlir/dialects) 目录下。
按照约定，`mlir-tblgen` 的输出文件名为 `_<dialect-namespace>_ops_gen.py`。
生成的操作类可以按上文所述进行扩展。
MLIR 提供了 [CMake 函数](https://github.com/llvm/llvm-project/blob/main/mlir/cmake/modules/AddMLIRPython.cmake) 来自动化这类文件的生成。
最后，需要创建 `python/mlir/dialects/<dialect-namespace>.py` 或
`python/mlir/dialects/<dialect-namespace>/__init__.py` 文件，并在其中 `import` 生成的文件，
从而支持在 Python 中 `import mlir.dialects.<dialect-namespace>`。

### Attributes and Types
方言属性和类型在 Python 中分别作为 `mlir.ir.Attribute` 和 `mlir.ir.Type` 的子类提供。
属性与类型的绑定 API 必须对接相应的 C API，因此需要先提供 C API。
下游/方言的 `Attribute` 和 `Type` 子类绑定，可以使用与“核心”扩展中完全相同的模式来定义：

```cpp
#include "mlir/Bindings/Python/IRCore.h"
#include "mlir/Bindings/Python/IRTypes.h"

using namespace mlir::python::MLIR_BINDINGS_PYTHON_DOMAIN;

struct PyTestType : PyConcreteType<PyTestType> {
  // 必填
  static constexpr IsAFunctionTy isaFunction = mlirTypeIsAPythonTestTestType;
  // 可选但推荐
  static constexpr GetTypeIDFunctionTy getTypeIdFunction =
      mlirPythonTestTestTypeGetTypeID;
  static constexpr const char *pyClassName = "TestType";
  using Base::Base;

  static void bindDerived(ClassTy &c) {
    c.def_static("get",
      [](DefaultingPyMlirContext context) {
        return PyTestType(context->getRef(), mlirPythonTestTestTypeGet(context.get()->get()));
      },
      nb::arg("context").none() = nb::none());
  }
};

class PyTestAttr : public PyConcreteAttribute<PyTestAttr> {
public:
  // 必填
  static constexpr IsAFunctionTy isaFunction =
      mlirAttributeIsAPythonTestTestAttribute;
  static constexpr const char *pyClassName = "TestAttr";
  static constexpr GetTypeIDFunctionTy getTypeIdFunction =
      mlirPythonTestTestAttributeGetTypeID;
  using Base::Base;

  static void bindDerived(ClassTy &c) {
    c.def_static(
      "get",
      [](DefaultingPyMlirContext context) {
        return PyTestAttr(context->getRef(), mlirPythonTestTestAttributeGet(context.get()->get()));
      },
      nb::arg("context").none() = nb::none());
  }
};

NB_MODULE(_mlirPythonTestNanobind, m) {
  PyTestAttr::bind(m);
  PyTestType::bind(m);
}
```

更多示例可参考 `mlir/test/python/lib/PythonTestModuleNanobind.cpp`。

**注意**：如果你在下游项目中定义这类类型/属性，务必将
`MLIR_BINDINGS_PYTHON_NB_DOMAIN`（用于确定 `MLIR_BINDINGS_PYTHON_DOMAIN`）设置为你的项目唯一、且对每组绑定独立的值。
详见上文 **CMake 变量** 一节。

方言的属性与类型绑定可放在 `lib/Bindings/Python/Dialect<Name>.cpp` 中，并编译为独立的“Python 扩展”库，
放置在 `python/mlir/_mlir_libs` 目录下，运行时由 Python 加载。
MLIR 提供了 [CMake 函数](https://github.com/llvm/llvm-project/blob/main/mlir/cmake/modules/AddMLIRPython.cmake) 来自动化这类库的生成。
该库应从方言主文件中 `import`，
以确保加载方言时类型可用。

### Passes
方言专属的 Pass 可以通过注册到上下文，供 Python 中的 Pass 管理器使用，依赖于从字符串描述解析 Pass 流水线的 API。
实现方式是：新建一个 nanobind 模块，在其中调用注册用的 C API——C API 需要先自行提供。
对于用 Tablegen 声明式定义的 Pass，可通过 `mlir-tblgen -gen-pass-capi-header` 和
`-mlir-tblgen -gen-pass-capi-impl` 自动生成 C API。
该 nanobind 模块必须编译为独立的“Python 扩展”库，可以从方言主文件中 `import`，
也可以放到独立的 `passes` 子模块中，
如果不希望 Pass 随方言一起加载的话。

### 其他功能
除 IR 对象与 Pass 外的方言功能（如辅助函数），暴露给 Python 的方式与属性、类型类似。
需要先存在对应的 C API，然后使用 pybind11 和
[`PybindAdaptors.h`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Bindings/Python/PybindAdaptors.h)，
或 nanobind 和
[`NanobindAdaptors.h`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Bindings/Python/NanobindAdaptors.h)
工具类与其余 Python API 对接。
绑定可以放在独立模块中，也可以与属性、类型放在同一模块，随方言一同加载。

## 在 Python 中扩展 MLIR
MLIR Python 绑定支持在 Python 中定义自定义组件，主要包括方言、Pass 和重写模式。
以下各节概述各自的实现方式。

### Dialects
可以通过 Python 中的 IRDL 方言绑定来定义方言。
IRDL 绑定提供了 `load_dialects` 函数，
可将包含 `irdl.dialect` 操作的 MLIR 模块转换为 MLIR 方言。
更多细节可参考 IRDL 方言文档。

### Passes
Pass 可以通过 `PassManager.add` API 以 Python 可调用对象的形式定义。
此时，该可调用对象会在内部被包装为一个 `mlir::Pass`，
并在 `PassManager.run` 执行时作为 Pass 流水线的一部分运行。
在可调用对象中，`op` 参数代表当前被变换的操作，
`pass_` 参数提供对当前 `Pass` 对象的访问，
可执行 `signalPassFailure()` 等操作。
可调用对象的生命周期至少会延续到 `PassManager` 销毁为止。

以下示例代码演示如何定义 Python Pass：

```python
def demo_pass(op, pass_):
    # 对给定的 op 执行某些操作
    pass

pm = PassManager('any')
pm.add(demo_pass)
pm.add('some-cpp-defined-passes')
...
pm.run(some_op)
```

### Rewrite Patterns
重写模式可以通过 Python 中 `mlir.rewrite.RewritePatternSet` 的 `add` 方法注册。
该方法接受待重写的操作类型，
以及定义“匹配与重写”逻辑的 Python 可调用对象。
注意：Python 可调用对象的实现应保证：当且仅当匹配成功时才应用重写，
对应返回值可被判定为 `False`。

`RewritePatternSet` 可通过 `freeze` 方法转换为
`FrozenRewritePatternSet`，
后者可通过贪心模式驱动 `apply_patterns_and_fold_greedily` 应用到操作上。

以下示例展示典型用法：

```python
def to_muli(op, rewriter):
    with rewriter.ip:
        new_op = arith.muli(op.lhs, op.rhs, loc=op.location)
    rewriter.replace_op(op, new_op)

patterns = RewritePatternSet()
patterns.add(arith.AddIOp, to_muli)  # 将 arith.addi 重写为 arith.muli
patterns.add(...)
frozen = patterns.freeze()

module = ...
apply_patterns_and_fold_greedily(module, frozen)
```

PDL 方言绑定也支持在 Python 中定义和生成重写模式。
`mlir.rewrite.PDLModule` 类接受包含 `pdl.pattern` 操作的模块，
可通过 `freeze` 方法转换为 `FrozenRewritePatternSet`。
该冻结后的集合可通过贪心重写模式驱动 `apply_patterns_and_fold_greedily` 应用到操作上。
更多信息可参考 PDL 方言文档。

## 自由线程（无 GIL）支持
自由线程（无 GIL）指的是 CPython 解释器（3.13 及以上版本）中全局解释器锁变为可选的模式。
相关主题详情请参考 [PEP-703](https://peps.python.org/pep-0703/) 和这份 [Python 自由线程指南](https://py-free-threading.github.io/)。

MLIR Python 绑定在以下意义上兼容自由线程（有例外，见下文）：在多个线程中使用**独立的** Context 是安全的。
以下是安全使用的示例代码：

```python
# python3.13t example.py
import concurrent.futures

import mlir.dialects.arith as arith
from mlir.ir import Context, Location, Module, IntegerType, InsertionPoint


def func(py_value):
    with Context() as ctx:
        module = Module.create(loc=Location.file("foo.txt", 0, 0))

        dtype = IntegerType.get_signless(64)
        with InsertionPoint(module.body), Location.name("a"):
            arith.constant(dtype, py_value)

    return module


num_workers = 8
with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
    futures = []
    for i in range(num_workers):
        futures.append(executor.submit(func, i))
    assert len(list(f.result() for f in futures)) == num_workers
```

自由线程兼容性的例外情况：
- IR 打印是不安全的，例如使用 `PassManager` 并调用 `PassManager.enable_ir_printing()` 时，会调用线程不安全的 `llvm::raw_ostream`。
- 使用 `Location.emit_error` 是不安全的（因底层 `llvm::raw_ostream` 线程不安全）。
- 使用 `Module.dump` 是不安全的（因底层 `llvm::raw_ostream` 线程不安全）。
- 使用 `mlir.dialects.transform.interpreter` 是不安全的。
- 使用 `mlir.dialects.gpu` 及 `gpu-module-to-binary` 是不安全的。