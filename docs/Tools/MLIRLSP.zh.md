# MLIR：语言服务器协议（Language Server Protocol）
[TOC]

本文档介绍各类 MLIR 配套语言，用于支持 [LSP](https://microsoft.github.io/language-server-protocol/) IDE 语言插件的工具与基础设施。一套 LSP 语言插件通常包含两部分：**language client（语言客户端）** 与 **language server（语言服务端）**。
- 语言客户端：与你正在使用的编辑器（如 VSCode）交互的代码模块；
- 语言服务端：作为后端处理客户端发起的各类查询，例如「跳转定义（Find Definition）」「查找引用（Find References）」等。

## MLIR LSP 语言服务端：`mlir-lsp-server`
MLIR 提供工具 `mlir-lsp-server`，实现了面向 `.mlir` 文本文件的 LSP 语言服务端。该工具基于 MLIR C++ API 实现，提供丰富的语言查询能力，如跳转定义。

### 自定义 Dialect 支持
和其他基于 MLIR 的工具一样，`mlir-lsp-server` 需要提前注册对应 **Dialect**，才能解析 `.mlir` 文本中自定义汇编格式。
LLVM 主仓库内置的 `mlir-lsp-server` 仅支持上游官方所有 MLIR Dialect。
下游、树外（out-of-tree）项目用户需要自行编译定制版 `mlir-lsp-server` 可执行文件，注册项目所需的自定义实体。
`mlir-lsp-server` 的核心逻辑封装为库，下游只需注册自身 Dialect，调用主入口函数即可，示例代码如下：
```cpp
#include "mlir/Tools../pic/mlir-lsp-server/MlirLspServerMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registerMyDialects(registry);
  return mlir::failed(mlir::MlirLspServerMain(argc, argv, registry));
}
```

下文「[编辑器插件](#editor-plugins)」章节会详细介绍 VSCode 等主流 LSP 客户端的配置方法。

### 功能特性
本节介绍 MLIR 语言服务端提供的核心能力。截图均基于 [VSCode](https://code.visualstudio.com/)，实际可用功能取决于你使用的编辑器客户端。

[mlir features]: #

#### 诊断信息（Diagnostics）
服务端会在你输入代码时实时执行 IR 校验，在代码行内原位展示所有诊断报错/提示。
![IMG](../pic/mlir-lsp-server/diagnostics.png)

##### 自动插入 `expected-` 诊断校验注释
MLIR 提供一套基础设施，用于校验预期诊断（expected diagnostics），在 IR 解析、校验用例编写中被大量使用，详情参考：[Diagnostics 文档](https://mlir.llvm.org/docs/Diagnostics/#sourcemgr-diagnostic-verifier-handler)。
语言服务端提供**代码操作（code action）**，可自动为识别到的诊断生成对应的预期校验注释。
![IMG](../pic/mlir-lsp-server/diagnostics_action.gif)

#### 代码补全（Code completion）
输入时实时给出补全建议，覆盖 Dialect 语法元素（Attribute、Operation、Type）、Block 名称、SSA Value 名称、关键字等。
![IMG](../pic/mlir-lsp-server/code_complete.gif)

#### 交叉引用（Cross-references）
支持遍历 SSA Value（运算结果、Block 参数）、[符号 Symbol](../SymbolsAndSymbolTables.md)、Block 的**定义-使用链（use/def chain）**。

##### 跳转定义（Find definition）
跳转到光标处 IR 实体的定义位置，示例如下：
- SSA Value
![SSA](../pic/mlir-lsp-server/goto_def_ssa.gif)
- 符号引用（Symbol References）
![Symbols](../pic/mlir-lsp-server/goto_def_symbol.gif)

若 Operation 附加了外部源码位置（source location），跳转定义还可直接打开生成该运算的原始源码文件。
![External Locations](../pic/mlir-lsp-server/goto_def_external.gif)

##### 查找引用（Find references）
展示光标下 IR 实体所有被引用的位置。
![IMG](../pic/mlir-lsp-server/find_references.gif)

#### 悬浮提示（Hover）
鼠标悬浮在 IR 实体上展示详情，展示内容随实体类型变化；例如悬浮在 `Operation` 上会展示其通用汇编格式（generic format）。
![IMG](../pic/mlir-lsp-server/hover.png)

#### 代码导航（Navigation）
服务端向编辑器上报 IR 内部符号表结构，支持在当前文件内一键跳转至 `func.func` 等符号的定义。
![IMG](../pic/mlir-lsp-server/navigation.gif)

#### 字节码编辑与查看（Bytecode Editing and Inspection）
支持 MLIR 字节码文件交互，编辑器可像打开文本 `.mlir` 一样透明查看、编辑字节码文件。
![IMG](../pic/mlir-lsp-server/bytecode_edit.gif)

## PDLL LSP 语言服务端：`mlir-pdll-lsp-server`
MLIR 提供工具 `mlir-pdll-lsp-server`，实现面向 `.pdll` 文本文件的 LSP 服务端。该工具基于 PDLL C++ API，提供代码补全、跳转定义等全套语言查询能力。

### 编译数据库（Compilation Database）
和 [`clangd`](https://clang.llvm.org/docs/JSONCompilationDatabase.html) 及其他编程语言 LSP 服务端一致，PDLL 语言服务端依赖编译数据库获取 `.pdll` 文件的构建信息，例如头文件包含目录（include directories）。
数据库保证服务端使用和项目编译完全一致的配置解析 `.pdll`。

#### 文件格式
PDLL 编译数据库为 YAML 文件，标准命名为 `pdll_compile_commands.yml`，由多条 `FileInfo` 记录组成，每条记录对应一个 `.pdll` 文件配置。

示例：
```yaml
--- !FileInfo:
  filepath: "/home/user/llvm/mlir/lib/Dialect/Arith/IR/ArithCanonicalization.pdll"
  includes: "/home/user/llvm/mlir/lib/Dialect/Arith/IR;/home/user/llvm/mlir/include"
```
- filepath：字符串，文件绝对路径
- includes：字符串，分号分隔的头文件包含绝对目录列表

#### 构建系统集成
规范约定：`pdll_compile_commands.yml` 放置在构建目录根目录。
使用 CMake + `mlir_pdll` 时，编译数据库会自动生成并输出至标准路径。

### 功能特性
本节介绍 PDLL 语言服务端核心能力，截图基于 [VSCode](https://code.visualstudio.com/)，实际功能由编辑器客户端决定。

[pdll features]: #

#### 诊断信息（Diagnostics）
输入时实时执行语法与逻辑校验，原位展示诊断信息。
![IMG](../pic/mlir-pdll-lsp-server/diagnostics.png)

#### 代码补全 + 签名提示（Code completion and signature help）
根据上下文可用的约束（constraint）、重写规则（rewrite）、Dialect、Operation 给出输入建议；填写约束/重写函数、运算时同步展示参数签名结构。
![IMG](../pic/mlir-pdll-lsp-server/code_complete.gif)

#### 交叉引用（Cross-references）
支持全工程符号跳转溯源。

##### 跳转定义（Find definition）
跳转到光标下符号的定义：
![IMG](../pic/mlir-pdll-lsp-server/goto_def.gif)

若存在 ODS 定义信息，可直接跳转至 Operation 名称对应的 ODS 源码：
![IMG](../pic/mlir-pdll-lsp-server/goto_def_ods.gif)

##### 查找引用（Find references）
列出光标下符号所有引用位置。
![IMG](../pic/mlir-pdll-lsp-server/find_references.gif)

#### 悬浮提示（Hover）
悬浮查看符号类型、文档注释等详细信息。
![IMG](../pic/mlir-pdll-lsp-server/hover.png)

存在 ODS 元数据时，可直接展示运算定义中的官方文档：
![IMG](../pic/mlir-pdll-lsp-server/hover_ods.png)

#### 代码导航（Navigation）
向编辑器上报全部符号结构，支持大纲快速跳转。
![IMG](../pic/mlir-pdll-lsp-server/navigation.gif)

#### 查看中间生成产物（View intermediate output）
支持查看编译各阶段中间产物：抽象语法树 AST、由 PDLL 生成的 PDL MLIR、自动生成的 C++ 胶水代码。
该能力属于 LSP 自定义扩展，并非所有编辑器客户端都支持。
![IMG](../pic/mlir-pdll-lsp-server/view_output.gif)

#### 内嵌提示（Inlay hints）
在源码行内嵌入只读虚拟文本补充信息，支持展示：
- 局部变量类型
- 操作数/结果分组名称
- 约束、重写函数参数名
![IMG](../pic/mlir-pdll-lsp-server/inlay_hints.png)

## TableGen LSP 语言服务端：`tblgen-lsp-server`
MLIR 提供 `tblgen-lsp-server` 工具，实现面向 `.td` TableGen 文件的 LSP 服务端。基于 TableGen C++ API，提供跳转定义等语言查询功能。

### 编译数据库（Compilation Database）
和 [`clangd`](https://clang.llvm.org/docs/JSONCompilationDatabase.html) 一致，TableGen LSP 依赖编译数据库获取 `.td` 文件构建参数，主要是头文件包含目录，保证解析环境和编译环境完全对齐。

#### 文件格式
TableGen 编译数据库为 YAML 文件，标准命名 `tablegen_compile_commands.yml`，由多条 `FileInfo` 记录组成。

示例：
```yaml
--- !FileInfo:
  filepath: "/home/user/llvm/mlir/lib/Dialect/Arith/IR/ArithCanonicalization.td"
  includes: "/home/user/llvm/mlir/lib/Dialect/Arith/IR;/home/user/llvm/mlir/include"
```
- filepath：字符串，文件绝对路径
- includes：字符串，分号分隔的头文件包含绝对目录列表

#### 构建系统集成
规范约定：`tablegen_compile_commands.yml` 放置在构建目录根目录。
CMake + `mlir_tablegen` 场景会自动生成该数据库文件。

### 功能特性
本节介绍 TableGen 语言服务端能力，截图基于 [VSCode](https://code.visualstudio.com/)。

[tablegen features]: #

#### 诊断信息（Diagnostics）
输入实时校验，行内展示诊断报错与提示。
![IMG](../pic/tblgen-lsp-server/diagnostics.png)

#### 交叉引用（Cross-references）
全工程符号溯源导航。

##### 跳转定义（Find definition）
跳转到光标符号的定义位置：
![IMG](../pic/tblgen-lsp-server/goto_def.gif)

##### 查找引用（Find references）
展示符号全部引用点：
![IMG](../pic/tblgen-lsp-server/find_references.gif)

#### 悬浮提示（Hover）
悬浮查看符号类型、文档注释；
![IMG](../pic/tblgen-lsp-server/hover_def.png)

悬浮在重写字段时，会同时展示基类定义中的文档说明：
![IMG](../pic/tblgen-lsp-server/hover_field.png)

## 语言服务端整体架构设计
MLIR 提供的三套语言服务端底层架构完全一致，整体分为三大核心模块：
1. 通信与传输层（基于 JSON-RPC）
2. LSP 协议层
3. 语言专属服务实现层

![Index Map Example](../includes/img/mlir-lsp-server-server_diagram.svg)

### 通信与传输层 Communication and Transport
`mlir-lsp-server` 等服务端通过**标准输入/标准输出 stdin/stdout** 基于 JSON-RPC 和客户端通信，代码中对应 `JSONTransport` 类。
该类不感知 LSP 协议细节，仅负责收发 JSON-RPC 消息；消息分发、解析逻辑交由 `MessageHandler` 类实现。
`MessageHandler` 将入站消息路由至 LSP 协议层处理器解析，同时封装出站消息交给传输层发送。
该类仅区分三类基础消息：通知（notifications）、请求调用（calls）、响应（replies），不深入 LSP 业务逻辑。

### LSP 协议层 Language Server Protocol
`LSPServer` 负责处理全部 LSP 协议细节：注册各类 LSP 请求回调，并转发至「语言专属服务层」执行业务逻辑。
该层承担 LSP 标准接口与各语言底层 API 的适配胶水代码；多数场景仅做简单转发，部分场景因两边接口模型存在差异，需要复杂适配逻辑。

### 语言专属服务层 Language-Specific Server
`MLIRServer`、`PDLLServer` 等专属服务类，实现该语言全部 LSP 查询逻辑。
直接对接对应语言的 C++ API，负责文本解析、定义/引用关系解析、IR 遍历等底层操作。

## 编辑器插件（Editor Plugins）
主流编辑器均支持 LSP 插件，MLIR 配套三套语言服务端理论上可兼容任意 LSP 客户端，仅功能完整度存在差异。下文介绍经过验证可用的插件。

### Visual Studio Code
[MLIR 官方扩展](https://marketplace.visualstudio.com/items?itemName=llvm-vs-code-extensions.vscode-mlir) 为三类 MLIR 相关语言提供完整 IDE 能力：
[MLIR](#mlir---mlir-textual-assembly-format)、[PDLL](#pdll---mlir-pdll-pattern-files)、[TableGen](#td---tablegen-files)

#### `.mlir` — MLIR 文本汇编文件
该扩展提供 [MLIR 文本汇编语法](https://mlir.llvm.org/docs/LangRef/) 完整支持。

##### 功能列表
- `.mlir` 文件、Markdown 内 `mlir` 代码块语法高亮
- 跳转定义、全局交叉引用
- IR 实体悬浮详情展示
- 符号表大纲与文件内导航
- 智能代码补全
- 实时解析与校验诊断

[mlir-vscode features]: #

##### 配置步骤
###### `mlir-lsp-server` 路径配置
`.mlir` 全部功能依赖 [`mlir-lsp-server`](https://mlir.llvm.org/docs/Tools/MLIRLSP/#mlir-lsp-language-server--mlir-lsp-server)。
若环境变量中无法找到该二进制，需在 VSCode 设置 `mlir.server_path` 指定路径，支持绝对路径或工作区相对路径。

#### `.pdll` — MLIR PDLL 模式匹配文件
扩展原生支持 [PDLL 模式语言](https://mlir.llvm.org/docs/PDLL/)。

##### 功能列表
- `.pdll` 文件、Markdown `pdll` 代码块语法高亮
- 跳转定义、交叉引用查找
- 悬浮展示类型与文档注释
- 代码补全、函数签名提示
- 一键查看 AST / 生成 PDL MLIR / 生成 C++ 胶水代码

[pdll-vscode features]: #

##### 配置步骤
###### `mlir-pdll-lsp-server` 路径配置
`.pdll` 功能依赖 [`mlir-pdll-lsp-server`](https://mlir.llvm.org/docs/Tools/MLIRLSP/#pdll-lsp-language-server--mlir-pdll-lsp-server)。
未在环境变量检索到时，通过 `mlir.pdll_server_path` 配置二进制路径，支持绝对/相对路径。

###### 项目工程配置
为让服务端正确解析 `.pdll`，必须提供项目编译参数信息，即 [`pdll_compile_commands.yml`](https://mlir.llvm.org/docs/Tools/MLIRLSP/#compilation-database)。
构建系统通常可自动生成该文件，服务端会自动检索项目 `build/` 目录；若文件存放在自定义路径，可通过配置项 `mlir.pdll_compilation_databases` 指定多个数据库文件，路径支持绝对、工作区相对路径。

#### `.td` — TableGen 定义文件
扩展支持 [TableGen 语言](https://llvm.org/docs/TableGen/ProgRef.html)。

##### 功能列表
- `.td` 文件、Markdown `tablegen` 代码块语法高亮
- 跳转定义、交叉引用查找
- 悬浮展示类型与文档注释

[tablegen-vscode features]: #

##### 配置步骤
###### `tblgen-lsp-server` 路径配置
`.td` 功能依赖 [`tblgen-lsp-server`](https://mlir.llvm.org/docs/Tools/MLIRLSP/#tablegen-lsp-language-server--tblgen-lsp-server)。
环境检索不到时，通过 `mlir.tablegen_server_path` 指定二进制路径。

###### 项目工程配置
解析 `.td` 需要构建参数配置文件 [`tablegen_compile_commands.yml`](https://mlir.llvm.org/docs/Tools/MLIRLSP/#compilation-database-1)。
构建系统自动生成，服务端默认检索 `build/`；自定义路径可通过 `mlir.tablegen_compilation_databases` 添加多个数据库文件。

### 贡献开发指南
该 VSCode 扩展在 [LLVM 单仓](https://github.com/llvm/llvm-project) 的 [`mlir/utils/vscode`](https://github.com/llvm/llvm-project/tree/main/mlir/utils/vscode) 目录维护。
贡献流程遵循 [LLVM 通用贡献规范](https://llvm.org/docs/Contributing.html)，代码评审通过 GitHub 提交补丁：[提交补丁指引](https://llvm.org/docs/Contributing.html#how-to-submit-a-patch)。

在 LLVM 源码仓内开发、打包该扩展需要额外部署步骤：
1. 将 `mlir/utils/textmate/mlir.json` 复制至扩展目录，重命名为 `grammar.json`
2. 将 `llvm/utils/textmate/tablegen.json` 复制至扩展目录，重命名为 `tablegen-grammar.json`
3. 下载图片 `https://mlir.llvm.org//LogoAssets/logo/PNG/full_color/mlir-identity-03.png`，放入扩展目录并重命名为 `icon.png`

提交代码请遵循现有代码风格，建议提交补丁前执行 `npm run format` 统一格式化代码。

