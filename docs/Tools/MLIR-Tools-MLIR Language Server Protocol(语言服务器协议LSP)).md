# MLIR：语言服务器协议（LSP）

- MLIR 语言服务器：**mlir-lsp-server**

    - 支持自定义方言

    - 功能特性

- PDLL 语言服务器：**mlir-pdll-lsp-server**

    - 编译数据库

    - 功能特性

- TableGen 语言服务器：**tblgen-lsp-server**

    - 编译数据库

    - 功能特性

- 语言服务器设计

    - 通信与传输

    - 语言服务器协议

    - 特定语言服务器

- 编辑器插件

    - Visual Studio Code

本文档介绍与**MLIR**相关的多种语言提供**LSP（Language Server Protocol，语言服务器协议）** IDE 语言扩展支持的工具与程序库。一个 LSP 语言扩展通常由两部分组成：**语言客户端（Language Client）与语言服务器（Language Server）**。语言客户端是与你所使用的 IDE（如 VSCode）交互的代码片段；语言服务器作为客户端各类查询请求的后端，例如「查找定义」「查找引用」等。

---

## MLIR 语言服务器：mlir-lsp-server

MLIR 以**mlir-lsp-server**工具的形式，为 **.mlir** 文本文件提供了 LSP 语言服务器实现。该工具通过 MLIR C++ API 提供丰富的语言查询能力，例如「查找定义」。

### 支持自定义方言

与其他基于 MLIR 的工具类似，**mlir-lsp-server**需要注册对应方言，才能解析 **.mlir** 文本文件中使用的自定义汇编格式。

MLIR 主线代码库中的 **mlir-lsp-server** 支持所有上游 MLIR 方言；下游与外部项目用户需要自行提供可执行文件，注册所需的方言实体。

**mlir-lsp-server**以库的形式实现，方便下游用户注册自定义方言并直接调用主逻辑。示例代码如下：

```cpp

#include "mlir/Tools/mlir-lsp-server/MlirLspServerMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registerMyDialects(registry);
  return mlir::failed(mlir::MlirLspServerMain(argc, argv, registry));
}
```

编辑器配置详见下文「编辑器插件」章节（如 VSCode）。

### 功能特性

本节介绍 MLIR 语言服务器的核心功能。截图基于 VSCode，实际可用功能取决于编辑器客户端。

#### 诊断（Diagnostics）

语言服务器在输入时实时对**IR（Intermediate Representation，中间表示）**执行校验，在代码中实时展示诊断信息。
![诊断（Diagnostics）](../pic/MLIR/2.1%201%20diagnostics.png)

##### 自动插入 expected- 诊断检查

MLIR 提供预期诊断检查基础设施，广泛用于 IR 解析与校验逻辑开发。语言服务器提供代码动作，可自动插入已知诊断的检查语句。
![自动插入 expected- 诊断检查](../pic/MLIR/2.1%202%20diagnostics_action.gif)

#### 代码补全（Code completion）

输入时自动给出建议，补全内容包括：方言结构（属性、操作、类型）、块名称、**SSA（Static Single Assignment，静态单赋值）**值名称、关键字等。
![代码补全（Code completion）](../pic/MLIR/2.1%203%20code_complete.gif)

#### 交叉引用（Cross-references）

支持遍历 SSA 值（操作结果、块参数）、符号（Symbols）、块的定义/使用链。

##### 查找定义（Find definition）

跳转到光标所在 IR 实体的定义处，例如：

- SSA 值
![交叉引用（SSA 值）](../pic/MLIR/2.1%204%20goto_def_ssa.gif)

- 符号引用
![符号引用](../pic/MLIR/2.1%205%20goto_def_symbol.gif)

操作的定义会关联源码位置，支持跳转到生成该操作的源文件。
![goto_def_external](../pic/MLIR/2.1%206%20goto_def_external.gif)

##### 查找引用（Find references）

展示光标所在 IR 实体的所有引用位置。
![查找引用（Find references）](../pic/MLIR/2.1%207%20find_references.gif)

#### 悬停提示（Hover）

悬停在 IR 实体上可查看详细信息，内容随实体类型变化。例如悬停在**Operation（操作）**上可显示其通用格式。
![悬停提示（Hover）](../pic/MLIR/2.1%208%20hover.png)

#### 导航（Navigation）

语言服务器向编辑器提供 IR 内符号表结构，支持直接跳转到文件内符号定义（如 **func.func**）。
![导航（Navigation）](../pic/MLIR/2.1%209%20navigation.gif)

#### 字节码编辑与查看（Bytecode Editing and Inspection）

语言服务器支持与 MLIR 字节码文件交互，让 IDE 可像文本 **.mlir** 文件一样透明查看、编辑字节码文件。
![字节码编辑与查看（Bytecode Editing and Inspection）](../pic/MLIR/2.1%2010%20bytecode_edit.gif)

---

## PDLL 语言服务器：mlir-pdll-lsp-server

MLIR 以**mlir-pdll-lsp-server**工具的形式，为 **.pdll** 文本文件提供 LSP 语言服务器实现。该工具通过 PDLL C++ API 提供代码补全、「查找定义」等丰富语言查询能力。

### 编译数据库（Compilation Database）

与 **clangd** 及其他编程语言的语言服务器类似，PDLL 语言服务器依赖编译数据库获取 **.pdll** 文件的构建系统信息（如头文件包含目录），确保服务器以与构建一致的配置处理文件。

#### 格式

PDLL 编译数据库为 YAML 文件，约定命名为**pdll_compile_commands.yml**，包含一组**FileInfo**文档，记录单个 **.pdll** 文件信息。

示例：

```cpp

--- !FileInfo:
  filepath: "/home/user/llvm/mlir/lib/Dialect/Arith/IR/ArithCanonicalization.pdll"
  includes: "/home/user/llvm/mlir/lib/Dialect/Arith/IR;/home/user/llvm/mlir/include"
```

- filepath：文件绝对路径

- includes：分号分隔的绝对包含目录列表

#### 构建系统集成

PDLL 编译数据库约定命名为**pdll_compile_commands.yml**，放置在构建目录顶层。使用 CMake 与 **mlir_pdll** 时，通常会自动生成并放置到对应位置。

### 功能特性

本节介绍 PDLL 语言服务器的核心功能。截图基于 VSCode，实际可用功能取决于编辑器客户端。

#### 诊断（Diagnostics）

输入时实时执行校验，在代码中实时展示诊断信息。
![诊断（Diagnostics）](../pic/MLIR/2.1%2011%20diagnostics.png)

#### 代码补全与签名帮助（Code completion and signature help）

输入时基于当前上下文的约束、重写逻辑、方言、操作等给出建议；填写约束、重写调用、操作等代码时，自动提示结构信息。
![代码补全与签名帮助（Code completion and signature help）](../pic/MLIR/2.1%2012%20code_complete.gif)

#### 交叉引用（Cross-references）

支持代码库导航。

##### 查找定义（Find definition）

跳转到光标所在符号的定义处；
![查找定义（Find definition）](../pic/MLIR/2.1%2013%20goto_def.gif)

若存在**ODS（Operation Definition Specification，操作定义规范）**信息，可跳转到操作名称等定义。
![ODS（Operation Definition Specification，操作定义规范）](../pic/MLIR/2.1%2014%20goto_def_ods.gif)

##### 查找引用（Find references）

展示光标所在符号的所有引用位置。
![查找引用（Find references）](../pic/MLIR/2.1%2015find_references.gif)

#### 悬停提示（Hover）

悬停在符号上查看类型、文档等信息；
![悬停提示（Hover）](../pic/MLIR/2.1%2016%20hover.png)

若存在 ODS 信息，可直接展示操作定义中的内容。
![hover_ods](../pic/MLIR/2.1%2016.1%20hover_ods.png)

#### 导航（Navigation）

向编辑器提供 IR 内符号结构，支持符号跳转。
![](../pic/MLIR/2.1%2017%20navigation.gif)

#### 查看中间输出（View intermediate output）

支持查看编译各阶段中间结果，如**AST（Abstract Syntax Tree，抽象语法树）**、生成 PDL 的 **.mlir**、生成的 C++ 粘合代码。该能力为自定义 LSP 扩展，并非所有 IDE 都支持。
![查看中间输出（View intermediate output）](../pic/MLIR/2.1%2018%20view_output.gif)

#### 内嵌提示（Inlay hints）

在代码中内嵌额外信息，编辑器以只读虚拟文本展示，包括：

- 局部变量类型

- 操作数与结果组名称

- 约束与重写参数
![内嵌提示（Inlay hints）](../pic/MLIR/2.1%2019%20inlay_hints.png)

---

## TableGen 语言服务器：tblgen-lsp-server

MLIR 以**tblgen-lsp-server**工具的形式，为 **.td** 文本文件提供 LSP 语言服务器实现。该工具通过 TableGen C++ API 提供「查找定义」等丰富语言查询能力。

### 编译数据库（Compilation Database）

与 **clangd** 及其他编程语言的语言服务器类似，TableGen 语言服务器依赖编译数据库获取 **.td** 文件的构建系统信息（如头文件包含目录），确保服务器以与构建一致的配置处理文件。

#### 格式

TableGen 编译数据库为 YAML 文件，约定命名为**tablegen_compile_commands.yml**，包含一组**FileInfo**文档，记录单个 **.td** 文件信息。

示例：

```cpp

--- !FileInfo:
  filepath: "/home/user/llvm/mlir/lib/Dialect/Arith/IR/ArithCanonicalization.td"
  includes: "/home/user/llvm/mlir/lib/Dialect/Arith/IR;/home/user/llvm/mlir/include"
```

- filepath：文件绝对路径

- includes：分号分隔的绝对包含目录列表

#### 构建系统集成

TableGen 编译数据库约定命名为**tablegen_compile_commands.yml**，放置在构建目录顶层。使用 CMake 与 **mlir_tablegen** 时，通常会自动生成并放置到对应位置。

### 功能特性

本节介绍 TableGen 语言服务器的核心功能。截图基于 VSCode，实际可用功能取决于编辑器客户端。

#### 诊断（Diagnostics）

输入时实时执行校验，在代码中实时展示诊断信息。
![诊断（Diagnostics）](../pic/MLIR/2.1%2020%20diagnostics.png)

#### 交叉引用（Cross-references）

支持代码库导航。

##### 查找定义（Find definition）

跳转到光标所在符号的定义处。
![查找定义（Find definition）](../pic/MLIR/2.1%2021%20goto_def.gif)

##### 查找引用（Find references）

展示光标所在符号的所有引用位置。
![查找引用（Find references）](../pic/MLIR/2.1%2022%20find_references.gif)

#### 悬停提示（Hover）

悬停在符号上查看类型、文档等信息；
![悬停提示（Hover）](../pic/MLIR/2.1%2023%20hover_def.png)

悬停在重写字段上可展示基值的文档等信息。
![hover_field](../pic/MLIR/2.1%2023.1hover_field.png)

---

## 语言服务器设计

MLIR 提供的各类语言服务器设计基本一致，主要由三部分组成：

- 通信与传输（基于 JSON-RPC）

- 语言服务器协议

- 特定语言服务器
![语言服务器设计](../pic/MLIR/2.1%2024%20mlir-lsp-server-server_diagram.svg)

### 通信与传输

语言服务器（如**mlir-lsp-server**）通过标准输入/输出的**JSON-RPC**与语言客户端通信，代码中对应**JSONTransport**类。该类仅处理 JSON-RPC 消息收发，不感知 LSP 协议；LSP 消息处理由**MessageHandler**类负责，负责路由消息到 LSP 层处理，并封装 outgoing 消息用于传输，仅感知通知、调用、响应三类核心消息。

### 语言服务器协议

**LSPServer**处理 LSP 协议细节，注册 LSP 消息处理器并转发到**特定语言服务器**处理。该层负责 LSP 世界与特定语言世界（MLIR、PDLL 等）的粘合逻辑，多数情况下直接转发消息，部分场景需处理协议适配差异。

### 特定语言服务器

特定语言服务器（如**MLIRServer**、**PDLLServer**）实现特定语言的全部 LSP 查询逻辑，直接调用对应语言 C++ API，包括文本解析、定义/引用解析等。

---

## 编辑器插件

多款主流编辑器支持 LSP 插件，MLIR 语言服务器原则上可兼容所有插件，功能与界面存在差异。以下为已验证可用的插件：

### Visual Studio Code

MLIR 扩展为 MLIR 相关语言（MLIR、PDLL、TableGen）提供 IDE 功能。

#### .mlir —— MLIR 文本汇编格式

MLIR 扩展为 **.mlir** 文本汇编格式提供语言支持。

##### 功能特性

- **.mlir** 文件与 mlir 标记的 markdown 代码块语法高亮

- 跳转到定义与交叉引用

- IR 实体悬停详情

- 符号与符号表大纲导航

- 代码补全

- 实时解析与校验诊断

##### 配置

###### mlir-lsp-server

**.mlir** 相关功能依赖**mlir-lsp-server**。若工作区路径未找到该程序，需通过**mlir.server_path**配置项指定路径，支持绝对路径或工作区相对路径。

#### .pdll —— MLIR PDLL 模式文件

MLIR 扩展为 PDLL 模式语言提供支持。

##### 功能特性

- **.pdll** 文件与 pdll 标记的 markdown 代码块语法高亮

- 跳转到定义与交叉引用

- 悬停展示类型与文档

- 代码补全与签名帮助

- 查看中间 AST、MLIR、C++ 输出

##### 配置

###### mlir-pdll-lsp-server

**.pdll** 相关功能依赖**mlir-pdll-lsp-server**。若工作区路径未找到该程序，需通过**mlir.pdll_server_path**配置项指定路径，支持绝对路径或工作区相对路径。

###### 项目配置

PDLL 语言服务器需要项目构建配置（编译参数），需提供项目对应的**pdll_compile_commands.yml**文件，通常由构建系统生成，服务器会在**build/目录下查找。若文件不在默认位置，可通过mlir.pdll_compilation_databases**配置项额外指定，支持绝对路径或工作区相对路径。

#### .td —— TableGen 文件

MLIR 扩展为 TableGen 语言提供支持。

##### 功能特性

- **.td** 文件与 tablegen 标记的 markdown 代码块语法高亮

- 跳转到定义与交叉引用

- 悬停展示类型与文档

##### 配置

###### tblgen-lsp-server

**.td** 相关功能依赖**tblgen-lsp-server**。若工作区路径未找到该程序，需通过**mlir.tablegen_server_path**配置项指定路径，支持绝对路径或工作区相对路径。

###### 项目配置

TableGen 语言服务器需要项目构建配置（编译参数），需提供项目对应的**tablegen_compile_commands.yml**文件，通常由构建系统生成，服务器会在**build/目录下查找。若文件不在默认位置，可通过mlir.tablegen_compilation_databases**配置项额外指定，支持绝对路径或工作区相对路径。

#### 贡献

该扩展在 LLVM 单一代码库中积极开发，路径为**mlir/utils/vscode**。贡献需遵循 LLVM 规范，通过 GitHub 提交代码评审。

在 LLVM 代码库中开发或部署该扩展需执行额外配置：

- 复制**mlir/utils/textmate/mlir.json**到扩展目录，重命名为**grammar.json**

- 复制**llvm/utils/textmate/tablegen.json**到扩展目录，重命名为**tablegen-grammar.json**

- 复制 [MLIR 官方图标](sslocal://flow/file_open?url=https%3A%2F%2Fmlir.llvm.org%2F%2FLogoAssets%2Flogo%2FPNG%2Ffull_color%2Fmlir-identity-03.png&flow_extra=eyJsaW5rX3R5cGUiOiJjb2RlX2ludGVycHJldGVyIn0=) 到扩展目录，重命名为**icon.png**

贡献代码建议遵循现有风格，提交补丁前执行**npm run format**。

