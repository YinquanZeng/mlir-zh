# 📘 MLIR 中文文档

本项目旨在提供 [MLIR（Multi-Level Intermediate Representation）官方英文文档](https://mlir.llvm.org/docs/) 的[中文版本](https://zyinquan.github.io/mlir-zh/)，帮助国内开发者更好地理解和使用 MLIR 编译器框架，降低 MLIR 的学习门槛。

## 🌐 在线文档

你可以直接访问我们的在线文档站点，无需本地部署：

👉 [MLIR 中文文档](https://zyinquan.github.io/mlir-zh/)

## 项目特点


* 📖 **完整中文文档**：完整翻译 MLIR 官方文档，覆盖核心概念、方言、Pass 等全部内容

* 👓 **保留原始文档**：完整保留中英文文档，方便对照参考

* 🔄 **同步官方更新**：持续跟进 MLIR 官方的版本更新

* 🚀 **轻量在线访问**：基于 Docsify + GitHub Pages 构建，无需本地构建，支持在线全文搜索，访问流畅

* 🤝 **开源协作**：欢迎所有开发者参与贡献，共同完善中文文档生态


## 🖥️ 本地预览文档

如果你想要在本地预览修改后的文档效果，可以按照以下步骤操作：

1. 确保你已经安装了 [Node.js](https://nodejs.org/) ，Docsify 依赖 Node.js 环境。(推荐 v20 及以上版本)

2. 全局安装 docsify-cli 工具：
    ```bash
    # 安装 docsify-cli 工具
    sudo npm i docsify-cli -g
    ```

1. 克隆本项目到本地：

    ```bash
    git clone https://github.com/yinquanzeng/mlir-zh.git

    cd mlir-zh
    ```

1. 启动本地文档服务：

    ```bash
    docsify serve docs
    ```
    
1. 打开浏览器访问 `http://localhost:3000` 即可查看文档

## 📁 项目目录结构

本项目的文档目录与 MLIR 官方文档保持对齐，方便你对照查找内容：

```
mlir-zh/

├── docs/                # 文档根目录（Docsify 服务目录）

│   ├── Bindings/ # 入门指南相关文档

│   ├── Dialects/        # 各方言相关文档

│   ├── Passes/          # 编译 Pass 相关文档

│   ├── Tutorials/       # 官方教程文档

│   ├── ...              # 其他官方文档章节

│   └── index.html       # Docsify 入口配置文件

└── README.md            # 项目说明文档
```

## 📝 翻译规范

为了保证翻译质量和术语统一，所有贡献者请遵循以下规范：

1. **术语统一**：核心 MLIR 术语遵循统一翻译，常用核心术语参考如下：

    | 英文术语         | 中文翻译 |
    | ------------ | ---- |
    | Block        | 块    |
    | Conversion   | 转换   |
    | Dialect      | 方言   |
    | Operation    | 操作   |
    | Attribute    | 属性   |
    | Type         | 类型   |
    | Pass         | Pass |
    | Lowering     | 降级   |
    | Module       | 模块   |
    | Region       | 区域   |
    | Legalization | 合法化  |

2. **格式对齐**：翻译时请保留原文档的格式、代码块、表格结构，保证与官方文档的一致性

3. **语义准确**：在保证中文可读性的同时，尽量忠实原文的语义，避免过度意译，专业内容优先保证准确性

4. **链接处理**：

    * 官方文档的内部链接，请替换为中文文档的对应路径

  * 外部链接（如引用的论文、其他项目链接）保留原链接即可

## 🤝 参与贡献

我们欢迎任何形式的贡献，无论你是新手还是资深开发者，都可以参与进来：

    * ✅ 修正错别字、翻译不准确的地方

    * 📝 提交新的文档章节翻译

    * 🔧 优化文档格式、修复失效链接

    * 💬 提出 Issue 或改进建议

### 贡献步骤

1. **Fork 本仓库**：点击本仓库右上角的 `Fork` 按钮，将仓库复制到你的 GitHub 账号下

2. **克隆仓库**：将你 Fork 后的仓库克隆到本地

    ```bash
    git clone https://github.com/你的用户名/mlir-zh.git

    cd mlir-zh
    ```

2. **创建分支**：创建一个新的分支来进行你的修改，分支名建议体现修改内容

    ```bash
    git checkout -b feature/translate-getting-started
    ```

3. **修改内容**：进行翻译或修改工作，你可以通过[本地预览](#%F0%9F%96%A5%EF%B8%8F-%E6%9C%AC%E5%9C%B0%E9%A2%84%E8%A7%88%E6%96%87%E6%A1%A3)查看修改后的效果

4. **提交修改**：提交你的修改，添加清晰的提交信息，建议遵循 `docs: 修改内容` 的格式

    ```bash
    git add .

    git commit -m "docs: 翻译 Getting Started 章节"
    ```

5. **提交 PR**：将你的分支推送到你的远程仓库，然后提交 Pull Request 到本仓库，我们会尽快审核你的贡献

## 📊 项目进度

本项目正在逐步完善中

- [x] 目前llvm v22.1.7版本已基本翻译完成。
- [ ] llvm v23 (预计下一个翻译版本)

我们会持续跟进官方文档的更新（llvm项目的发布版本，一般跟进大版本）。如果你有想要优先翻译的章节，欢迎提交 Issue 告知我们。

## 📜 许可证

本项目采用 MIT License 开源许可证，详情请参考 [LICENSE](./LICENSE) 文件。

## ⭐ 支持我们

如果这个项目对你的学习或工作有帮助，欢迎点击仓库右上角的 **Star** 支持我们，你的支持是我们持续更新的最大动力！
