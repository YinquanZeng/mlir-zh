# 设计依据
本节收录一系列文档，阐述 MLIR 部分设计方案背后的设计动机与理论依据。

[MLIR：在机器学习框架中分阶段落地图算法](../Rationale/MLIRForGraphAlgorithms.zh.md)
：探讨如何分阶段引入 MLIR，且每个阶段均可获得实际收益；反驳“必须完整迁移至 MLIR 才能享受其优势”的观点。

[MLIR 整体设计依据](../Rationale/Rationale.zh.md)
：介绍 MLIR 的诞生初衷，记录 MLIR 各类核心特性的设计研讨过程与最终决策。

[通用有向无环图（DAG）重写基础设施设计依据](../Rationale/RationaleGenericDAGRewriter.zh.md)
：详细说明 MLIR 通用 DAG 互转重写基础设施的设计考量。

[Linalg 方言设计依据：适配编译器的自定义算子方案](../Rationale/RationaleLinalgDialect.zh.md)
：梳理支撑当前 Linalg 实现的核心设计原则，以及开发过程中积累的经验教训。

[MLIR：采用简化多面体表示形式的设计思路](../Rationale/RationaleSimplifiedPolyhedralForm.zh.md)
：一份早期设计提案，对比分析在 MLIR 中采用简化多面体表示、而非传统多面体调度列表形式实现多面体编译技术的取舍。

[MLIR 核心 IR 类型中 const 关键字的使用规范](../Rationale/UsageOfConst.zh.md)
：阐述 MLIR 核心 IR 数据类型完全不使用 `const` 修饰的设计理由。