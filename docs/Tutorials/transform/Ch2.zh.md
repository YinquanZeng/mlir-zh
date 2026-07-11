# 第2章：添加一个简单的新变换操作

## 添加新变换的准备工作

在定义新的变换操作之前，我们需要确定其实现的存放位置。尽管MLIR鼓励向上游贡献代码，但直接修改Transform方言（Transform dialect）主干并非总是可行，也并非总是合理——例如，当该变换仅针对某个未合入主线的外部分支（out-of-tree）方言，且该方言本身不在上游代码库中时，就不适合修改主干代码。

Transform方言采用**方言扩展（dialect extension）** 机制，支持在不修改方言本身的前提下注入额外操作。方言扩展会注册到MLIR上下文（context）中，并在方言加载时一并加载。扩展的定义方式十分简洁：

```cpp
// 位于 MyExtension.cpp 中
#include "mlir/Dialect/Transform/IR/TransformDialect.h"

// 定义一个新的Transform方言扩展。此处使用CRTP惯用法来标识扩展类型。
class MyExtension : public ::mlir::transform::TransformDialectExtension<MyExtension> {
public:
  // 扩展必须继承基类的构造函数。
  using Base::Base;

  // 该函数用于初始化扩展，作用类似方言定义中的 `initialize` 方法。
  // 在此处列出所有自定义操作与依赖的方言。
  void init();
};

void MyExtension::init() {
  // 与方言类似，扩展可以声明依赖的方言。
  // 被依赖的方言会随扩展一同加载，也即随Transform方言一同加载。
  // 仅将变换操作的属性、类型所属的方言声明为依赖方言。
  // **不要**将变换过程中生成的操作所属的方言声明为依赖方言。
  //
  // declareDependentDialect<MyDialect>();

  // 执行变换时，可能会生成原本未加载方言中的新操作。
  // 通常情况下，Pass需要声明自身依赖这些包含新操作的方言。
  // 为了与扩展自身依赖的方言区分开，Transform方言将方言分为两类：
  //   - 依赖方言（dependent dialects）：变换操作自身实现所依赖的方言
  //   - 生成方言（generated dialects）：包含变换执行后可能产生的实体（属性、操作、类型）的方言，
  //     即便原始负载IR中不存在这些实体，变换也可能生成它们。
  // 本章后续会添加生成函数调用与结构化控制流操作的变换，
  // 因此我们将对应方言声明为生成方言。
  declareGeneratedDialect<::mlir::scf::SCFDialect>();
  declareGeneratedDialect<::mlir::func::FuncDialect>();

  // 最后，向方言注册新增的变换操作。
  registerTransformOps<
    // TODO: 在此列出操作类
  >();
}
```

操作本身可以通过ODS（操作定义规范）定义，定义方式与方言中的普通操作完全一致。

```tablegen
// 位于 MyExtension.td 中
#ifndef MY_EXTENSION
#define MY_EXTENSION

include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def MyOp : Op<Transform_Dialect, "transform.my.op", [
    // TODO: 在此填写接口与特质
   ]> {
  let summary = "my transform op";
  // TODO: 定义操作的属性
}

#endif // MY_EXTENSION
```

与方言开发类似，我们必须使用TableGen生成这些操作的头文件与实现代码。可以通过如下方式配置CMake来自动完成生成：

```sh
# 位于 MyExtension.td 同级目录的 CMakeLists.txt 中

# 指定 TableGen 的输入文件为 MyExtension.td
set(LLVM_TARGET_DEFINITIONS MyExtension.td)

# 让 TableGen 根据 ODS 生成操作的声明与实现代码
mlir_tablegen(MyExtension.h.inc -gen-op-decls)
mlir_tablegen(MyExtension.cpp.inc -gen-op-defs)

# 定义一个CMake目标作为依赖，确保编译前完成代码生成
add_public_tablegen_target(MyExtensionIncGen)

# 不要忘记生成文档，执行后会在 Dialects 目录下生成 MyExtension.md
add_mlir_doc(MyExtension MyExtension Dialects/ -gen-op-doc)
```

```sh
# 位于 MyExtension.cpp 同级目录的 CMakeLists.txt 中
add_mlir_library(
  # 库名称为 MyExtension
  MyExtension

  # 编译所需的源文件
  MyExtension.cpp

  # 确保编译前完成ODS声明与实现代码的生成
  DEPENDS
  MyExtensionIncGen

  # 链接Transform方言以及所有生成方言的依赖库
  LINK_LIBS PUBLIC
  MLIRTransformDialect
  MLIRFuncDialect
  MLIRSCFDialect
)
```

上述配置会生成 `MyExtension.h.inc` 和 `MyExtension.cpp.inc` 两个文件，它们需要分别被包含到变换操作的声明文件与实现文件中。

```cpp
// 位于 MyExtension.h 中
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"

#define GET_OP_CLASSES
#include "MyExtension.h.inc"
```

```cpp
// 位于 MyExtension.cpp 中

#include "MyExtension.h"

#define GET_OP_CLASSES
#include "MyExtension.cpp.inc"

// …
void MyExtension::init() {
  // …

  // 最后，向方言注册所有新增的变换操作。
  // 列出所有由ODS生成的操作。该调用会执行额外检查，
  // 验证操作是否实现了方言解释器所需的变换接口与内存效应接口，
  // 未实现则会触发断言。
  registerTransformOps<
#define GET_OP_LIST
#include "MyExtension.cpp.inc"
  >();
}
```

## 定义变换操作

完成准备工作后，我们就可以定义用于改写函数调用的新变换操作了。这一过程与定义方言中的普通操作完全相同。需要注意的是，Transform方言要求操作必须实现 `TransformOpInterface` 与 `MemoryEffectsOpInterface` 接口，分别用于定义变换执行逻辑、标识操作数是被消费还是仅被读取。我们可以按如下形式定义操作：

```tablegen
// 位于 MyExtension.td 中

// 定义新操作。按照惯例，操作名前加上扩展的前缀 "my."。
// 完整的操作名还会自动加上 "transform." 前缀。
def ChangeCallTargetOp : Op<Transform_Dialect, "my.change_call_target",
    // 声明操作实现了必需的 TransformOpInterface 与 MemoryEffectsOpInterface 接口
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  // 提供操作的简短说明与详细描述。
  // 建议在详细描述中说明操作对操作数的影响，以及对各类失败场景的处理方式。
  let summary = "将调用操作的被调用方替换为指定目标";
  let description = [{
    对与句柄绑定的每一个 `func.call` 负载操作，将其被调用方替换为
    本操作属性中指定的符号名称。

    若与操作数绑定的负载操作不是 `func.call`，则产生可静默失败（silenceable failure）。
    本操作仅读取操作数，不会消费句柄。
  }];

  // 操作参数包括：指向负载操作的句柄，以及指定新被调用方的属性。
  // 句柄必须实现 TransformHandleTypeInterface 接口。
  // 此处使用字符串属性，因为符号可能不存在于变换IR中，否则验证会报错。
  let arguments = (ins
    TransformHandleTypeInterface:$call,
    StrAttr:$new_target);

  // 本变换不产生新的负载句柄，因此结果为空。
  let results = (outs);

  // 定义易读的语法格式
  let assemblyFormat = "$call `,` $new_target attr-dict `:` type($call)";
}
```

要完成变换操作的定义，我们还需要实现接口方法。`TransformOpInterface` 目前仅要求实现一个 `apply` 方法，用于执行实际的变换逻辑。最佳实践是：将方法主体限制在Transform方言结构的处理上，把实际的IR修改逻辑抽离为独立函数，方便代码其他位置复用。与重写模式（rewrite pattern）类似，所有IR修改都必须通过传入的重写器（rewriter）完成。

```cpp
// 位于 MyExtension.cpp 中

// Transform方言操作的实现。
// 该方法返回三态结果，取值包括：
// - success：变换执行成功
// - definite failure（确定性失败）：变换失败，且后续变换无法继续或不建议继续，
//   通常意味着负载IR已被修改至无效状态；要求返回确定性错误前必须先输出诊断信息
// - silenceable failure（可静默失败）：变换失败，但后续变换仍可执行，
//   通常是变换的前置条件不满足，且负载IR未被修改。可静默失败会附带诊断信息，
//   可按需输出给用户。
::mlir::DiagnosedSilenceableFailure mlir::transform::ChangeCallTargetOp::apply(
    // 修改IR时必须使用的重写器
    ::mlir::transform::TransformRewriter &rewriter,
    // 变换结果列表，用于绑定本操作输出值对应的负载IR实体。
    // 本例中操作无输出，因此该列表可保持为空。
    ::mlir::transform::TransformResults &results,
    // 变换执行状态。可通过该对象查询变换IR值与负载IR实体的当前绑定关系，
    // 也可存储用户自定义的状态数据。
    ::mlir::transform::TransformState &state) {

  // 首先，获取与输入操作数句柄绑定的所有负载操作
  auto payload = state.getPayloadOps(getCall());

  // 遍历所有负载操作，执行实际的IR修改逻辑，同时检查前置条件。
  for (Operation *payloadOp : payload) {
    auto call = dyn_cast<::mlir::func::CallOp>(payloadOp);
    if (!call) {
      DiagnosedSilenceableFailure diag = emitSilenceableError()
          << "仅适用于 func.call 负载操作";
      diag.attachNote(payloadOp->getLoc()) << "出错的负载操作位置";
      return diag;
    }

    updateCallee(call, getNewTarget());
  }

  // 全部执行成功，返回成功状态
  return DiagnosedSilenceableFailure::success();
}
```

`MemoryEffectsOpInterface` 的实现必须指明操作对其操作数的影响（消费或只读），以及对负载IR的影响（修改或只读）。Transform方言的验证器会检查副作用声明是否完整，Debug构建下若缺失则会触发断言。

```cpp
// 位于 MyExtension.cpp 中

void ChangeCallTargetOp::getEffects(
    ::llvm::SmallVectorImpl<::mlir::MemoryEffects::EffectInstance> &effects) {
  // 声明 `call` 句柄仅被读取：因为关联的操作不会被删除，只是原地修改，
  // 句柄指向的引用仍然有效。
  onlyReadsHandle(getCall(), effects);

  // 声明本操作会修改负载IR
  modifiesPayload(effects);
}
```

## 注册与使用

完成以上内容，变换操作的定义就全部完成了。最后一步是提供扩展的注册入口函数，以便在项目的 `main` 函数中调用。

```cpp
// 位于 TransformDialect.cpp 中（不要忘记在 TransformDialect.h 中添加声明）；

void registerMyExtension(::mlir::DialectRegistry &registry) {
  registry.addExtensions<MyExtension>();
}
```

注册扩展后，我们就可以在Transform方言解释器中使用这个新操作了。上游提供的测试Pass可以直接复用。对应的示例代码位于 `mlir/test/Examples/transform/Ch2/sequence.mlir`，其中包含了 `microkernel` 的实现逻辑。

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %arg0: !transform.any_op,
      %arg1: !transform.op<"linalg.matmul">,
      %arg2: !transform.op<"linalg.elementwise">) {
    // 由于 %arg2 句柄绑定了两个逐元素操作，
    // 我们需要将它拆分为两个句柄，以便只针对第二个逐元素操作做变换。
    %add, %max = transform.split_handle %arg2
        : (!transform.op<"linalg.elementwise">)
        -> (!transform.any_op, !transform.any_op)

    // 实际的分块（tiling）变换以属性形式接收分块尺寸，
    // 并输出一个指向分块后生成循环的句柄。
    %tiled, %loop = transform.structured.tile_using_forall %max
                    tile_sizes [8, 32]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 接下来可以将其他操作融合（fuse）进循环中。此处我们逐个完成融合。
    // 融合要求被融合的操作定义了循环内部使用的值，因此融合的顺序很重要。
    // 也可以使用 `transform.merge_handles` 将所有操作打包为一个句柄，
    // 再传给 `fuse_into_containing_op`，它会自动处理融合顺序。
    %add_fused, %loop2 = transform.structured.fuse_into_containing_op %add into %loop
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    %matmul_fused, %loop3 = transform.structured.fuse_into_containing_op %arg1
                    into %loop2
        : (!transform.op<"linalg.matmul">, !transform.any_op)
       -> (!transform.any_op, !transform.any_op)

    // 再次分块以得到目标尺寸。注意这次分块针对的是 "add" 操作，
    // 并将matmul融合进新循环，但不会影响 "max" 操作。
    // 这体现了Transform方言的精准靶向能力——否则很难区分同类型的 "add" 与 "max" 操作。
    %tiled_second, %loop_second = transform.structured.tile_using_forall %add_fused
                        tile_sizes [4, 4]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %matmul_fused_2, %loop_second_2 = transform.structured.fuse_into_containing_op %matmul_fused
                      into %loop_second
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 由于函数外提（outline）目前仅支持带区域的操作（比如循环），
    // 我们先以尺寸1做一次分块，生成最外层循环作为外提的目标。
    %_0, %loop_third = transform.structured.tile_using_forall %tiled_second tile_sizes [1]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %_1, %outline_target = transform.structured.fuse_into_containing_op %matmul_fused_2 into %loop_third
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    %func, %call = transform.loop.outline %outline_target
                   {func_name = "outlined"}
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)

    // 改写调用目标
    transform.my.change_call_target %call, "microkernel" : !transform.any_op

    transform.yield
  }
}
```

## 附录：自动生成的文档

[include "Tutorials/transform/MyExtensionCh2.md"]