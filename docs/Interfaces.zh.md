# 接口（Interfaces）

MLIR 是一个通用且可扩展的框架，支持表示各类方言（Dialect）及其各自的属性（Attribute）、操作（Operation）、类型（Type）等元素。MLIR 方言能够表达语义各异、抽象层级不同的操作。但这也带来了一个问题：MLIR 的变换（Transformation）与分析（Analysis）要么需要掌握每一种操作的语义，要么只能采取过于保守的处理策略。若不加注意，代码中会为每种支持的操作类型都编写大量特例分支。为了解决这一问题，MLIR 提出了**接口（Interface）** 的概念。

[TOC]

## 设计动机（Motivation）

接口提供了一种与 IR 交互的通用方式。其核心目标是让变换与分析逻辑可以基于接口来编写，无需嵌入关于具体操作或方言的特定知识。这样一来，新增方言和操作可以与变换/分析的实现解耦，从而提升编译器的可扩展性。

### 方言接口（Dialect Interfaces）

方言接口适用于这样的场景：某个变换 Pass 或分析需要对可能来自不同方言的一组属性/操作/类型进行通用处理。这类接口通常覆盖整个方言的范围，且仅用于少数几个分析或变换。在这种情况下，为每个操作单独注册接口过于繁琐。接口并非操作的核心特性，而只是服务于特定的变换。内联（Inlining）就是这类接口的典型应用场景：内联通常需要查询方言内操作的高层信息（如开销模型、合法性），这些信息往往不针对某一个具体操作。

方言接口通过继承基于[奇异递归模板模式（CRTP）](https://en.wikipedia.org/wiki/Curiously_recurring_template_pattern)的基类 `DialectInterfaceBase::Base<>` 来定义。该基类提供了向方言注册接口所需的工具方法，方便后续查询使用。接口定义完成后，各方言可以结合自身的特定信息对接口进行重写。方言通过 `addInterfaces<>` 方法注册接口，这一机制与属性、操作、类型的注册方式类似。

```cpp
/// 定义内联接口基类，各方言可通过实现该接口接入内联器
class DialectInlinerInterface :
    public DialectInterface::Base<DialectInlinerInterface> {
public:
  /// 若源区域 'src' 可以内联到目标区域 'dest' 中则返回 true。
  /// 目标区域 'dest' 隶属于当前方言注册的某个操作。
  /// 'valueMapping' 包含源区域内所有值的重映射关系，
  /// 可用于查询哪些值会替换源区域的入口参数等。
  virtual bool isLegalToInline(Region *dest, Region *src,
                               IRMapping &valueMapping) const {
    return false;
  }
};

/// 重写内联接口，为 Affine 方言添加内联支持，启用仿射操作的内联
struct AffineInlinerInterface : public DialectInlinerInterface {
  /// 仿射结构有特定的内联约束
  bool isLegalToInline(Region *dest, Region *src,
                       IRMapping &valueMapping) const final {
    ...
  }
};

/// 向方言注册该接口
AffineDialect::AffineDialect(MLIRContext *context) ... {
  addInterfaces<AffineInlinerInterface>();
}
```

注册完成后，分析或变换逻辑可以直接从方言对象上查询接口，无需判断具体的方言子类：

```cpp
Dialect *dialect = ...;
if (DialectInlinerInterface *interface = dyn_cast<DialectInlinerInterface>(dialect)) {
  // 该方言提供了此接口的实现
  ...
}
```

#### 利用 ODS 框架（Utilizing the ODS framework）

注意：阅读本节前，建议先熟悉[操作定义规范（Operation Definition Specification）](DefiningDialects/Operations.md)文档中的相关概念。

MLIR 也支持直接在 **TableGen** 中定义方言接口，以此减少样板代码，让开发者可以声明式地定义高层接口结构。

例如，上述接口可以用 ODS 定义如下：

```tablegen
def DialectInlinerInterface : DialectInterface<"DialectInlinerInterface"> {
  let description = [{
     定义内联接口基类，各方言可通过实现该接口接入内联器。
  }];

  let methods = [
    InterfaceMethod<[{
        若源区域 'src' 可以内联到隶属于当前方言操作的目标区域 'dest' 中则返回 true。
        'valueMapping' 包含源区域内所有值的重映射关系，
        可用于查询哪些值会替换源区域的入口参数等。
      }],
      "bool", "isLegalToInline",
      (ins "Region *":$dest, "Region *":$src, "IRMapping &":$valueMapping),
      [{
        return false;
      }]
      >
  ];
}
```

`DialectInterfaces` 类由以下组件构成：

*   C++ 类名（通过模板参数传入）
    -   生成的 C++ 接口类的名称。
*   描述（`description`）
    -   接口的字符串描述，包括其不变量、使用示例等。
*   C++ 命名空间（`cppNamespace`）
    -   生成接口类所在的 C++ 命名空间。
*   方法（`methods`）
    -   由 IR 对象定义的接口钩子方法列表。
    -   方法的结构定义见[接口方法](#interface-methods)。

可通过以下命令生成头文件：

```bash
mlir-tblgen --gen-dialect-interface-decls DialectInterface.td
```

若在 CMake 中使用 ODS 框架生成方言接口声明，写法如下：

```cmake
set(LLVM_TARGET_DEFINITIONS DialectInlinerInterface.td)
mlir_tablegen(DialectInlinerInterface.h.inc -gen-dialect-interface-decls)
```

可以在 `mlir/include/mlir/Transforms` 目录下的 DialectInlinerInterface 实现及对应 `CMakeLists.txt` 中找到相关示例。

#### 方言接口集合（DialectInterfaceCollection）

框架还提供了 `DialectInterfaceCollection` 工具类。该类可以收集 `MLIRContext` 实例中所有注册了指定接口的方言，能够封装并优化方言接口的查找逻辑。

```cpp
class InlinerInterface : public
    DialectInterfaceCollection<DialectInlinerInterface> {
  /// 该类的钩子与 DialectInlinerInterface 的钩子一一对应，
  /// 默认实现会调用对应方言接口上的钩子方法。
  virtual bool isLegalToInline(Region *dest, Region *src,
                               IRMapping &valueMapping) const {
    auto *handler = getInterfaceFor(dest->getContainingOp());
    return handler ? handler->isLegalToInline(dest, src, valueMapping) : false;
  }
};

MLIRContext *ctx = ...;
InlinerInterface interface(ctx);
if(!interface.isLegalToInline(...))
   ...
```

### 属性/操作/类型接口（Attribute/Operation/Type Interfaces）

顾名思义，属性、操作、类型接口是注册在具体属性、操作、类型层级上的接口。这类接口通过定义一套必须实现的虚接口，为派生对象提供统一的访问方式。例如，很多分析和变换都需要推导操作的副作用，以优化性能并保证正确性。操作的副作用通常与具体操作的语义绑定，比如 `affine.load` 操作具有“读取”副作用（顾名思义）。

这类接口通过继承对应 IR 实体的 [CRTP](https://en.wikipedia.org/wiki/Curiously_recurring_template_pattern) 类来定义，分别为 `AttrInterface`、`OpInterface` 和 `TypeInterface`。这些类接收一个 `Traits` 类作为模板参数，`Traits` 类中定义了 `Concept` 和 `Model` 两个内部类，实现基于概念的多态机制：`Concept` 定义了一组虚方法，而针对具体实体类型模板化的 `Model` 类则重写这些虚方法。需要注意的是，这些类应当保持纯接口特性，不应包含非静态数据成员或其他可变数据。

要将接口附加到对象上，基接口类提供了一个 [`Trait`](Traits) 类，可以追加到该对象的特性（Trait）列表中。

```cpp
struct ExampleOpInterfaceTraits {
  /// 定义概念基类，指定需要实现的虚接口
  struct Concept {
    virtual ~Concept();

    /// 操作的非静态钩子示例
    virtual unsigned exampleInterfaceHook(Operation *op) const = 0;

    /// 操作的静态钩子示例。静态钩子不需要操作的具体实例。
    /// 由于钩子的实现仍然需要间接分发，它和非静态钩子一样是虚函数。
    virtual unsigned exampleStaticInterfaceHook() const = 0;
  };

  /// 定义模型类，针对指定操作类型特化概念
  template <typename ConcreteOp>
  struct Model : public Concept {
    /// 重写方法，分发到具体操作的实现
    unsigned exampleInterfaceHook(Operation *op) const final {
      return llvm::cast<ConcreteOp>(op).exampleInterfaceHook();
    }

    /// 重写静态方法，分发到具体操作类型的静态实现
    unsigned exampleStaticInterfaceHook() const final {
      return ConcreteOp::exampleStaticInterfaceHook();
    }
  };
};

/// 定义主接口类，供分析和变换逻辑使用
class ExampleOpInterface : public OpInterface<ExampleOpInterface,
                                              ExampleOpInterfaceTraits> {
public:
  /// 继承基类构造函数，以支持 LLVM 风格的类型转换
  using OpInterface<ExampleOpInterface, ExampleOpInterfaceTraits>::OpInterface;

  /// 接口方法分发到 'getImpl()'，该方法由基类 `OpInterface` 提供，
  /// 返回一个概念（Concept）实例。
  unsigned exampleInterfaceHook() const {
    return getImpl()->exampleInterfaceHook(getOperation());
  }
  unsigned exampleStaticInterfaceHook() const {
    return getImpl()->exampleStaticInterfaceHook(getOperation()->getName());
  }
};

```

接口定义完成后，只需将 `ExampleOpInterface::Trait` 特性加入操作的特性列表，即可完成注册。使用接口的方式与使用其他派生操作类型一致，即通过类型转换：

```cpp
/// 定义操作时，通过 `OpInterface<>` 基类提供的嵌套 `Trait` 类注册接口
class MyOp : public Op<MyOp, ExampleOpInterface::Trait> {
public:
  /// 派生操作上的接口方法实现
  unsigned exampleInterfaceHook() { return ...; }
  static unsigned exampleStaticInterfaceHook() { return ...; }
};

/// 之后可以查询某个操作（如 'MyOp'）是否实现了指定接口
Operation *op = ...;
if (ExampleOpInterface example = dyn_cast<ExampleOpInterface>(op))
  llvm::errs() << "hook returned = " << example.exampleInterfaceHook() << "\n";
```

#### 属性、操作与类型接口的外部模型（External Models）

有时我们希望在不修改 IR 对象定义的前提下，为其提供接口实现。这种机制尤其可以为内置类型等定义在其他方言中的属性、操作和类型实现接口。

实现方式是在基于概念的多态模型基础上，再派生两个类，扩展 `Concept`：

```cpp
struct ExampleTypeInterfaceTraits {
  struct Concept {
    virtual unsigned exampleInterfaceHook(Type type) const = 0;
    virtual unsigned exampleStaticInterfaceHook() const = 0;
  };

  template <typename ConcreteType>
  struct Model : public Concept { /*...*/ };

  /// 与 `Model` 不同，`FallbackModel` 会将类型对象透传给钩子，
  /// 即使方法没有定义在类本身中、无法通过 `this` 访问，也能在方法体中获取类型对象。
  /// ODS 会为所有接口自动生成该类。
  template <typename ConcreteType>
  struct FallbackModel : public Concept {
    unsigned exampleInterfaceHook(Type type) const override {
      getImpl()->exampleInterfaceHook(type);
    }
    unsigned exampleStaticInterfaceHook() const override {
      ConcreteType::exampleStaticInterfaceHook();
    }
  };

  /// `ExternalModel` 提供了接口方法默认实现的承载位置，
  /// 它将实现接口的模型类与被实现接口的类型类显式分离。
  /// 开发者可以利用 `cast<ConcreteType>` 泛化地定义默认实现；
  /// 若 `ConcreteType` 不满足默认实现所需的 API，自定义实现可以直接基于 `FallbackModel` 重写。
  /// 由于位于类模板中，它不会被实例化，也不会导致编译错误。
  /// ODS 会自动生成该类，并将方法的默认实现放入其中。
  template <typename ConcreteModel, typename ConcreteType>
  struct ExternalModel : public FallbackModel<ConcreteModel> {
    unsigned exampleInterfaceHook(Type type) const override {
      // 可在此处提供默认实现
      return cast<ConcreteType>(type).callSomeTypeSpecificMethod();
    }
  };
};
```

要为属性、操作和类型接口提供外部模型，只需继承 `FallbackModel` 或 `ExternalModel`，并在指定上下文中将模型类注册到对应类上。未注册的上下文无法看到该接口。

```cpp
/// 针对具体类的外部接口实现，无需修改类型类本身的定义
struct ExternalModelExample
    : public ExampleTypeInterface::ExternalModel<ExternalModelExample,
                                                 IntegerType> {
  static unsigned exampleStaticInterfaceHook() {
    // 在此提供实现
    return IntegerType::someStaticMethod();
  }

  // 无需定义 `exampleInterfaceHook`，因为 ExternalModel 中已有默认实现；
  // 如有需要也可以重写
}

int main() {
  MLIRContext context;
  /* ... */;

  // 使用前，在指定上下文中将接口模型附加到类型上。
  // 此时包含该类型的方言应当已加载。
  IntegerType::attachInterface<ExternalModelExample>(context);
}
```

注意：强烈建议仅在你“拥有”所应用的接口时使用该机制。否则可能出现方言所有者与接口所有者都不知道存在这份接口实现的情况，进而导致实现重复或行为不一致。

忘记注册外部模型可能导致难以排查的错误。可以使用 `declarePromisedInterface` 函数声明某个操作必须提供外部模型实现。

```cpp
  void MyDialect::initialize() {
    declarePromisedInterface<SomeInterface, SomeOp>();
     ...
  }
```

此时若在未注册外部模型的情况下尝试使用该接口（例如进行类型转换），会触发如下运行时错误：

```
LLVM ERROR: checking for an interface (`SomeInterface`) that was promised by dialect 'mydialect' but never implemented. This is generally an indication that the dialect extension implementing the interface was never registered.
```

如果你在使用 MLIR 提供的某个方言接口时遇到该错误，可以查找名为 `register<Dialect><Interface>ExternalModels(DialectRegistry &registry);` 的方法，通过 `git grep 'register.*SomeInterface.*Model' mlir` 命令可以快速定位。

#### 操作接口的方言回退机制（Dialect Fallback for OpInterface）

部分方言采用开放生态，不会注册所有可能的操作。在这种情况下，仍然可以为这些操作提供 `OpInterface` 的实现支持。当某个操作未注册，或未提供接口实现时，接口查询会回退到方言本身进行处理。

ODS 定义接口时会自动生成名为 `FallbackModel` 的第二类模型，用于这种场景。开发者可以为特定方言实现该模型：

```cpp
// `ExampleOpInterface` 的方言回退实现
struct FallbackExampleOpInterface
    : public ExampleOpInterface::FallbackModel<
          FallbackExampleOpInterface> {
  static bool classof(Operation *op) { return true; }

  unsigned exampleInterfaceHook(Operation *op) const;
  unsigned exampleStaticInterfaceHook() const;
};
```

方言可以实例化该实现，并重写 `getRegisteredInterfaceForOp` 方法，为指定操作返回对应接口：

```cpp
void *TestDialect::getRegisteredInterfaceForOp(TypeID typeID,
                                               StringAttr opName) {
  if (typeID == TypeID::get<ExampleOpInterface>()) {
    if (isSupported(opName))
      return fallbackExampleOpInterface;
    return nullptr;
  }
  return nullptr;
}
```

#### 利用 ODS 框架（Utilizing the ODS Framework）

如上所述，[接口](#attributeoperationtype-interfaces)让属性、操作和类型可以暴露方法调用，而调用者无需知道具体的派生类型。但这套基础设施的缺点是需要编写大量样板代码来串联各个组件。MLIR 提供了在 ODS 中声明式定义接口的机制，自动生成对应的 C++ 定义。

例如，使用 ODS 框架可以这样定义上述示例接口：

```tablegen
def ExampleOpInterface : OpInterface<"ExampleOpInterface"> {
  let description = [{
    这是一个接口定义示例。
  }];

  let methods = [
    InterfaceMethod<
      "操作的非静态钩子示例。",
      "unsigned", "exampleInterfaceHook"
    >,
    StaticInterfaceMethod<
      "操作的静态钩子示例。",
      "unsigned", "exampleStaticInterfaceHook"
    >,
  ];
}
```

定义 `AttrInterface`、`OpInterface` 或 `TypeInterface` 类后，框架会自动生成对应的 C++ 接口类。接口由以下组件构成：

*   C++ 类名（通过模板参数传入）
    -   C++ 接口类的名称。
*   接口基类（Interface Base Classes）
    -   接口类需要继承的一组接口。详见下文[接口继承](#interface-inheritance)。
*   描述（`description`）
    -   接口的字符串描述，包括其不变量、使用示例等。
*   C++ 命名空间（`cppNamespace`）
    -   生成接口类所在的 C++ 命名空间。
*   方法（`methods`）
    -   由 IR 对象定义的接口钩子方法列表。
    -   方法结构见下文说明。
*   额外类声明（可选：`extraClassDeclaration`）
    -   注入到接口类声明中的额外 C++ 代码。可用于定义面向用户的接口方法等，这些方法不需要挂钩到 IR 实体。
    -   这些声明**不会**隐式出现在接口方法的默认实现中，但静态声明可以通过全限定名访问。
*   额外共享类声明（可选：`extraSharedClassDeclaration`）
    -   同时注入到接口类和特性（Trait）类声明中的额外 C++ 代码。可用于定义同时暴露在接口和实现接口的派生实体（如属性、操作等）上的工具方法。
    -   在非静态方法中，可使用 `$_attr`/`$_op`/`$_type`（根据接口类型）指代 IR 实体实例。在接口声明中，实例类型为接口类；在特性声明中，实例类型为具体实体类（如 `IntegerAttr`、`FuncOp` 等）。
*   额外特性类声明（可选：`extraTraitClassDeclaration`）
    -   注入到接口特性声明中的额外 C++ 代码。
    -   支持与额外共享类声明相同的替换变量。

`OpInterface` 类还可包含以下额外组件：

*   验证器（`verify`）
    -   附加到该接口的操作所需执行的额外验证逻辑 C++ 代码块。
    -   代码块结构与 [`Trait::verifyTrait`](Traits) 方法一一对应。

##### 接口方法（Interface Methods）

接口支持两种方法类型：`InterfaceMethod` 和 `StaticInterfaceMethod`。二者核心组成相同，区别在于 `StaticInterfaceMethod` 对应派生 IR 对象上的静态方法。

接口方法由以下组件构成：

*   描述（Description）
    -   方法的字符串描述，包括其不变量、使用示例等。
*   返回类型（ReturnType）
    -   方法对应的 C++ 返回类型字符串。
*   方法名（MethodName）
    -   方法对应的 C++ 名称字符串。
*   参数（Arguments，可选）
    -   由字符串组成的 dag 结构，分别对应 C++ 类型和变量名。
*   方法体（MethodBody，可选）
    -   接口方法的可选显式实现。
    -   该实现位于 `Model` 特性类的方法中，而非附加在 IR 实体上的 `Trait` 类中。换言之，方法体仅对接口类可见，不影响派生 IR 实体本身。
    -   `ConcreteAttr`/`ConcreteOp`/`ConcreteType` 是隐式定义的类型名，指代当前处理的派生 IR 实体的类型。
    -   非静态方法中，可使用 `$_op` 和 `$_self` 指代派生 IR 实体的实例。
*   默认实现（DefaultImplementation，可选）
    -   接口方法的可选显式默认实现。
    -   该实现位于附加在 IR 实体上的 `Trait` 类中，不直接影响任何接口类。因此，该方法与其他 [`Trait`](Traits) 方法具有相同的特性。
    -   `ConcreteAttr`/`ConcreteOp`/`ConcreteType` 是隐式定义的类型名，指代当前处理的派生 IR 实体的类型。
    -   可通过限定名引用接口类的静态字段，例如 `TestOpInterface::staticMethod()`。

ODS 还支持：当操作通过 `DeclareOpInterfaceMethods` 指定接口时，自动生成操作的接口方法声明（示例见下文）。

示例：

```tablegen
def MyInterface : OpInterface<"MyInterface"> {
  let description = [{
    这是该接口的描述，提供接口语义及编译器使用方式的具体说明。
  }];

  let methods = [
    InterfaceMethod<[{
      无参数、无返回值的简单非静态接口方法。
      所有实现该接口的操作都必须实现此方法。
      对应实现接口的操作大致如下：

      ```cpp
      class ConcreteOp ... {
      public:
        void nonStaticMethod();
      };
      ```
    }], "void", "nonStaticMethod"
    >,

    InterfaceMethod<[{
      带有非空返回值和一个名为 `i` 的 unsigned 类型参数的非静态接口方法。
      所有实现该接口的操作都必须实现此方法。
      对应实现接口的操作大致如下：

      ```cpp
      class ConcreteOp ... {
      public:
        Value nonStaticMethod(unsigned i);
      };
      ```
    }], "Value", "nonStaticMethodWithParams", (ins "unsigned":$i)
    >,

    StaticInterfaceMethod<[{
      无参数、无返回值的静态接口方法。
      所有实现该接口的操作都必须实现此方法。
      对应实现接口的操作大致如下：

      ```cpp
      class ConcreteOp ... {
      public:
        static void staticMethod();
      };
      ```
    }], "void", "staticMethod"
    >,

    StaticInterfaceMethod<[{
      带有显式方法体实现的静态接口方法。
      由于已提供显式实现，实现该接口的操作无需再定义此方法。
      方法仅利用操作已有的特性，此处为其 `build` 方法。
      对应接口 `Model` 类中的实现大致如下：

      ```cpp
      struct InterfaceTraits {
        /// ... 此处省略 `Concept` 类 ...

        template <typename ConcreteOp>
        struct Model : public Concept {
          Operation *create(OpBuilder &builder, Location loc) const override {
            return ConcreteOp::create(builder, loc);
          }
        }
      }
      ```

      注意：实现带该方法的接口时，操作本身无需做任何修改。
    }],
      "Operation *", "create", (ins "OpBuilder &":$builder, "Location":$loc),
      /*methodBody=*/[{
        return ConcreteOp::create(builder, loc);
    }]>,

    InterfaceMethod<[{
      带有显式方法体实现的非静态方法。
      由于已提供显式实现，实现该接口的操作无需再定义此方法。
      方法仅利用操作已有的特性，此处为其输入输出数量。
      对应接口 `Model` 类中的实现大致如下：

      ```cpp
      struct InterfaceTraits {
        /// ... 此处省略 `Concept` 类 ...

        template <typename ConcreteOp>
        struct Model : public Concept {
          unsigned getNumInputsAndOutputs(Operation *opaqueOp) const override {
            ConcreteOp op = cast<ConcreteOp>(opaqueOp);
            return op.getNumInputs() + op.getNumOutputs();
          }
        }
      }
      ```

      注意：实现带该接口的操作时，操作本身无需做任何修改。
    }],
      "unsigned", "getNumInputsAndOutputs", (ins), /*methodBody=*/[{
        return $_op.getNumInputs() + $_op.getNumOutputs();
    }]>,

    InterfaceMethod<[{
      带有默认方法体实现的非静态方法。
      此处定义的实现会被注入到每一个实现该接口的操作的特性类中。
      它不会影响生成的 `Concept` 和 `Model` 类。
      对应接口 `Trait` 类中的实现大致如下：

      ```cpp
      template <typename ConcreteOp>
      class MyTrait : public OpTrait::TraitBase<ConcreteType, MyTrait> {
      public:
        bool isSafeToTransform() {
          ConcreteOp op = cast<ConcreteOp>(this->getOperation());
          return op.getProperties().hasFlag;
        }
      };
      ```

      如[特性（Trait）](Traits)中所述，由于实现接口的操作都会继承接口特性，
      接口上的方法会被派生操作继承。这样就可以向每个实现接口的操作注入默认方法实现，
      而无需修改接口类本身。如果操作想要重写默认实现，只需自行定义该方法，
      派生的实现会被接口类透明地拾取。

      ```cpp
      class ConcreteOp ... {
      public:
        bool isSafeToTransform() {
          // 可以在此重写特性提供的钩子默认实现
        }
      };
      ```
    }],
      "bool", "isSafeToTransform", (ins), /*methodBody=*/[{}],
      /*defaultImplementation=*/[{
        return $_op.getProperties().hasFlag;
    }]>,
  ];
}

// 操作接口可以可选地包裹在 `DeclareOpInterfaceMethods` 中，
// 这样会自动生成 `foo`、`bar`、`fooStatic` 等成员的声明。
// 带有方法体的方法不会在操作声明中生成声明，而是直接由操作接口特性处理。
def OpWithInferTypeInterfaceOp : Op<...
    [DeclareOpInterfaceMethods<MyInterface>]> { ... }

// 带有默认实现的方法不会生成声明。
// 如果操作希望重写默认行为，可以显式指定想要重写的方法，
// 这会强制为这些方法生成声明。
def OpWithOverrideInferTypeInterfaceOp : Op<...
    [DeclareOpInterfaceMethods<MyInterface, ["getNumWithDefault"]>]> { ... }
```

##### 接口继承（Interface Inheritance）

接口支持有限形式的继承，可以基于已有接口进行扩展，类似 C++ 等编程语言中的类继承。这让接口的构建更具模块化，避免了大量显式类型转换。要启用继承，只需在接口定义中指定所需的基类集合即可。例如：

```tablegen
def MyBaseInterface : OpInterface<"MyBaseInterface"> {
  ...
}

def MyInterface : OpInterface<"MyInterface", [MyBaseInterface]> {
  ...
}
```

这样 `MyInterface` 会继承 `MyBaseInterface` 的各类组件，主要是接口方法和额外类声明。由于这些继承的组件是不透明的 C++ 代码片段，框架无法对名称做隔离处理。因此需要确保继承的组件不会产生命名冲突，否则会在接口生成时报错。

`MyInterface` 也会隐式继承 `MyBaseInterface` 上定义的所有基类。但需要注意：对于任意一个属性、操作或类型，每个接口始终只有一个实例。继承的接口方法会直接转发给基接口的实现，整体机制更简洁，也避免了“菱形继承”的潜在问题。可以将属性/操作/类型上的接口看作一个集合，每个接口（包括基接口）在集合中唯一，并可在其他地方被引用。

当向属性、操作或类型添加一个带继承的接口时，所有基接口也会被隐式添加。用户也可以手动指定基接口，例如配合 `Declare<Attr|Op|Type>InterfaceMethods` 辅助类使用。

若接口定义如下：

```tablegen
def MyBaseInterface : OpInterface<"MyBaseInterface"> {
  ...
}

def MyOtherBaseInterface : OpInterface<MyOtherBaseInterface, [MyBaseInterface]> {
  ...
}

def MyInterface : OpInterface<"MyInterface", [MyBaseInterface, MyOtherBaseInterface]> {
  ...
}
```

那么附加了 `MyInterface` 的操作，会拥有以下接口：

* MyBaseInterface、MyOtherBaseInterface、MyInterface

`MyInterface` 和 `MyOtherBaseInterface` 中来自 `MyBaseInterface` 的方法，都会转发到该操作唯一的基接口实现。

##### 代码生成（Generation）

接口定义完成后，可以使用 mlir-tblgen 的 `--gen-<attr|op|type>-interface-decls` 和 `--gen-<attr|op|type>-interface-defs` 选项生成对应的 C++ 头文件和源文件。注意：生成接口时，mlir-tblgen 仅会生成顶层输入 `.td` 文件中定义的接口，也就是说，被包含的头文件中定义的接口不会参与生成。

注意：已有的 C++ 定义的操作接口，可以通过 `OpInterfaceTrait` 类在 ODS 框架中访问。

#### 操作接口一览（Operation Interface List）

MLIR 内置了一系列标准接口，提供跨多种操作通用的能力。以下是部分可直接被任意方言使用的核心接口。每个接口小节的标题格式为：

*   `接口类名`
    -   （`C++ 类名` -- `ODS 类名`（如适用））

##### 调用接口（CallInterfaces）
*   `CallOpInterface` —— 用于表示“调用”类操作
    -   `CallInterfaceCallable getCallableForCallee()`
    -   `void setCalleeFromCallable(CallInterfaceCallable)`
    -   `ArrayAttr getArgAttrsAttr()`
    -   `ArrayAttr getResAttrsAttr()`
    -   `void setArgAttrsAttr(ArrayAttr)`
    -   `void setResAttrsAttr(ArrayAttr)`
    -   `Attribute removeArgAttrsAttr()`
    -   `Attribute removeResAttrsAttr()`
*   `CallableOpInterface` —— 用于表示被调用的目标对象
    -   `Region * getCallableRegion()`
    -   `ArrayRef<Type> getArgumentTypes()`
    -   `ArrayRef<Type> getResultTypes()`
    -   `ArrayAttr getArgAttrsAttr()`
    -   `ArrayAttr getResAttrsAttr()`
    -   `void setArgAttrsAttr(ArrayAttr)`
    -   `void setResAttrsAttr(ArrayAttr)`
    -   `Attribute removeArgAttrsAttr()`
    -   `Attribute removeResAttrsAttr()`

##### 区域类型接口（RegionKindInterfaces）

*   `RegionKindInterface` —— 用于描述区域的抽象语义
    -   `RegionKind getRegionKind(unsigned index)` —— 返回操作中指定索引区域的类型
        -   RegionKind::Graph —— 图区域，无控制流语义
        -   RegionKind::SSACFG —— [SSA 风格控制流](LangRef.md/#control-flow-and-ssacfg-regions)区域，包含基本块与可达性分析
    -   `hasSSADominance(unsigned index)` —— 若指定索引的区域要求支配性则返回 true

##### 符号接口（SymbolInterfaces）

*   `SymbolOpInterface` —— 用于表示[符号（Symbol）](SymbolsAndSymbolTables.md/#symbol)操作，这类操作直接位于定义了[符号表（SymbolTable）](SymbolsAndSymbolTables.md/#symbol-table)的区域内

*   `SymbolUserOpInterface` —— 用于表示引用[符号（Symbol）](SymbolsAndSymbolTables.md/#symbol)操作的操作。该接口支持对符号使用进行安全高效的验证，并提供额外功能。