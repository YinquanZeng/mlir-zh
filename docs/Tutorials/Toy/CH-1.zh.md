# 第 1 章：Toy 语言与抽象语法树（AST）

[TOC]

## 语言介绍

本教程将围绕一门名为 **Toy** 的示例语言展开讲解（命名总是件难事……）。Toy 是一门**基于张量（tensor）** 的语言，支持函数定义、数学运算与结果打印。

为了简化实现，本教程的代码生成仅支持**秩（rank）** 不超过 2 的张量，且 Toy 中唯一的数据类型是 64 位浮点数（对应 C 语言中的 `double`）。因此，所有值均隐式为双精度类型，**值（Value）不可变**（即每次运算都会返回新分配的值），内存释放由系统自动管理。空谈概念不如看一个示例，能帮你更快理解这门语言：

```toy
def main() {
  # 定义形状为 <2, 3> 的变量 `a`，使用字面值初始化
  # 形状可从给定的字面值中自动推导
  var a = [[1, 2, 3], [4, 5, 6]];

  # b 与 a 完全等价，张量字面值会被隐式变形（reshape）
  # 定义新变量是张量变形的方式（需保证元素总数一致）
  var b<2, 3> = [1, 2, 3, 4, 5, 6];

  # transpose() 和 print() 是仅有的两个内置函数
  # 下面的代码会先对 a 和 b 分别转置，再进行逐元素相乘，最后打印结果
  print(transpose(a) * transpose(b));
}
```

类型检查通过**类型推导（type inference）** 静态完成；语言仅在需要指定张量形状时，才要求显式声明类型。函数是**泛型（generic）** 的：函数参数为无秩（unranked）张量——换言之，我们知道它们是张量，但不知道具体维度。函数会在调用点根据每一组新的参数签名进行**特化（specialize）**。我们给前面的例子加上一个用户自定义函数，来具体说明：

```toy
# 用户自定义的泛型函数，接收形状未知的参数
def multiply_transpose(a, b) {
  return transpose(a) * transpose(b);
}

def main() {
  # 定义形状为 <2, 3> 的变量 `a`，使用字面值初始化
  var a = [[1, 2, 3], [4, 5, 6]];
  var b<2, 3> = [1, 2, 3, 4, 5, 6];

  # 本次调用会使用 <2, 3> 的参数形状特化 multiply_transpose
  # 并在初始化变量 c 时推导出返回值形状为 <3, 2>
  var c = multiply_transpose(a, b);

  # 第二次以 <2, 3> 调用 multiply_transpose 时
  # 会复用之前特化并推导好的版本，直接返回 <3, 2> 的结果
  var d = multiply_transpose(b, a);

  # 若传入 <3, 2>（而非 <2, 3>）的新形状调用函数
  # 会触发 multiply_transpose 的另一次特化
  var e = multiply_transpose(c, d);

  # 最后，若传入形状不匹配的参数（<2, 3> 和 <3, 2>）
  # 调用 multiply_transpose 会触发形状推导错误
  var f = multiply_transpose(a, c);
}
```

## 抽象语法树（AST）

上述代码对应的 AST 结构非常直观，以下是 AST 的打印结果：

```
Module:
  Function 
    Proto 'multiply_transpose' @test/Examples/Toy/Ch1/ast.toy:4:1
    Params: [a, b]
    Block {
      Return
        BinOp: * @test/Examples/Toy/Ch1/ast.toy:5:25
          Call 'transpose' [ @test/Examples/Toy/Ch1/ast.toy:5:10
            var: a @test/Examples/Toy/Ch1/ast.toy:5:20
          ]
          Call 'transpose' [ @test/Examples/Toy/Ch1/ast.toy:5:25
            var: b @test/Examples/Toy/Ch1/ast.toy:5:35
          ]
    } // Block
  Function 
    Proto 'main' @test/Examples/Toy/Ch1/ast.toy:8:1
    Params: []
    Block {
      VarDecl a<> @test/Examples/Toy/Ch1/ast.toy:11:3
        Literal: <2, 3>[ <3>[ 1.000000e+00, 2.000000e+00, 3.000000e+00], <3>[ 4.000000e+00, 5.000000e+00, 6.000000e+00]] @test/Examples/Toy/Ch1/ast.toy:11:11
      VarDecl b<2, 3> @test/Examples/Toy/Ch1/ast.toy:15:3
        Literal: <6>[ 1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00] @test/Examples/Toy/Ch1/ast.toy:15:17
      VarDecl c<> @test/Examples/Toy/Ch1/ast.toy:19:3
        Call 'multiply_transpose' [ @test/Examples/Toy/Ch1/ast.toy:19:11
          var: a @test/Examples/Toy/Ch1/ast.toy:19:30
          var: b @test/Examples/Toy/Ch1/ast.toy:19:33
        ]
      VarDecl d<> @test/Examples/Toy/Ch1/ast.toy:22:3
        Call 'multiply_transpose' [ @test/Examples/Toy/Ch1/ast.toy:22:11
          var: b @test/Examples/Toy/Ch1/ast.toy:22:30
          var: a @test/Examples/Toy/Ch1/ast.toy:22:33
        ]
      VarDecl e<> @test/Examples/Toy/Ch1/ast.toy:25:3
        Call 'multiply_transpose' [ @test/Examples/Toy/Ch1/ast.toy:25:11
          var: c @test/Examples/Toy/Ch1/ast.toy:25:30
          var: d @test/Examples/Toy/Ch1/ast.toy:25:33
        ]
      VarDecl f<> @test/Examples/Toy/Ch1/ast.toy:28:3
        Call 'multiply_transpose' [ @test/Examples/Toy/Ch1/ast.toy:28:11
          var: a @test/Examples/Toy/Ch1/ast.toy:28:30
          var: c @test/Examples/Toy/Ch1/ast.toy:28:33
        ]
    } // Block
```

你可以在 `examples/toy/Ch1/` 目录下复现该结果并自行调试示例，执行命令：
`path/to/BUILD/bin/toyc-ch1 test/Examples/Toy/Ch1/ast.toy -emit=ast`

词法分析器（Lexer）的实现非常简单，全部代码集中在单个头文件中：`examples/toy/Ch1/include/toy/Lexer.h`。解析器（Parser）位于 `examples/toy/Ch1/include/toy/Parser.h`，采用**递归下降解析器（recursive descent parser）**实现。如果你对这类词法/语法分析器不熟悉，其实现逻辑与 [Kaleidoscope 教程](https://llvm.org/docs/tutorial/MyFirstLanguageFrontend/LangImpl02.html)前两章介绍的 LLVM Kaleidoscope 对应部分高度相似。

[下一章](Ch-2.md) 将演示如何将该 AST 转换为 MLIR。