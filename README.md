# mini-vllm

vLLM 与 vLLM-Ascend 的缩小版教学实现。两个目录并排放在这里：

| 目录 | 讲什么 | 入口 |
| --- | --- | --- |
| `mini-vllm/` | Core 引擎链：从命令行到引擎、KV 四组的诞生、worker 施工、HiSparse 登场、每步循环、decode 读路径 | [mini-vllm/README.md](mini-vllm/README.md) |
| `mini-vllm-ascend/` | 插件侧纵深：插件卡注册、indexer 选 top-k、绑定期施工、resolver 三级查找、SFA 注意力、host 池 | [mini-vllm-ascend/README.md](mini-vllm-ascend/README.md) |

**这是什么**：类名、函数名、属性名与真实仓一致，逻辑大幅简化。**不能运行**，用来呈现各模块的功能、归属关系和调用链。顺着调用链读，等于跟着一个请求走完一生。

**基准版本**：vLLM `v0.34.0`；vLLM-Ascend 的 `hisparse-fused-lim-copy-sfa-fix` 分支（含 PR #20926 及后续演进）。每个文件头部标注它对应的真实文件路径。

**怎么读**：先看 `mini-vllm/README.md` 的“怎么读”，再进 `mini-vllm-ascend/README.md`。两份 README 各有“文件与真实仓的映射表”和推荐阅读顺序。跨文件的交接写成真实的 import 加调用，点符号就能跳到下一环。
