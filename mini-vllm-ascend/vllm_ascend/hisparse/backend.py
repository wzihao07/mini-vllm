'''对应真实文件：vllm_ascend/hisparse/backend.py（273 行）'''
"""插件卡：子类化 Core 的 HiSparseBackend，提供 NPU 侧实现集。

Core 只认接口（check_available / create_cache_ops / validate_kv_cache_config…），
本文件全部覆写——这就是"插件换零件"的落点。模块级工厂函数
（prepare_hisparse_workspaces / _allocate_resolver_workspace）不进类，
因为它们的调用方是 NPUWorker.determine_available_memory（worker.py:748），
在 backend 实例化之前就要跑。
"""

from vllm.v1.hisparse.backend import HiSparseBackend


def _allocate_resolver_workspace(runtime):
    '''真实 :36：组级 scratch 工厂。四个尺寸全来自 runtime：
    max_rows=max_swap_rows（并发搬运上界）/ hot_size=region_stride（热区行数）/
    max_union_rows / max_topk（indexer 的 shared_topk.device_topk_rows.shape[1]）
    ★ b6201d73f 定尺寸口径的落点'''
    from vllm_ascend.hisparse.cache_ops import ResolverWorkspace

    return ResolverWorkspace(
        max_rows=runtime.max_swap_rows,
        hot_size=runtime.region_stride,
        max_union_rows=runtime.max_union_rows,
        device=runtime.device,
        max_topk=runtime.index_group.shared_topk.device_topk_rows.shape[1],
    )


def _allocate_attention_lengths(runtime):
    '''真实 :48：C8 量化（kv_dtype=int8/fp8_e4m3fn）才有——
    ①arange(max_swap_rows+1) 长度阶梯 ②(1,) 当前实际长度槽（运行时标量）'''
    if runtime.kv_dtype not in (torch.int8, torch.float8_e4m3fn):
        return None
    return (
        torch.arange(runtime.max_swap_rows + 1, dtype=torch.int32, device=runtime.device),
        torch.empty((1,), dtype=torch.int32, device=runtime.device),
    )


def prepare_hisparse_workspaces(forward_context) -> None:
    '''真实 :58（模块级）：profile 量显存**之前**给每个 index_group 备两样
    常驻资源——①ResolverWorkspace（组级 scratch）②C8 attention lengths。
    docstring 原话："Core's total-consumption measurement includes these
    retained allocations"——量显存要含它们，不然 num_blocks 偏大 → OOM。
    真实调用方：NPUWorker.determine_available_memory（worker.py:748）'''
    from vllm.v1.worker.workspace import current_workspace_manager

    for layer in forward_context.values():
        cache = getattr(layer, "hisparse_cache", None)
        if cache is None:
            continue  # 非 HiSparse 层跳过
        runtime = cache.runtime
        group = runtime.index_group
        workspace = getattr(group, "_ascend_profiled_resolver", None)
        if workspace is None:
            # 身份（object()）而不是形状做 key——manager 不保留 runtime/池 owner
            key = ("ascend_hisparse_resolver", object())
            workspace = current_workspace_manager().get_persistent_resource(
                key, lambda runtime=runtime: _allocate_resolver_workspace(runtime)
            )
            group._ascend_profiled_resolver = workspace
        # 落点二：runtime 挂 (workspace, lengths)，绑定期 create_cache_ops 优先取
        if not hasattr(runtime, "_ascend_profiled_cache_ops"):
            runtime._ascend_profiled_cache_ops = (
                workspace, _allocate_attention_lengths(runtime))


class AscendHiSparseBackend(HiSparseBackend):
    '''真实 :65：插件卡本体——Core 生命周期钩子的 NPU 覆写'''

    stats_dtype = torch.int64
    _D2H_BATCH_LIMIT = 2047
    '''真实 :68 注释原话（节选）："Verified for row and page D2H on the
    installed A5 runtime. Use this conservative bound so the driver never
    receives an oversized batch."——驱动不收超尺寸批，动态量上界化'''

    def check_available(self) -> None:
        '''真实 :85：启动自检 fail-fast——校验 P/D 配置、装 host 池
        补丁、确认 AscendC 扩展（swap_blocks_batch/resolver）已编译，
        缺一样立刻 raise，不带病启动'''

    def create_cache_ops(self, runtime) -> "HiSparseNPUOps":
        '''真实 :149-197：绑定期装配算子集——leader 分配 resolver
        工作区（优先复用 profile 期那份 _ascend_profiled_resolver），
        follower 共享 leader 的；造 HiSparseNPUOps 挂回 runtime.cache_ops'''
        group = runtime.index_group
        if runtime is group.leader:
            workspace = getattr(group, "_ascend_profiled_resolver", None) \
                or _allocate_resolver_workspace(runtime)
        else:
            leader_ops = group.leader.cache_ops
            workspace = leader_ops.workspace  # follower 共享
        '''→ vllm_ascend/hisparse/cache_ops.py :: HiSparseNPUOps'''
        ops = HiSparseNPUOps(runtime, workspace)
        runtime.cache_ops = ops
        return ops

    def validate_kv_cache_config(self, kv_cache_config) -> None:
        '''真实 :199-245：出图纸后校验 indexer 规格、组几何等'''


class AscendSharedHostHiSparseBackend(AscendHiSparseBackend):
    '''真实 :246 起：共享 host 池变体——MemFabric 多卡同池时
    platform.get_hisparse_backend_cls 返回本类；分配/绑定差异在
    host_pool.py 的 MemFabricSharedHostRegion 配合下完成'''
