'''对应真实文件：vllm_ascend/hisparse/backend.py（:86/:142/:200 起）'''
"""Ascend 的 HiSparse 后端：子类化 Core 的 HiSparseBackend，提供 NPU 算子集。

真实类清单：AscendHiSparseBackend:86 / AscendSharedHostHiSparseBackend:270
（共享 host 池变体）。
"""

from vllm.v1.hisparse.backend import HiSparseBackend


def _allocate_resolver_workspace(runtime):
    '''真实 :36：组级 scratch 的工厂——四个尺寸全来自 runtime：
    max_rows=max_swap_rows（并发搬运上限）/ hot_size=region_stride
    （热区行数）/ max_union_rows / max_topk（indexer 的
    shared_topk.device_topk_rows.shape[1]）'''
    from vllm_ascend.hisparse.cache_ops import ResolverWorkspace

    return ResolverWorkspace(
        max_rows=runtime.max_swap_rows,
        hot_size=runtime.region_stride,
        max_union_rows=runtime.max_union_rows,
        device=runtime.device,
        max_topk=runtime.index_group.shared_topk.device_topk_rows.shape[1],
    )


def _allocate_attention_lengths(runtime):
    '''真实 :48：C8 量化（kv_dtype=int8/fp8_e4m3fn）才分配，否则 None。
    docstring 说的 "fresh C8 lengths for each consumed binding
    generation" 就是这份'''
    if runtime.kv_dtype not in (torch.int8, torch.float8_e4m3fn):
        return None
    return (
        torch.arange(runtime.max_swap_rows + 1, dtype=torch.int32, device=runtime.device),
        torch.empty((1,), dtype=torch.int32, device=runtime.device),
    )


class AscendHiSparseBackend(HiSparseBackend):
    def create_cache_ops(self, runtime) -> "HiSparseNPUOps":
        '''真实调用方：Core runtime 绑定期（经 platform 钩子反射进来）'''
        group = runtime.index_group
        '''组内所有权模式：leader 分配 resolver 工作区，follower 共享 leader 的'''
        if runtime is group.leader:
            workspace = _allocate_resolver_workspace(runtime)
        else:
            leader_ops = group.leader.cache_ops
            if not isinstance(leader_ops, HiSparseNPUOps):
                raise RuntimeError("Bind the HiSparse leader before follower caches.")
            workspace = leader_ops.workspace
        ''':142-198 造算子集（映射表＋工作区＋量化时的注意力长度表），
        挂回干活者（resolver 调用点从这里取）'''
        '''→ vllm_ascend/hisparse/cache_ops.py :: HiSparseNPUOps'''
        ops = HiSparseNPUOps(...)
        runtime.cache_ops = ops
        return ops

    def validate_kv_cache_config(self, kv_cache_config) -> None:
        '''真实调用方：EngineCore 出图纸后（Platform 反射调用）'''
        ''':200-204 校验 indexer 规格等'''
        ...


class AscendSharedHostHiSparseBackend(AscendHiSparseBackend):
    '''共享 host 池变体（:270 起）：多 rank 共用一个 host 池时的注册/绑定差异'''


def prepare_hisparse_workspaces(forward_context) -> None:
    '''真实 :58（模块级函数）：profile 量显存**之前**给每个
    index_group 备两样常驻资源——①ResolverWorkspace（组级 scratch）
    ②C8 attention lengths 表。docstring 原话："Core's total-consumption
    measurement includes these retained allocations"——这些是常驻的、
    真绑定期 create_cache_ops 复用同一份，Core 的总量测量必须含它们；
    不然量出的余量偏大 → num_blocks 偏大 → 施工即 OOM。

    真实调用方：NPUWorker.determine_available_memory（worker.py:748）
    ——profile_run 前一步。'''
    from vllm.v1.worker.workspace import current_workspace_manager

    for layer in forward_context.values():
        cache = getattr(layer, "hisparse_cache", None)
        if cache is None:
            continue  # 非 HiSparse 层跳过
        runtime = cache.runtime
        group = runtime.index_group
        workspace = getattr(group, "_ascend_profiled_resolver", None)
        if workspace is None:
            # 用"身份"（object()）而不是形状做 key（真实注释原话
            # "Identity, not shape, separates groups"）：manager 的
            # key 不保留 runtime 或 Host 池/Graph owner——防泄漏
            key = ("ascend_hisparse_resolver", object())
            workspace = current_workspace_manager().get_persistent_resource(
                key, lambda runtime=runtime: _allocate_resolver_workspace(runtime)
            )
            group._ascend_profiled_resolver = workspace
        # 落点二：runtime 上挂 (workspace, lengths) 二元组，
        # 绑定期 create_cache_ops 优先取这份
        if not hasattr(runtime, "_ascend_profiled_cache_ops"):
            runtime._ascend_profiled_cache_ops = (
                workspace, _allocate_attention_lengths(runtime))
