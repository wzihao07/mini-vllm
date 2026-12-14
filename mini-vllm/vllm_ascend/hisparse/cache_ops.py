'''对应真实文件：vllm_ascend/hisparse/cache_ops.py（:45/:117/:498 起）'''
"""ResolverWorkspace＋HiSparseNPUOps＋pack_attention_rows。

核心是 hisparse_resolve_residency（PR #20926 的 AscendC resolver）——
三级查找的设备端实现，decode 读路径的心脏。
"""


class ResolverWorkspace:
    '''真实 :45，docstring 原话："Fixed scratch shared by one index group
    on its ordered copy stream"——一个 index group 的组级固定 scratch
    （leader 造，follower 共享）。★ 融合算子适配分支反复调尺寸的就是它'''

    def __init__(self, max_rows, hot_size, max_union_rows, device, *, max_topk=None):
        '''尺寸约束（真实 :53-55）：0 < max_union_rows <= hot_size <= 32768，
        且 0 < max_topk <= hot_size'''
        self.max_rows = max_rows
        self.hot_size = hot_size
        self.max_union_rows = max_union_rows
        self.max_topk = hot_size if max_topk is None else max_topk
        self.native = _load_resolver()  # AscendC resolver（PR #20926）
        # 真实 :62-63 注释原话："One resolved Host row per selected token,
        # not per Hot-cache slot"——按被选中 token 数计，不按 Hot 槽位计
        self.first_refs = torch.empty(
            max_rows * self.max_topk, dtype=torch.int32, device=device)
        self.errors = torch.zeros(
            (max_rows, 8), dtype=torch.int32, device=device)


class HiSparseNPUOps:
    def __init__(self, workspace):
        self.workspace = workspace

    def hisparse_resolve_residency(
        self,
        host_cache,
        hot_cache,
        hot_block_table,
        topk_indices,
        device_global_indices,
        lru_slots,
        request_state_indices,
        region_stride,
        max_union_rows,
        swap_stats,
        physical_topk_indices,
        attention_block_stride,
        req_id_per_token,
        block_table,
        block_size,
    ):
        '''对每个 top-k token 依次三级查找（kernel 内并行）：

        ① 驻留页：查 residency[state_row][页号]（值＝显存驻留池页号，0=null）
           非 0 → 直接读驻留页（零拷贝），物理址＝驻留页×128＋偏移，结束
        ② 热区：全局行号 = block_table[batch行][页号]×128＋偏移（host 坐标）
           → 在 dg[state_row] 行里搜该值：命中 → 物理址＝热区基址＋槽位，结束
        ③ miss：从 host_cache 该行 DMA 进热区（LRU 挑槽）＋更新 dg 条目
           ＋把这对（源，目的槽）记进 swap 清单（异步搬运）

        产出 physical_topk_indices 交给 attention 直接读；同时维护 dg/LRU。
        '''
        torch.ops._C_ascend.hisparse_resolve_residency(...)


def pack_attention_rows(packed_cache, physical_topk, selected_latent_out, selected_rope_out, latent_dim) -> None:
    ''':498 把选中的物理行打包进连续工作区，供稀疏 attention 一次读'''
    ...
