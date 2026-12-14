'''对应真实文件：vllm_ascend/hisparse/cache_ops.py（566 行）'''
"""算子集：resolver 三级查找（读路径心脏）＋行级搬运（scatter/pack/gather）。

贯穿例：indexer 给出 top-k 行引用后，resolver 查三级账本——
hot 表（命中→热区行号）→ resident 表（命中→驻留页，搬上行）→
source 表（miss→host 母本，登记搬运）。产出 physical_topk。
"""


def _load_resolver():
    '''真实 :36：import vllm_ascend_C 取 AscendC resolver 句柄
    （csrc/attention/hi_sparse_resolve_residency/——PR #20926 唯一自研 C++）'''


class ResolverWorkspace:
    '''真实 :45，docstring 原话："Fixed scratch shared by one index group
    on its ordered copy stream"——组级固定 scratch（leader 造，follower 共享）'''

    def __init__(self, max_rows, hot_size, max_union_rows, device, *, max_topk=None):
        '''约束（真实 :53-55）：0 < max_union_rows <= hot_size <= 32768'''
        self.max_rows = max_rows
        self.hot_size = hot_size
        self.max_union_rows = max_union_rows
        self.max_topk = hot_size if max_topk is None else max_topk
        self.native = _load_resolver()
        # 真实 :62-63 注释原话："One resolved Host row per selected token,
        # not per Hot-cache slot"——按被选中 token 计，不按 Hot 槽位计
        self.first_refs = torch.empty(
            max_rows * self.max_topk, dtype=torch.int32, device=device)
        self.errors = torch.zeros((max_rows, 8), dtype=torch.int32, device=device)


def _cache_layout(host_cache, hot_cache) -> tuple:
    '''真实 :66：校验 host/hot 两池的行宽一致（字节级），返回布局四元组'''


class HiSparseNPUOps:
    '''真实 :117：绑定期装配的算子集（backend.create_cache_ops 造），
    挂在 runtime.cache_ops 上——resolver 调用点从这里取'''

    def __init__(self, runtime, workspace: ResolverWorkspace):
        '''真实 :121：持 runtime＋组级 workspace'''

    def hisparse_resolve_residency(
        self, host_cache, hot_cache, hot_block_table, topk_indices,
        device_global_indices, lru_slots, request_state_indices,
        region_stride, max_union_rows, swap_stats, physical_topk_indices,
    ) -> None:
        '''真实 :136：三级查找入口——查 hot 表 → resident 表 → source 表，
        产出 physical_topk（device 行号）＋swap 行清单（要搬的 host 行）。
        参数就是 ResolverWorkspace 的缓冲＋三张表（源码签名原样）'''

    def _resolve(self, workspace: ResolverWorkspace, arguments) -> None:
        '''真实 :254：调 native resolver 的薄壳（workspace.first_refs
        /errors 就是它的输出缓冲）'''

    def hisparse_gather_compact(self, *args, **kwargs):
        '''真实 :292：按解析结果紧凑 gather（去洞）'''

    def hisparse_gather_plan(self, *args, **kwargs):
        '''真实 :297：gather 的规划（哪些行、什么顺序——间接寻址的清单）'''

    def _gather(self, *args, **kwargs):
        '''真实 :320：执行 gather（device 内行搬运）'''

    def hisparse_invalidate_written_slots(self, *args, **kwargs):
        '''真实 :369：写完的槽位失效标记（防 stale 复用——
        与 recycled_invalidate.py 呼应）'''


def gather_resident_rows(source, destination, row_ids) -> None:
    '''真实 :456：驻留页行 gather（resident → hot 上行搬运）'''


def pack_attention_rows(packed_cache, physical_topk, selected_latent_out,
                        selected_rope_out, latent_dim) -> None:
    '''真实 :498：把选中的 nope/rope 行打包进紧凑布局
    （attention 吃的输入就是这份）'''


def scatter_packed_kv(k_nope, k_rope, packed_cache, slot_mapping,
                      num_valid_rows=None) -> None:
    '''真实 :533：KV 写回——新算的 K 按 slot_mapping 散进 packed 池
    （slot_mapping 填 -1 时跳写——profile 假前向就靠这个）'''
