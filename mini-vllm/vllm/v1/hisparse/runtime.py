'''对应真实文件：vllm/v1/hisparse/runtime.py（v0.34.0 行号）'''
"""HiSparse 干活者（HiSparseRuntime）＋ 句柄（HiSparseCacheHandle）。

一句话分工：句柄是 attention 面前的门面（拿表、换入）；干活者持有全部设备侧状态
（热区张量、dg、LRU、host 池视图）。一层一个干活者；同 index group 里一个 leader
带一串 follower（共享组级状态）。
"""


class HiSparseIndexGroup:
    """组级共享状态（leader 的干活者创建，follower 复用）。"""

    def __init__(self, device, max_num_reqs, region_stride, max_swap_rows, top_k):
        '''
        :606 dg（device_global_indices）：反查表"内容→槽"，(max_num_reqs, region_stride)，
        int32，初始全 -1。第 s 个条目＝该请求热区第 s 槽当前缓存内容对应的
        全局行号（source 池坐标）；行号＝state row（跟请求走，不跟 batch 座位走）
        '''
        self.device_global_indices = full((max_num_reqs, region_stride), -1, dtype=int32)
        '''
        :613-616 lru_slots：热区槽的 LRU 淘汰顺序，int16（NPU arange 不支持
        int16 输出，先生成 int32 再转——:612 注释）
        '''
        self.lru_init = arange(region_stride).to(int16)
        self.lru_slots = self.lru_init.repeat(max_num_reqs, 1)
        '''搬运统计'''
        self.swap_stats = zeros(max_num_reqs)


class HiSparseRuntime:
    def __init__(self, config, max_num_reqs, kv_dtype, device, index_group=None):
        self.max_num_reqs = max_num_reqs
        self.kv_dtype = kv_dtype
        '''
        :660 region_stride ＝ device_buffer_size（每请求热区行数；
        None 时自动解析为 (max_decode_query_len+1)×topk，:131-138）
        '''
        self.region_stride = config.device_buffer_size
        ''':671 leader 判定：index_group 为 None 的是组主（自己建组），follower 传入共享组'''
        self.is_group_leader = index_group is None
        if index_group is None:
            index_group = HiSparseIndexGroup(device, max_num_reqs, self.region_stride)
        self.index_group = index_group
        '''由 initialize_hisparse_runtime_buffers 注入'''
        self.request_state_indices: Tensor | None = None

    '''── 状态生命周期 ─────────────────────────────────────────'''
    def begin_forward(self):
        ''':843 每步开跑时把 _swap_step 归零。真实调用链：句柄.prepare_group_for_batch(:1158)→_prepare_for_batch(:1163)→本方法'''
        self._swap_step = 0

    def reset_hot_state(self):
        '''
        :817-825 图捕获重置用：dg 整体清 -1（注释原话 "hits become misses"）、
        LRU 复位、统计清零。调用链：connector.reset_capture_state → 这里
        '''
        self.index_group.device_global_indices.fill_(-1)
        self.index_group.lru_slots.copy_(self.index_group.lru_init.expand_as(...))

    def invalidate_sorted_slots(self, sorted_slots, state_indices):
        '''
        :827-841 请求结束/块释放时的失效通道：拿待吊销的全局行号列表，
        在受影响 state row 的 dg 行里 searchsorted 撞中才清 -1。
        这就是"回收行在新主人来之前被清空"的机制
        '''
        ...

    '''── 换入（decode 读路径的心脏）────────────────────────────'''
    def swap_in(self, *, resident, req_id_per_token, block_table, logical_topk_indices):
        """对 top-k 选中的每个 token 做三级查找，保证它们的行在本层热区可用。

        只有 leader 真解析（组内一次）；follower 各自把行搬进自己的热区。
        三级顺序（对每个 token）：
        ①查 residency（state row 索引，值=驻留池页号，非 0 → 直读驻留页，零拷贝，完）
        ②驻留没有 → 算全局行号 = block_table[页号]×128+偏移（host 坐标）
          → 到 dg 该 state row 搜 → 命中：热区槽已有，直接读
        ③都没有 → miss：从 host 池该行 DMA 进热区某槽（LRU 挑牺牲槽）＋更新 dg
        """
        '''
        :904-925 把全部输入交给平台算子（Ascend 上是他的 resolver，见 cache_ops.py）：
        cache_ops.hisparse_resolve_residency(
        host_cache, hot.cache, hot_block_table, topk, device_global_indices,
        lru_slots, request_state_indices, region_stride, ..., block_table)
        '''
        ...
        '''产出 physical_topk_indices：每个选中 token 的物理行址（attention 直接读）'''
        return physical_topk_indices


class HiSparseCacheHandle:
    """attention 面前的门面（:1126）。"""

    def __init__(self, runtime: HiSparseRuntime):
        self.runtime = runtime
        ''':1131-1132 草稿层的行在目标前向之后写'''
        self.draft_layer = False
        self._reset_binding_state()

    def _reset_binding_state(self):
        '''
        :1136-1151 绑定态字段：view（驻留张量视图）、block_table（＝residency 表，
        state row 索引！）、source_block_table（batch 行索引）、slot_mapping、
        dummy_batch、req_id_per_token、decode_batch ...
        '''
        self.view = None
        self.block_table: Tensor | None = None
        self.source_block_table: Tensor | None = None
        self.dummy_batch = False

    def prepare_group_for_batch(self, attn_metadata):
        ''':1158 组主开跑时对组里每个成员跑 _prepare_for_batch（含 begin_forward）'''
        for cache in self.index_group_caches:
            cache._prepare_for_batch(attn_metadata)

    def swap_in(self, req_id_per_token, block_table, logical_topk_indices):
        ''':1227 门面薄壳：转给 runtime.swap_in（self 当 resident 参数）'''
        return self.runtime.swap_in(resident=self)


def create_hisparse_cache_handle(vllm_config, model_top_k, *, is_index_group_leader):
    ''':1269 层登记时造句柄（+干活者）。max_swap_rows 来自 vllm_config（推测容量）'''
    ...


def initialize_hisparse_runtime_buffers(cache_handles, *, max_num_reqs):
    '''
    :1252 造组内共享的 request_state_indices：(max_num_seqs,) int32，
    含义 request_state_indices[batch行] = state row（连接器 worker 每步重灌，
    未绑定位置是 -1）。每个干活者持有同一张量的引用
    '''
    ...
