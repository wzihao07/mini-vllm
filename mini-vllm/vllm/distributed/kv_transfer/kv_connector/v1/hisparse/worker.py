'''对应真实文件：vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py'''
"""HiSparse 传话插件对——worker 半边。state row 的登记、失效通道、host DMA 都在这。"""


class HiSparseConnectorWorker:
    def __init__(self, cache_handles):
        self.cache_handles = cache_handles
        ''':325-334 组内必须共享同一张 request_state_indices（校验后取引用）'''
        self.request_state_indices = cache_handles[0].runtime.request_state_indices
        ''':339 失效器：块释放时按 state row 清 dg 条目'''
        self._pending_invalid_block_ids: list = []  # 待失效块 id 积压（:444 收集）
        '''待失效的块 id 积压（:444 收集）'''
        self._pending_invalid_block_ids: list = []

    '''── 每步开跑（前向之前）──────────────────────────────────'''
    def start_step(self, metadata: HiSparseConnectorMetadata, request_state_indices, request_ids):
        '''
        真实调用链：model_runner:2124 → kv_connector.pre_forward →
        HiSparseConnector.start_load_kv(kvconnector:338) → 本方法(:350调)。
        :407 每步入口，四件事：
        ① host 块 DMA（prefill 暂存的整块搬运，块粒度——区别于 decode 的行粒度）
        self._copy_host_blocks(metadata.host_block_copies, ...)
        ② 失效积压落账（释放块的行号进失效通道 → dg 条目清 -1）
        '''
        if self._pending_invalid_block_ids:
            self.invalidate_blocks(self._pending_invalid_block_ids, request_state_indices)
        '''③ ★ state row 映射重灌（:445-446）'''
        if request_state_indices is not None:
            self.set_request_state_indices(request_state_indices)
        '''
        ④ 驻留更新写 residency 表（调度器侧管家决策的执行端）
        update_hisparse_residency(metadata.residency_updates, ...)
        '''

    def set_request_state_indices(self, indices):
        '''
        :367-378 换算表整体刷新："Attention indexes persistent request state by
        input-batch row"。先 fill(-1) 再拷贝——未绑定的 batch 行显式为 -1
        （胶水里 U 的判定就是消费这个语义）
        '''
        if self.backend.is_current_stream_capturing():
            '''图捕获中不动表'''
            return
        self.request_state_indices.fill_(-1)
        self.request_state_indices[: indices.numel()].copy_(indices)

    def reset_hot_state(self):
        ''':554-556 对组里每个干活者跑 runtime.reset_hot_state'''
        for handle in self.cache_handles:
            handle.runtime.reset_hot_state()

    def invalidate_blocks(self, block_ids, indices):
        '''真实 :537-553：块释放 → 行号列表 → 逐 runtime 调'''
        for runtime in self.cache_handles:
            runtime.invalidate_sorted_slots(sorted_slots, state_indices)

    def register_kv_caches(self, kv_caches):
        ''':301 model_runner:7083 调用：张量视图登记，随后触发 binding.py 的绑定'''
        ...


# 真实文件没有独立的失效器类：失效逻辑就是本类 invalidate_blocks 的体内实现
