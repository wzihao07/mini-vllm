'''对应真实文件：vllm/v1/core/sched/scheduler.py（:86 起，3934 行的骨架版）'''
"""Scheduler(SchedulerInterface)：排批＋发块＋连接器钩子。

HiSparse 的驻留决策每步都从这条链经过。
"""


class Scheduler(SchedulerInterface):
    def __init__(self, vllm_config):
        self.scheduler_config = vllm_config.scheduler_config
        ''':177 连接器（HiSparse 的"传话插件对"scheduler 半边）经工厂造'''
        '''点 create_connector 跳 → kv_connector/factory.py :: KVConnectorFactory
        （真实经 KVConnectorFactory 按配置选实现）'''
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        self.connector = KVConnectorFactory.create_connector(vllm_config)
        ''':201 是否要求 KV 送达才能跑（HiSparse 依赖此语义）'''
        self.requires_kv_delivery = self.connector.requires_kv_delivery()
        ''':351 发块窗口：Scheduler 自己造 KVCacheManager
        （它进而造 coordinator 和各族 single_type manager）'''
        '''点 KVCacheManager 跳 → vllm/v1/core/kv_cache_manager.py'''
        from vllm.v1.core.kv_cache_manager import KVCacheManager

        self.kv_cache_manager = KVCacheManager(kv_cache_config)
        ''':384 绑定：连接器拿到 kvcm 的引用——HiSparse 的驻留管家
        （HiSparseCoordinator）在这里被延迟创建'''
        self.connector.bind_kv_cache_manager(self.kv_cache_manager)
        self.running: list = []

    def add_request(self, request: Request) -> None:
        ''':3065 请求入队；有连接器时先过 on_new_request 钩子（:3084）'''
        self.connector.on_new_request(request)
        self.waiting.append(request)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        ''':716 每步排批。真实体内含预算计算、chunked prefill、抢占等
        （数千行状态机，此处留骨架和钩子顺序）'''
        '''步首 :762：kv_cache_manager.new_step_starts()'''
        self.kv_cache_manager.new_step_starts()
        '''
        ── 钩子①（调度中，:1178）：问连接器 host 侧前缀命中 ──
        HiSparse 的实现恒答 0——host 命中走 source 池的前缀哈希
        （HiSparseSourceManager），不走这条
        '''
        ''':686 连接器自己的账走 get_computed_blocks_for_connector；
        :691/:1246 普通前缀命中走 get_computed_blocks'''
        ''':1178 连接器钩子（HiSparse 恒答 0）——真实在这查'''
        connector_prefill_hits = self.connector.get_num_new_matched_tokens(req, req.num_computed_tokens)
        connector_hits = self.kv_cache_manager.get_computed_blocks_for_connector(req)
        hits = self.kv_cache_manager.get_computed_blocks(req)
        '''── 排批：decode 全保＋prefill 按 max_num_batched_tokens 切片 ──'''
        scheduled = ...
        '''── 发块：allocate_slots（前缀命中块先查 get_computed_blocks）──'''
        blocks = self.kv_cache_manager.allocate_slots(req, num_new_tokens, ...)
        '''── 钩子②（分配后，:1544/:3271）：连接器更新分配态 ──
        HiSparse 的驻留管家推进（advance_scheduled→update_residency）
        在连接器自己的步末元数据构建里发生（build_connector_meta 内）'''
        self.connector.update_state_after_alloc(req, blocks)
        '''步末（真实 :1808-1812）：打包连接器元数据——驻留管家推进
        （update_residency）就发生在这个调用的体内'''
        scheduler_output = SchedulerOutput(...)
        if self.connector is not None:
            scheduler_output.kv_connector_metadata = self._build_kv_connector_meta(
                self.connector, scheduler_output
            )
        return scheduler_output

    def _build_kv_connector_meta(self, connector, scheduler_output):
        '''真实 :1840-1843：薄壳转发（多 connector 场景的统一入口）'''
        return connector.build_connector_meta(scheduler_output)

    def update_from_output(self, scheduler_output, engine_core_outputs):
        ''':2301 记账：完成 token 计数、结束请求出队——出队时调连接器的
        request_finished（:3529；HiSparse 在这里释放页/state row）'''
        ...
        ''':3229-3231 真实：结束先 free 全部块；连接器要求延迟释放的
        请求改走 pop_blocks_for_free（先弹出暂不还池，等镜像完成）'''
        self.kv_cache_manager.free(req)
        blocks = self.kv_cache_manager.pop_blocks_for_free(req)
        delay_free, kv_xfer_params = self.connector.request_finished(req, blocks)
