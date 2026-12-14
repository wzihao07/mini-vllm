'''对应真实文件：vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py'''
"""HiSparse 连接器——scheduler 半边（真实类清单 :57/:67/:95/:223）：
HiSparseConnectorMetadata / HiSparseConnectorWorkerMetadata /
HiSparseConnectorScheduler / HiSparseConnector。

骑在调度循环上的钩子集：不接管调度，只在固定时刻被叫。
"""

from vllm.v1.core.hisparse.coordinator import HiSparseCoordinator


class HiSparseConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config):
        self.connector_scheduler = HiSparseConnectorScheduler(vllm_config, ...)
        '''worker 半边（见 worker.py 的 HiSparseConnectorWorker）'''
        self.connector_worker = HiSparseConnectorWorker(...)

    '''调度器调的钩子（真实 :223 起的方法清单节选）：'''

    def get_num_new_matched_tokens(self, request, num_computed_tokens) -> int:
        '''调度前问："host 侧已经备好多少前缀？" 恒答 0——host 命中走
        source 池的块哈希（HiSparseSourceManager），不走连接器协议'''
        return 0

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        ''':274-281 调度器把发块窗口递给连接器——驻留管家在这里被创建
        并挂上（get_hisparse_coordinator：记忆化扫描→无则新建→回挂各族）'''
        from vllm.v1.core.hisparse.coordinator import get_hisparse_coordinator

        self.connector_scheduler.bind_coordinator(
            get_hisparse_coordinator(
                kv_cache_manager,
                import_step_tokens=self.connector_scheduler.import_step_tokens,
            )
        )

    def requires_kv_delivery(self) -> bool:
        '''真实 :282-284 return False——scheduler :201 读它决定
        是否等 KV 送达才跑（加载在 pre_forward 已同步启动）'''
        return False

    def build_connector_meta(self, scheduler_output) -> "HiSparseConnectorMetadata":
        '''步末钩子（scheduler 半边实现见 HiSparseConnectorScheduler:126）：
        ①推进驻留管家（每请求 advance_scheduled → plan_prefix_materialization
        ＋update_residency，三阶段）——一步决策、下一步生效；
        ②打包元数据（host 块拷贝清单、驻留更新、state row 映射）随
        SchedulerOutput 发 worker 半边。真实 :131 还置 has_sync_kv_loads=True
        （加载必须在前向前开始）'''
        scheduled_requests = tuple(
            (request.req_id, request.num_computed_tokens)
            for request in scheduler_output.scheduled_new_reqs
        )
        self.connector_scheduler.coordinator.advance_scheduled(scheduled_requests)
        return HiSparseConnectorMetadata(host_block_copies=[], residency_updates=[])

    def register_kv_caches(self, kv_caches) -> None:
        '''绑定期钩子：张量视图登记（转 worker 半边）'''
        ...

    def reset_capture_state(self) -> None:
        '''图捕获重置入口——真实调用方 kv_connector.py:134
        （worker 侧包装层捕获前调）→ worker.reset_hot_state（dg 全清）'''
        self.connector_worker.reset_hot_state()

    def finish_forward(self) -> None:
        '''前向结束钩子——真实调用方 kv_connector.py:131/:173
        （worker 侧 KVConnectorBase 包装层在每步收尾时调）'''
        self.connector_worker.finish_forward()

    def start_load_kv(self, forward_context, **kwargs):
        '''真实 :338-356：包装层 pre_forward（has_sync_kv_loads=True）调这里 →
        connector_worker.start_step(:407)——state row 重灌/驻留更新/DMA 总入口'''
        self.connector_worker.start_step(metadata, request_state_indices, request_ids)


class HiSparseConnectorScheduler:
    ''':95 scheduler 侧的账房：持驻留管家的引用，步末推进三阶段'''
    def __init__(self, vllm_config):
        '''驻留管家（HiSparseCoordinator）——bind 时挂上'''
        self.coordinator: HiSparseCoordinator | None = None


class HiSparseConnectorMetadata(KVConnectorMetadata):
    ''':57 步末元数据（真实字段：host 块拷贝清单、驻留更新、state row 映射）'''
    host_block_copies: list
    residency_updates: list

# 工厂真身在 vllm/distributed/kv_transfer/kv_connector/factory.py ::
# KVConnectorFactory.create_connector（scheduler.py:177 调用）——按配置实例化本类
