'''对应真实文件：vllm/distributed/kv_transfer/kv_connector/factory.py（:27 起）'''
"""KVConnectorFactory：按配置把 connector 类实例化成 scheduler/worker 两个半边。

真实注释原话（NOTE(Kuntai)）：v1 connector 显式拆两角色——
· Scheduler 半边：跟 scheduler 进程同址，只在 Scheduler 类里用
· Worker 半边：跟 worker 进程同址，只在前向上下文/注意力层里用
HiSparse 例：worker 半边真身是
vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py::HiSparseConnectorWorker
"""


class KVConnectorFactory:
    '''真实 :27'''

    @classmethod
    def create_connector(cls, config, role, kv_cache_config):
        '''真实调用方：
        · Scheduler 侧——scheduler.py:177
        · Worker 侧——kv_transfer_state.py::ensure_kv_transfer_initialized
          （NPUWorker.initialize_from_config 第三步）'''
        kv_transfer_config = config.kv_transfer_config
        connector_cls = cls.get_connector_class(kv_transfer_config)
        # HMA（hybrid KV cache manager）启用时校验 connector 支不支持
        return connector_cls(role=role, kv_cache_config=kv_cache_config)
