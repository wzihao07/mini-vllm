'''对应真实文件：vllm/distributed/kv_transfer/kv_transfer_state.py（:73 起）'''
"""KV 传输并行组的进程级单例初始化。"""

from vllm.distributed.kv_transfer.kv_connector.factory import (
    KVConnectorFactory,
)

_KV_CONNECTOR_AGENT = None
'''进程级单例——scheduler 半边和 worker 半边各在自己的进程里持一份'''


def ensure_kv_transfer_initialized(vllm_config, kv_cache_config) -> None:
    '''真实 :73：Initialize KV cache transfer parallel group（docstring 原话）。
    真实调用方：
    · NPUWorker.initialize_from_config（worker.py:1285）——必须在
      initialize_kv_cache 施工**之前**，施工会把 connector 无关的组
      （如 KV 共享层）注进图纸，晚了 connector 看不见
    · GPU Worker.initialize_from_config（gpu_worker.py:874，同样顺序约束）'''
    global _KV_CONNECTOR_AGENT
    if _KV_CONNECTOR_AGENT is not None:
        return  # 已初始化过（幂等）
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
        _KV_CONNECTOR_AGENT = KVConnectorFactory.create_connector(
            config=vllm_config, role=KVConnectorRole.WORKER,
            kv_cache_config=kv_cache_config,
        )
        '''→ vllm/distributed/kv_transfer/kv_connector/factory.py ::
        KVConnectorFactory.create_connector——造出 worker 半边
        （HiSparse 例：HiSparseConnectorWorker）'''
