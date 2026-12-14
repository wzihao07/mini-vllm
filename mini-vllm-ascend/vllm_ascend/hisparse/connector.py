'''对应真实文件：vllm_ascend/hisparse/connector.py（20 行）'''
"""连接器总装薄壳：把 Ascend 的 worker 半边注册进 Core 连接器。"""

from vllm.v1.kv_connector.hisparse import HiSparseConnector as CoreHiSparseConnector


class HiSparseConnector(CoreHiSparseConnector):
    '''真实 :11：薄壳——Core 连接器＋Ascend worker 半边的组装点。
    KVConnectorFactory.create_connector 按配置反射到此类'''

    def __init__(self, vllm_config, role, kv_cache_config):
        '''真实 :12：role 决定造哪个半边（SCHEDULER/CORE 走 Core 实现，
        WORKER 走 vllm_ascend/hisparse/worker.py :: AscendHiSparseConnectorWorker）'''
