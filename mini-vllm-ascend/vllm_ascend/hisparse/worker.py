'''对应真实文件：vllm_ascend/hisparse/worker.py（69 行）'''
"""连接器 worker 半边：设备侧执行器（DMA 初始化＋页恢复＋块失效）。

scheduler 半边在 Core（HiSparseConnectorScheduler）；两半各在自己的
进程，经 KVConnectorFactory.create_connector 分别实例化。
"""

from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker as _core,
)


class AscendHiSparseConnectorWorker(_core.HiSparseConnectorWorker):
    '''真实 :14：子类化 Core 的 worker 半边，接上 NPU 的 DMA 执行器'''

    def initialize(self, *args, **kwargs):
        '''真实 :15：初始化（host 池挂接＋元数据注册）'''

    def _init_dma(self):
        '''真实 :48：DMA 通道初始化（固定映射、批量上界 2047）'''

    def _restore_pages(self, transfers):
        '''真实 :52：页恢复——host→device 批量上行（驻留页回迁）'''

    def invalidate_blocks(self, block_ids, request_state_indices):
        '''真实 :59：块失效入口
        → vllm_ascend/hisparse/recycled_invalidate.py :: try_call'''

    def _finish_previous_step(self) -> None:
        '''真实 :64：结算上一步挂起的搬运（每步开头，与
        NPUModelRunner.execute_model 的 d2h_retire 同一时序哲学）'''
