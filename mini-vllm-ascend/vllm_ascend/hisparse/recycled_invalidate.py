'''对应真实文件：vllm_ascend/hisparse/recycled_invalidate.py（134 行）'''
"""回收块失效：块还池后防脏读的最后一道闸。

块被回收进空闲池→可能立刻分给别的请求→若热表/驻留表还留着旧行号，
下一个 top-k 就会读到别人的 KV。本文件在块回收时机上打失效标记。
"""


def _normalize_blocks(block_ids, block_size):
    '''真实 :22：块号归一化（页→行粒度展开）'''


class RecycledGroupInvalidator:
    '''真实 :32：组级失效器——把回收块的行号在表里标失效'''

    def __init__(self, tables, block_size):
        '''真实 :33：持三张表（hot/resident/source）＋块大小'''

    @classmethod
    def bind(cls, worker):
        '''真实 :45：绑定期挂到 worker（缓存句柄上）'''

    def _launch(self, blocks, indices):
        '''真实 :84：发起失效 kernel（设备侧打标，不回 CPU）'''

    def try_call(self, worker, block_ids, indices) -> bool:
        '''真实 :99：尝试失效——本步是否具备条件（缓冲就绪等），
        不具备就返回 False 交给慢路径（保证不丢失效）'''
