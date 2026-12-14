'''对应真实文件：vllm_ascend/hisparse/host_mirror.py（331 行）'''
"""eager host mirror：行级 DMA 的连接器包装。

HiSparse 的 D2H/D2H 搬运走"有序拷贝流"，不在计算图里——本文件把它
包装成连接器协议（pre_forward/finish_forward），让调度侧可见可控。
"""


def _host_disjoint(caches, draft_layers) -> bool:
    '''真实 :10：本机各池与 draft 层的 host 区不重叠（防误写）'''


class _DirectMirrorSources:
    '''真实 :86：直连镜像源（哪些池参与行级 DMA）'''

    def bind(cls, worker, speculator):
        '''真实 :95：绑定期挂到 worker（speculator 存在时带 draft 层）'''

    def can_defer(self, worker) -> bool:
        '''真实 :115：本步可否延迟（拷贝流没堵就能等）'''


class HostMirrorConnector:
    '''真实 :131：连接器包装——把行级 DMA 接进连接器协议。
    NPUModelRunner.execute_model 开头的
    mirror.begin_execution(not dummy_run and not is_profile)
    说的就是它（真实 model_runner.py:766-767）'''

    def __getattr__(self, name):
        '''真实 :161：兜底转发（与 WorkerWrapperBase 同款技巧——
        本类是包装器，不继承被包装的连接器基类）'''

    def begin_execution(self, allow_step: bool) -> None:
        '''真实 :170：每步前向开头调——上一步的挂起搬运是否放行'''

    def pre_forward(self, scheduler_output, input_batch=None,
                    attn_metadata=None):
        '''真实 :176：前向前收搬运任务（看 scheduler_output 的退驻清单）'''

    def finish_forward(self) -> None:
        '''真实 :188：前向后收尾——join_pending 或挂异步'''

    def join_pending(self) -> None:
        '''真实 :164：等拷贝流排空（确定性场合才调）'''
