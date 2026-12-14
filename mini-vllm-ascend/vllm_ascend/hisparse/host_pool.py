'''对应真实文件：vllm_ascend/hisparse/host_pool.py（407 行）'''
"""pinned host 池：source 母本的落地＋固定映射＋MemFabric 共享区。

三件事：①host 内存怎么 pin 住（固定物理页，DMA 地址不变）；
②多卡怎么共享一个池（MemFabric）；③offload 管理器怎么记账。
"""


def validate_hisparse_pd_order(vllm_config) -> None:
    '''真实 :40：P/D 分离部署的顺序校验（decode 机与 prefill 机
    的 host 池拓扑必须一致——backend.check_available 调）'''


class MemFabricSharedHostRegion:
    '''真实 :62：MemFabric 共享 host 区——多卡同池变体
    （platform 选 AscendSharedHostHiSparseBackend 时的地基）'''

    def __init__(self, tensor_sizes: list[int], *, group=None) -> None:
        '''真实 :65：按各池尺寸开共享区（ leader 分配，follower 挂靠）'''

    def _bind_host_pool(self, offload, pool_size: int, group, *, leader: bool) -> None:
        '''真实 :115：把共享区绑成 offload 的 host 池'''

    def cleanup(self) -> None:
        '''真实 :155：进程退出时归还共享区'''


class MappedHostTensor:
    '''真实 :160：固定映射的 host 张量——DMA 引擎看它的地址**恒定**，
    变的是内容（图捕获/间接寻址原则在 host 侧的落点）'''

    def __init__(self, tensor: torch.Tensor, *,
                 memfabric_device_ptr: int | None = None) -> None:
        '''真实 :167：pin＋注册 DMA 映射，记 device 侧指针'''

    def address_of(self, tensor: torch.Tensor) -> int:
        '''真实 :221：取映射地址（行级 DMA 的目的地址查询）'''

    def close(self) -> None:
        '''真实 :230：解除映射'''


def allocate_mapped_host(shape, dtype, *, memfabric: bool = False) -> torch.Tensor:
    '''真实 :242：开一块固定映射的 host 内存（source 池的母本就从这来）'''


def uses_memfabric_pd(transfer) -> bool:
    '''真实 :310：本部署是否 MemFabric P/D'''


class AscendHiSparseOffloadManager:
    '''真实 :332：offload 记账——host 池水位、页分配、写回账本
    （source 池是"host 命中的账本"说的就是这里的账）'''
